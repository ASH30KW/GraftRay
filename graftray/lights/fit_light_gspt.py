#!/usr/bin/env python
"""Radiance-only light fit with OUR path tracer (gs_pt_render, OptiX backend)
and FIXED emitter geometry, e.g. the GT rectangles of gt_light.json.

Same method as fit_light_mitsuba.py, with the Gaussian scene in place of the
Mitsuba one: the image is linear in each emitter's radiance, so one render per
emitter per view at unit radiance spans every light the fit can reach, and the
radiance is a small least-squares problem in display space (clipped png pixels
enter as censored, one-sided residuals). No learnable geometry, no sky
texture / sun / indirect scale -- the question this answers is how well the
scene reconstruction alone (geometry + frozen materials + tracer) pins the
radiance when the light's placement is known.

The tracer's firefly clamp (--clamp) is a radiance threshold, so it is NOT
linear in L: a basis at unit radiance is rendered with clamp/--clamp-ref, which
reproduces "clamp at --clamp" exactly for a fit near --clamp-ref.

Usage:
    python -m graftray.lights.fit_light_gspt --ply <ply> --dataset <ds> \\
        --materials-dir <mats> --light gt_light.json --emitter-pt <pt> \\
        --views 16 --holdout 8 --spp 256 --out <dir>
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--ply", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--materials-dir", required=True)
ap.add_argument("--normals-pt", default=None)
ap.add_argument("--light", required=True, help="gt_light.json (geometry only is used)")
ap.add_argument("--emitter-pt", default=None)
ap.add_argument("--clear-emitter-slab", type=float, default=0.0)
ap.add_argument("--albedo-scale", type=float, default=1.0,
                help="global multiplier on the estimated albedo (gs_pt_render "
                     "--albedo-scale); interreflection makes it separable from L")
ap.add_argument("--albedo-linear", action="store_true",
                help="albedo.pt is already linear (e.g. fitted to GT base colour); passed to gs_pt_render")
ap.add_argument("--gt-cloud", default=None,
                help="gt_cloud.npz: swap in GT materials (isolates the material "
                     "error from the reconstruction's share of the radiance error)")
ap.add_argument("--conductor-cloud", default=None,
                help="gt_cloud.npz: GT conductor materials (mirrors) on the matched "
                     "Gaussians; passed to gs_pt_render")
ap.add_argument("--views", type=int, default=16)
ap.add_argument("--holdout", type=int, default=8)
ap.add_argument("--spp", type=int, default=256)
ap.add_argument("--max-depth", type=int, default=8)
ap.add_argument("--clamp", type=float, default=10.0)
ap.add_argument("--clamp-ref", type=float, default=10.0,
                help="radiance the --clamp is meant for; the unit-radiance basis "
                     "is rendered with clamp/clamp-ref")
ap.add_argument("--backend", choices=["warp", "optix"], default="optix")
ap.add_argument("--clip-at", type=float, default=0.98)
ap.add_argument("--censored", action=argparse.BooleanOptionalAction, default=True)
ap.add_argument("--our-light-json", default=None,
                help="a free-param light.json of the learned pipeline, reported "
                     "in the same table")
ap.add_argument("--exclude-views", type=int, nargs="*", default=[],
                help="dataset frames to leave out (e.g. a camera inside geometry)")
ap.add_argument("--skip-render", action="store_true",
                help="reuse the basis renders already in --out")
ap.add_argument("--l-max", type=float, default=200.0,
                help="upper bound of a solved radiance (light_solve's box constraint); small bright "
                     "fixtures (downlights) need more than the default")
ap.add_argument("--gpus", type=int, nargs="*", default=None,
                help="render the per-emitter bases concurrently, one gs_pt_render per "
                     "listed GPU (CUDA_VISIBLE_DEVICES); the fit itself is unchanged")
ap.add_argument("--fixed-shape", action="store_true",
                help="keep the windows' current radiance_rgb as a fixed shape and fit one global scale "
                     "(1 basis render); result.json gets windows_rgb / windows_white")
ap.add_argument("--chroma-fit", action="store_true",
                help="also fit 'fitK': every light's colour restricted to a blackbody chromaticity "
                     "(--cct-lamp for lamps / ceiling lights / other, --cct-window for windows), one shared "
                     "CCT per kind first, then per light; only the brightnesses are solved (bounded, clipped "
                     "display-space LS like fit1/fit3). Written to result.json as L_chroma / cct")
ap.add_argument("--cct-lamp", type=float, nargs=2, default=[2700.0, 6500.0])
ap.add_argument("--cct-window", type=float, nargs=2, default=[5500.0, 6500.0])
ap.add_argument("--out", required=True)
A = ap.parse_args()

OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
DS = Path(A.dataset)
cj = json.load(open(DS / "cameras.json"))
frames = cj["frames"]
HERE = Path(__file__).resolve().parent

# same fit/holdout split as fit_light_mitsuba.py, so the two are comparable
idx = np.linspace(0, len(frames) - 1, A.views + A.holdout).round().astype(int)
is_ho = np.zeros(len(idx), bool)
is_ho[np.linspace(0.5, len(idx) - 0.5, A.holdout).astype(int)] = True
fit_v, ho_v = idx[~is_ho], idx[is_ho]
fit_v = np.array([v for v in fit_v if v not in A.exclude_views])
ho_v = np.array([v for v in ho_v if v not in A.exclude_views])
print(f"{len(frames)} frames -> fit on {len(fit_v)}, holdout {len(ho_v)}")

light = json.load(open(A.light))
wins = light["windows"]
J = len(wins)
shape = None
if A.fixed_shape:
    # keep the windows' current radiance_rgb (relative strength and colour, hand corrections included)
    # and fit one global scale on top of it: a single basis render instead of one per window
    top = light.get("radiance_rgb_linear", [1.0, 1.0, 1.0])
    # not normalised: the fitted scale stays near 1, far from --l-max even for small, very bright lamps
    shape = np.array([w.get("radiance_rgb_linear", w.get("radiance_rgb", top)) for w in wins], np.float64)
    J = 1
gt_rad = np.tile(np.array(light.get("radiance_rgb_linear", [1.0, 1.0, 1.0]), np.float64), (J, 1))
print(f"{J} rect emitters from {A.light}, GT radiance {gt_rad[0].round(4).tolist()}")


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


# ---- basis renders: one gs_pt_render run per emitter, all views ------------
all_v = np.concatenate([fit_v, ho_v])
t0 = time.time()
import os, shutil


def basis_done(j):
    return all((OUT / f"basis_{j}" / f"hdr_view{v:04d}.npy").exists() for v in all_v)


# ---- 1. every basis job up front, in a manifest other workers can read ------
cmds = {}
for j in range(J):
    bdir = OUT / f"basis_{j}"
    lj = {"type": "area_uniform",
          "windows": [dict(w, radiance_rgb=shape[k].tolist()) for k, w in enumerate(wins)] if shape is not None else
                     [dict(w, radiance_rgb=[1.0, 1.0, 1.0] if k == j else [0.0, 0.0, 0.0])
                      for k, w in enumerate(wins)]}
    json.dump(lj, open(OUT / f"basis_{j}.json", "w"), indent=1)
    cmd = [sys.executable, str(__import__("graftray.paths", fromlist=["paths"]).script("gs_pt_render.py")),
           "--ply", A.ply, "--dataset", A.dataset, "--materials-dir", A.materials_dir,
           "--light", str(OUT / f"basis_{j}.json"),
           "--views", *map(str, all_v.tolist()),
           "--spp", str(A.spp), "--max-depth", str(A.max_depth),
           "--clamp", str(A.clamp / A.clamp_ref), "--backend", A.backend,
           "--out", str(bdir)]
    if A.backend == "optix":
        cmd.append("--adaptive-aabb")
    if A.normals_pt:
        cmd += ["--normals-pt", A.normals_pt]
    if A.emitter_pt:
        cmd += ["--emitter-pt", A.emitter_pt]
    if A.clear_emitter_slab > 0:
        cmd += ["--clear-emitter-slab", str(A.clear_emitter_slab)]
    if A.gt_cloud:
        cmd += ["--gt-cloud", A.gt_cloud]
    if A.conductor_cloud:
        cmd += ["--conductor-cloud", A.conductor_cloud]
    if A.albedo_scale != 1.0:
        cmd += ["--albedo-scale", str(A.albedo_scale)]
    if A.albedo_linear:
        cmd += ["--albedo-linear"]
    cmds[j] = cmd
man_p = OUT / "manifest.json"
man = {"J": J, "views": all_v.tolist(), "cmds": {str(j): c for j, c in cmds.items()}}
old = json.load(open(man_p)) if man_p.exists() else None
def _man_norm(mm):
    # interpreter + script path (cmds[*][0:2]) may differ between machines / code layouts;
    # only the arguments decide whether bases are stale.
    return {**mm, "cmds": {k: list(c[2:]) for k, c in mm.get("cmds", {}).items()}}


if old is not None and _man_norm(old) != _man_norm(man) and not A.skip_render:
    # a different light / setting in the same --out: its bases are stale
    for j in range(max(J, old.get("J", 0))):
        shutil.rmtree(OUT / f"basis_{j}", ignore_errors=True)
        shutil.rmtree(OUT / f"basis_{j}.claim", ignore_errors=True)
    print("manifest changed: stale bases removed", flush=True)
if not A.skip_render and old is None:
    for j in range(J):                      # fresh run: no leftovers count as done
        shutil.rmtree(OUT / f"basis_{j}.claim", ignore_errors=True)
json.dump(man, open(OUT / "manifest.tmp", "w"), indent=1)
os.replace(OUT / "manifest.tmp", man_p)

# ---- 2. claim-and-render. A basis is claimed by creating basis_<j>.claim (an
# atomic mkdir), so extra workers (basis_helper.py on other GPUs or machines) can take
# bases of the same fit; the result is the same set of files either way. -----
vis = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x]
gpus = A.gpus if A.gpus else [None]


def claim(j):
    try:
        os.mkdir(OUT / f"basis_{j}.claim")
        open(OUT / f"basis_{j}.claim" / "owner", "w").write(f"{os.uname().nodename} {os.getpid()}\n")
        return True
    except FileExistsError:
        return False


free, running, took = list(gpus), [], []
while True:
    busy = {r[0] for r in running}
    while free:
        pick = None
        for j in range(J):
            if j in busy or basis_done(j):
                continue
            if claim(j):
                pick = j; break
            # someone else holds it: steal only if it looks abandoned
            age = time.time() - (OUT / f"basis_{j}.claim").stat().st_mtime
            limit = max(3 * float(np.median(took)), 1200.0) if took else 2700.0
            if age > limit:
                shutil.rmtree(OUT / f"basis_{j}.claim", ignore_errors=True)
                if claim(j):
                    print(f"  basis {j}: claim stale ({age/60:.0f} min), re-rendering", flush=True)
                    pick = j; break
        if pick is None:
            break
        g = free.pop(0)
        env = dict(os.environ)
        if g is not None:
            env["CUDA_VISIBLE_DEVICES"] = vis[g] if g < len(vis) else str(g)
        log = open(OUT / f"basis_{pick}.log", "w")
        print(f"emitter {pick}: rendering {len(all_v)} views" + (f" on GPU {g}" if g is not None else "")
              + " ...", flush=True)
        running.append((pick, g, subprocess.Popen(cmds[pick], stdout=log, stderr=subprocess.STDOUT, env=env),
                        log, time.time()))
        busy.add(pick)
    for r in list(running):
        j, g, pr, log, ts = r
        if pr.poll() is not None:
            log.close(); running.remove(r); free.append(g)
            if pr.returncode:
                sys.exit(f"gs_pt_render failed for emitter {j}, see {OUT}/basis_{j}.log")
            took.append(time.time() - ts)
            print(f"  emitter {j} done ({time.time()-t0:.0f}s)", flush=True)
    if not running and all(basis_done(j) for j in range(J)):
        break
    time.sleep(5)
print(f"all {J} bases present ({time.time()-t0:.0f}s)", flush=True)


def gt_image(v):
    return np.asarray(Image.open(DS / frames[v]["file_path"]).convert("RGB"),
                      np.float64) / 255.0


BSCALE = 1.0      # --fixed-shape: basis pre-scale so the solve starts unsaturated (reported L are multiplied back)


def basis(v):
    return BSCALE * np.stack([np.load(OUT / f"basis_{j}" / f"hdr_view{v:04d}.npy")
                              for j in range(J)], -1).astype(np.float64)   # (H,W,3,J)


if shape is not None:
    # the kept radiance can be orders of magnitude off the rendering's scale (a blown-out basis gives the
    # clipped display-space solve no gradient): match the basis' mean linear brightness to the images first
    num = den = 0.0
    for v in fit_v:
        bs = basis(v)[..., 0]; g = gt_image(v)
        lin = np.where(g <= 0.04045, g / 12.92, ((g + 0.055) / 1.055) ** 2.4)
        keep = g.max(-1) < A.clip_at
        num += lin[keep].sum(); den += bs[keep].sum()
    BSCALE = num / max(den, 1e-12)
    print(f"fixed shape: basis pre-scaled by {BSCALE:.4g}")


B, Y, Bc, bad_v = [], [], [], []
for v in fit_v:
    bs, g = basis(v), gt_image(v)
    if bs.sum(-1).mean() < 1e-3:
        print(f"  view {v:3d}  render is black, skipped"); bad_v.append(int(v)); continue
    keep = g.max(-1) < A.clip_at
    B.append(bs[keep]); Y.append(g[keep]); Bc.append(bs[~keep])
    print(f"  view {v:3d}  {keep.mean()*100:5.1f}% unclipped")
B = np.concatenate(B, 0); Y = np.concatenate(Y, 0)
Bc = np.concatenate(Bc, 0) if A.censored else np.zeros((0, 3, J))
print(f"{len(B):,} pixel equations"
      + (f" + {len(Bc):,} censored" if len(Bc) else " (clipped pixels dropped)"))


# ---- solve (light_solve.py, torch on the GPU) ------------------------------
def _pred(M, L):
    return linear_to_srgb((M * np.asarray(L, np.float64).T[None]).sum(-1))


def sse(L):
    r = (_pred(B, L) - Y).ravel()
    if len(Bc):
        r = np.concatenate([r, np.maximum(0, A.clip_at - _pred(Bc, L)).ravel()])
    return (r ** 2).mean()


def psnr(L):
    return -10 * np.log10(((_pred(B, L) - Y) ** 2).mean())


from graftray.lights.light_solve import solve_all                                       # noqa: E402

t_s = time.time()
L1, L3, L6 = solve_all(B, Y, Bc, A.clip_at, hi=A.l_max)
print(f"solved on the GPU in {time.time()-t_s:.1f}s")
L3m = np.tile(L3, (J, 1))
L1m = np.full((J, 3), L1)

gt_mean = gt_rad.mean()
print(f"\n=== recovered radiance [{A.backend} path tracer, GT geometry], "
      f"display-space fit over {len(B):,} pixels ===")
print(f"  GT (scene xml)             {gt_rad[0].round(4).tolist()}   both emitters")
print(f"  1 param  shared white      {L1:8.4f}          "
      f"{L1/gt_mean*100:6.2f}% of GT   fit {psnr(L1m):5.2f} dB")
print(f"  3 params shared RGB        {np.round(L3,4).tolist()}")
print(f"           |L|/GT {L3.mean()/gt_mean*100:6.2f}%   colour G/R {L3[1]/L3[0]:.4f}  "
      f"B/R {L3[2]/L3[0]:.4f}   fit {psnr(L3m):5.2f} dB")
print(f"  6 params free per emitter")
for j in range(J):
    print(f"      window {j}  {np.round(L6[j],4).tolist()}   "
          f"{L6[j].mean()/gt_mean*100:6.2f}% of GT   "
          f"G/R {L6[j][1]/L6[j][0]:.4f}  B/R {L6[j][2]/L6[j][0]:.4f}")
print(f"           fit {psnr(L6):5.2f} dB   (GT radiance: {psnr(gt_rad):5.2f} dB)")

res = {"light": A.light, "backend": A.backend, "gt_radiance": gt_rad.tolist(),
       "L_white": float(L1), "L_rgb": L3.tolist(), "L_free": L6.tolist(),
       "censored": A.censored, "spp": A.spp, "max_depth": A.max_depth,
       "clamp": A.clamp, "clamp_ref": A.clamp_ref, "gt_cloud": A.gt_cloud, "albedo_scale": A.albedo_scale,
       "l_max": A.l_max,
       "fit_views": [int(v) for v in fit_v if v not in bad_v], "skipped_views": bad_v,
       "holdout_views": ho_v.tolist(), "n_pixels": int(len(B))}
if shape is not None:
    # per-window radiance = the kept shape times the fitted global scale (white / RGB)
    # undo the basis pre-scale: L are multipliers of the kept per-window radiance
    res["basis_prescale"] = BSCALE
    res["L_white"] = float(L1) * BSCALE
    res["L_rgb"] = (np.asarray(L3) * BSCALE).tolist()
    res["L_free"] = (np.asarray(L6) * BSCALE).tolist()
    res["fixed_shape"] = shape.tolist()
    res["windows_rgb"] = (shape * np.asarray(res["L_rgb"])[None]).tolist()
    res["windows_white"] = (shape * res["L_white"]).tolist()

cands = [("GT", gt_rad), ("fit1", L1m), ("fit3", L3m), ("fit6", L6)]


def blackbody_rgb(T):
    """linear-sRGB colour of a Planckian radiator at T kelvin, luminance Y = 1 (Kang et al. 2002)."""
    t = 1.0 / T
    x = (-0.2661239e9 * t**3 - 0.2343589e6 * t**2 + 0.8776956e3 * t + 0.179910) if T <= 4000 else \
        (-3.0258469e9 * t**3 + 2.1070379e6 * t**2 + 0.2226347e3 * t + 0.240390)
    if T <= 2222:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif T <= 4000:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    X, Y, Z = x / y, 1.0, (1 - x - y) / y
    return np.array([3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z,
                     0.0557 * X - 0.2040 * Y + 1.0570 * Z]).clip(1e-4)


if A.chroma_fit and shape is None:
    from graftray.lights.light_solve import solve_channel                                # noqa: E402
    kinds = [w.get("kind", "window" if "window" in w.get("name", "") else "lamp") for w in wins]
    rng = {k: (A.cct_window if k == "window" else A.cct_lamp) for k in set(kinds)}
    grid = {k: np.unique(np.round(np.geomspace(r[0], r[1], 9 if r[1] / r[0] > 1.5 else 5), -1)) for k, r in rng.items()}
    sub = np.arange(0, len(B), 4); subc = np.arange(0, len(Bc), 4)

    def solve_k(T, full=False):
        C = np.stack([blackbody_rgb(t) for t in T])                     # (J,3)
        b, bc = (B, Bc) if full else (B[sub], Bc[subc] if len(Bc) else Bc)
        Mu = (b * C.T[None]).transpose(0, 1, 2).reshape(-1, J)          # rows = pixel x channel
        Mc = (bc * C.T[None]).reshape(-1, J) if len(bc) else np.zeros((0, J))
        s = solve_channel(Mu, Y[sub if not full else slice(None)].reshape(-1), Mc, A.clip_at, hi=A.l_max)
        L = s[:, None] * C
        return L, sse(L) if full else float(((_pred(b, L) - Y[sub]) ** 2).mean())

    T = np.array([np.sqrt(rng[k][0] * rng[k][1]) for k in kinds])
    best = solve_k(T)[1]
    for it in range(2):                                                 # shared CCT per kind
        for k in sorted(set(kinds)):
            for t in grid[k]:
                T2 = np.where(np.array(kinds) == k, t, T); e = solve_k(T2)[1]
                if e < best: best, T = e, T2
    T_shared = T.copy(); LK_shared, _ = solve_k(T_shared, full=True)
    for j in range(J):                                                  # then per light
        for t in grid[kinds[j]]:
            T2 = T.copy(); T2[j] = t; e = solve_k(T2)[1]
            if e < best: best, T = e, T2
    LK, _ = solve_k(T, full=True)
    print(f"\n  fitK blackbody-constrained (lamp CCT {A.cct_lamp}, window CCT {A.cct_window}), fit {psnr(LK):5.2f} dB"
          f"  (shared per kind: {psnr(LK_shared):5.2f} dB)")
    for j in range(J):
        print(f"      {wins[j].get('name', j):18s} {kinds[j]:14s} CCT {T[j]:6.0f} K (shared {T_shared[j]:6.0f})  "
              f"L {np.round(LK[j], 4).tolist()}   shared {np.round(LK_shared[j], 4).tolist()}")
    res.update(L_chroma=LK.tolist(), cct=T.tolist(), L_chroma_shared=LK_shared.tolist(), cct_shared=T_shared.tolist(),
               cct_lamp=A.cct_lamp, cct_window=A.cct_window)
    cands += [("fitKs", LK_shared), ("fitK", LK)]
if A.our_light_json:
    ours = json.load(open(A.our_light_json))
    Lo = np.array([w["radiance_rgb"] for w in ours["windows"]], np.float64)
    print(f"\n  learned pipeline light ({Path(A.our_light_json).parent.name}), "
          f"as radiance (its own geometry, NOT re-rendered here):")
    for j in range(len(Lo)):
        print(f"      window {j}  {np.round(Lo[j],4).tolist()}   {Lo[j].mean()/gt_mean*100:6.2f}% of GT   "
              f"G/R {Lo[j][1]/Lo[j][0]:.4f}  B/R {Lo[j][2]/Lo[j][0]:.4f}")
    res["ours_radiance"] = Lo.tolist()

# ---- holdout: superpose the basis renders (exact, the image is linear in L)
print(f"\n=== holdout views: {A.backend} render vs the dataset images (PSNR) ===")
rows = []
for v in ho_v:
    bs, g = basis(v), gt_image(v)
    if bs.sum(-1).mean() < 1e-3:
        print(f"  view {v:3d}  render is black, skipped"); continue
    out = {}
    for tag, L in cands:
        img = _pred(bs, L)
        out[tag] = -10 * np.log10(((img - g) ** 2).mean())
        if v == ho_v[0]:
            Image.fromarray((img * 255).astype(np.uint8)).save(OUT / f"holdout_v{v:04d}_{tag}.png")
    if v == ho_v[0]:
        Image.fromarray((g * 255).astype(np.uint8)).save(OUT / f"holdout_v{v:04d}_dataset.png")
    rows.append(out)
    print(f"  view {v:3d}   " + "   ".join(f"{k} {x:5.2f}" for k, x in out.items()), flush=True)
mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
print("  " + "-" * 52 + "\n  mean      " + "   ".join(f"{k} {x:5.2f}" for k, x in mean.items()))
res["holdout_psnr_mean"] = mean
json.dump(res, open(OUT / "result.json", "w"), indent=1)
print(f"\nwrote {OUT}/result.json")
