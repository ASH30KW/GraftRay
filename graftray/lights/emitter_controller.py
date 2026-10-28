#!/usr/bin/env python
"""Adaptive control over DBSCAN emitter candidates: SPLIT the big ones along
their largest axis, render one radiance basis per candidate, solve every
radiance at once in display space (censored least squares) and PRUNE the
candidates whose flux is negligible. The prune/split controller of AEGIR
(sec. 3.2) on top of our linear-in-radiance fit instead of their joint gradient
optimisation -- each step is a small convex problem.

Every candidate is a hypothesis "this bright patch IS an emitter". Its basis is
rendered with ONLY that rectangle in the scene and the bright Gaussians in its
slab cleared (the rectangle replaces their appearance); in every other basis the
patch stays as reconstructed, i.e. a reflector. Pixels that look straight at any
candidate carry no information under LDR clipping (both hypotheses give >= 1)
and are dropped, so a candidate survives only if the light it throws INTO the
room is needed to explain the unclipped pixels. A window-lit ceiling patch is
then explained by the windows and its own radiance goes to zero.

Usage:
    python -m graftray.lights.emitter_controller --spec <light_spec.json> \\
        --ply <ply> --dataset <ds> --materials-dir <mats> --albedo-scale 1.2 \\
        --views 16 --holdout 4 --spp 256 --out <dir>
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument("--spec", required=True,
                help="light_spec.json (lights_3d) or a windows json")
ap.add_argument("--ply", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--materials-dir", required=True)
ap.add_argument("--normals-pt", default=None)
ap.add_argument("--albedo-scale", type=float, default=1.0)
ap.add_argument("--clear-emitter-slab", type=float, default=0.15,
                help="bright Gaussians within this distance of a candidate's "
                     "rectangle are cleared IN ITS OWN BASIS ONLY")
ap.add_argument("--split-half", type=float, default=0.6,
                help="split a rectangle along its largest axis while that "
                     "half-size exceeds this (metres); 0 = never split")
ap.add_argument("--prune-frac", type=float, default=0.05,
                help="drop candidates whose flux share is below this, "
                     "re-solve, repeat until stable")
ap.add_argument("--views", type=int, default=16)
ap.add_argument("--holdout", type=int, default=4)
ap.add_argument("--exclude-views", type=int, nargs="*", default=[325])
ap.add_argument("--spp", type=int, default=256)
ap.add_argument("--max-depth", type=int, default=8)
ap.add_argument("--clamp", type=float, default=10.0)
ap.add_argument("--clamp-ref", type=float, default=10.0)
ap.add_argument("--clip-at", type=float, default=0.98)
ap.add_argument("--direct-dilate", type=int, default=3,
                help="pixels: grow the dropped direct-view region by this much")
ap.add_argument("--gt-light", default=None, help="gt_light.json for the report")
ap.add_argument("--skip-render", action="store_true")
ap.add_argument("--out", required=True)
A = ap.parse_args()

OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
DS = Path(A.dataset)
cj = json.load(open(DS / "cameras.json"))
frames = cj["frames"]
K = cj["intrinsics"]

idx = np.linspace(0, len(frames) - 1, A.views + A.holdout).round().astype(int)
is_ho = np.zeros(len(idx), bool)
is_ho[np.linspace(0.5, len(idx) - 0.5, A.holdout).astype(int)] = True
fit_v = np.array([v for v in idx[~is_ho] if v not in A.exclude_views])
ho_v = np.array([v for v in idx[is_ho] if v not in A.exclude_views])
all_v = np.concatenate([fit_v, ho_v])
print(f"{len(frames)} frames -> fit on {len(fit_v)}, holdout {len(ho_v)}")


# ---- candidates: read, then split recursively --------------------------------
def unit(x):
    x = np.asarray(x, np.float64); return x / (np.linalg.norm(x) + 1e-12)


spec = json.load(open(A.spec))
src = spec.get("lights_3d") or spec["windows"]
cands = []
for k, l in enumerate(src):
    cands.append({"name": f"L{k}", "kind": l.get("kind", "window"),
                  "center": list(map(float, l["center"])), "u": unit(l["u"]).tolist(),
                  "v": unit(l["v"]).tolist(), "normal": unit(l["normal"]).tolist(),
                  "half_size": list(map(float, l["half_size"])),
                  "flatness": l.get("flatness"), "n_gaussians": l.get("n_gaussians")})
print(f"{len(cands)} candidates from {A.spec}")


def split(c):
    """AEGIR eq. (2): children at p +- 1/2 S_k* k*, half-size halved on k*."""
    hs = c["half_size"]; k = int(np.argmax(hs))
    axis = np.asarray(c["u" if k == 0 else "v"], np.float64)
    out = []
    for tag, s in (("a", -1.0), ("b", 1.0)):
        ch = dict(c); ch["name"] = c["name"] + tag
        ch["center"] = (np.asarray(c["center"]) + s * 0.5 * hs[k] * axis).tolist()
        ch["half_size"] = [hs[0] * (0.5 if k == 0 else 1.0), hs[1] * (0.5 if k == 1 else 1.0)]
        ch["parent"] = c["name"]
        out.append(ch)
    return out


if A.split_half > 0:
    queue, cands = cands, []
    while queue:
        c = queue.pop(0)
        if max(c["half_size"]) > A.split_half:
            kids = split(c)
            print(f"  split {c['name']}  half {np.round(c['half_size'],3).tolist()}"
                  f" -> {kids[0]['name']},{kids[1]['name']}  half {np.round(kids[0]['half_size'],3).tolist()}")
            queue = kids + queue
        else:
            cands.append(c)
J = len(cands)
print(f"{J} candidates after splitting: {[c['name'] for c in cands]}")
json.dump(cands, open(OUT / "candidates.json", "w"), indent=1)


# ---- one basis per candidate: only its rectangle, only its slab cleared ------
t0 = time.time()
for j, c in enumerate(cands):
    bdir = OUT / f"basis_{c['name']}"
    if A.skip_render and all((bdir / f"hdr_view{v:04d}.npy").exists() for v in all_v):
        continue
    lj = {"type": "area_uniform",
          "windows": [{"name": c["name"], "center": c["center"], "u": c["u"], "v": c["v"],
                       "normal": c["normal"], "half_size": c["half_size"],
                       "radiance_rgb": [1.0, 1.0, 1.0]}]}
    json.dump(lj, open(OUT / f"basis_{c['name']}.json", "w"), indent=1)
    cmd = [sys.executable, str(__import__("graftray.paths", fromlist=["paths"]).script("gs_pt_render.py")),
           "--ply", A.ply, "--dataset", A.dataset, "--materials-dir", A.materials_dir,
           "--light", str(OUT / f"basis_{c['name']}.json"),
           "--views", *map(str, all_v.tolist()),
           "--spp", str(A.spp), "--max-depth", str(A.max_depth),
           "--clamp", str(A.clamp / A.clamp_ref), "--backend", "optix", "--adaptive-aabb",
           "--clear-emitter-slab", str(A.clear_emitter_slab),
           "--out", str(bdir)]
    if A.normals_pt:
        cmd += ["--normals-pt", A.normals_pt]
    if A.albedo_scale != 1.0:
        cmd += ["--albedo-scale", str(A.albedo_scale)]
    print(f"[{j+1}/{J}] {c['name']}: rendering {len(all_v)} views ...", flush=True)
    with open(OUT / f"basis_{c['name']}.log", "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    if rc:
        sys.exit(f"gs_pt_render failed for {c['name']}, see {OUT}/basis_{c['name']}.log")
    print(f"  done ({time.time()-t0:.0f}s)", flush=True)


# ---- pixels that look straight at a candidate: uninformative, dropped -------
def direct_view_mask(v, H, W):
    c2w = np.array(frames[v]["c2w"], np.float64)
    ys, xs = np.mgrid[0:H, 0:W]
    d = np.stack([(xs + 0.5 - K["cx"]) / K["fx"], (ys + 0.5 - K["cy"]) / K["fy"],
                  np.ones_like(xs, np.float64)], -1) @ c2w[:3, :3].T
    o = c2w[:3, 3]
    m = np.zeros((H, W), bool)
    for c in cands:
        n = np.asarray(c["normal"]); den = d @ n
        t = ((np.asarray(c["center"]) - o) @ n) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        p = o + d * t[..., None] - np.asarray(c["center"])
        hit = (t > 1e-4) & (np.abs(p @ np.asarray(c["u"])) <= c["half_size"][0]) \
            & (np.abs(p @ np.asarray(c["v"])) <= c["half_size"][1])
        m |= hit
    if A.direct_dilate > 0:
        from scipy.ndimage import binary_dilation
        m = binary_dilation(m, iterations=A.direct_dilate)
    return m


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def gt_image(v):
    return np.asarray(Image.open(DS / frames[v]["file_path"]).convert("RGB"), np.float64) / 255.0


def basis(v):
    return np.stack([np.load(OUT / f"basis_{c['name']}" / f"hdr_view{v:04d}.npy")
                     for c in cands], -1).astype(np.float64)          # (H,W,3,J)


B, Y, Bc = [], [], []
for v in fit_v:
    bs, g = basis(v), gt_image(v)
    H, W = g.shape[:2]
    if bs.shape[0] != H:
        raise SystemExit(f"basis {bs.shape} vs image {g.shape}: render at dataset resolution")
    dv = direct_view_mask(v, H, W)
    keep = (g.max(-1) < A.clip_at) & ~dv
    cens = (g.max(-1) >= A.clip_at) & ~dv
    B.append(bs[keep]); Y.append(g[keep]); Bc.append(bs[cens])
    print(f"  view {v:3d}  {keep.mean()*100:5.1f}% unclipped, {cens.mean()*100:4.1f}% censored, "
          f"{dv.mean()*100:4.1f}% direct-view dropped")
B = np.concatenate(B); Y = np.concatenate(Y); Bc = np.concatenate(Bc)
print(f"{len(B):,} pixel equations + {len(Bc):,} censored, {J} unknown radiances x 3")

from graftray.lights.light_solve import solve_channel                                  # noqa: E402


def solve(active):
    """Per-candidate RGB radiance for the active subset (others fixed at 0)."""
    L = np.zeros((J, 3))
    a = np.asarray(active)
    for ch in range(3):
        L[a, ch] = solve_channel(B[:, ch, :][:, a], Y[:, ch], Bc[:, ch, :][:, a], A.clip_at)
    return L


def pred(M, L):
    return linear_to_srgb((M * L.T[None]).sum(-1))


def psnr(L):
    return -10 * np.log10(((pred(B, L) - Y) ** 2).mean())


area = np.array([4 * c["half_size"][0] * c["half_size"][1] for c in cands])
gt = json.load(open(A.gt_light)) if A.gt_light else None
gt_rad = float(np.mean(gt["radiance_rgb_linear"])) if gt else None


def report(L, active, title):
    flux = L.mean(1) * area
    share = flux / max(flux.sum(), 1e-12)
    print(f"\n=== {title}   fit {psnr(L):5.2f} dB ===")
    print(f"  {'cand':8s} {'kind':9s} {'area':>6s}  {'L_e (mean)':>10s} {'flux':>7s} {'share':>6s}"
          + ("   vs GT" if gt else ""))
    for j, c in enumerate(cands):
        if not active[j]:
            continue
        extra = f"   {L[j].mean()/gt_rad*100:6.1f}% of GT L_e" if gt else ""
        print(f"  {c['name']:8s} {c['kind']:9s} {area[j]:6.2f}  {L[j].mean():10.3f} {flux[j]:7.2f} "
              f"{share[j]*100:5.1f}%{extra}")
    return share


active = np.ones(J, bool)
history = []
L = solve(active); share = report(L, active, "round 0: all candidates")
history.append({"active": [c["name"] for c in cands], "L": L.tolist(), "psnr": float(psnr(L))})
r = 0
while True:
    r += 1
    drop = active & (share < A.prune_frac)
    if not drop.any():
        break
    print(f"  prune: {[cands[j]['name'] for j in np.where(drop)[0]]}  (share < {A.prune_frac})")
    active &= ~drop
    L = solve(active); share = report(L, active, f"round {r}: after pruning")
    history.append({"active": [c["name"] for j, c in enumerate(cands) if active[j]],
                    "L": L.tolist(), "psnr": float(psnr(L))})

# ---- holdout, before/after --------------------------------------------------
L0 = np.asarray(history[0]["L"])
print(f"\n=== holdout PSNR ===")
rows = []
for v in ho_v:
    bs, g = basis(v), gt_image(v)
    dv = direct_view_mask(v, *g.shape[:2])
    m = ~dv
    out = {}
    for tag, LL in (("all", L0), ("pruned", L)):
        img = pred(bs, LL)
        out[tag] = -10 * np.log10(((img[m] - g[m]) ** 2).mean())
        Image.fromarray((img * 255).astype(np.uint8)).save(OUT / f"holdout_v{v:04d}_{tag}.png")
    Image.fromarray((g * 255).astype(np.uint8)).save(OUT / f"holdout_v{v:04d}_dataset.png")
    rows.append(out)
    print(f"  view {v:3d}   " + "   ".join(f"{k} {x:5.2f}" for k, x in out.items()))
mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
print("  mean      " + "   ".join(f"{k} {x:5.2f}" for k, x in mean.items()))

# ---- the light that survives --------------------------------------------------
wins = []
for j, c in enumerate(cands):
    if active[j]:
        wins.append({"name": c["name"], "kind": c["kind"], "parent": c.get("parent"),
                     "center": c["center"], "u": c["u"], "v": c["v"], "normal": c["normal"],
                     "half_size": c["half_size"], "area_m2": float(area[j]),
                     "radiance_rgb": L[j].tolist()})
json.dump({"type": "area_uniform", "method": "highlight_dbscan + split/prune controller",
           "spec": A.spec, "albedo_scale": A.albedo_scale, "windows": wins,
           "radiance_rgb_linear": (np.array([w["radiance_rgb"] for w in wins]).mean(0).tolist()
                                   if wins else None)},
          open(OUT / "light_after.json", "w"), indent=1)
json.dump({"candidates": cands, "history": history, "holdout_psnr": mean,
           "fit_views": fit_v.tolist(), "holdout_views": ho_v.tolist(), "n_pixels": int(len(B)),
           "prune_frac": A.prune_frac, "split_half": A.split_half},
          open(OUT / "result.json", "w"), indent=1)
print(f"\n{int(active.sum())}/{J} candidates survive -> {OUT}/light_after.json")
