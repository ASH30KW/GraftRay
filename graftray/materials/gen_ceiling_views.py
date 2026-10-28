"""Add steep upward views aimed at the ceiling the dataset never covered ("ceilfix").

generate_more_views.py clamps the look direction to --max-pitch-deg (35 deg) so
no frame flips, which leaves the ceiling seen only at grazing angles: in the
Spaitial apartment the never-covered Gaussians make ~5 % of the pixel weight of
a 70-degree upward view and up to 24 % of a single one. Uncovered ceiling
albedo then gets baked by the light fit (the bedroom's grey ceiling clouds).

  1. coverage of the ceiling band (top --band of the room height) over every
     existing view: project, depth-test against the gsplat depth (same test as
     median_mdepth_allseeds), so no rgb2x output is needed yet
  2. repeat: pick an uncovered ceiling Gaussian (opacity weighted), put the eye
     at a camera height seen in the dataset, --pitch-min..--pitch-max below it,
     look at it; keep the frame if the target is actually visible (rendered
     depth at the centre ~ distance), the camera is not in a wall (p5 depth),
     and the frame is covered; mark what it sees as covered
  3. stop at --n views or when the uncovered ceiling weight falls below
     --stop-frac of its start value

Appends r_NNNN frames to <dataset>/cameras.json (tagged "ceil": true) and
writes the images next to the others, so run_rgb2x picks them up unchanged.

Usage (GraftRay env):
    python -m graftray.materials.gen_ceiling_views --ply <ply> --dataset <rgbx_dataset> \\
        --n 200 --world-up 0 1 0
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402
import graftray.materials.generate_more_views as gmv  # noqa: E402

DEV = "cuda"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True, help="dir with cameras.json + images/")
    ap.add_argument("--n", type=int, default=200, help="max views to add")
    ap.add_argument("--world-up", type=float, nargs=3, default=None,
                    help="scene up (default: cameras.json world_up)")
    ap.add_argument("--band", type=float, default=0.0,
                    help="> 0: ceiling = top fraction of the room height (global); "
                         "0 (default): flat up/down-facing Gaussians above eye level")
    ap.add_argument("--min-normal-up", type=float, default=0.85)
    ap.add_argument("--min-rise", type=float, default=0.5,
                    help="(local mode) metres above the median camera height")
    ap.add_argument("--pitch-min", type=float, default=55.0)
    ap.add_argument("--pitch-max", type=float, default=75.0)
    ap.add_argument("--min-opacity", type=float, default=0.3)
    ap.add_argument("--depth-tol", type=float, default=0.05)
    ap.add_argument("--min-depth-p5", type=float, default=0.6)
    ap.add_argument("--min-alpha-frac", type=float, default=0.9)
    ap.add_argument("--stop-frac", type=float, default=0.1)
    ap.add_argument("--max-attempts", type=int, default=0, help="0 = 30 x --n")
    ap.add_argument("--seed", type=int, default=7)
    A = ap.parse_args()
    rng = np.random.default_rng(A.seed)

    ds = Path(A.dataset)
    cams = json.load(open(ds / "cameras.json"))
    up = np.asarray(A.world_up if A.world_up else cams.get("world_up", [0, -1, 0]), np.float32)
    up /= np.linalg.norm(up)
    gmv.WORLD_UP = up
    it = cams["intrinsics"]
    K = np.array([[it["fx"], 0, it["cx"]], [0, it["fy"], it["cy"]], [0, 0, 1]], np.float32)
    W, H = int(it["w"]), int(it["h"])
    Kt = torch.from_numpy(K).to(DEV)

    xyz, quats, scales, opa, colors_sh, sh_deg = load_ply_gsplat(Path(A.ply))
    mt, qt, st, ot = (torch.from_numpy(a).to(DEV) for a in (xyz, quats, scales, opa))
    ct = torch.from_numpy(colors_sh).to(DEV)

    # ---- the ceiling band --------------------------------------------------------
    h = xyz @ up
    solid = opa > 0.5
    lo, hi = np.percentile(h[solid], [1, 99])
    cpos = np.array([np.linalg.inv(np.array(f["w2c"], np.float64))[:3, 3] for f in cams["frames"]])
    hor = xyz - np.outer(h, up)
    hlo, hhi = np.percentile(hor[solid], 2, 0), np.percentile(hor[solid], 98, 0)
    inside = np.all((hor >= hlo - 1e-3) & (hor <= hhi + 1e-3), 1)
    if A.band > 0:
        band = (h > hi - A.band * (hi - lo)) & (opa > A.min_opacity) & inside
        desc = f"top {A.band:.0%} height band"
    else:
        # local definition: a flat Gaussian facing straight up/down, above eye
        # level. Works for every storey and every room's own ceiling height,
        # where a global height band picks a two-storey foyer's upper ceiling
        # and misses the rooms under it.
        qn = quats / np.linalg.norm(quats, axis=1, keepdims=True)
        w_, x_, y_, z_ = qn.T
        Rm = np.stack([
            np.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_)], -1),
            np.stack([2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_)], -1),
            np.stack([2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)], -1)], 1)
        sc = np.exp(scales) if scales.max() < 0 else scales
        order = np.argsort(sc, 1)
        nrm = Rm[np.arange(len(sc)), :, order[:, 0]]              # shortest axis
        flat = sc[np.arange(len(sc)), order[:, 0]] < 0.3 * sc[np.arange(len(sc)), order[:, 1]]
        eye_level = float(np.median(cpos @ up))
        band = (np.abs(nrm @ up) > A.min_normal_up) & flat & (h > eye_level + A.min_rise) \
            & (opa > A.min_opacity) & inside
        desc = f"flat, |n.up| > {A.min_normal_up}, > {A.min_rise} m above eye level {eye_level:.2f}"
    bi = np.nonzero(band)[0]
    print(f"room height {lo:.2f}..{hi:.2f}; ceiling set ({desc}): {len(bi):,} Gaussians")
    bm = mt[torch.from_numpy(bi).to(DEV)]
    bw = torch.from_numpy(opa[bi]).to(DEV)

    def depth_of(w2c):
        vm = torch.from_numpy(w2c).to(DEV)[None]
        d, a, _ = rasterization(means=mt, quats=qt, scales=st, opacities=ot,
                                colors=torch.zeros_like(mt), viewmats=vm, Ks=Kt[None],
                                width=W, height=H, near_plane=0.01, render_mode="ED")
        return d[0, ..., 0], a[0, ..., 0]

    def seen_by(w2c, depth):
        R = torch.from_numpy(w2c[:3, :3]).to(DEV); t = torch.from_numpy(w2c[:3, 3]).to(DEV)
        c = bm @ R.T + t
        z = c[:, 2]; zc = z.clamp(min=0.01)
        u = (K[0, 0] * c[:, 0] / zc + K[0, 2]).long(); v = (K[1, 1] * c[:, 1] / zc + K[1, 2]).long()
        ok = (z > 0.01) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        rz = depth[v.clamp(0, H - 1), u.clamp(0, W - 1)]
        return ok & (rz > 1e-4) & ((rz - z).abs() / zc < A.depth_tol)

    # ---- 1. coverage by the existing views --------------------------------------
    cov = torch.zeros(len(bi), dtype=torch.bool, device=DEV)
    t0 = time.time()
    for i, f in enumerate(cams["frames"]):
        w2c = np.array(f["w2c"], np.float32)
        d, _ = depth_of(w2c)
        cov |= seen_by(w2c, d)
        if (i + 1) % 500 == 0:
            print(f"  coverage pass {i + 1}/{len(cams['frames'])}  {time.time() - t0:.0f}s")
    w0 = float((bw * (~cov)).sum())
    print(f"ceiling band uncovered: {int((~cov).sum()):,} Gaussians, "
          f"{100 * w0 / float(bw.sum()):.1f} % of its opacity weight")

    # ---- 2. greedy upward views --------------------------------------------------
    eye_h = cpos @ up
    shutil.copy2(ds / "cameras.json", ds / f"cameras.json.bak.{int(time.time())}")
    next_idx = len(cams["frames"])
    new, att = [], 0
    rej = {"eye_out": 0, "occluded": 0, "near": 0, "alpha": 0}
    max_att = A.max_attempts or 30 * A.n
    while len(new) < A.n and att < max_att:
        att += 1
        unc = (~cov).nonzero(as_tuple=True)[0]
        wu = bw[unc]
        if float(wu.sum()) < A.stop_frac * w0:
            print("uncovered ceiling weight below the stop fraction"); break
        k = int(unc[torch.multinomial(wu, 1)])
        tgt = xyz[bi[k]].astype(np.float32)
        eh = float(rng.choice(eye_h)) + rng.uniform(-0.15, 0.15)
        drop = float(tgt @ up) - eh
        if drop < 0.4:
            rej["eye_out"] += 1; continue
        p = np.radians(rng.uniform(A.pitch_min, A.pitch_max))
        a = rng.uniform(0, 2 * np.pi)
        e1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 0, 1.0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(up, e1)
        hdir = np.cos(a) * e1 + np.sin(a) * e2
        eye = (tgt - up * drop - hdir * drop / np.tan(p)).astype(np.float32)
        eh_ = eye - (eye @ up) * up
        if np.any(eh_ < hlo) or np.any(eh_ > hhi):
            rej["eye_out"] += 1; continue
        w2c = gmv.lookat_w2c_ydown(eye, tgt)
        d, al = depth_of(w2c)
        dist = float(np.linalg.norm(tgt - eye))
        cz = float(d[H // 2, W // 2])
        if abs(cz - dist) > 0.15 * dist:                 # something between eye and target
            rej["occluded"] += 1; continue
        vis = d[al > 0.5]
        if vis.numel() < A.min_alpha_frac * H * W:
            rej["alpha"] += 1; continue
        if float(torch.quantile(vis[::7], 0.05)) < A.min_depth_p5:
            rej["near"] += 1; continue
        rgb, _, _ = gmv.render_rgb_alpha(mt, qt, st, ot, ct, sh_deg, w2c, K, W, H)
        stem = f"r_{next_idx:04d}"
        Image.fromarray((rgb * 255).astype(np.uint8)).save(ds / "images" / f"{stem}.png")
        new.append({"file_path": f"images/{stem}.png", "eye_world": eye.tolist(),
                    "target_world": tgt.tolist(), "ceil": True,
                    "c2w": np.linalg.inv(w2c).astype(np.float32).tolist(),
                    "w2c": w2c.tolist()})
        next_idx += 1
        cov |= seen_by(w2c, d)
        if len(new) % 20 == 0:
            left = float((bw * (~cov)).sum()) / w0
            print(f"  {len(new)} views, {att} attempts, uncovered weight {100 * left:.1f} % of start, rejects {rej}")
    cams["frames"].extend(new)
    json.dump(cams, open(ds / "cameras.json", "w"), indent=2)
    left = float((bw * (~cov)).sum()) / max(w0, 1e-9)
    print(f"added {len(new)} ceiling views (now {len(cams['frames'])}); "
          f"uncovered ceiling weight {100 * left:.1f} % of start; rejects {rej}")


if __name__ == "__main__":
    main()
