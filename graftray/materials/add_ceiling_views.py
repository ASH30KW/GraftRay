"""Append upward-looking views to a render_for_rgbx.py dataset (the ceiling was left unobserved).

The outward walkthrough of render_for_rgbx.py looks mostly level (one face-on ceiling view),
so the ceiling of a large room gets no rgb2x observation and the backprojection leaves it
black. This adds --n views from eyes spread over the room at mid height, looking 45-75 deg
up at random azimuths, rejecting views whose near depth says the camera is in or at a wall.
Images continue the r_NNNN numbering; cameras.json (and meta/transforms.json) get the frames
appended (a backup of each is kept as *.before_ceiling).

Usage (GraftRay env):
    python -m graftray.materials.add_ceiling_views <ply> <dataset dir> [--n 60 --world-up 0 -1 0 --seed 1]
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from gsplat.rendering import rasterization

import graftray.materials.render_for_rgbx as R
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat, look_at_view


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply"); ap.add_argument("dataset")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--world-up", type=float, nargs=3, default=(0.0, -1.0, 0.0))
    ap.add_argument("--elev", type=float, nargs=2, default=(45.0, 75.0), help="degrees above the horizon")
    ap.add_argument("--min-depth-p5", type=float, default=0.4, help="reject views this close to a surface")
    ap.add_argument("--seed", type=int, default=1)
    A = ap.parse_args()
    up = np.asarray(A.world_up, np.float32); up /= np.linalg.norm(up); R.WORLD_UP = up
    ds = Path(A.dataset); cams = json.load(open(ds / "cameras.json")); it = cams["intrinsics"]
    W, H, fx, fy, cx, cy = it["w"], it["h"], it["fx"], it["fy"], it["cx"], it["cy"]
    start = len(cams["frames"])
    xyz, quats, scales, opacity, colors_sh, sh_degree = load_ply_gsplat(Path(A.ply))
    lo, hi = R.scene_bbox(xyz, opacity); center = 0.5 * (lo + hi); half = 0.5 * (hi - lo)
    dev = R.DEVICE
    g = tuple(torch.from_numpy(a).to(dev) for a in (xyz, quats, scales, opacity, colors_sh))
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    a1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 0, 1.0]); a1 /= np.linalg.norm(a1); a2 = np.cross(up, a1)
    hor = np.abs(half - up * (half @ up))                                      # horizontal half extents
    h_up = abs(float(half @ up))
    rng = np.random.default_rng(A.seed)
    for name in ("cameras.json", "meta/transforms.json"):
        p = ds / name
        if p.exists() and not (ds / (name + ".before_ceiling")).exists():
            shutil.copy(p, ds / (name + ".before_ceiling"))
    tf = json.load(open(ds / "meta/transforms.json")) if (ds / "meta/transforms.json").exists() else None
    got, tries = 0, 0
    while got < A.n and tries < A.n * 40:
        tries += 1
        eye = center + a1 * rng.uniform(-0.6, 0.6) * float(hor @ np.abs(a1)) + a2 * rng.uniform(-0.6, 0.6) * float(hor @ np.abs(a2)) \
            + up * rng.uniform(-0.25, 0.25) * h_up
        el = math.radians(rng.uniform(*A.elev)); az = rng.uniform(0, 2 * math.pi)
        d = math.cos(el) * (math.cos(az) * a1 + math.sin(az) * a2) + math.sin(el) * up
        tgt = eye + d * 2.0
        w2c = look_at_view(eye=eye.astype(np.float32), target=tgt.astype(np.float32), up=up)
        img, _, _ = rasterization(*g[:4], g[4], torch.from_numpy(w2c).to(dev)[None], K, W, H,
                                  sh_degree=sh_degree, near_plane=0.01, render_mode="RGB+ED")
        dep = img[0, ..., 3].cpu().numpy()
        if np.percentile(dep, 5) < A.min_depth_p5 or (dep < 1e-3).mean() > 0.05:
            continue                                                            # inside / at a wall, or a hole
        k = start + got; name = f"r_{k:04d}"
        Image.fromarray((img[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(ds / "images" / f"{name}.png")
        c2w = np.linalg.inv(w2c).astype(np.float32)
        cams["frames"].append({"file_path": f"images/{name}.png", "eye_world": eye.tolist(), "target_world": tgt.tolist(),
                               "c2w": c2w.tolist(), "w2c": w2c.astype(np.float32).tolist()})
        if tf is not None:
            tf["frames"].append({"file_path": f"./images/{name}", "rotation": 0.0,
                                 "transform_matrix": R.c2w_opengl_from_w2c_opencv(w2c).tolist()})
        got += 1
    json.dump(cams, open(ds / "cameras.json", "w"), indent=1)
    if tf is not None:
        json.dump(tf, open(ds / "meta/transforms.json", "w"), indent=1)
    print(f"{ds.parent.name}: added {got} ceiling views r_{start:04d}..r_{start + got - 1:04d} ({tries} tried)")


if __name__ == "__main__":
    main()
