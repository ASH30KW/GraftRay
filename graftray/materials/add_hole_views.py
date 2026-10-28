"""Append views aimed at what the backprojection still left unobserved (corners behind furniture,
beam undersides, ...), to a render_for_rgbx.py dataset.

Visible Gaussians (opacity > 0.5) with zero coverage in <materials>/coverage.pt are binned into
--cell-size voxels; the fullest --max-views voxels each get one camera: placed 0.8-2 m from the
voxel's centre on the side its (geometric) normal faces, oriented towards the room's cameras,
looking at it; a candidate is kept only if the rendered depth at the image centre reaches the
voxel (nothing in between) and the camera is not against a surface. Frames are appended like
add_ceiling_views.py (backups *.before_holes).

Usage (GraftRay env):
    python -m graftray.materials.add_hole_views <ply> <dataset dir> --materials <median_mdepth dir> [--max-views 40]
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
from scipy.spatial.transform import Rotation

import graftray.materials.render_for_rgbx as R
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat, look_at_view


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply"); ap.add_argument("dataset")
    ap.add_argument("--materials", required=True)
    ap.add_argument("--max-views", type=int, default=40)
    ap.add_argument("--cell-size", type=float, default=0.4)
    ap.add_argument("--min-points", type=int, default=150, help="unobserved Gaussians a voxel needs to get a view")
    ap.add_argument("--world-up", type=float, nargs=3, default=(0.0, -1.0, 0.0))
    ap.add_argument("--seed", type=int, default=2)
    A = ap.parse_args()
    up = np.asarray(A.world_up, np.float32); up /= np.linalg.norm(up); R.WORLD_UP = up
    ds = Path(A.dataset); cams = json.load(open(ds / "cameras.json")); it = cams["intrinsics"]
    W, H, fx, fy, cx, cy = it["w"], it["h"], it["fx"], it["fy"], it["cx"], it["cy"]
    start = len(cams["frames"])
    room = np.mean([np.asarray(f["c2w"])[:3, 3] for f in cams["frames"]], 0)
    xyz, quats, scales, opacity, colors_sh, sh_degree = load_ply_gsplat(Path(A.ply))
    cov = torch.load(Path(A.materials) / "coverage.pt", weights_only=False).float().numpy().reshape(-1)
    op = opacity.reshape(-1)
    hole = (op > 0.5) & (cov == 0)
    print(f"{ds.parent.name}: {int(hole.sum()):,} visible Gaussians unobserved")
    hx = xyz[hole]
    Rm = Rotation.from_quat(np.concatenate([quats[hole][:, 1:], quats[hole][:, :1]], 1)).as_matrix()
    k = np.argmin(scales[hole], 1); hn = Rm[np.arange(len(k)), :, k]
    hn *= np.sign(((room - hx) * hn).sum(1, keepdims=True) + 1e-9)          # towards the room
    key = np.floor(hx / A.cell_size).astype(np.int64)
    uk, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-cnt); order = order[cnt[order] >= A.min_points]
    dev = R.DEVICE
    g = tuple(torch.from_numpy(a).to(dev) for a in (xyz, quats, scales, opacity, colors_sh))
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    rng = np.random.default_rng(A.seed)
    for name in ("cameras.json", "meta/transforms.json"):
        p = ds / name
        if p.exists() and not (ds / (name + ".before_holes")).exists():
            shutil.copy(p, ds / (name + ".before_holes"))
    tf = json.load(open(ds / "meta/transforms.json")) if (ds / "meta/transforms.json").exists() else None
    got = 0
    for ci in order:
        if got >= A.max_views:
            break
        m = inv == ci; c = hx[m].mean(0); n = hn[m].mean(0); n /= np.linalg.norm(n) + 1e-9
        for _ in range(40):                                                  # candidates around the normal
            v = n + rng.normal(0, 0.45, 3); v /= np.linalg.norm(v)
            if v @ n < 0.5:
                continue
            dist = rng.uniform(0.8, 2.0); eye = (c + v * dist).astype(np.float32)
            fwd = (c - eye) / dist
            if abs(float(fwd @ up)) > 0.97:                                    # straight up/down: roll undefined
                continue
            w2c = look_at_view(eye=eye, target=c.astype(np.float32), up=up)
            img, _, _ = rasterization(*g[:4], g[4], torch.from_numpy(w2c).to(dev)[None], K, W, H,
                                      sh_degree=sh_degree, near_plane=0.01, render_mode="RGB+ED")
            dep = img[0, ..., 3].cpu().numpy()
            ctr = np.median(dep[H // 2 - 8:H // 2 + 8, W // 2 - 8:W // 2 + 8])
            if abs(ctr - dist) > 0.15 * dist or np.percentile(dep, 5) < 0.25 or (dep < 1e-3).mean() > 0.05:
                continue
            kk = start + got; nm = f"r_{kk:04d}"
            Image.fromarray((img[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(ds / "images" / f"{nm}.png")
            c2w = np.linalg.inv(w2c).astype(np.float32)
            cams["frames"].append({"file_path": f"images/{nm}.png", "eye_world": eye.tolist(), "target_world": c.tolist(),
                                   "c2w": c2w.tolist(), "w2c": w2c.astype(np.float32).tolist()})
            if tf is not None:
                tf["frames"].append({"file_path": f"./images/{nm}", "rotation": 0.0,
                                     "transform_matrix": R.c2w_opengl_from_w2c_opencv(w2c).tolist()})
            got += 1
            break
    json.dump(cams, open(ds / "cameras.json", "w"), indent=1)
    if tf is not None:
        json.dump(tf, open(ds / "meta/transforms.json", "w"), indent=1)
    print(f"{ds.parent.name}: {len(order)} voxels with >= {A.min_points} unobserved, added {got} views "
          f"r_{start:04d}..r_{start + got - 1:04d}")


if __name__ == "__main__":
    main()
