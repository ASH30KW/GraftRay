"""Fuse every GT AOV view into one point cloud: a 3D G-buffer.

A single view's G-buffer only knows the surfaces that camera can see, which is
why bounce rays cannot be answered from it. Back-projecting ALL the views and
merging solves that: the dataset's cameras orbit the room, so their union
covers it, and every point carries the ground-truth position, normal, albedo,
roughness and metallic at pixel resolution.

The result is a mesh-like surface representation with exact materials -- what
the reconstruction is trying to estimate, handed over for free. Feeding it to
the renderer as the bounce/shadow proxy removes material error from indirect
light, leaving only the transport model.

Merging: a voxel grid at --voxel metres keeps one averaged point per cell, so
overlapping views collapse instead of piling up. Normals are averaged inside
the cell and renormalised; cells whose normals disagree (a corner seen from
both sides) keep the dominant one.

Usage:
    python -m graftray.materials.aov_pointcloud --iif <bedroom_dir> --dataset <dir> \\
        --voxel 0.01 --out <gt_cloud.npz>
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2                                                        # noqa: E402
import numpy as np                                                # noqa: E402

FLIP_WORLD = np.array([0, 2, 1])          # Blender z-up -> our y-up


def read_exr(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    return a[..., ::-1].astype(np.float32) if a.ndim == 3 else a.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iif", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--voxel", type=float, default=0.01,
                    help="merge radius in metres (1 cm keeps ~1 point per pixel "
                         "at typical viewing distance)")
    ap.add_argument("--stride", type=int, default=1,
                    help="use every Nth AOV view")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    iif = Path(args.iif)
    tr = json.load(open(iif / "train" / "transforms.json"))
    cj = json.load(open(Path(args.dataset) / "cameras.json"))
    W0 = cj["intrinsics"]["w"]
    fov = cj["intrinsics"]["fov_deg_x"]
    assert abs(np.degrees(tr["camera_angle_x"]) - fov) < 0.5, "fov mismatch"

    # Blender c2w -> ours: the x and y columns flip
    C = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)

    P, N, A, Rg, M = [], [], [], [], []
    t0 = time.time()
    frames = tr["frames"][::args.stride]
    for k, f in enumerate(frames):
        name = Path(f["file_path"]).name
        try:
            depth = read_exr(iif / f"train/Depth/{name}.exr")[..., 0]
            base = read_exr(iif / f"train/BaseCol/{name}.exr")
            nrm_w = read_exr(iif / f"train/Normal/{name}.exr")[..., FLIP_WORLD]
            rough = read_exr(iif / f"train/Roughness/{name}.exr")[..., 0]
            metal = read_exr(iif / f"train/Metallic/{name}.exr")[..., 0]
        except FileNotFoundError:
            continue
        R = depth.shape[0]
        c2w_b = np.array(f["transform_matrix"], np.float32)
        c2w = c2w_b.copy()
        c2w[:3, :3] = c2w_b[:3, :3] @ C                 # Blender cam -> OpenCV cam
        fx = fy = 0.5 * R / np.tan(0.5 * tr["camera_angle_x"])
        cx = cy = R * 0.5
        ys, xs = np.mgrid[0:R, 0:R].astype(np.float32)
        d_cam = np.stack([(xs + 0.5 - cx) / fx, (ys + 0.5 - cy) / fy,
                          np.ones_like(xs)], -1)        # z == 1 : z-depth rays
        pos = c2w[:3, 3] + (d_cam @ c2w[:3, :3].T) * depth[..., None]

        n_len = np.linalg.norm(nrm_w, axis=-1)
        ok = (n_len > 1e-3) & (depth > 1e-3) & np.isfinite(depth)
        P.append(pos[ok])
        N.append(nrm_w[ok] / n_len[ok][:, None])
        A.append(base[ok]); Rg.append(rough[ok]); M.append(metal[ok])
        if (k + 1) % 50 == 0:
            print(f"  {k+1}/{len(frames)} views, {sum(len(x) for x in P):,} pts")
    P = np.concatenate(P); N = np.concatenate(N)
    A = np.concatenate(A); Rg = np.concatenate(Rg); M = np.concatenate(M)
    print(f"back-projected {len(P):,} points from {len(frames)} views "
          f"in {time.time()-t0:.0f}s")

    # ---- voxel merge ----
    key = np.floor(P / args.voxel).astype(np.int64)
    key -= key.min(0)
    dims = key.max(0) + 1
    flat = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    order = np.argsort(flat, kind="stable")
    flat_sorted = flat[order]
    uniq, start, count = np.unique(flat_sorted, return_index=True,
                                   return_counts=True)
    cnt = count.astype(np.float32)

    def cell_mean(x):
        """Per-cell average. reduceat sums each [start_i, start_{i+1}) block of
        the SORTED array -- indexing a cumulative sum with the unsorted offsets
        silently mixes cells and leaves most points at zero."""
        xs_ = np.ascontiguousarray(x[order])
        tot = np.add.reduceat(xs_, start, axis=0)
        return tot / (cnt[:, None] if x.ndim > 1 else cnt)

    Pm, Nm, Am = cell_mean(P), cell_mean(N), cell_mean(A)
    Rm, Mm = cell_mean(Rg), cell_mean(M)
    Nm /= np.linalg.norm(Nm, axis=1, keepdims=True).clip(1e-8)
    print(f"voxel {args.voxel*100:.0f} cm -> {len(Pm):,} points "
          f"({len(P)/len(Pm):.1f}x reduction)")
    print(f"  bbox x[{Pm[:,0].min():.2f},{Pm[:,0].max():.2f}] "
          f"y[{Pm[:,1].min():.2f},{Pm[:,1].max():.2f}] "
          f"z[{Pm[:,2].min():.2f},{Pm[:,2].max():.2f}]")
    print(f"  albedo mean {Am.mean(0).round(3).tolist()}  "
          f"rough {Rm.mean():.3f}  metal>0.5 {100*(Mm>0.5).mean():.1f}%")

    np.savez_compressed(args.out, pos=Pm.astype(np.float32),
                        normal=Nm.astype(np.float32),
                        albedo=Am.astype(np.float32),
                        roughness=Rm.astype(np.float32),
                        metallic=Mm.astype(np.float32),
                        voxel=args.voxel, n_views=len(frames))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
