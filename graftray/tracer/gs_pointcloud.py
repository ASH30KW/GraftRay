"""3DGS reconstruction -> the same 3D G-buffer schema the GT AOVs produce.

aov_pointcloud.py fuses the dataset's ground-truth AOVs into a point cloud that
surfel_mesh turns into intersectable geometry. This writes the same npz from
OUR reconstruction instead -- Gaussian centres for position, the estimated
per-Gaussian normal and material for the rest -- so both files feed the exact
same renderers and the only thing that changes between them is the data.

That makes the comparison clean: same surfel construction, same tracer, same
Mitsuba scene, GT cloud versus reconstructed cloud.

Two choices worth knowing about:

  * Voxel merging at the GT cloud's own --voxel keeps the two clouds at
    comparable density and gives every surfel the same size, so surfel_mesh
    behaves identically on both. Without it the Gaussians' wildly varying
    scales would confound the comparison with a geometry-resolution effect.
  * The estimated metallic averages 0.49 across the scene, which would make
    half the bedroom a mirror; the rest of the pipeline clamps it to 0.05 and
    --metallic-clamp keeps that convention. Pass 1.0 to see it unclamped.

Usage:
    python -m graftray.tracer.gs_pointcloud --ply <point_cloud.ply> \\
        --materials-dir <median_mdepth_ceilfix> --emitter-pt <emission.pt> \\
        --voxel 0.01 --out <gs_cloud.npz>
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def voxel_merge(P, arrays, voxel):
    """One averaged sample per occupied cell. See aov_pointcloud for why the
    per-cell sum uses reduceat on the sorted array rather than a cumsum."""
    key = np.floor(P / voxel).astype(np.int64)
    key -= key.min(0)
    dims = key.max(0) + 1
    flat = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    order = np.argsort(flat, kind="stable")
    _, start, count = np.unique(flat[order], return_index=True, return_counts=True)
    cnt = count.astype(np.float32)

    def cell_mean(x):
        tot = np.add.reduceat(np.ascontiguousarray(x[order]), start, axis=0)
        return tot / (cnt[:, None] if x.ndim > 1 else cnt)
    return cell_mean(P), [cell_mean(a) for a in arrays], count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--materials-dir", default=None,
                    help="default: <ply>/../../02_image_2rgbx/median_mdepth_ceilfix")
    ap.add_argument("--emitter-pt", default=None,
                    help="per-Gaussian emission; those Gaussians are dropped so "
                         "they cannot occlude the analytic emitter rectangles")
    ap.add_argument("--opacity-min", type=float, default=0.1,
                    help="drop near-transparent Gaussians -- floaters that are "
                         "invisible when splatted but are solid as surfels")
    ap.add_argument("--metallic-clamp", type=float, default=0.05)
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat
    from graftray.tracer.relight_moving_light import srgb_to_linear

    t0 = time.time()
    xyz, quats, scales, opacity, _, _ = load_ply_gsplat(args.ply)
    mat_dir = Path(args.materials_dir) if args.materials_dir else \
        Path(args.ply).parent.parent / "02_image_2rgbx" / "median_mdepth_ceilfix"
    ld = lambda n: torch.load(mat_dir / f"{n}.pt", weights_only=False).float()
    alb = srgb_to_linear(ld("albedo").clamp(0, 1)).numpy()
    rgh = ld("roughness").mean(1).clamp(0.02, 1.0).numpy()
    met = ld("metallic").mean(1).clamp(0.0, args.metallic_clamp).numpy()
    nrm = ld("normal_world").numpy()
    print(f"loaded {len(xyz):,} gaussians + materials from {mat_dir.name} "
          f"in {time.time()-t0:.0f}s")

    keep = opacity.reshape(-1) >= args.opacity_min
    n_len = np.linalg.norm(nrm, axis=1)
    keep &= n_len > 1e-3
    if args.emitter_pt:
        em = torch.load(args.emitter_pt, weights_only=False).float()
        keep &= ~(em.max(dim=1).values > 0).numpy()
    print(f"kept {keep.sum():,} ({100*keep.mean():.0f}%) after opacity >= "
          f"{args.opacity_min}, valid normal, non-emitter")

    P = xyz[keep].astype(np.float32)
    N = (nrm[keep] / n_len[keep][:, None]).astype(np.float32)
    A, Rg, M = alb[keep], rgh[keep], met[keep]

    Pm, (Nm, Am, Rm, Mm), _ = voxel_merge(P, [N, A, Rg, M], args.voxel)
    Nm /= np.linalg.norm(Nm, axis=1, keepdims=True).clip(1e-8)
    print(f"voxel {args.voxel*100:.0f} cm -> {len(Pm):,} points "
          f"({len(P)/len(Pm):.1f}x reduction)")
    print(f"  bbox x[{Pm[:,0].min():.2f},{Pm[:,0].max():.2f}] "
          f"y[{Pm[:,1].min():.2f},{Pm[:,1].max():.2f}] "
          f"z[{Pm[:,2].min():.2f},{Pm[:,2].max():.2f}]")
    print(f"  albedo mean {Am.mean(0).round(3).tolist()}  "
          f"rough {Rm.mean():.3f}  metal {Mm.mean():.3f}")

    np.savez_compressed(args.out, pos=Pm.astype(np.float32),
                        normal=Nm.astype(np.float32),
                        albedo=Am.astype(np.float32),
                        roughness=Rm.astype(np.float32).reshape(-1),
                        metallic=Mm.astype(np.float32).reshape(-1),
                        voxel=args.voxel, n_views=0)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
