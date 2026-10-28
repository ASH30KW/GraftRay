"""Per-Gaussian environment visibility via r3dg's CUDA LBVH.

For each receiver Gaussian, sample N cosine-weighted hemisphere rays around
its shortest-axis normal and query r3dg's trace_bvh_opacity (front-face,
opacity-aware ray transmittance). The receiver's visibility is the fraction
of samples that escape the Gaussian field unblocked.

This is a static-environment AO-like term — multiplying it into direct
shading darkens crevices and contact regions that aren't ray-traced
shadow-correct in the gsplat rasterizer.

Output:
    <materials-dir>/visibility.pt   (N,) float32 in [0, 1]

Usage:
    python -m graftray.tracer.gs_visibility_bvh \\
        --ply inputs/rooms/ply/Academic_Dorm_Room_Set.ply \\
        --dataset inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set \\
        --materials-dir <same>/refined_gi_bvh \\
        --samples 8
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402
from graftray.tracer.r3dg_bvh import RayTracer, covariance_packed  # noqa: E402

DEVICE = "cuda"


def hemisphere_dirs(normals: torch.Tensor, n_samples: int, seed: int = 0):
    """Cosine-weighted hemisphere dirs around each normal. Returns (N, S, 3)."""
    N = normals.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.rand(N, n_samples, 2, generator=gen).to(DEVICE)
    r = u[..., 0].sqrt()
    phi = 2 * math.pi * u[..., 1]
    x = r * phi.cos()
    y = r * phi.sin()
    z = (1.0 - x * x - y * y).clamp_min(0).sqrt()
    local = torch.stack([x, y, z], dim=-1)  # (N, S, 3), +Z = up

    n = normals.unsqueeze(1)  # (N, 1, 3)
    helper = torch.where(n[..., 1:2].abs() < 0.9,
                         torch.tensor([0.0, 1.0, 0.0], device=DEVICE),
                         torch.tensor([1.0, 0.0, 0.0], device=DEVICE))
    t = torch.linalg.cross(n.expand_as(local), helper.expand_as(local), dim=-1)
    t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = torch.linalg.cross(n.expand_as(local), t, dim=-1)
    world = (local[..., 0:1] * t + local[..., 1:2] * b
             + local[..., 2:3] * n.expand_as(local))
    return world / world.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", default=None,
                    help="Output dir for visibility.pt (default: --dataset)")
    ap.add_argument("--out", default=None,
                    help="Override output path (default: <materials-dir>/visibility.pt)")
    ap.add_argument("--samples", type=int, default=8,
                    help="Hemisphere samples per receiver Gaussian")
    ap.add_argument("--receiver-opacity", type=float, default=0.05,
                    help="Only bake visibility for receivers with opacity above this")
    ap.add_argument("--chunk", type=int, default=200_000,
                    help="Receivers per BVH query batch")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dataset = Path(args.dataset)
    mat_dir = Path(args.materials_dir) if args.materials_dir else dataset
    mat_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (mat_dir / "visibility.pt")

    print(f"Loading {args.ply}")
    xyz, quats, scales, opacity, _, _ = load_ply_gsplat(Path(args.ply))
    N = xyz.shape[0]

    normals = np.load(dataset / "normals.npy").astype(np.float32)

    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)
    normals_t = torch.from_numpy(normals).to(DEVICE)

    print(f"Building r3dg BVH over {N:,} Gaussians…")
    t0 = time.time()
    rt = RayTracer(means_t, scales_t, quats_t)
    symm_inv = covariance_packed(scales_t, quats_t, inverse=True)
    torch.cuda.synchronize()
    print(f"  BVH + symm_inv built in {time.time() - t0:.2f}s")

    recv_mask = opa_t > args.receiver_opacity
    recv_idx = recv_mask.nonzero(as_tuple=True)[0]
    R = int(recv_idx.numel())
    S = int(args.samples)
    print(f"Tracing visibility for {R:,}/{N:,} receivers × {S} samples each")

    visibility = torch.zeros(N, dtype=torch.float32, device=DEVICE)

    t0 = time.time()
    for s in range(0, R, args.chunk):
        e = min(R, s + args.chunk)
        ridx = recv_idx[s:e]
        R_c = int(ridx.numel())
        nrm = normals_t[ridx]                                         # (R_c, 3)
        rays = hemisphere_dirs(nrm, S, seed=args.seed + s)            # (R_c, S, 3)
        rays_o = means_t[ridx].unsqueeze(1).expand(-1, S, -1).reshape(-1, 3)
        rays_d = rays.reshape(-1, 3)
        out = rt.trace_visibility(rays_o, rays_d, means_t, symm_inv, opa_t, normals_t)
        vis_per_sample = out["visibility"].view(R_c, S)                # (R_c, S) in {0, 1}
        # Average over samples → per-receiver visibility ∈ [0, 1]
        visibility[ridx] = vis_per_sample.float().mean(dim=1)

        elapsed = time.time() - t0
        done_pct = (e / R) * 100
        eta = elapsed / max(e, 1) * (R - e)
        print(f"  {e:,}/{R:,} ({done_pct:.0f}%)  elapsed={elapsed:.1f}s ETA={eta:.1f}s")

    torch.save(visibility.cpu().contiguous(), out_path)
    lit = visibility[recv_mask]
    print(f"\nWrote {out_path}: {N:,} Gaussians, "
          f"baked={R:,}, "
          f"mean visibility(receivers)={lit.mean().item():.3f}  "
          f"min={lit.min().item():.3f}  max={lit.max().item():.3f}")


if __name__ == "__main__":
    main()
