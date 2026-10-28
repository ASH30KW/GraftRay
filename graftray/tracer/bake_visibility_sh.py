"""Pre-bake per-Gaussian visibility SH (r3dg / SSS-GS style).

Idea: visibility is a geometric property — it depends on the Gaussian's
position relative to other Gaussians, not on the light. So we can sample N
hemisphere directions ONCE, BVH-trace each, fit the resulting binary
visibility to a degree-3 SH (16 coefficients) per Gaussian, and reuse the
SH at every frame:

    inference:  vis(dir) = sum_k coefs[k] * Y_k(dir)    # ~µs per Gaussian

vs the per-frame BVH trace which costs ~60 s per frame on this scene.

Sampling:
  - Fibonacci sphere → uniform points on the upper hemisphere oriented by
    each Gaussian's shortest-axis normal (the existing normals.npy).
  - For each direction, call r3dg.trace_visibility → scalar visibility ∈ {0, 1}.
  - Monte-Carlo project to SH: c_k = (2π / S) Σ_s vis_s · Y_k(dir_s).
    The 2π factor accounts for hemisphere solid angle (uniform sampling).

Output:
  <materials-dir>/visibility_sh.pt   (N, 16) float32

Usage:
  python -m graftray.tracer.bake_visibility_sh \\
      --ply inputs/rooms/ply/Academic_Dorm_Room_Set.ply \\
      --dataset inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set \\
      --materials-dir <same>/refined_gi_bvh \\
      --samples 64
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


def fibonacci_hemisphere_local(n_samples: int) -> torch.Tensor:
    """Return (S, 3) Fibonacci-sphere points in the upper hemisphere (z >= 0)
    in a *local* frame where the normal is +Z. Same distribution regardless of
    receiver — TBN is applied per-Gaussian later.
    """
    i = torch.arange(n_samples, device=DEVICE).float() + 0.5
    # Map i ∈ [0, S) to z ∈ (0, 1) on the upper hemisphere only (skip z<0).
    z = 1.0 - (i / n_samples)                                  # (S,)  z ∈ (0, 1)
    r = (1.0 - z * z).clamp_min(0).sqrt()
    phi = math.pi * (1.0 + 5.0 ** 0.5) * i                     # golden angle
    return torch.stack([r * phi.cos(), r * phi.sin(), z], dim=-1)  # (S, 3)


def transform_to_tbn(local_dirs: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
    """(S, 3) local + (R, 3) normals → (R, S, 3) world. TBN built per receiver."""
    R = normals.shape[0]; S = local_dirs.shape[0]
    helper = torch.where(normals[:, 1:2].abs() < 0.9,
                          torch.tensor([0.0, 1.0, 0.0], device=DEVICE),
                          torch.tensor([1.0, 0.0, 0.0], device=DEVICE))     # (R, 3)
    t = torch.linalg.cross(normals, helper, dim=-1)
    t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = torch.linalg.cross(normals, t, dim=-1)
    # world[r, s] = lx*t[r] + ly*b[r] + lz*normal[r]
    lx = local_dirs[:, 0]; ly = local_dirs[:, 1]; lz = local_dirs[:, 2]
    return (lx.view(1, S, 1) * t.view(R, 1, 3)
            + ly.view(1, S, 1) * b.view(R, 1, 3)
            + lz.view(1, S, 1) * normals.view(R, 1, 3))


def sh_basis_deg3(d: torch.Tensor) -> torch.Tensor:
    """Real spherical harmonics through degree 3 evaluated at unit vectors
    d (..., 3). Returns (..., 16). Standard ordering ((l, m) =
    (0,0), (1,-1), (1,0), (1,1), (2,-2), ...)."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    Y = [
        0.282095 * torch.ones_like(x),
        -0.488603 * y,
         0.488603 * z,
        -0.488603 * x,
         1.092548 * x * y,
        -1.092548 * y * z,
         0.315392 * (3 * z * z - 1),
        -1.092548 * x * z,
         0.546274 * (x * x - y * y),
        -0.590044 * y * (3 * x * x - y * y),
         2.890611 * x * y * z,
        -0.457046 * y * (5 * z * z - 1),
         0.373176 * z * (5 * z * z - 3),
        -0.457046 * x * (5 * z * z - 1),
         1.445306 * z * (x * x - y * y),
        -0.590044 * x * (x * x - 3 * y * y),
    ]
    return torch.stack(Y, dim=-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", required=True)
    ap.add_argument("--out", default=None,
                    help="Output path (default <materials-dir>/visibility_sh.pt)")
    ap.add_argument("--samples", type=int, default=64,
                    help="Fibonacci hemisphere samples per Gaussian")
    ap.add_argument("--receiver-opacity", type=float, default=0.05)
    ap.add_argument("--chunk", type=int, default=50_000,
                    help="Receivers per BVH batch. Per call ≈ C * S * 3 * 4 bytes.")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    mat_dir = Path(args.materials_dir)
    mat_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (mat_dir / "visibility_sh.pt")

    print(f"Loading {args.ply}")
    xyz, quats, scales, opa, _, _ = load_ply_gsplat(Path(args.ply))
    N = xyz.shape[0]
    means_t  = torch.from_numpy(xyz).to(DEVICE)
    quats_t  = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t    = torch.from_numpy(opa).to(DEVICE)
    normals  = torch.from_numpy(
        np.load(dataset / "normals.npy").astype(np.float32)).to(DEVICE)

    print(f"Building r3dg LBVH over {N:,} Gaussians…")
    rt = RayTracer(means_t, scales_t, quats_t)
    bvh_symm_inv = covariance_packed(scales_t, quats_t, inverse=True)

    S = int(args.samples)
    local_dirs = fibonacci_hemisphere_local(S)            # (S, 3)
    print(f"  {S} Fibonacci hemisphere samples per Gaussian")

    recv_mask = opa_t > args.receiver_opacity
    recv_idx = recv_mask.nonzero(as_tuple=True)[0]
    R_total = int(recv_idx.numel())
    print(f"Receivers: {R_total:,}/{N:,} (opacity > {args.receiver_opacity})")

    coefs = torch.zeros((N, 16), dtype=torch.float32, device=DEVICE)
    integral_factor = 2.0 * math.pi   # uniform hemisphere MC normalization

    t0 = time.time()
    for s in range(0, R_total, args.chunk):
        e = min(R_total, s + args.chunk)
        ridx = recv_idx[s:e]
        R_c = int(ridx.numel())
        nrm = normals[ridx]                                    # (R_c, 3)
        world_dirs = transform_to_tbn(local_dirs, nrm)         # (R_c, S, 3)
        flat_dirs = world_dirs.reshape(-1, 3).contiguous()      # (R_c*S, 3)
        flat_origins = (means_t[ridx].unsqueeze(1).expand(-1, S, -1)
                         .reshape(-1, 3).contiguous())
        flat_normals = (nrm.unsqueeze(1).expand(-1, S, -1)
                         .reshape(-1, 3).contiguous())

        vis_flat = rt.trace_visibility(
            flat_origins, flat_dirs, means_t, bvh_symm_inv, opa_t, flat_normals,
        )["visibility"]                                         # (R_c*S, 1)
        vis = vis_flat.view(R_c, S)                              # (R_c, S)

        basis = sh_basis_deg3(world_dirs)                        # (R_c, S, 16)
        c = (vis.unsqueeze(-1) * basis).mean(dim=1) * integral_factor  # (R_c, 16)
        coefs[ridx] = c

        if (e == R_total) or ((s // args.chunk) % 10 == 0):
            el = time.time() - t0
            eta = el / max(e, 1) * (R_total - e)
            print(f"  {e:,}/{R_total:,}  elapsed={el:.0f}s  ETA={eta:.0f}s")

    torch.save(coefs.cpu().contiguous(), out_path)

    # Sanity stats
    nz = (coefs.abs().sum(dim=-1) > 1e-6).sum().item()
    dc = coefs[:, 0]                                              # (N,)
    # Average vis at the normal direction (DC term * 0.282095 ≈ const, plus rest)
    print(f"\nWrote {out_path}  shape={tuple(coefs.shape)}  "
          f"non-zero={nz:,}  DC mean(lit)={dc[recv_mask].mean().item():.3f}")


if __name__ == "__main__":
    main()
