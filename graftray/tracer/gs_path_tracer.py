"""B-lite path tracer for 3DGS: bake per-Gaussian indirect irradiance.

Replaces IIF's Mitsuba scene + mesh ray-intersection with a sparse voxel-grid
DDA traversal over 3DGS. For every Gaussian we shoot N hemispheric rays around
its shortest-axis normal, find the first Gaussian hit along each ray, and take
that Gaussian's pre-computed "emission + direct shading" colour as the incoming
radiance. Per-Gaussian indirect irradiance is the mean over the N samples.

This is non-differentiable (a one-shot bake). For the inverse-rendering loop
we just re-run this script between optimisation cycles — IIF's
3_cache_shading idea: cache the expensive shading, refit cheap parameters,
repeat.

Tradeoffs vs IIF's Mitsuba PT:
  - Single bounce only (we accumulate one hop, not a tree of bounces).
  - First-hit by ellipsoid-projection test, not analytic Gaussian convolution.
  - No importance sampling — uniform hemisphere sampling.
  - But: stays in 3DGS world, no mesh extraction, no custom CUDA kernel.

Output:
    <dataset>/indirect.pt    (N, 3) float32 linear-domain per-Gaussian indirect

Usage:
    python -m graftray.tracer.gs_path_tracer \\
        --ply inputs/rooms/ply/Academic_Dorm_Room_Set.ply \\
        --dataset inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set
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
from graftray.tracer.train_pbr_gsplat import shade_per_gaussian, bake_envmap_sh, DEVICE  # noqa: E402


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def build_voxel_grid(xyz: np.ndarray, opacity: np.ndarray,
                     bbox_lo: np.ndarray, bbox_hi: np.ndarray,
                     grid_res: int, max_per_voxel: int,
                     opacity_thresh: float = 0.05):
    """Sparse voxel grid: per-voxel sorted list of Gaussian indices, top-K by opacity.

    Returns dict with tensors:
        cell_start: (G+1,) cumulative count to slice into cell_idx
        cell_idx:   (M,)   Gaussian indices, sorted by cell then by descending opacity
        bbox_lo/hi: (3,)   inclusive lo, exclusive hi
        cell_size:  (3,)   voxel size in world units
        grid_res:   int
    where G = grid_res³.
    """
    keep = opacity > opacity_thresh
    pts = xyz[keep]
    op = opacity[keep]
    orig_idx = np.where(keep)[0]  # global Gaussian indices

    extent = bbox_hi - bbox_lo
    cell_size = extent / grid_res
    cells = np.clip(((pts - bbox_lo) / cell_size).astype(np.int64), 0, grid_res - 1)
    cell_id = cells[:, 0] * grid_res * grid_res + cells[:, 1] * grid_res + cells[:, 2]

    # Sort by (cell_id, -opacity) so top-K-by-opacity per voxel are at the front
    order = np.lexsort((-op, cell_id))
    cell_id_sorted = cell_id[order]
    orig_idx_sorted = orig_idx[order]

    # Take only top max_per_voxel per cell
    keep_mask = np.zeros(len(cell_id_sorted), dtype=bool)
    cur_cell, count = -1, 0
    for i, cid in enumerate(cell_id_sorted):
        if cid != cur_cell:
            cur_cell, count = cid, 0
        if count < max_per_voxel:
            keep_mask[i] = True
            count += 1
    cell_id_kept = cell_id_sorted[keep_mask]
    orig_idx_kept = orig_idx_sorted[keep_mask]

    # Build cumulative index
    G = grid_res ** 3
    cell_start = np.zeros(G + 1, dtype=np.int64)
    np.add.at(cell_start, cell_id_kept + 1, 1)
    cell_start = np.cumsum(cell_start)
    print(f"  voxel grid {grid_res}³ = {G:,} cells, "
          f"{len(orig_idx_kept):,} stored (avg {len(orig_idx_kept) / max(1, (cell_start[-1] > 0).sum()):.1f}/non-empty cell)")
    return {
        "cell_start": torch.from_numpy(cell_start).to(DEVICE),
        "cell_idx": torch.from_numpy(orig_idx_kept).to(DEVICE),
        "bbox_lo": torch.from_numpy(bbox_lo.astype(np.float32)).to(DEVICE),
        "bbox_hi": torch.from_numpy(bbox_hi.astype(np.float32)).to(DEVICE),
        "cell_size": torch.from_numpy(cell_size.astype(np.float32)).to(DEVICE),
        "grid_res": int(grid_res),
    }


def hemisphere_dirs(normals: torch.Tensor, n_samples: int, seed: int = 0):
    """For each input normal (N, 3), return (N, S, 3) uniformly-sampled hemisphere dirs.

    Cosine-weighted via the Malley's method (square → disk → hemisphere)."""
    N = normals.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.rand(N, n_samples, 2, generator=gen).to(DEVICE)
    r = u[..., 0].sqrt()
    phi = 2 * math.pi * u[..., 1]
    x = r * phi.cos()
    y = r * phi.sin()
    z = (1.0 - x * x - y * y).clamp_min(0).sqrt()
    local = torch.stack([x, y, z], dim=-1)  # (N, S, 3), z = up
    # Build TBN
    n = normals.unsqueeze(1)                                # (N, 1, 3)
    helper = torch.where(n[..., 1:2].abs() < 0.9,
                         torch.tensor([0.0, 1.0, 0.0], device=DEVICE),
                         torch.tensor([1.0, 0.0, 0.0], device=DEVICE))
    t = torch.linalg.cross(n.expand_as(local), helper.expand_as(local), dim=-1)
    t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = torch.linalg.cross(n.expand_as(local), t, dim=-1)
    world = (local[..., 0:1] * t + local[..., 1:2] * b
             + local[..., 2:3] * n.expand_as(local))
    return world / world.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def ray_march(origins: torch.Tensor, dirs: torch.Tensor, grid: dict,
              xyz: torch.Tensor, scales: torch.Tensor,
              colors: torch.Tensor, opacity: torch.Tensor,
              max_steps: int, hit_alpha_thresh: float = 0.5):
    """DDA ray-march over the voxel grid; return (R, 3) accumulated colour.

    Per ray:
      walk through visited voxels with DDA
      at each voxel, evaluate each Gaussian's contribution at the ray's current t
      accumulate alpha-weighted colour
      stop when accumulated alpha > hit_alpha_thresh or ray exits the grid
    """
    R = origins.shape[0]
    bbox_lo = grid["bbox_lo"]; bbox_hi = grid["bbox_hi"]
    cell_size = grid["cell_size"]; res = grid["grid_res"]
    cell_start = grid["cell_start"]; cell_idx = grid["cell_idx"]

    # ---- Ray-box intersection to clip to grid ----
    inv_d = 1.0 / dirs.where(dirs.abs() > 1e-8, torch.full_like(dirs, 1e-8))
    t0 = (bbox_lo - origins) * inv_d
    t1 = (bbox_hi - origins) * inv_d
    t_enter = torch.minimum(t0, t1).max(dim=-1).values.clamp_min(0)
    t_exit = torch.maximum(t0, t1).min(dim=-1).values
    valid = t_enter < t_exit  # (R,)

    accum_rgb = torch.zeros(R, 3, device=DEVICE)
    accum_alpha = torch.zeros(R, device=DEVICE)
    done = ~valid

    # Start slightly inside the grid
    t_cur = (t_enter + 1e-3).where(valid, torch.zeros_like(t_enter))

    # DDA setup
    eps = 1e-6
    step_sign = dirs.sign()
    cell_size_signed = cell_size * step_sign
    inv_d_abs = 1.0 / dirs.abs().clamp_min(eps)

    for step in range(max_steps):
        # Position at current t
        p = origins + t_cur.unsqueeze(-1) * dirs
        # Cell index
        rel = (p - bbox_lo) / cell_size
        ci = rel.floor().long().clamp(0, res - 1)  # (R, 3)
        cell_id = ci[:, 0] * res * res + ci[:, 1] * res + ci[:, 2]   # (R,)

        # Per-ray cell slice
        c_lo = cell_start[cell_id]
        c_hi = cell_start[cell_id + 1]
        cell_count = (c_hi - c_lo).clamp_min(0)  # (R,)

        # Evaluate Gaussian contributions in active voxels
        max_per_voxel = int(cell_count.max().item()) if (cell_count > 0).any() else 0
        if max_per_voxel > 0:
            # (R, max_per_voxel) — indices, with -1 padding
            offs = torch.arange(max_per_voxel, device=DEVICE).unsqueeze(0)
            in_range = offs < cell_count.unsqueeze(1)
            gather_idx = (c_lo.unsqueeze(1) + offs).clamp(max=cell_idx.numel() - 1)
            g_idx = torch.where(in_range, cell_idx[gather_idx], torch.full_like(gather_idx, -1))

            # For each (ray, slot): if g_idx != -1, project Gaussian centre onto ray and test
            ray_o = origins.unsqueeze(1).expand(-1, max_per_voxel, -1)         # (R, S, 3)
            ray_d = dirs.unsqueeze(1).expand(-1, max_per_voxel, -1)            # (R, S, 3)
            safe_g_idx = g_idx.clamp_min(0)
            g_centre = xyz[safe_g_idx]                                          # (R, S, 3)
            g_scale = scales[safe_g_idx].mean(dim=-1)                           # (R, S) — isotropic approx
            t_proj = ((g_centre - ray_o) * ray_d).sum(dim=-1)                   # (R, S)
            closest = ray_o + t_proj.unsqueeze(-1) * ray_d
            perp = (g_centre - closest).norm(dim=-1)                            # (R, S)
            hit_radius = g_scale * 2.5
            forward = t_proj > t_cur.unsqueeze(1) - 1e-3
            hit_mask = (g_idx >= 0) & forward & (perp < hit_radius)

            # Soft alpha at the hit point: gaussian falloff in perp distance
            alpha_g = (-(perp / hit_radius.clamp_min(1e-6)).pow(2)).exp() \
                      * opacity[safe_g_idx]                                     # (R, S)
            alpha_g = alpha_g * hit_mask.float()

            # Sort each ray's hits by t_proj ascending so we accumulate in depth order
            t_proj_for_sort = torch.where(hit_mask, t_proj, torch.full_like(t_proj, 1e9))
            sort_idx = t_proj_for_sort.argsort(dim=1)
            alpha_sorted = torch.gather(alpha_g, 1, sort_idx)
            colors_g = colors[safe_g_idx]                                       # (R, S, 3)
            colors_sorted = torch.gather(colors_g, 1, sort_idx.unsqueeze(-1).expand_as(colors_g))

            # Front-to-back composite within this voxel pass
            for slot in range(max_per_voxel):
                a = alpha_sorted[:, slot]                                       # (R,)
                c = colors_sorted[:, slot]                                      # (R, 3)
                free = (1.0 - accum_alpha)
                contrib = a * free
                accum_rgb = accum_rgb + contrib.unsqueeze(-1) * c
                accum_alpha = accum_alpha + contrib
            done = done | (accum_alpha > hit_alpha_thresh)

        # Advance t_cur to next voxel boundary using DDA
        # Next boundary in each axis: ((ci + sign>0).int() * cell_size + bbox_lo - p) / d
        next_cell_edge = (ci + (step_sign > 0).long()).float() * cell_size + bbox_lo
        t_next_axis = (next_cell_edge - origins) * inv_d
        t_next = t_next_axis.min(dim=-1).values + eps
        t_cur = torch.where(done, t_cur, torch.maximum(t_next, t_cur + eps))
        done = done | (t_cur >= t_exit)
        if done.all():
            break

    return accum_rgb


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", default=None,
                    help="Subdir to load .pt materials from (default <dataset>)")
    ap.add_argument("--out", default=None,
                    help="Output .pt path (default <materials-dir>/indirect.pt)")
    ap.add_argument("--grid-res", type=int, default=64)
    ap.add_argument("--max-per-voxel", type=int, default=24)
    ap.add_argument("--samples", type=int, default=4, help="Hemisphere samples per Gaussian")
    ap.add_argument("--max-steps", type=int, default=80, help="Max DDA voxel steps per ray")
    ap.add_argument("--receiver-opacity", type=float, default=0.2,
                    help="Only bake indirect for Gaussians with opacity above this (saves cost)")
    ap.add_argument("--chunk", type=int, default=8000,
                    help="Receivers per GPU batch (memory tuner)")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    mat_dir = Path(args.materials_dir) if args.materials_dir else dataset
    out_path = Path(args.out) if args.out else (mat_dir / "indirect.pt")

    print(f"Loading {args.ply}")
    xyz, quats, scales, opacity, colors_sh, sh_deg = load_ply_gsplat(Path(args.ply))
    N = xyz.shape[0]

    normals = np.load(dataset / "normals.npy").astype(np.float32)
    albedo_srgb = torch.load(mat_dir / "albedo.pt").float()
    rough_srgb = torch.load(mat_dir / "roughness.pt").float()
    metal_srgb = torch.load(mat_dir / "metallic.pt").float()
    albedo_lin = srgb_to_linear(albedo_srgb.clamp(0, 1)).to(DEVICE)
    roughness = rough_srgb.mean(dim=1).clamp(0.02, 1.0).to(DEVICE)
    metallic = metal_srgb.mean(dim=1).clamp(0.0, 1.0).to(DEVICE)
    emission = (torch.load(mat_dir / "emission.pt").float()
                if (mat_dir / "emission.pt").exists()
                else torch.zeros_like(albedo_lin)).to(DEVICE)

    # Env SH baked from own ply
    keep = opacity > 0.1
    bbox_lo = np.percentile(xyz[keep], 2, axis=0)
    bbox_hi = np.percentile(xyz[keep], 98, axis=0)
    center = 0.5 * (bbox_lo + bbox_hi)
    pad = 0.05 * (bbox_hi - bbox_lo)
    bbox_lo -= pad; bbox_hi += pad

    print("Baking env SH from own scene…")
    env_sh = bake_envmap_sh(xyz, quats, scales, opacity, colors_sh, sh_deg, center)
    env_sh_t = torch.from_numpy(env_sh).to(DEVICE)

    means_t = torch.from_numpy(xyz).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)
    normals_t = torch.from_numpy(normals).to(DEVICE)

    # Per-Gaussian "outgoing radiance" approximated as emission + direct(env, cam=Gaussian centre).
    # We use each Gaussian's own centre as the "viewer" position when computing its direct shading
    # — this is rough (light direction approximated as ray to centre) but cheap.
    print("Computing per-Gaussian outgoing radiance (emission + direct)…")
    src_rgb_chunks = []
    for s in range(0, N, args.chunk * 4):
        e = min(N, s + args.chunk * 4)
        idx_slc = slice(s, e)
        # Use each Gaussian's own position as cam_pos → V≈0 → NoV≈0; fall back: pick scene centre
        cam_pos = torch.from_numpy(center.astype(np.float32)).to(DEVICE)
        direct = shade_per_gaussian(
            means_t[idx_slc], normals_t[idx_slc],
            albedo_lin[idx_slc], roughness[idx_slc], metallic[idx_slc],
            cam_pos, env_sh_t,
        )
        src_rgb_chunks.append((direct + emission[idx_slc]).clamp_min(0))
    src_rgb = torch.cat(src_rgb_chunks, dim=0)

    print(f"Building voxel grid {args.grid_res}³ (top {args.max_per_voxel}/cell)…")
    grid = build_voxel_grid(xyz, opacity, bbox_lo, bbox_hi,
                            args.grid_res, args.max_per_voxel)

    # Pick receiver Gaussians
    recv_mask = opa_t > args.receiver_opacity
    recv_idx = recv_mask.nonzero(as_tuple=True)[0]
    print(f"Tracing indirect for {len(recv_idx):,}/{N:,} receiver Gaussians "
          f"(opacity > {args.receiver_opacity}) × {args.samples} samples each")

    indirect = torch.zeros((N, 3), dtype=torch.float32, device=DEVICE)

    t0 = time.time()
    for s in range(0, len(recv_idx), args.chunk):
        e = min(len(recv_idx), s + args.chunk)
        ridx = recv_idx[s:e]
        nrm = normals_t[ridx]
        # Make sure normal points away from any obvious "interior" — we don't actually know
        # the outward side. Random per-batch sign per Gaussian: try both and keep brighter.
        rays = hemisphere_dirs(nrm, args.samples, seed=s)                       # (R, S, 3)
        R = rays.shape[0]; S = rays.shape[1]
        # Offset origin slightly along the normal to avoid self-hit
        offset = nrm.unsqueeze(1) * scales_t[ridx].mean(dim=-1, keepdim=True).unsqueeze(-1) * 2.0
        origins = (means_t[ridx].unsqueeze(1) + offset).expand(-1, S, -1).reshape(-1, 3)
        dirs = rays.reshape(-1, 3)
        contrib = ray_march(origins, dirs, grid, means_t, scales_t,
                            src_rgb, opa_t, max_steps=args.max_steps)
        # Average across samples per receiver
        contrib = contrib.view(R, S, 3).mean(dim=1)
        indirect[ridx] = contrib
        elapsed = time.time() - t0
        done_pct = (e / len(recv_idx)) * 100
        eta = elapsed / max(e, 1) * (len(recv_idx) - e)
        print(f"  {e:,}/{len(recv_idx):,} ({done_pct:.0f}%)  "
              f"elapsed={elapsed:.0f}s ETA={eta:.0f}s")

    torch.save(indirect.cpu().contiguous(), out_path)
    nz = (indirect > 0).any(dim=-1).sum().item()
    print(f"\nWrote {out_path}: {N:,} Gaussians, "
          f"{nz:,} ({100*nz/N:.1f}%) with non-zero indirect, "
          f"mean per-channel={indirect[indirect.sum(dim=-1) > 0].mean(dim=0).tolist()}")


if __name__ == "__main__":
    main()
