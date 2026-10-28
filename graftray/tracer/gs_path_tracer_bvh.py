"""B-lite path tracer for 3DGS, BVH variant: bake per-Gaussian indirect irradiance.

Same role as gs_path_tracer.py (sparse voxel + DDA), but replaces the voxel
marcher with a proper AABB BVH (NVIDIA Warp) over per-Gaussian 3-sigma
ellipsoid bounds. Supports multi-bounce path tracing (default 2 bounces) so
EM cycles can converge on reflections that single-bounce misses.

Pipeline:
  1. Per-Gaussian world-space AABB from R diag(s^2) R^T (3-sigma extent).
  2. Per-Gaussian "outgoing radiance" = emission + direct(env, own centre).
  3. Build wp.Bvh once.
  4. For each receiver Gaussian, launch S threads (samples). Each thread:
       - Cosine-weighted hemisphere ray around the receiver's shortest-axis normal.
       - Walk the BVH, refine each AABB hit with an analytic ray-Gaussian
         closest-approach + opacity falloff to pick the nearest valid hit.
       - On hit, accumulate src_rgb of that Gaussian.
       - For bounces > 1, re-sample from the hit point, attenuating by
         albedo * (1 - metallic) of the hit.
  5. Mean over samples -> indirect.pt (N, 3) linear-domain radiance.

Output:
    <materials-dir>/indirect.pt    (N, 3) float32

Usage:
    python -m graftray.tracer.gs_path_tracer_bvh \\
        --ply inputs/rooms/ply/Academic_Dorm_Room_Set.ply \\
        --dataset inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set \\
        --materials-dir <same>/refined \\
        --samples 8 --max-bounces 2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402
from graftray.tracer.gs_normals import quat_to_rotmat  # noqa: E402
from graftray.tracer.train_pbr_gsplat import shade_per_gaussian, bake_envmap_sh, DEVICE  # noqa: E402


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def gaussian_aabbs(xyz: np.ndarray, quats: np.ndarray, scales: np.ndarray,
                   sigma: float = 3.0):
    """Per-Gaussian world-space axis-aligned bounding box at `sigma` standard deviations.

    Sigma_world = R diag(s^2) R^T, AABB half-extent_i = sigma * sqrt(Sigma_ii).
    Returns (lower, upper) each (N, 3) float32.
    """
    R = quat_to_rotmat(quats)                # (N, 3, 3)
    s2 = (scales ** 2)[:, None, :]           # (N, 1, 3)
    # diag(Sigma) = sum over k of R[:,i,k]^2 * s2[:,0,k]
    diag = (R ** 2 * s2).sum(axis=2)         # (N, 3)
    half = sigma * np.sqrt(np.maximum(diag, 0.0)).astype(np.float32)
    return xyz - half, xyz + half


class GaussianOcclusion:
    """Reusable distance-limited occlusion tester over a Gaussian scene.

    occ = GaussianOcclusion(xyz, quats, scales, opacity)   # numpy arrays
    vis = occ.visibility(origins_t, dirs_t, max_ts_t)      # cuda tensors -> (R,)
    Opacity can be modified per-instance (e.g. zero out emitters so lights
    don't block rays that head toward them).
    """

    def __init__(self, xyz, quats, scales, opacity, hit_alpha_thresh=0.05,
                 device="cuda:0"):
        lo, up = gaussian_aabbs(xyz, quats, scales, sigma=3.0)
        self.bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device=device),
                          wp.array(up, dtype=wp.vec3, device=device))
        self.xyz_wp = wp.array(xyz.astype(np.float32), dtype=wp.vec3, device=device)
        self.scales_wp = wp.array(scales.astype(np.float32), dtype=wp.vec3, device=device)
        self.opa_wp = wp.array(opacity.astype(np.float32), dtype=wp.float32, device=device)
        self.thresh = float(hit_alpha_thresh)
        self.device = device

    def visibility(self, origins_t, dirs_t, max_ts_t):
        n = origins_t.shape[0]
        out = torch.empty(n, dtype=torch.float32, device="cuda")
        wp.launch(occlusion_kernel, dim=n,
                  inputs=[self.bvh.id, self.xyz_wp, self.scales_wp, self.opa_wp,
                          wp.from_torch(origins_t.contiguous(), dtype=wp.vec3),
                          wp.from_torch(dirs_t.contiguous(), dtype=wp.vec3),
                          wp.from_torch(max_ts_t.contiguous(), dtype=wp.float32),
                          self.thresh,
                          wp.from_torch(out, dtype=wp.float32)],
                  device=self.device)
        wp.synchronize_device(self.device)
        return out


@wp.kernel
def occlusion_kernel(
    bvh_id: wp.uint64,
    xyz: wp.array(dtype=wp.vec3),
    scales: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32),
    rays_o: wp.array(dtype=wp.vec3),
    rays_d: wp.array(dtype=wp.vec3),
    max_ts: wp.array(dtype=wp.float32),
    hit_alpha_thresh: wp.float32,
    out_vis: wp.array(dtype=wp.float32),
):
    """Distance-limited binary occlusion: vis=0 iff some Gaussian with
    alpha >= thresh lies on the ray within (eps, max_t). Same analytic
    ray-Gaussian test as trace_kernel, but bounded — geometry beyond the
    target (e.g. outdoors past a window) cannot occlude."""
    tid = wp.tid()
    o = rays_o[tid]
    d = rays_d[tid]
    tmax = max_ts[tid]
    vis = wp.float32(1.0)
    query = wp.bvh_query_ray(bvh_id, o, d)
    cand = wp.int32(-1)
    while wp.bvh_query_next(query, cand):
        c = xyz[cand]
        d_c = c - o
        t = wp.dot(d_c, d)
        if t <= 1.0e-4:
            continue
        if t >= tmax:
            continue
        closest = o + d * t
        perp = wp.length(c - closest)
        sc = scales[cand]
        sc_avg = (sc[0] + sc[1] + sc[2]) / 3.0
        radius = sc_avg * 2.5
        if perp >= radius:
            continue
        falloff = wp.exp(-(perp / wp.max(sc_avg, 1.0e-6))
                         * (perp / wp.max(sc_avg, 1.0e-6)) * 0.5)
        alpha = falloff * opacities[cand]
        if alpha < hit_alpha_thresh:
            continue
        vis = 0.0
        break
    out_vis[tid] = vis


@wp.kernel
def trace_kernel(
    bvh_id: wp.uint64,
    xyz: wp.array(dtype=wp.vec3),
    scales: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32),
    normals: wp.array(dtype=wp.vec3),
    src_rgb: wp.array(dtype=wp.vec3),
    albedo: wp.array(dtype=wp.vec3),
    metallic: wp.array(dtype=wp.float32),
    recv_idx: wp.array(dtype=wp.int32),
    out_per_sample: wp.array(dtype=wp.vec3),  # (R * S,)
    n_samples: wp.int32,
    max_bounces: wp.int32,
    seed: wp.int32,
    hit_alpha_thresh: wp.float32,
):
    tid = wp.tid()
    recv_i = tid / n_samples
    gi = recv_idx[recv_i]

    rng = wp.rand_init(seed, tid)

    # Build TBN around the receiver's normal
    n = normals[gi]
    s_avg = (scales[gi][0] + scales[gi][1] + scales[gi][2]) / 3.0
    cur_origin = xyz[gi] + n * (s_avg * 2.0)
    cur_normal = n
    prev_idx = gi

    accum = wp.vec3(0.0, 0.0, 0.0)
    weight = wp.vec3(1.0, 1.0, 1.0)

    for b in range(max_bounces):
        # Cosine-weighted hemisphere sample in local frame (Malley).
        u0 = wp.randf(rng)
        u1 = wp.randf(rng)
        r = wp.sqrt(u0)
        phi = 2.0 * 3.14159265358979 * u1
        lx = r * wp.cos(phi)
        ly = r * wp.sin(phi)
        lz = wp.sqrt(wp.max(0.0, 1.0 - u0))

        # Build orthonormal tangent / bitangent around cur_normal
        helper = wp.vec3(0.0, 1.0, 0.0)
        if wp.abs(cur_normal[1]) > 0.9:
            helper = wp.vec3(1.0, 0.0, 0.0)
        t_vec = wp.cross(cur_normal, helper)
        t_vec = wp.normalize(t_vec)
        b_vec = wp.cross(cur_normal, t_vec)

        dir = wp.normalize(t_vec * lx + b_vec * ly + cur_normal * lz)

        # BVH ray traversal: collect candidates, refine with analytic ellipsoid hit,
        # keep closest valid t.
        query = wp.bvh_query_ray(bvh_id, cur_origin, dir)
        best_t = wp.float32(1.0e30)
        best_idx = wp.int32(-1)
        cand = wp.int32(-1)
        while wp.bvh_query_next(query, cand):
            if cand == prev_idx:
                continue
            c = xyz[cand]
            d_c = c - cur_origin
            t = wp.dot(d_c, dir)
            if t <= 1.0e-4:
                continue
            if t >= best_t:
                continue
            closest = cur_origin + dir * t
            perp = wp.length(c - closest)
            sc = scales[cand]
            sc_avg = (sc[0] + sc[1] + sc[2]) / 3.0
            radius = sc_avg * 2.5
            if perp >= radius:
                continue
            falloff = wp.exp(-(perp / wp.max(sc_avg, 1.0e-6))
                             * (perp / wp.max(sc_avg, 1.0e-6)) * 0.5)
            alpha = falloff * opacities[cand]
            if alpha < hit_alpha_thresh:
                continue
            best_t = t
            best_idx = cand

        if best_idx < 0:
            break

        contrib = src_rgb[best_idx]
        accum = accum + wp.cw_mul(weight, contrib)

        if b + 1 >= max_bounces:
            break

        # Prepare next bounce: advance to hit point, sample from hit normal.
        hit_normal = normals[best_idx]
        hit_scale = scales[best_idx]
        hit_savg = (hit_scale[0] + hit_scale[1] + hit_scale[2]) / 3.0
        cur_origin = cur_origin + dir * best_t + hit_normal * (hit_savg * 2.0)
        cur_normal = hit_normal

        # Attenuate by Lambertian albedo * (1 - metallic) of the hit surface.
        a = albedo[best_idx]
        m = metallic[best_idx]
        weight = wp.cw_mul(weight, a * (1.0 - m))
        prev_idx = best_idx

    out_per_sample[tid] = accum


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", default=None,
                    help="Subdir to load .pt materials from (default <dataset>)")
    ap.add_argument("--out", default=None,
                    help="Output .pt path (default <materials-dir>/indirect.pt)")
    ap.add_argument("--samples", type=int, default=8,
                    help="Hemisphere samples per receiver Gaussian")
    ap.add_argument("--max-bounces", type=int, default=2)
    ap.add_argument("--receiver-opacity", type=float, default=0.2,
                    help="Only bake indirect for Gaussians with opacity above this")
    ap.add_argument("--hit-alpha-thresh", type=float, default=0.05,
                    help="Min effective alpha for a BVH candidate to count as a hit")
    ap.add_argument("--chunk", type=int, default=200_000,
                    help="Receivers per kernel launch (memory tuner; R*S vec3 buffer)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--normals-pt", default=None,
                    help="Per-Gaussian normals .pt (e.g. median_mdepth/normal_world.pt) "
                         "to use instead of <dataset>/normals.npy (shortest-axis).")
    ap.add_argument("--emission-pt", default=None,
                    help="Override the emission source (e.g. a fitted gs_emission.pt) "
                         "instead of <materials-dir>/emission.pt.")
    ap.add_argument("--no-env", action="store_true", default=False,
                    help="Source radiance = emission ONLY (skip the env-SH direct "
                         "term). Use when the emission already IS the full light "
                         "source, e.g. for the EM rebake from a fitted emission.")
    ap.add_argument("--src-slf", action="store_true", default=False,
                    help="Source radiance = each Gaussian's own MEASURED SH-DC "
                         "colour brought to linear (surface light field), with "
                         "emission overriding on emitter Gaussians — the IRIS/IIF "
                         "accounting. Replaces the re-lit env-SH source, which "
                         "double-counts direct light and hands dark corners the "
                         "room-average brightness.")
    ap.add_argument("--src-emitters", choices=["hdr", "zero"], default="hdr",
                    help="(with --src-slf) what emitter Gaussians radiate in the "
                         "gather. hdr: the emission values (IRIS one-integral "
                         "accounting — use ONLY if no separate direct-light term "
                         "is added at render time). zero: emitters excluded — the "
                         "split accounting, where a portal/area light carries the "
                         "direct term and this bake must carry bounces only, or "
                         "the window is counted twice.")
    args = ap.parse_args()

    wp.init()
    device = "cuda:0"

    dataset = Path(args.dataset)
    mat_dir = Path(args.materials_dir) if args.materials_dir else dataset
    out_path = Path(args.out) if args.out else (mat_dir / "indirect.pt")

    print(f"Loading {args.ply}")
    xyz, quats, scales, opacity, colors_sh, sh_deg = load_ply_gsplat(Path(args.ply))
    N = xyz.shape[0]

    if args.normals_pt:
        normals = torch.load(args.normals_pt, weights_only=False).float().numpy()
        print(f"Normals from {args.normals_pt}")
    else:
        normals = np.load(dataset / "normals.npy").astype(np.float32)
    albedo_srgb = torch.load(mat_dir / "albedo.pt").float()
    rough_srgb = torch.load(mat_dir / "roughness.pt").float()
    metal_srgb = torch.load(mat_dir / "metallic.pt").float()
    albedo_lin = srgb_to_linear(albedo_srgb.clamp(0, 1)).to(DEVICE)
    roughness = rough_srgb.mean(dim=1).clamp(0.02, 1.0).to(DEVICE)
    metallic = metal_srgb.mean(dim=1).clamp(0.0, 1.0).to(DEVICE)
    em_path = Path(args.emission_pt) if args.emission_pt else (mat_dir / "emission.pt")
    emission = (torch.load(em_path, weights_only=False).float()
                if em_path.exists()
                else torch.zeros_like(albedo_lin)).to(DEVICE)
    if args.emission_pt:
        print(f"Emission source override: {em_path}")

    # Scene centre for env SH bake.
    keep = opacity > 0.1
    bbox_lo = np.percentile(xyz[keep], 2, axis=0)
    bbox_hi = np.percentile(xyz[keep], 98, axis=0)
    center = 0.5 * (bbox_lo + bbox_hi)

    print("Baking env SH from own scene…")
    env_sh = bake_envmap_sh(xyz, quats, scales, opacity, colors_sh, sh_deg, center)
    env_sh_t = torch.from_numpy(env_sh).to(DEVICE)

    means_t = torch.from_numpy(xyz).to(DEVICE)
    normals_t = torch.from_numpy(normals).to(DEVICE)

    if args.src_slf:
        # Measured surface light field: what the cameras actually saw at each
        # Gaussian, inverse-sRGB'd to linear. Emitters are the one exception —
        # their observed value is LDR-clipped, so the (HDR) emission wins there.
        SH_C0 = 0.28209479177387814
        rgb_ldr = torch.from_numpy(
            (colors_sh[:, 0, :] * SH_C0 + 0.5).clip(0.0, 1.0).astype(np.float32)
        ).to(DEVICE)
        src_lin = srgb_to_linear(rgb_ldr)
        print("SLF source: measured SH-DC, sRGB⁻¹")
        is_em = emission.max(dim=-1).values > 0
        em_val = emission if args.src_emitters == "hdr" else torch.zeros_like(emission)
        src_rgb_t = torch.where(is_em.unsqueeze(-1), em_val,
                                src_lin.clamp_min(0))
        print(f"  {int(is_em.sum()):,} emitter Gaussians -> "
              f"{args.src_emitters.upper()} in the gather source")
    else:
        # Per-Gaussian "outgoing radiance" = emission + direct(env_sh, own centre).
        print("Computing per-Gaussian outgoing radiance (emission + direct)…")
        src_chunks = []
        chunk_radio = 32_000
        for s in range(0, N, chunk_radio):
            e = min(N, s + chunk_radio)
            idx_slc = slice(s, e)
            cam_pos = torch.from_numpy(center.astype(np.float32)).to(DEVICE)
            direct = shade_per_gaussian(
                means_t[idx_slc], normals_t[idx_slc],
                albedo_lin[idx_slc], roughness[idx_slc], metallic[idx_slc],
                cam_pos, env_sh_t,
            )
            src_chunks.append(((0.0 if args.no_env else 1.0) * direct
                               + emission[idx_slc]).clamp_min(0))
        src_rgb_t = torch.cat(src_chunks, dim=0)

    # ---- Per-Gaussian AABBs + BVH build ----
    print("Computing per-Gaussian AABBs (3σ)…")
    lo, up = gaussian_aabbs(xyz, quats, scales, sigma=3.0)
    print("Building wp.Bvh…")
    t_bvh = time.time()
    lo_wp = wp.array(lo, dtype=wp.vec3, device=device)
    up_wp = wp.array(up, dtype=wp.vec3, device=device)
    bvh = wp.Bvh(lo_wp, up_wp)
    wp.synchronize_device(device)
    print(f"  BVH built over {N:,} primitives in {time.time() - t_bvh:.2f}s")

    # ---- Convert per-Gaussian tensors to wp.array (zero-copy from torch) ----
    def t2wp_vec3(t: torch.Tensor):
        return wp.from_torch(t.contiguous().to(DEVICE), dtype=wp.vec3)

    def t2wp_f32(t: torch.Tensor):
        return wp.from_torch(t.contiguous().to(DEVICE), dtype=wp.float32)

    xyz_wp = t2wp_vec3(means_t)
    scales_wp = t2wp_vec3(torch.from_numpy(scales).to(DEVICE))
    opa_wp = t2wp_f32(torch.from_numpy(opacity).to(DEVICE))
    normals_wp = t2wp_vec3(normals_t)
    src_wp = t2wp_vec3(src_rgb_t)
    albedo_wp = t2wp_vec3(albedo_lin)
    metallic_wp = t2wp_f32(metallic)

    # ---- Receiver list ----
    recv_mask = torch.from_numpy(opacity).to(DEVICE) > args.receiver_opacity
    recv_idx_t = recv_mask.nonzero(as_tuple=True)[0].to(torch.int32)
    R = int(recv_idx_t.numel())
    S = int(args.samples)
    print(f"Tracing indirect for {R:,}/{N:,} receivers × {S} samples × "
          f"{args.max_bounces} bounces")

    indirect = torch.zeros((N, 3), dtype=torch.float32, device=DEVICE)

    t0 = time.time()
    for s in range(0, R, args.chunk):
        e = min(R, s + args.chunk)
        ridx = recv_idx_t[s:e].contiguous()
        R_c = int(ridx.numel())
        n_threads = R_c * S
        out_buf = torch.zeros((n_threads, 3), dtype=torch.float32, device=DEVICE)
        out_wp = wp.from_torch(out_buf, dtype=wp.vec3)
        ridx_wp = wp.from_torch(ridx, dtype=wp.int32)

        wp.launch(
            trace_kernel,
            dim=n_threads,
            inputs=[
                bvh.id,
                xyz_wp, scales_wp, opa_wp, normals_wp,
                src_wp, albedo_wp, metallic_wp,
                ridx_wp, out_wp,
                wp.int32(S), wp.int32(args.max_bounces),
                wp.int32(args.seed + s),
                wp.float32(args.hit_alpha_thresh),
            ],
            device=device,
        )
        wp.synchronize_device(device)

        # (R_c * S, 3) -> (R_c, 3) by averaging across samples
        mean_c = out_buf.view(R_c, S, 3).mean(dim=1)
        indirect[ridx.long()] = mean_c

        elapsed = time.time() - t0
        done_pct = (e / R) * 100
        eta = elapsed / max(e, 1) * (R - e)
        print(f"  {e:,}/{R:,} ({done_pct:.0f}%)  "
              f"elapsed={elapsed:.0f}s ETA={eta:.0f}s")

    torch.save(indirect.cpu().contiguous(), out_path)
    nz = (indirect > 0).any(dim=-1).sum().item()
    lit_mean = indirect[indirect.sum(dim=-1) > 0].mean(dim=0).tolist() \
        if nz > 0 else [0.0, 0.0, 0.0]
    print(f"\nWrote {out_path}: {N:,} Gaussians, "
          f"{nz:,} ({100 * nz / N:.1f}%) with non-zero indirect, "
          f"mean per-channel (lit only)={lit_mean}")


if __name__ == "__main__":
    main()
