"""Bake a per-Gaussian specular indirect cache, in IIF's split-sum form.

Our indirect term has only ever been `indirect * albedo * (1 - metallic)`: a
Lambert lobe and nothing else. A metal therefore receives *no* indirect light
at all — the factor is zero — which is why a physically correct mirror renders
black, and why roughness had almost nothing to explain and stayed pinned near
the scene mean (std 0.19 against IIF's 0.34).

IIF solves this with a second cache. Alongside the diffuse one it bakes, per
view, six roughness levels x two split-sum terms, and at shading time reads

    ks = 0.04 * (1 - metallic) + albedo * metallic
    Ls = ks * lerp(L0, roughness) + lerp(L1, roughness)

where L0 and L1 are the radiance gathered with the Fresnel split into its
F0-weighted and bias parts (`fresnelSchlick_sep`), so the material can be
changed after baking without re-tracing. This does the same thing per Gaussian:
GGX-importance-sample the lobe at each of six fixed roughness levels, trace one
bounce, and accumulate the two weighted sums.

The cache is (N, 6, 3) per term — 280 MB for 2M Gaussians, on disk, which is
the point: IIF keeps its directional information in files rather than holding a
whole-scene probe in VRAM. Shading then costs a gather and a lerp.

    python -m graftray.tracer.gs_bake_specular --ply P --dataset D --materials-dir M \
        --src-slf --samples 64 --out MD/specular_gs.pt
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.tracer.gs_path_tracer_bvh import gaussian_aabbs, srgb_to_linear  # noqa: E402
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402

R_MIN, R_MAX, R_NUM = 0.02, 1.0, 6
ROUGH_LEVELS = np.linspace(R_MIN, R_MAX, R_NUM).astype(np.float32)


@wp.kernel
def spec_trace_kernel(
    bvh_id: wp.uint64,
    xyz: wp.array(dtype=wp.vec3),
    scales: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32),
    normals: wp.array(dtype=wp.vec3),
    view_dir: wp.array(dtype=wp.vec3),
    src_rgb: wp.array(dtype=wp.vec3),
    recv_idx: wp.array(dtype=wp.int32),
    n_samples: wp.int32,
    roughness: wp.float32,
    seed: wp.int32,
    hit_alpha_thresh: wp.float32,
    out_L0: wp.array(dtype=wp.vec3),
    out_L1: wp.array(dtype=wp.vec3),
):
    """GGX-sample the lobe, trace one bounce, accumulate the two split-sum terms.

    Weights follow IIF's sample_specular: with the GGX pdf D*NoH/(4*VoH) the
    estimator reduces to G*VoH*NoL/NoH times the separated Fresnel, so D cancels
    and only the geometry/Fresnel factors remain.
    """
    tid = wp.tid()
    recv_i = tid / n_samples
    gi = recv_idx[recv_i]
    rng = wp.rand_init(seed, tid)

    n = normals[gi]
    wo = view_dir[gi]
    if wp.dot(n, wo) < 0.0:
        n = -n

    # GGX half-vector sample in the local frame
    a = roughness * roughness
    u1 = wp.randf(rng)
    u2 = wp.randf(rng)
    cos_t = wp.sqrt((1.0 - u1) / (1.0 + (a * a - 1.0) * u1 + 1.0e-8))
    sin_t = wp.sqrt(wp.max(0.0, 1.0 - cos_t * cos_t))
    phi = 2.0 * 3.14159265358979 * u2

    helper = wp.vec3(0.0, 1.0, 0.0)
    if wp.abs(n[1]) > 0.9:
        helper = wp.vec3(1.0, 0.0, 0.0)
    t_vec = wp.normalize(wp.cross(n, helper))
    b_vec = wp.cross(n, t_vec)
    h = wp.normalize(t_vec * (sin_t * wp.cos(phi))
                     + b_vec * (sin_t * wp.sin(phi)) + n * cos_t)

    wi = wp.normalize(h * (2.0 * wp.dot(wo, h)) - wo)

    NoL = wp.dot(n, wi)
    NoV = wp.dot(n, wo)
    VoH = wp.dot(wo, h)
    NoH = wp.dot(n, h)
    if NoL <= 0.0 or NoV <= 0.0 or VoH <= 0.0 or NoH <= 1.0e-4:
        out_L0[tid] = wp.vec3(0.0, 0.0, 0.0)
        out_L1[tid] = wp.vec3(0.0, 0.0, 0.0)
        return

    # Smith G (separable Schlick-GGX, direct-lighting k)
    k = a / 2.0
    g1v = NoV / (NoV * (1.0 - k) + k)
    g1l = NoL / (NoL * (1.0 - k) + k)
    fac = (g1v * g1l) * VoH * NoL / NoH

    # Fresnel split: F = F0 * f0w + f1w  (Schlick, separated)
    m = wp.pow(1.0 - VoH, 5.0)
    f0w = 1.0 - m
    f1w = m

    # trace the sampled direction
    s_avg = (scales[gi][0] + scales[gi][1] + scales[gi][2]) / 3.0
    o = xyz[gi] + n * (s_avg * 2.0)
    query = wp.bvh_query_ray(bvh_id, o, wi)
    best_t = wp.float32(1.0e30)
    best_i = wp.int32(-1)
    cand = wp.int32(-1)
    while wp.bvh_query_next(query, cand):
        if cand == gi:
            continue
        c = xyz[cand]
        t = wp.dot(c - o, wi)
        if t <= 1.0e-4 or t >= best_t:
            continue
        perp = wp.length(c - (o + wi * t))
        sc = scales[cand]
        sa = (sc[0] + sc[1] + sc[2]) / 3.0
        if perp >= sa * 2.5:
            continue
        if wp.exp(-(perp / wp.max(sa, 1.0e-6)) * (perp / wp.max(sa, 1.0e-6)) * 0.5) \
                * opacities[cand] < hit_alpha_thresh:
            continue
        best_t = t
        best_i = cand

    if best_i < 0:
        out_L0[tid] = wp.vec3(0.0, 0.0, 0.0)
        out_L1[tid] = wp.vec3(0.0, 0.0, 0.0)
        return

    Li = src_rgb[best_i]
    out_L0[tid] = Li * (fac * f0w)
    out_L1[tid] = Li * (fac * f1w)


@wp.kernel
def diffuse_trace_kernel(
    bvh_id: wp.uint64,
    xyz: wp.array(dtype=wp.vec3),
    scales: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32),
    normals: wp.array(dtype=wp.vec3),
    src_rgb: wp.array(dtype=wp.vec3),
    recv_idx: wp.array(dtype=wp.int32),
    n_samples: wp.int32,
    seed: wp.int32,
    hit_alpha_thresh: wp.float32,
    out_L: wp.array(dtype=wp.vec3),
):
    """Cosine-weighted hemisphere gather, the diffuse half of the same estimator.

    Matches gs_path_tracer_bvh's trace_kernel at one bounce so an inserted mesh
    and the room agree; the voxel-DDA marcher it replaces walked a 128^3 grid
    for at most 80 steps, about a third of its diagonal, and lost everything
    past that -- measured 8-12x low against the room's baked GI at the same
    positions.
    """
    tid = wp.tid()
    gi = recv_idx[tid / n_samples]
    rng = wp.rand_init(seed, tid)

    n = normals[gi]
    s_avg = (scales[gi][0] + scales[gi][1] + scales[gi][2]) / 3.0
    o = xyz[gi] + n * wp.max(s_avg * 2.0, 1.0e-3)

    u0 = wp.randf(rng)
    u1 = wp.randf(rng)
    r = wp.sqrt(u0)
    phi = 2.0 * 3.14159265358979 * u1
    helper = wp.vec3(0.0, 1.0, 0.0)
    if wp.abs(n[1]) > 0.9:
        helper = wp.vec3(1.0, 0.0, 0.0)
    t_vec = wp.normalize(wp.cross(n, helper))
    b_vec = wp.cross(n, t_vec)
    d = wp.normalize(t_vec * (r * wp.cos(phi)) + b_vec * (r * wp.sin(phi))
                     + n * wp.sqrt(wp.max(0.0, 1.0 - u0)))

    query = wp.bvh_query_ray(bvh_id, o, d)
    best_t = wp.float32(1.0e30)
    best_i = wp.int32(-1)
    cand = wp.int32(-1)
    while wp.bvh_query_next(query, cand):
        if cand == gi:
            continue
        c = xyz[cand]
        t = wp.dot(c - o, d)
        if t <= 1.0e-4 or t >= best_t:
            continue
        perp = wp.length(c - (o + d * t))
        sc = scales[cand]
        sa = (sc[0] + sc[1] + sc[2]) / 3.0
        if perp >= sa * 2.5 or sa <= 0.0:
            continue
        if wp.exp(-(perp / wp.max(sa, 1.0e-6)) * (perp / wp.max(sa, 1.0e-6)) * 0.5) \
                * opacities[cand] < hit_alpha_thresh:
            continue
        best_t = t
        best_i = cand

    if best_i < 0:
        out_L[tid] = wp.vec3(0.0, 0.0, 0.0)
    else:
        out_L[tid] = src_rgb[best_i]


def bake_points(positions, normals, view_dirs, xyz, quats, scales, opacity,
                src_rgb, samples=64, hit_alpha_thresh=0.05, device="cuda:0",
                seed=4231):
    """Bake the same split-sum cache for arbitrary receiver points.

    The room cache is indexed by gaussian, so an inserted mesh cannot read it —
    its vertices are not gaussians. This trace runs from the given points into
    the same gaussian BVH with the same estimator, so an inserted object gets
    indirect specular on the identical model the room does, rather than falling
    back to a nine-coefficient SH probe.

    Cheap enough to run per placement: a chair is ~18k vertices, so 6 levels x
    64 samples is ~7M rays against the room's 786M.

    Returns L0, L1 each (P, 6, 3) plus the roughness levels.
    """
    import warp as wp
    wp.init()
    P = len(positions)
    lo, up = gaussian_aabbs(xyz, quats, scales, sigma=3.0)
    bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device=device),
                 wp.array(up, dtype=wp.vec3, device=device))
    # receivers are appended after the gaussians so one index space serves both:
    # the kernel reads geometry by index, and ids >= N are the mesh points.
    N = len(xyz)
    cat = lambda a, b: np.concatenate([a, b], 0).astype(np.float32)
    xyz_all = cat(xyz, positions)
    nrm_all = cat(np.zeros_like(xyz), normals)
    view_all = cat(np.zeros_like(xyz), view_dirs)
    sc_all = cat(scales, np.zeros((P, 3), np.float32))
    op_all = np.concatenate([opacity.reshape(-1), np.zeros(P, np.float32)])
    src_all = cat(src_rgb, np.zeros((P, 3), np.float32))

    args_wp = [bvh.id,
               wp.array(xyz_all, dtype=wp.vec3, device=device),
               wp.array(sc_all, dtype=wp.vec3, device=device),
               wp.array(op_all, dtype=wp.float32, device=device),
               wp.array(np.ascontiguousarray(nrm_all), dtype=wp.vec3, device=device),
               wp.array(np.ascontiguousarray(view_all), dtype=wp.vec3, device=device),
               wp.array(src_all, dtype=wp.vec3, device=device)]
    idx = torch.arange(N, N + P, dtype=torch.int32, device="cuda").contiguous()
    L0 = torch.zeros(P, R_NUM, 3)
    L1 = torch.zeros(P, R_NUM, 3)
    for ri, rough in enumerate(ROUGH_LEVELS):
        o0 = torch.empty(P * samples, 3, dtype=torch.float32, device="cuda")
        o1 = torch.empty(P * samples, 3, dtype=torch.float32, device="cuda")
        wp.launch(spec_trace_kernel, dim=P * samples,
                  inputs=args_wp + [wp.from_torch(idx, dtype=wp.int32),
                                    int(samples), float(rough), seed + 977 * ri,
                                    float(hit_alpha_thresh),
                                    wp.from_torch(o0, dtype=wp.vec3),
                                    wp.from_torch(o1, dtype=wp.vec3)],
                  device=device)
        wp.synchronize_device(device)
        L0[:, ri] = o0.view(P, samples, 3).mean(1).cpu()
        L1[:, ri] = o1.view(P, samples, 3).mean(1).cpu()
    # diffuse half, same BVH and same source
    Ld = torch.zeros(P, 3)
    od = torch.empty(P * samples, 3, dtype=torch.float32, device="cuda")
    wp.launch(diffuse_trace_kernel, dim=P * samples,
              inputs=args_wp[:4] + [args_wp[4], args_wp[6],
                                    wp.from_torch(idx, dtype=wp.int32),
                                    int(samples), seed + 31337,
                                    float(hit_alpha_thresh),
                                    wp.from_torch(od, dtype=wp.vec3)],
              device=device)
    wp.synchronize_device(device)
    Ld = od.view(P, samples, 3).mean(1).cpu()
    return L0, L1, ROUGH_LEVELS.copy(), Ld


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", required=True)
    ap.add_argument("--normals-pt", default=None)
    ap.add_argument("--emission-pt", default=None)
    ap.add_argument("--samples", type=int, default=64,
                    help="GGX samples per roughness level (IIF uses 64-128)")
    ap.add_argument("--view-angle", type=float, default=45.0,
                    help="incidence angle (deg) baked into the cache; 0 would\n                         make the Fresnel bias term vanish identically")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--hit-alpha-thresh", type=float, default=0.05)
    args = ap.parse_args()

    wp.init()
    dev = "cuda:0"
    xyz, quats, scales, opacity, colors_sh, _ = load_ply_gsplat(Path(args.ply))
    N = len(xyz)
    print(f"{N:,} gaussians, {R_NUM} roughness levels {ROUGH_LEVELS.round(3)}, "
          f"{args.samples} samples each")

    # source radiance = measured SH-DC brought to linear (the SLF accounting),
    # emitters overridden by their fitted emission
    dc = torch.from_numpy(colors_sh[:, 0, :].astype(np.float32)) * 0.2820948 + 0.5
    dc = dc.clamp(0, 1).cuda()
    src = srgb_to_linear(dc)
    print("source radiance: measured DC through inverse sRGB")
    if args.emission_pt:
        em = torch.load(args.emission_pt, weights_only=False).float().cuda()
        lit = em.sum(-1) > 0
        src[lit] = em[lit]
        print(f"  {int(lit.sum()):,} emitter gaussians override with fitted emission")

    md = Path(args.materials_dir)
    if args.normals_pt:
        nrm = torch.load(args.normals_pt, weights_only=False).float()
    else:
        nrm = torch.from_numpy(np.load(md / "normals.npy").astype(np.float32))
    nrm = torch.nn.functional.normalize(nrm, dim=-1).cuda()

    # View direction for the bake. IIF bakes per view and uses the real wo; a
    # per-Gaussian cache has no single view, so pick a representative one.
    #
    # Not wo = n: head-on gives VoH = 1, so Schlick's (1 - VoH)^5 bias term is
    # identically zero and the whole L1 channel bakes out empty. Tilt to a
    # moderate incidence instead, which is where a room's surfaces are typically
    # seen and where the two Fresnel terms are both meaningful.
    _t = torch.tensor([0.0, 1.0, 0.0], device=nrm.device).expand_as(nrm)
    _t = torch.where(nrm[:, 1:2].abs() > 0.9,
                     torch.tensor([1.0, 0.0, 0.0], device=nrm.device).expand_as(nrm), _t)
    tang = torch.nn.functional.normalize(torch.cross(nrm, _t, dim=-1), dim=-1)
    ct, st = math.cos(math.radians(args.view_angle)), math.sin(math.radians(args.view_angle))
    view = torch.nn.functional.normalize(nrm * ct + tang * st, dim=-1)
    print(f"bake view direction: {args.view_angle:.0f} deg off normal "
          f"(head-on would zero the L1 Fresnel-bias channel)")

    lo, up = gaussian_aabbs(xyz, quats, scales, sigma=3.0)
    bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device=dev),
                 wp.array(up, dtype=wp.vec3, device=dev))
    xyz_wp = wp.array(xyz.astype(np.float32), dtype=wp.vec3, device=dev)
    sc_wp = wp.array(scales.astype(np.float32), dtype=wp.vec3, device=dev)
    op_wp = wp.array(opacity.astype(np.float32).reshape(-1), dtype=wp.float32, device=dev)
    nrm_wp = wp.from_torch(nrm.contiguous(), dtype=wp.vec3)
    view_wp = wp.from_torch(view.contiguous(), dtype=wp.vec3)
    src_wp = wp.from_torch(src.contiguous(), dtype=wp.vec3)

    L0 = torch.zeros(N, R_NUM, 3)
    L1 = torch.zeros(N, R_NUM, 3)
    t0 = time.time()
    for ri, rough in enumerate(ROUGH_LEVELS):
        for s in range(0, N, args.chunk):
            e = min(s + args.chunk, N)
            idx = torch.arange(s, e, dtype=torch.int32, device="cuda").contiguous()
            n_out = (e - s) * args.samples
            o0 = torch.empty(n_out, 3, dtype=torch.float32, device="cuda")
            o1 = torch.empty(n_out, 3, dtype=torch.float32, device="cuda")
            wp.launch(spec_trace_kernel, dim=n_out,
                      inputs=[bvh.id, xyz_wp, sc_wp, op_wp, nrm_wp, view_wp, src_wp,
                              wp.from_torch(idx, dtype=wp.int32),
                              int(args.samples), float(rough), 977 * (ri + 1) + s,
                              float(args.hit_alpha_thresh),
                              wp.from_torch(o0, dtype=wp.vec3),
                              wp.from_torch(o1, dtype=wp.vec3)],
                      device=dev)
            wp.synchronize_device(dev)
            L0[s:e, ri] = o0.view(e - s, args.samples, 3).mean(1).cpu()
            L1[s:e, ri] = o1.view(e - s, args.samples, 3).mean(1).cpu()
        print(f"  roughness {rough:.3f}: L0 mean {L0[:, ri].mean():.4f}  "
              f"L1 mean {L1[:, ri].mean():.4f}  ({time.time()-t0:.0f}s)")

    torch.save({"L0": L0, "L1": L1, "roughness_levels": ROUGH_LEVELS.tolist()}, args.out)
    print(f"saved {args.out}  ({L0.numel()*4*2/1048576:.0f} MB)")


if __name__ == "__main__":
    main()
