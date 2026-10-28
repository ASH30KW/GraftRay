"""Specular reflection rays over a Gaussian scene (Warp BVH).

The room shader in insert_object_sweep.py is a point-light Cook-Torrance
evaluation per Gaussian. It has no way to answer "what does this surface see
along its reflection direction", so a Gaussian carrying a physically correct
mirror description (metallic~1, roughness~0) loses both its diffuse and its GI
term — `albedo * (1 - metallic)` — and keeps only a needle-thin GGX lobe that
almost never catches the light. The Gaussian renders black.

IIF does not have this problem: its renderer is a Mitsuba path tracer, so a
specular BSDF simply traces. This module ports that one mechanism onto our
Gaussians, reusing the BVH + analytic ray-Gaussian intersection from
gs_path_tracer_bvh.py but replacing the cosine-hemisphere sample with the
mirror direction R = reflect(-V, N).

Resolution note: we shade per Gaussian, not per pixel, so the reflected image
is sampled at the density of Gaussians lying on the mirror — a 0.56 x 0.77 m
mirror carrying ~12 k Gaussians resolves roughly 110 x 110. Large structure
(bed, window, wall art) comes through; fine detail does not.

    from graftray.tracer.gs_mirror_trace import MirrorTracer
    tr = MirrorTracer(xyz, quats, scales, opacity)
    L  = tr.reflect(idx, origins, dirs, src_rgb)     # (R, 3) radiance
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.tracer.gs_path_tracer_bvh import gaussian_aabbs  # noqa: E402


@wp.kernel
def mirror_kernel(
    bvh_id: wp.uint64,
    xyz: wp.array(dtype=wp.vec3),
    scales: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32),
    normals: wp.array(dtype=wp.vec3),
    src_rgb: wp.array(dtype=wp.vec3),
    albedo: wp.array(dtype=wp.vec3),
    metallic: wp.array(dtype=wp.float32),
    recv_idx: wp.array(dtype=wp.int32),
    rays_o: wp.array(dtype=wp.vec3),
    rays_d: wp.array(dtype=wp.vec3),
    miss_rgb: wp.vec3,
    min_t: wp.float32,
    hit_alpha_thresh: wp.float32,
    mirror_metallic_thr: wp.float32,
    max_bounces: wp.int32,
    out_rgb: wp.array(dtype=wp.vec3),
):
    """Trace an explicit direction and return the radiance seen along it.

    Bounce continuation is specular, not diffuse: if the hit Gaussian is itself
    mirror-like (metallic >= thr) we reflect again about its normal and
    attenuate by its albedo (= F0 for a metal), so mirror-facing-mirror works.
    Anything else terminates the path with that Gaussian's outgoing radiance.
    """
    tid = wp.tid()
    gi = recv_idx[tid]

    cur_o = rays_o[tid]
    cur_d = rays_d[tid]
    weight = wp.vec3(1.0, 1.0, 1.0)
    accum = wp.vec3(0.0, 0.0, 0.0)
    prev_idx = gi
    hit_any = wp.int32(0)

    for _b in range(max_bounces):
        query = wp.bvh_query_ray(bvh_id, cur_o, cur_d)
        best_t = wp.float32(1.0e30)
        best_idx = wp.int32(-1)
        cand = wp.int32(-1)
        while wp.bvh_query_next(query, cand):
            if cand == prev_idx:
                continue
            c = xyz[cand]
            d_c = c - cur_o
            t = wp.dot(d_c, cur_d)
            # min_t rejects co-planar neighbours on the same mirror slab, which
            # a bare t > 0 test would happily accept at grazing angles.
            if t <= min_t:
                continue
            if t >= best_t:
                continue
            closest = cur_o + cur_d * t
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

        hit_any = 1
        m = metallic[best_idx]
        if m < mirror_metallic_thr:
            accum = accum + wp.cw_mul(weight, src_rgb[best_idx])
            break

        # Mirror hit: keep going along the reflected direction.
        hn = normals[best_idx]
        if wp.dot(hn, cur_d) > 0.0:
            hn = -hn
        hs = scales[best_idx]
        hs_avg = (hs[0] + hs[1] + hs[2]) / 3.0
        cur_o = cur_o + cur_d * best_t + hn * (hs_avg * 2.0)
        cur_d = wp.normalize(cur_d - hn * (2.0 * wp.dot(cur_d, hn)))
        weight = wp.cw_mul(weight, albedo[best_idx])
        prev_idx = best_idx

    if hit_any == 0:
        accum = miss_rgb

    out_rgb[tid] = accum


class MirrorTracer:
    """BVH over the room Gaussians, reusable across frames.

    The BVH is built once from geometry; `src_rgb` is passed per call because
    the reflected radiance has to be the *current* frame's shading (the light
    moves, so what the mirror sees moves with it).
    """

    def __init__(self, xyz, quats, scales, opacity,
                 hit_alpha_thresh: float = 0.05, device: str = "cuda:0"):
        lo, up = gaussian_aabbs(xyz, quats, scales, sigma=3.0)
        self.bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device=device),
                          wp.array(up, dtype=wp.vec3, device=device))
        self.xyz_wp = wp.array(xyz.astype(np.float32), dtype=wp.vec3, device=device)
        self.scales_wp = wp.array(scales.astype(np.float32), dtype=wp.vec3, device=device)
        self.opa_wp = wp.array(opacity.astype(np.float32).reshape(-1),
                               dtype=wp.float32, device=device)
        self.thresh = float(hit_alpha_thresh)
        self.device = device

    def reflect(self, recv_idx_t, origins_t, dirs_t, src_rgb_t, normals_t,
                albedo_t, metallic_t, miss_rgb=(0.0, 0.0, 0.0),
                min_t: float = 0.02, mirror_metallic_thr: float = 0.5,
                max_bounces: int = 2):
        n = int(recv_idx_t.shape[0])
        out = torch.empty(n, 3, dtype=torch.float32, device="cuda")
        wp.launch(
            mirror_kernel, dim=n,
            inputs=[
                self.bvh.id, self.xyz_wp, self.scales_wp, self.opa_wp,
                wp.from_torch(normals_t.contiguous(), dtype=wp.vec3),
                wp.from_torch(src_rgb_t.contiguous(), dtype=wp.vec3),
                wp.from_torch(albedo_t.contiguous(), dtype=wp.vec3),
                wp.from_torch(metallic_t.contiguous(), dtype=wp.float32),
                wp.from_torch(recv_idx_t.contiguous(), dtype=wp.int32),
                wp.from_torch(origins_t.contiguous(), dtype=wp.vec3),
                wp.from_torch(dirs_t.contiguous(), dtype=wp.vec3),
                wp.vec3(float(miss_rgb[0]), float(miss_rgb[1]), float(miss_rgb[2])),
                float(min_t), self.thresh, float(mirror_metallic_thr), int(max_bounces),
                wp.from_torch(out, dtype=wp.vec3),
            ],
            device=self.device)
        wp.synchronize_device(self.device)
        return out


def mirror_rays(means, normals, cam_pos, idx, offset_scale, scales):
    """R = reflect(-V, N), with N flipped to face the camera.

    2DGS normals carry no consistent orientation, so a raw normal points the
    ray into the wall half the time. Returns (origins, dirs) for `idx`.
    """
    p = means[idx]
    n = normals[idx]
    v = torch.nn.functional.normalize(cam_pos.view(1, 3) - p, dim=-1)
    n = torch.where((n * v).sum(-1, keepdim=True) < 0, -n, n)
    n = torch.nn.functional.normalize(n, dim=-1)
    d = torch.nn.functional.normalize(2.0 * (n * v).sum(-1, keepdim=True) * n - v, dim=-1)
    s_avg = scales[idx].mean(-1, keepdim=True)
    o = p + n * (s_avg * offset_scale)
    return o.contiguous(), d.contiguous(), n, v
