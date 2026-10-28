"""Differentiable soft visibility for area-light fitting.

The fit's shadow term used to be a PRECOMPUTED binary table: a Gaussian is
either fully lit or fully dark, and the table only changes when it is manually
refreshed every N steps. Two consequences:

  * zero gradient — the optimiser cannot feel the shadow move when it moves
    the light, so the one image cue that constrains an area light's SIZE
    (penumbra softness) never reaches the parameters;
  * a different shadow model from the evaluation path tracer, whose shadow
    rays multiply continuous per-Gaussian transmittances — the fit compensates
    for the mismatch by distorting the light's geometry.

This module replaces the table with the path tracer's own formula, written
differentiably:

    vis(x, q) = prod_j ( 1 - alpha_j ),
    alpha_j   = opacity_j * exp( -perp_j^2 / (2 s_j^2) )

where perp_j is blocker j's distance to the ray x -> q. The light sample
position q enters perp_j, so d vis / d q exists and flows into the light's
centre, orientation and half-extents.

Frozen-topology trick (same trade as LiveBounce): WHICH Gaussians sit near
each ray is found with a warp BVH walk — discrete, non-differentiable, cheap —
and only the top-K blockers per ray are kept. Their alphas are then recomputed
in torch from the CURRENT light position. The topology is refreshed every
step (it costs ~0.1 ms/ray-row), so unlike the old table nothing is stale;
only the K-truncation is approximate.

Usage:
    sv = SoftVisibility(occ)                    # reuse GaussianOcclusion's BVH
    vis = sv(recv_xyz, pts_sel)                 # (m, N), differentiable in pts
"""
from __future__ import annotations

import numpy as np
import torch
import warp as wp

K_BLOCKERS = 4          # top-K opaque blockers kept per ray (compile-time)


@wp.kernel
def topk_blockers_kernel(
    bvh_id: wp.uint64,
    xyz: wp.array(dtype=wp.vec3),
    scales: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32),
    recv: wp.array(dtype=wp.vec3),          # (N,) receiver positions
    pts: wp.array(dtype=wp.vec3),           # (m,) light sample positions
    n_recv: wp.int32,
    out_idx: wp.array(dtype=wp.int32),      # (m * N * K)
    out_res: wp.array(dtype=wp.float32),    # (m * N) residual transmittance
):
    """For every (light sample, receiver) ray record the K strongest blockers.

    Same candidate test as occlusion_kernel (BVH walk, perpendicular-distance
    falloff, 2.5 sigma radius cutoff), but instead of a binary verdict it keeps
    the K largest alphas by insertion sort so torch can re-evaluate them
    differentiably.
    """
    tid = wp.tid()
    j = tid / n_recv
    i = tid - j * n_recv
    o = recv[i]
    # pts holds one target per THREAD (m*N entries): per-receiver fresh points
    # (Mitsuba-style NEE) and the shared-grid mode both flow through here.
    to_l = pts[tid] - o
    dist = wp.length(to_l)
    d = to_l / wp.max(dist, 1.0e-6)
    o = o + d * 0.03
    tmax = wp.max(dist - 0.06, 0.0)

    a0 = float(0.0); a1 = float(0.0); a2 = float(0.0); a3 = float(0.0)
    i0 = int(-1); i1 = int(-1); i2 = int(-1); i3 = int(-1)
    prod_all = float(1.0)

    query = wp.bvh_query_ray(bvh_id, o, d)
    cand = wp.int32(-1)
    while wp.bvh_query_next(query, cand):
        c = xyz[cand]
        t = wp.dot(c - o, d)
        if t <= 1.0e-4:
            continue
        if t >= tmax:
            continue
        closest = o + d * t
        perp = wp.length(c - closest)
        sc = scales[cand]
        s_avg = (sc[0] + sc[1] + sc[2]) / 3.0
        if perp >= s_avg * 2.5:
            continue
        fall = wp.exp(-(perp / wp.max(s_avg, 1.0e-6))
                      * (perp / wp.max(s_avg, 1.0e-6)) * 0.5)
        alpha = fall * opacities[cand]
        if alpha < 0.01:
            continue
        prod_all = prod_all * (1.0 - wp.min(alpha, 0.999))
        # insertion into the sorted top-4 (a0 >= a1 >= a2 >= a3)
        if alpha > a0:
            a3 = a2; i3 = i2
            a2 = a1; i2 = i1
            a1 = a0; i1 = i0
            a0 = alpha; i0 = cand
        elif alpha > a1:
            a3 = a2; i3 = i2
            a2 = a1; i2 = i1
            a1 = alpha; i1 = cand
        elif alpha > a2:
            a3 = a2; i3 = i2
            a2 = alpha; i2 = cand
        elif alpha > a3:
            a3 = alpha; i3 = cand

    base = tid * 4
    out_idx[base + 0] = i0
    out_idx[base + 1] = i1
    out_idx[base + 2] = i2
    out_idx[base + 3] = i3
    # transmittance carried by every DROPPED blocker (rays crossing more than
    # K gaussians): prod over all divided by prod over the kept four. Exact at
    # the current parameters -- the topology is rebuilt per step -- it just
    # contributes no gradient.
    top = (1.0 - wp.min(a0, 0.999)) * (1.0 - wp.min(a1, 0.999)) \
        * (1.0 - wp.min(a2, 0.999)) * (1.0 - wp.min(a3, 0.999))
    out_res[tid] = prod_all / wp.max(top, 1.0e-6)


class SoftVisibility:
    """Differentiable transmittance between scene Gaussians and light samples.

    Args:
        occ: a GaussianOcclusion (its BVH / xyz / scales / opacity arrays are
            reused; build it with the emitters already made transparent).
        xyz_t, scales_t, opacity_t: the SAME data as torch cuda tensors (the
            differentiable re-evaluation runs on these).
    """

    def __init__(self, occ, xyz_t, scales_t, opacity_t, chunk=400_000):
        self.occ = occ
        self.xyz = xyz_t.detach()
        self.s_avg = scales_t.detach().mean(dim=1).clamp_min(1e-6)
        self.opa = opacity_t.detach()
        self.chunk = int(chunk)

    def blocker_topology(self, recv_xyz, pts_detached):
        """(m, N, K) blocker indices — the non-differentiable, fresh-per-step part."""
        m, N = pts_detached.shape[0], recv_xyz.shape[0]
        if pts_detached.dim() == 2:                       # (m,3) shared grid
            pts_detached = pts_detached[:, None, :].expand(m, N, 3)
        pts_detached = pts_detached.reshape(m * N, 3).contiguous()
        out = torch.empty(m * N * K_BLOCKERS, dtype=torch.int32, device="cuda")
        res = torch.empty(m * N, dtype=torch.float32, device="cuda")
        wp.launch(topk_blockers_kernel, dim=m * N,
                  inputs=[self.occ.bvh.id, self.occ.xyz_wp, self.occ.scales_wp,
                          self.occ.opa_wp,
                          wp.from_torch(recv_xyz.contiguous(), dtype=wp.vec3),
                          wp.from_torch(pts_detached.contiguous(), dtype=wp.vec3),
                          N,
                          wp.from_torch(out, dtype=wp.int32),
                          wp.from_torch(res, dtype=wp.float32)],
                  device=self.occ.device)
        wp.synchronize_device(self.occ.device)
        return out.view(m, N, K_BLOCKERS), res.view(m, N)

    def __call__(self, recv_xyz, pts):
        """(m, N) transmittance; differentiable in `pts` (the light samples)."""
        idx, res = self.blocker_topology(recv_xyz, pts.detach())
        m, N = pts.shape[0], recv_xyz.shape[0]
        vis = torch.empty(m, N, device=pts.device)
        for s in range(0, N, self.chunk):
            e = min(s + self.chunk, N)
            idc = idx[:, s:e].long().clamp_min(0)              # (m, Nc, K)
            valid = (idx[:, s:e] >= 0)
            r_c = recv_xyz[s:e]                                # (Nc, 3)
            to_l = (pts[:, None, :] - r_c[None]) if pts.dim() == 2 \
                else (pts[:, s:e] - r_c[None])                 # (m, Nc, 3)
            dist = to_l.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            d = to_l / dist
            cb = self.xyz[idc] - r_c[None, :, None, :]         # (m, Nc, K, 3)
            t = (cb * d.unsqueeze(2)).sum(-1)                  # (m, Nc, K)
            perp2 = (cb * cb).sum(-1) - t * t
            s_b = self.s_avg[idc]
            alpha = self.opa[idc] * torch.exp(-0.5 * perp2.clamp_min(0)
                                              / (s_b * s_b))
            # same gates as the walk: inside the segment, inside 2.5 sigma
            gate = valid & (t > 1e-4) & (t < dist.squeeze(-1).unsqueeze(-1) - 0.06) \
                & (perp2 < (2.5 * s_b) ** 2)
            alpha = torch.where(gate, alpha.clamp(0.0, 0.999),
                                torch.zeros_like(alpha))
            vis[:, s:e] = (1.0 - alpha).prod(dim=-1) * res[:, s:e]
        return vis
