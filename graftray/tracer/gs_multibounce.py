"""Multi-bounce indirect at render time, over room Gaussians and inserted mesh.

IIF optimises materials with a single bounce that terminates in the measured
surface light field (`indir_depth: 0`), but its *final* image is not that --
`4_render` path traces at `depth: 4`. We had carried the fit's single frozen
bounce into rendering as well, which has two consequences: the room never lights
itself past one bounce, and an inserted object cannot return any light to the
room, because the room's GI was baked before the object existed.

This traces the Neumann series live instead. The source is *this frame's direct
radiance*, not the measured cache -- feeding the cache into a multi-bounce walk
would count every bounce it already contains a second time, which is the same
double-count that forced `--max-bounces 1` during baking.

Room Gaussians and the inserted mesh live in one index space and one BVH, so
both directions of transport fall out of the same walk: the room shadows and
lights the object, and the object bounces light back onto the room. The mesh is
carried as surfels (vertex, normal, disc radius from the local edge length),
which is the representation the tracer already understands.

Geometry is static across a light sweep, so the BVH is built once; only the
per-frame source radiance changes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.tracer.gs_path_tracer_bvh import gaussian_aabbs, trace_kernel  # noqa: E402


def mesh_surfels(verts: np.ndarray, faces: np.ndarray, normals: np.ndarray):
    """Vertex-centred discs whose radius covers the incident triangles.

    A surfel that is too small leaves gaps the tracer shoots straight through
    (the object stops casting light and stops occluding); too large and it
    over-occludes, ringing the object with a shadow halo far wider than it is.

    The size here is the tracer's `scales`, not a radius: trace_kernel accepts a
    hit while the gaussian falloff stays above hit_alpha_thresh, which puts the
    real cutoff at about 2.45 * scale. To have that cutoff land on half the mean
    incident edge length -- just closing the surface -- the scale must be about
    a fifth of the edge, not a half.
    """
    e = np.zeros(len(verts), dtype=np.float64)
    cnt = np.zeros(len(verts), dtype=np.float64)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        i, j = faces[:, a], faces[:, b]
        d = np.linalg.norm(verts[i] - verts[j], axis=1)
        np.add.at(e, i, d); np.add.at(cnt, i, 1.0)
        np.add.at(e, j, d); np.add.at(cnt, j, 1.0)
    r = np.where(cnt > 0, e / np.maximum(cnt, 1.0), 0.0) * 0.2
    r = np.clip(r, 1e-4, None).astype(np.float32)
    return np.repeat(r[:, None], 3, axis=1)


class MultiBounceGI:
    """Live Neumann-series gather; BVH warm across frames, radiance re-fed."""

    def __init__(self, xyz, quats, scales, opacity, normals,
                 mesh_verts=None, mesh_faces=None, mesh_normals=None,
                 samples=16, max_bounces=4, hit_alpha_thresh=0.05,
                 device="cuda:0"):
        wp.init()
        self.device = device
        self.S = int(samples)
        self.B = int(max_bounces)
        self.thresh = float(hit_alpha_thresh)
        self.N = len(xyz)                       # room Gaussians occupy [0, N)

        lo, up = gaussian_aabbs(xyz, quats, scales, sigma=3.0)
        pos = np.ascontiguousarray(xyz.astype(np.float32))
        sc = np.ascontiguousarray(scales.astype(np.float32))
        op = opacity.astype(np.float32).reshape(-1)
        nrm = normals.astype(np.float32)

        self.M = 0
        if mesh_verts is not None and len(mesh_verts):
            mv = np.ascontiguousarray(mesh_verts.astype(np.float32))
            msc = mesh_surfels(mv, mesh_faces.astype(np.int64), mesh_normals)
            self.M = len(mv)
            lo = np.concatenate([lo, mv - msc * 2.5], axis=0)
            up = np.concatenate([up, mv + msc * 2.5], axis=0)
            pos = np.concatenate([pos, mv], axis=0)
            sc = np.concatenate([sc, msc], axis=0)
            op = np.concatenate([op, np.ones(self.M, dtype=np.float32)], axis=0)
            nrm = np.concatenate([nrm, mesh_normals.astype(np.float32)], axis=0)

        nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-8)
        self.bvh = wp.Bvh(wp.array(lo.astype(np.float32), dtype=wp.vec3, device=device),
                          wp.array(up.astype(np.float32), dtype=wp.vec3, device=device))
        self.xyz = wp.array(pos, dtype=wp.vec3, device=device)
        self.sc = wp.array(sc, dtype=wp.vec3, device=device)
        self.op = wp.array(op, dtype=wp.float32, device=device)
        self.nrm = wp.array(np.ascontiguousarray(nrm), dtype=wp.vec3, device=device)

        self.room_idx = torch.arange(self.N, device="cuda", dtype=torch.int32)
        self.mesh_idx = torch.arange(self.N, self.N + self.M,
                                     device="cuda", dtype=torch.int32)
        print(f"MultiBounceGI: {self.N:,} gaussians + {self.M:,} mesh surfels, "
              f"{self.S} rays x {self.B} bounces")

    # ---- per-frame ----------------------------------------------------

    def gather(self, src_rgb, albedo, metallic, recv_idx, seed=0, chunk=400_000,
               samples=None):
        """Incoming radiance at `recv_idx`, (R, 3).

        `src_rgb`, `albedo`, `metallic` are (N+M, ...) over the joint index
        space; `src_rgb` must be direct-only radiance for this frame.

        `samples` overrides the per-receiver ray count. Cost is dominated by
        the ~2M room receivers, so an inserted mesh's few thousand vertices can
        be traced far more heavily for almost nothing -- and it needs to be,
        because a mesh has no overlapping-splat averaging to hide variance
        behind and its noise lands directly on a smooth surface.
        """
        S = int(samples) if samples else self.S
        idx_all = recv_idx.to(torch.int32).contiguous()
        out = torch.empty(len(idx_all), 3, dtype=torch.float32, device="cuda")
        src = wp.from_torch(src_rgb.detach().contiguous(), dtype=wp.vec3)
        alb = wp.from_torch(albedo.detach().contiguous(), dtype=wp.vec3)
        met = wp.from_torch(metallic.detach().reshape(-1).contiguous().float(),
                            dtype=wp.float32)
        for s in range(0, len(idx_all), chunk):
            e = min(s + chunk, len(idx_all))
            sub = idx_all[s:e].contiguous()
            per = torch.empty((e - s) * S, 3, dtype=torch.float32, device="cuda")
            wp.launch(trace_kernel, dim=(e - s) * S,
                      inputs=[self.bvh.id, self.xyz, self.sc, self.op, self.nrm,
                              src, alb, met, wp.from_torch(sub, dtype=wp.int32),
                              wp.from_torch(per, dtype=wp.vec3),
                              S, self.B, int(seed) + s, self.thresh],
                      device=self.device)
            wp.synchronize_device(self.device)
            out[s:e] = per.view(e - s, S, 3).mean(1)
            del per
        return out

    def join(self, room, mesh):
        """Stack a room (N,C) and mesh (M,C) quantity into the joint space."""
        if self.M == 0:
            return room.contiguous()
        return torch.cat([room, mesh], dim=0).contiguous()
