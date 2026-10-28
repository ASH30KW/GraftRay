"""Standalone wrapper around r3dg's CUDA LBVH (vendored from
Relightable3DGaussian/bvh). Decoupled from r3dg's scene utils so this module
can be imported from any project — the only requirement is wxyz quaternions
and linear-domain (post-activation) scales.

Two CUDA 12 fixes vs upstream:
  * src/construct.cu: thrust::reduce lambda replaced with a file-scope
    __host__ __device__ functor so CUB can query its return type.
  * (re-)JIT build happens here via torch.utils.cpp_extension.load on first
    import; cached under ~/.cache/torch_extensions.

Public API:
    rt = RayTracer(means3D, scales, rotations)        # build BVH
    out = rt.trace_visibility(rays_o, rays_d,         # transmittance / hits
                              means3D, symm_inv,
                              opacity, normals)
    # out: {"visibility": (R, 1), "contribute": (R, 1)}

    out2 = rt.trace_bvh(rays_o, rays_d, means3D,      # full hit list
                         covs3D, opacity)
    # out2 raw tuple from the native bindings (num_rendered, point_list,
    # position_list, ray_id_list) — useful when you need per-hit Gaussian IDs.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.cpp_extension import load

_HERE = Path(__file__).resolve().parent
_C = load(
    name="_r3dg_bvh",
    extra_cuda_cflags=["-O3", "--expt-extended-lambda"],
    extra_cflags=["-O3"],
    sources=[str(_HERE / "src" / f) for f in [
        "bvh.cu", "trace.cu", "construct.cu", "bindings.cpp",
    ]],
    extra_include_paths=[str(_HERE / "include")],
    verbose=False,
)


def _build_rotation(q_wxyz: torch.Tensor) -> torch.Tensor:
    """(N, 4) wxyz -> (N, 3, 3) rotation matrix. Mirrors r3dg's build_rotation."""
    q = q_wxyz / q_wxyz.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.empty((q.shape[0], 3, 3), device=q.device, dtype=q.dtype)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def covariance_packed(scales: torch.Tensor, rotations: torch.Tensor,
                      inverse: bool = False) -> torch.Tensor:
    """Build symmetric (xx, xy, xz, yy, yz, zz) covariance per Gaussian.

    inverse=True returns Sigma^-1 (uses 1/scales). Matches r3dg's
    get_covariance / get_inverse_covariance packing.
    """
    s = (1.0 / scales) if inverse else scales
    R = _build_rotation(rotations)
    M = R * s.unsqueeze(1)           # (N, 3, 3), columns scaled
    cov = M @ M.transpose(1, 2)      # (N, 3, 3)
    out = torch.empty((cov.shape[0], 6), device=cov.device, dtype=cov.dtype)
    out[:, 0] = cov[:, 0, 0]
    out[:, 1] = cov[:, 0, 1]
    out[:, 2] = cov[:, 0, 2]
    out[:, 3] = cov[:, 1, 1]
    out[:, 4] = cov[:, 1, 2]
    out[:, 5] = cov[:, 2, 2]
    return out


class RayTracer:
    def __init__(self, means3D: torch.Tensor, scales: torch.Tensor,
                 rotations: torch.Tensor):
        """Build an LBVH over 3-sigma AABBs of the input Gaussians.

        means3D:   (N, 3) float32, world space
        scales:    (N, 3) float32, linear (post-activation) Gaussian scales
        rotations: (N, 4) float32, wxyz quaternions
        """
        assert means3D.is_cuda and means3D.dtype == torch.float32
        P = means3D.shape[0]
        R = _build_rotation(rotations)
        a, b, c = R[:, :, 0], R[:, :, 1], R[:, :, 2]
        m = 3.0
        sa, sb, sc = m * scales[:, 0], m * scales[:, 1], m * scales[:, 2]

        # 8 ellipsoid-corner points -> per-Gaussian AABB
        corners = []
        for sx, sy, sz in [(+1, +1, +1), (+1, +1, -1), (+1, -1, +1), (+1, -1, -1),
                           (-1, +1, +1), (-1, +1, -1), (-1, -1, +1), (-1, -1, -1)]:
            corners.append(means3D
                           + sx * a * sa[:, None]
                           + sy * b * sb[:, None]
                           + sz * c * sc[:, None])
        C = torch.stack(corners, dim=0)           # (8, N, 3)
        aabb_min = C.min(dim=0).values
        aabb_max = C.max(dim=0).values

        nodes = torch.full((2 * P - 1, 5), -1, device=means3D.device, dtype=torch.int32)
        nodes[:P - 1, 4] = 0
        nodes[P - 1:, 4] = 1
        aabbs = torch.zeros(2 * P - 1, 6, device=means3D.device, dtype=torch.float32)
        aabbs[:, :3] = 1e5
        aabbs[:, 3:] = -1e5
        aabbs[P - 1:] = torch.cat([aabb_min, aabb_max], dim=-1)

        self.tree, self.aabb, self.morton = _C.create_bvh(
            means3D, scales, rotations, nodes, aabbs)

    @torch.no_grad()
    def trace_visibility(self, rays_o: torch.Tensor, rays_d: torch.Tensor,
                         means3D: torch.Tensor, symm_inv: torch.Tensor,
                         opacity: torch.Tensor, normals: torch.Tensor,
                         self_hit_offset: float = 0.05) -> dict:
        """Per-ray transmittance through the Gaussian field (visibility).

        symm_inv: (N, 6) inverse covariance packed (xx, xy, xz, yy, yz, zz),
                  e.g. r3dg_bvh.covariance_packed(scales, quats, inverse=True).

        Returns:
            visibility: (R, 1) — 1.0 if ray escapes (low cumulative alpha),
                        0.0 once cumulative transmittance drops below 0.9.
            contribute: (R, 1) — number of Gaussian intersections along the ray.
        """
        if self_hit_offset:
            rays_o = rays_o + rays_d * self_hit_offset
        contrib, opa = _C.trace_bvh_opacity(self.tree, self.aabb,
                                            rays_o, rays_d,
                                            means3D, symm_inv,
                                            opacity, normals)
        return {"visibility": opa.unsqueeze(-1),
                "contribute": contrib.unsqueeze(-1)}

    @torch.no_grad()
    def trace_bvh(self, rays_o: torch.Tensor, rays_d: torch.Tensor,
                  means3D: torch.Tensor, covs3D: torch.Tensor,
                  opacity: torch.Tensor):
        """Full per-ray hit-list trace. Returns the raw native tuple
        (num_rendered, point_list, position_list, ray_id_list) so callers can
        compute first-hit-per-ray or any custom reduction."""
        return _C.trace_bvh(self.tree, self.aabb,
                            rays_o, rays_d,
                            means3D, covs3D, opacity)
