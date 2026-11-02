"""Sweep a point light around an inserted .glb object in a 3DGS scene and
record the moving cast shadow on the floor — IIF-style shadow_sweep video.

Per frame:
  1. Move light to next position on the chosen path (orbit / line / lissajous).
  2. Re-shade the room Gaussians (Cook-Torrance point light + shadow):
       - shade_point_light_pbr: GGX NDF + Smith G + Schlick Fresnel
       - room→light through room geometry  (r3dg LBVH)
       - room→light through chair triangles (Warp wp.Mesh BVH) → cast shadow.
  3. Re-shade chair vertices (same Cook-Torrance + shadow):
       - chair→light through room geometry  (r3dg LBVH)
       - chair→light through chair self     (Warp wp.Mesh BVH) → self-shadow.
  4. Rasterise room (gsplat RGB+ED) and chair (nvdiffrast). Depth-composite.
  5. Save PNG, append to MP4 and palette-quantised GIF at the end.

Ambient/indirect terms (env SH, per-vertex chair ambient) use the low-frequency
shade_per_gaussian variant instead: Lambertian SH-L2(N) diffuse + Schlick-
Fresnel-weighted SH-L2(R) specular scaled by (1 - roughness) — no GGX lobe,
since an SH-L2 environment carries no high-frequency detail to focus.

BVHs are built ONCE up front (room ~0.1 s, chair ~0 s), so per-frame cost is
~1–3 s on a 2.2 M-Gaussian room. The 0.05 m self-hit offset in r3dg's
trace_visibility means even hard shadows aren't 100 % opaque against floater
Gaussians along the ray, so a fixed --shadow-strength soft-blend keeps the
shadow visible without making walls go pitch-black.

Usage:
    python -m graftray.composite.insert_object_sweep \\
        --ply inputs/rooms/ply/Academic_Dorm_Room_Set.ply \\
        --glb inputs/objects/orange_armchair.glb \\
        --dataset inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set \\
        --materials-dir inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set/refined_gi_bvh \\
        --camera-idx 100 --place-xz 0 1.2 --floor-y 1.4 \\
        --path orbit --path-center 0 0.3 1.2 --path-radius 0.9 0 0.5 \\
        --n-frames 60 --fps 24 \\
        --out-dir outputs/insert/sweep_dorm_armchair
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp
try:
    import nvdiffrast.torch as dr
except ImportError:      # only _raster_attrs (mesh rasterisation) needs it, and
    dr = None            # importers like optimize_point_light never call it

from PIL import Image
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402
from graftray.tracer.relight_moving_light import (srgb_to_linear, linear_to_srgb,  # noqa: E402
                                    shade_point_light)
from graftray.composite.insert_object import (load_glb_as_one_mesh, load_glb_pbr,  # noqa: E402
                             load_glb_pbr_multi, rotation_y,
                           opencv_w2c_to_gl_view, proj_from_intrinsics)
from graftray.tracer.train_pbr_gsplat import shade_per_gaussian, bake_envmap_sh  # noqa: E402
from graftray.tracer.gs_path_tracer import build_voxel_grid, hemisphere_dirs, ray_march  # noqa: E402
from graftray.composite.insert_object_shadowed import (cone_sample_dirs, chair_visibility,  # noqa: E402
                                      chair_visibility_gpu, chair_hit,
                                      render_mesh_with_colors)
import graftray.tracer.gs_deferred as gs_deferred  # noqa: E402
from graftray.tracer.gs_multibounce import MultiBounceGI  # noqa: E402
from graftray.tracer.r3dg_bvh import RayTracer, covariance_packed  # noqa: E402

SH_C0 = 0.28209479177387814   # Y_0,0 — SH DC coeff → RGB

DEVICE = "cuda"
wp.init()


class OidnDenoiser:
    """Persistent Intel Open Image Denoise filter. One context per script run;
    the filter is committed lazily on first frame so we can size to the image."""

    def __init__(self):
        import oidn
        self._oidn = oidn
        self.device = oidn.NewDevice()
        oidn.CommitDevice(self.device)
        self.filter = None
        self._shape = None
        self._color_buf = None
        self._out_buf = None

    def __call__(self, img_u8: np.ndarray) -> np.ndarray:
        oidn = self._oidn
        h, w = img_u8.shape[:2]
        if self._shape != (h, w):
            if self.filter is not None:
                oidn.ReleaseFilter(self.filter)
            self.filter = oidn.NewFilter(self.device, "RT")
            self._color_buf = np.empty((h, w, 3), dtype=np.float32)
            self._out_buf = np.empty((h, w, 3), dtype=np.float32)
            oidn.SetSharedFilterImage(self.filter, "color", self._color_buf,
                                      oidn.FORMAT_FLOAT3, w, h)
            oidn.SetSharedFilterImage(self.filter, "output", self._out_buf,
                                      oidn.FORMAT_FLOAT3, w, h)
            oidn.CommitFilter(self.filter)
            self._shape = (h, w)
        np.divide(img_u8, 255.0, out=self._color_buf, casting="unsafe")
        oidn.ExecuteFilter(self.filter)
        return (np.clip(self._out_buf, 0, 1) * 255).astype(np.uint8)

    def close(self):
        if self.filter is not None:
            self._oidn.ReleaseFilter(self.filter)
        self._oidn.ReleaseDevice(self.device)


def shade_point_light_pbr(positions, normals, albedo, roughness, metallic,
                          cam_pos, light_pos, light_color, light_power,
                          r2_min=1e-4, light_normal=None, rough_floor: float = 0.0):
    """Cook-Torrance point-light shading: GGX NDF + Smith G + Schlick F.

    f_r = (1 - F) (1 - metal) albedo / π        (diffuse, energy-conserved)
        + (D F G) / (4 NoL NoV)                  (specular microfacet)

    Incident irradiance from a point light at distance r, intensity I:
        E_i = light_color * (I / r²) * max(0, NoL)

    Outgoing radiance toward the camera:
        L_o = f_r * E_i
    """
    V = cam_pos.view(1, 3) - positions
    V = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    NoV_raw = (normals * V).sum(dim=-1, keepdim=True)
    N = torch.where(NoV_raw < 0, -normals, normals)
    NoV = NoV_raw.abs().clamp_min(1e-4)

    L_vec = light_pos.view(-1, 3) - positions   # (1,3) point light or (N,3) per-gaussian
    # r2_min > default = instant-radiosity-style clamping: kills the 1/r²
    # singularity when the light is a Gaussian embedded in a surface
    r2 = (L_vec * L_vec).sum(dim=-1, keepdim=True).clamp_min(r2_min)
    L = L_vec / r2.sqrt()
    NoL = (N * L).sum(dim=-1, keepdim=True).clamp_min(0.0)

    H = V + L
    H = H / H.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    NoH = (N * H).sum(dim=-1, keepdim=True).clamp_min(0.0)
    VoH = (V * H).sum(dim=-1, keepdim=True).clamp_min(0.0)

    rough = roughness.unsqueeze(-1).clamp(0.045, 1.0)
    metal = metallic.unsqueeze(-1)
    alpha = rough * rough
    if isinstance(rough_floor, torch.Tensor) or rough_floor > 0.0:
        # A VPL is a stand-in for a PATCH of window, not a
        # point: its specular lobe must be at least as wide
        # as the solid angle that patch subtends, or 129
        # samples paint 129 sharp streaks where the window
        # lays down one broad reflection.
        alpha = torch.clamp(alpha, min=rough_floor)
    alpha2 = alpha * alpha

    # Schlick Fresnel at the half angle (more accurate than NoL-based variant).
    F0 = 0.04 * (1.0 - metal) + albedo * metal
    F = F0 + (1.0 - F0) * (1.0 - VoH).pow(5)

    # GGX normal distribution.
    denom_d = NoH * NoH * (alpha2 - 1.0) + 1.0
    D = alpha2 / (math.pi * denom_d.pow(2).clamp_min(1e-7))

    # Smith G (Schlick-GGX) for direct lighting.
    k_smith = (alpha + 1.0).pow(2) / 8.0
    G_l = NoL / (NoL * (1.0 - k_smith) + k_smith).clamp_min(1e-7)
    G_v = NoV / (NoV * (1.0 - k_smith) + k_smith).clamp_min(1e-7)
    G = G_l * G_v

    f_diffuse = (1.0 - F) * (1.0 - metal) * albedo / math.pi
    f_specular = D * F * G / (4.0 * NoL.clamp_min(1e-4) * NoV)

    E_i = light_color.view(-1, 3) * (light_power / r2) * NoL
    if light_normal is not None:
        # oriented-disk emitter: Lambertian cos falloff at the SOURCE — a
        # window radiates perpendicular to the glass, nothing in-plane.
        cos_e = (L * light_normal.view(-1, 3)).sum(-1, keepdim=True).abs()
        E_i = E_i * cos_e
    return (f_diffuse + f_specular) * E_i


def sh_basis_deg3(d: torch.Tensor) -> torch.Tensor:
    """Real SH basis through degree 3 (16 coefs) at unit vectors d (..., 3).
    Mirror of graftray/tracer/bake_visibility_sh.py:sh_basis_deg3 so the projected
    coefs evaluate to the same numbers we baked."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return torch.stack([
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
    ], dim=-1)


SH_A = [3.141593,                                    # Â0 = π
        2.094395, 2.094395, 2.094395,                # Â1 = 2π/3
        0.785398, 0.785398, 0.785398, 0.785398, 0.785398]   # Â2 = π/4
"""Lambertian convolution coefficients (Ramamoorthi & Hanrahan 2001, Eq. 8).
Turn a radiance SH into an irradiance SH: E(n) = Σ_k Â_k c_k Y_k(n)."""


def hemisphere_dirs_uniform(normals: torch.Tensor, n_samples: int, seed: int = 0):
    """(N, 3) normals → (N, S, 3) UNIFORMLY-sampled hemisphere directions.

    gs_path_tracer.hemisphere_dirs is cosine-weighted (Malley), which is ideal
    for estimating irradiance but bad for projecting onto SH: the MC estimator
    then carries a 1/cos that explodes at grazing angles. Uniform sampling has
    a constant pdf = 1/2π, so the projection is just a weighted sum.
    """
    N = normals.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.rand(N, n_samples, 2, generator=gen).to(DEVICE)
    z = u[..., 0]                                   # cosθ ~ U[0,1]
    r = (1.0 - z * z).clamp_min(0).sqrt()
    phi = 2 * math.pi * u[..., 1]
    local = torch.stack([r * phi.cos(), r * phi.sin(), z], dim=-1)
    n = normals.unsqueeze(1)
    helper = torch.where(n[..., 1:2].abs() < 0.9,
                         torch.tensor([0.0, 1.0, 0.0], device=DEVICE),
                         torch.tensor([1.0, 0.0, 0.0], device=DEVICE))
    t = torch.linalg.cross(n.expand_as(local), helper.expand_as(local), dim=-1)
    t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = torch.linalg.cross(n.expand_as(local), t, dim=-1)
    world = (local[..., 0:1] * t + local[..., 1:2] * b
             + local[..., 2:3] * n.expand_as(local))
    return world / world.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def sh_ambient_shade(sh: torch.Tensor, n: torch.Tensor, v: torch.Tensor,
                     albedo: torch.Tensor, metallic: torch.Tensor,
                     roughness: torch.Tensor) -> torch.Tensor:
    """Shade vertices with a per-vertex SH-L2 radiance probe.

    sh: (V, 9, 3) radiance coefs, n/v: (V, 3) normal and view dir (surface→eye),
    returns (V, 3) outgoing radiance = Lambert(E) + a rough specular lobe.

    The specular term is what a scalar ambient can never give: it reads the
    probe along the reflection direction, so a leather chair picks up a bright
    edge from whichever wall happens to be lit.
    """
    A = torch.tensor(SH_A, dtype=torch.float32, device=sh.device).view(1, 9, 1)
    Yn = sh_basis_deg3(n)[..., :9].unsqueeze(-1)                  # (V, 9, 1)
    irradiance = (A * sh * Yn).sum(dim=1).clamp_min(0)            # (V, 3) = E(n)
    diffuse = irradiance / math.pi * albedo * (1 - metallic).unsqueeze(-1)

    # rough specular: SH-L2 is already a heavily blurred probe, which is the
    # right band for a roughness ~0.35 surface — just read it along R.
    NoV = (n * v).sum(-1, keepdim=True).clamp_min(1e-4)
    refl = (2.0 * NoV * n - v)
    refl = refl / refl.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    Yr = sh_basis_deg3(refl)[..., :9].unsqueeze(-1)
    L_refl = (sh * Yr).sum(dim=1).clamp_min(0)                    # (V, 3)
    F0 = 0.04 * (1 - metallic).unsqueeze(-1) + albedo * metallic.unsqueeze(-1)
    fresnel = F0 + (1.0 - F0) * (1.0 - NoV).pow(5)
    # energy of the lobe shrinks as the surface roughens
    spec = L_refl * fresnel * (1.0 - roughness).clamp_min(0.0).unsqueeze(-1)
    return diffuse + spec


def sphere_light_dir_batch(light_pos: torch.Tensor, light_radius: float,
                             receivers: torch.Tensor, K: int,
                             seed: int) -> tuple:
    """Generate K samples per receiver in a single batched tensor so the
    downstream BVH call processes all K*R rays in ONE GPU launch. This is
    the main throughput win — sequential per-sample launches leave the BVH
    kernel underfilled and the trace_visibility CPU sync dominates.

    Returns:
        dirs:  (K * R, 3) flat — K samples stacked then per-receiver
        dists: (K * R,)
    Memory (rough): peak ~6 * K * R * 4 bytes for the intermediate
    sphere/delta/dist tensors. K=16 with R=2.2M → ~840 MB transient.
    """
    R = receivers.shape[0]
    if light_radius <= 0.0:
        d = light_pos.view(1, 3) - receivers
        dist = d.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        dirs = (d / dist)
        return (dirs.unsqueeze(0).expand(K, -1, -1).reshape(-1, 3),
                dist.squeeze(-1).unsqueeze(0).expand(K, -1).reshape(-1))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.rand(K, R, 2, generator=gen).to(receivers.device)
    z = 2.0 * u[..., 0] - 1.0
    r = (1.0 - z * z).clamp_min(0).sqrt()
    phi = 2.0 * math.pi * u[..., 1]
    sphere = torch.stack([r * phi.cos(), r * phi.sin(), z], dim=-1)    # (K, R, 3)
    sample_pts = light_pos.view(1, 1, 3) + light_radius * sphere       # (K, R, 3)
    delta = sample_pts - receivers.unsqueeze(0)                          # (K, R, 3)
    dist = delta.norm(dim=-1, keepdim=True).clamp_min(1e-4)              # (K, R, 1)
    dirs = (delta / dist).reshape(-1, 3)
    dists = (dist.squeeze(-1) - 1e-3).clamp_min(1e-4).reshape(-1)
    return dirs, dists


def _mat_to_quat(R):
    """3x3 rotation -> quaternion (w, x, y, z)."""
    t = np.trace(R)
    if t > 0:
        w = np.sqrt(1.0 + t) / 2.0
        x = (R[2, 1] - R[1, 2]) / (4 * w)
        y = (R[0, 2] - R[2, 0]) / (4 * w)
        z = (R[1, 0] - R[0, 1]) / (4 * w)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        r = np.sqrt(max(1.0 + R[i, i] - R[j, j] - R[k, k], 1e-12))
        q = np.zeros(4)
        q[1 + i] = r / 2.0
        q[0] = (R[k, j] - R[j, k]) / (2 * r)
        q[1 + j] = (R[j, i] + R[i, j]) / (2 * r)
        q[1 + k] = (R[k, i] + R[i, k]) / (2 * r)
        return q
    return np.array([w, x, y, z])


def _quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def camera_trajectory(c2w_a, c2w_b, n_frames):
    """Smooth dolly from pose A to pose B: position lerp + rotation slerp,
    smoothstep-eased. Returns a list of per-frame w2c (4x4 float32)."""
    qa, qb = _mat_to_quat(c2w_a[:3, :3]), _mat_to_quat(c2w_b[:3, :3])
    if np.dot(qa, qb) < 0:
        qb = -qb
    omega = np.arccos(np.clip(np.dot(qa, qb), -1.0, 1.0))
    traj = []
    for fi in range(n_frames):
        t = fi / max(n_frames - 1, 1)
        sgm = 3 * t * t - 2 * t * t * t                  # ease in/out
        if omega < 1e-4:
            q = (1 - sgm) * qa + sgm * qb
        else:
            q = (np.sin((1 - sgm) * omega) * qa
                 + np.sin(sgm * omega) * qb) / np.sin(omega)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = _quat_to_mat(q)
        c2w[:3, 3] = (1 - sgm) * c2w_a[:3, 3] + sgm * c2w_b[:3, 3]
        traj.append(np.linalg.inv(c2w).astype(np.float32))
    return traj


def waypoint_path(wps: np.ndarray, n_frames: int):
    """Catmull-Rom spline through waypoints, arc-length paced.
    Returns positions (n,3) and unit tangents (n,3)."""
    P = np.asarray(wps, dtype=np.float32)
    if len(P) < 2:
        raise ValueError("need >= 2 waypoints")
    # pad endpoints for Catmull-Rom
    Pp = np.vstack([P[0] + (P[0] - P[1]), P, P[-1] + (P[-1] - P[-2])])
    seg_len = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg_len)])
    total = max(cum[-1], 1e-6)
    pos = []
    for fi in range(n_frames):
        d = total * fi / max(n_frames - 1, 1)
        i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(P) - 2)
        u = (d - cum[i]) / max(seg_len[i], 1e-6)
        p0, p1, p2, p3 = Pp[i], Pp[i + 1], Pp[i + 2], Pp[i + 3]
        u2, u3 = u * u, u * u * u
        pos.append(0.5 * ((2 * p1) + (-p0 + p2) * u
                          + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * u3))
    pos = np.asarray(pos, dtype=np.float32)
    tan = np.gradient(pos, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True).clip(min=1e-6)
    return pos, tan.astype(np.float32)
def _catmull_at(P, g: float):
    """Catmull-Rom point at continuous keyframe index g (0 .. len(P)-1)."""
    P = np.asarray(P, dtype=np.float32)
    if len(P) == 1:
        return P[0].copy()
    Pp = np.vstack([P[0] + (P[0] - P[1]), P, P[-1] + (P[-1] - P[-2])])
    i = int(np.clip(np.floor(g), 0, len(P) - 2))
    u = float(np.clip(g - i, 0.0, 1.0))
    p0, p1, p2, p3 = Pp[i], Pp[i + 1], Pp[i + 2], Pp[i + 3]
    u2, u3 = u * u, u * u * u
    return 0.5 * ((2 * p1) + (-p0 + p2) * u
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * u3)


def _slerp_q(Q, g: float):
    """Quaternion at continuous keyframe index g over a hemisphere-aligned Q."""
    i = int(np.clip(np.floor(g), 0, len(Q) - 2))
    u = float(np.clip(g - i, 0.0, 1.0))
    qa, qb = Q[i], Q[i + 1]
    om = np.arccos(np.clip(np.dot(qa, qb), -1.0, 1.0))
    if om < 1e-4:
        q = (1 - u) * qa + u * qb
    else:
        q = (np.sin((1 - u) * om) * qa + np.sin(u * om) * qb) / np.sin(om)
    return q / max(np.linalg.norm(q), 1e-8)


def _post_modulation(mod: torch.Tensor, blur_px: float, mono: bool,
                     lo: float, hi: float) -> torch.Tensor:
    """Clean the rasterised object-modulation map. (H, W, 3) in, same out."""
    if mono:
        w = torch.tensor([0.2126, 0.7152, 0.0722], device=mod.device)
        mod = (mod * w).sum(-1, keepdim=True).expand_as(mod)
    if blur_px > 0:
        r = max(1, int(round(blur_px)))
        k = torch.arange(-r, r + 1, device=mod.device, dtype=torch.float32)
        k = torch.exp(-(k ** 2) / (2.0 * (blur_px / 2.0) ** 2))
        k = (k / k.sum()).view(1, 1, -1)
        x = mod.permute(2, 0, 1).unsqueeze(0)                    # (1,3,H,W)
        C = x.shape[1]
        x = torch.nn.functional.conv2d(
            torch.nn.functional.pad(x, (r, r, 0, 0), mode="replicate"),
            k.expand(C, 1, -1).unsqueeze(2), groups=C)
        x = torch.nn.functional.conv2d(
            torch.nn.functional.pad(x, (0, 0, r, r), mode="replicate"),
            k.expand(C, 1, -1).unsqueeze(3), groups=C)
        mod = x[0].permute(1, 2, 0)
    return mod.clamp(lo, hi)


def _still_pose(eye, tgt, up_world=np.array([0.0, 1.0, 0.0], np.float32)):
    """c2w looking from eye at tgt (OpenCV: +X right, +Y down, +Z forward)."""
    eye = np.asarray(eye, np.float32); tgt = np.asarray(tgt, np.float32)
    f = tgt - eye; f /= max(np.linalg.norm(f), 1e-6)
    r = np.cross(f, up_world)
    if np.linalg.norm(r) < 1e-4:
        r = np.cross(f, np.array([0, 0, 1], np.float32))
    r /= max(np.linalg.norm(r), 1e-6)
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = np.stack([r, np.cross(f, r), f], axis=1)
    m[:3, 3] = eye
    return m


def camera_tour(c2ws, n_frames: int, loop: bool = False, lookat=None,
                ease: bool = True, turn_weight: float = 1.5,
                up_world=np.array([0.0, 1.0, 0.0], np.float32)):
    """One continuous fly-through of >= 2 keyframe poses.

    camera_trajectory eases in AND out of every pair, so chaining it stops the
    camera dead at each stop. Here a single arc-length pacing over the eye
    polyline produces a continuous keyframe parameter g, and BOTH the eye
    spline and the look-at spline are evaluated at that same g -- so eye stop i
    is always framed with look-at stop i and the camera never whips its head
    around because the two splines had different total lengths.

    lookat: None    -> interpolate the keyframe orientations (smoothed slerp)
            (M, 3)  -> aim at that point (M=1) or at a spline of points, which
                       is what you want when the camera should keep the scene
                       framed while it walks around the room.

    turn_weight: metres of virtual travel charged per radian of heading change.
    Pacing on translation ALONE makes a stop that barely moves but swings the
    aim across the room burn through its frames in a fraction of a second --
    the camera whips. Charging the turn as distance hands those stops the
    frames the rotation actually needs. 0 restores pure arc-length pacing.
    Returns a list of per-frame w2c (4x4 float32).
    """
    C = np.asarray([np.asarray(c)[:3, 3] for c in c2ws], dtype=np.float32)
    Q = np.stack([_mat_to_quat(np.asarray(c)[:3, :3]) for c in c2ws], 0)
    if loop:
        C = np.vstack([C, C[:1]])
        Q = np.vstack([Q, Q[:1]])
    for i in range(1, len(Q)):        # one hemisphere -> slerp takes the short way
        if np.dot(Q[i - 1], Q[i]) < 0:
            Q[i] = -Q[i]

    # Per-keyframe view direction, so the pacing below can charge for rotation.
    T = None
    if lookat is not None:
        T = np.asarray(lookat, dtype=np.float32).reshape(-1, 3)
        if loop and len(T) == len(C) - 1:
            T = np.vstack([T, T[:1]])
    rescale = 1.0 if T is None or len(T) < 2 else (len(T) - 1) / max(len(C) - 1, 1)
    if T is not None and len(T) > 1:
        look = T[(np.arange(len(C)) * rescale).round().astype(int).clip(0, len(T) - 1)]
        view = look - C
    elif T is not None:
        view = T[0][None, :] - C
    else:                                   # orientation keyframes: c2w +Z axis
        view = np.stack([_quat_to_mat(q)[:, 2] for q in Q], 0)
    view = view / np.linalg.norm(view, axis=1, keepdims=True).clip(min=1e-6)

    # Pacing: translation + turn_weight * heading change, so a stop that mostly
    # rotates still gets frames proportional to how far the aim actually swings.
    #
    # Measured on the DENSE spline, not on the keyframe polyline. Charging the
    # cost per straight segment and then walking the parameter linearly inside
    # it makes the parameter rate jump at every keyframe -- the spline's own
    # speed there does not match, and the camera stutters (9 m/s^2 spikes at the
    # 8 stops of the bedroom tour). Sampling the real curve and inverting its
    # cumulative cost keeps the cost rate exactly constant, so speed and pan
    # both vary smoothly across the stops.
    K = len(C) - 1
    gg = np.linspace(0.0, K, max(64 * K, 512))
    Pd = np.stack([_catmull_at(C, g) for g in gg], 0)
    if T is not None:
        Td = (np.repeat(T[:1], len(gg), axis=0) if len(T) == 1
              else np.stack([_catmull_at(T, g * rescale) for g in gg], 0))
        Vd = Td - Pd
    else:                               # orientation keyframes: slerp the +Z axis
        Vd = np.stack([_quat_to_mat(_slerp_q(Q, g))[:, 2] for g in gg], 0)
    Vd = Vd / np.linalg.norm(Vd, axis=1, keepdims=True).clip(min=1e-6)

    cost = np.linalg.norm(np.diff(Pd, axis=0), axis=1)
    if turn_weight > 0:
        dots = (Vd[:-1] * Vd[1:]).sum(axis=1).clip(-1.0, 1.0)
        cost = cost + float(turn_weight) * np.arccos(dots)
    cum = np.concatenate([[0.0], np.cumsum(cost)])
    total = max(cum[-1], 1e-9)
    ts = np.arange(n_frames) / max(n_frames - 1, 1)
    if ease:                            # smoothstep: glide out of the first pose
        ts = 3 * ts ** 2 - 2 * ts ** 3  # and settle into the last one
    gs = np.interp(total * ts, cum, gg)
    pos = np.stack([_catmull_at(C, g) for g in gs], 0)

    if T is not None:
        traj = []
        for fi in range(n_frames):
            tgt = T[0] if len(T) == 1 else _catmull_at(T, gs[fi] * rescale)
            f = tgt - pos[fi]
            f /= max(np.linalg.norm(f), 1e-6)
            r = np.cross(f, up_world)
            if np.linalg.norm(r) < 1e-4:              # looking straight up/down
                r = np.cross(f, np.array([0, 0, 1], np.float32))
            r /= max(np.linalg.norm(r), 1e-6)
            d = np.cross(f, r)                        # OpenCV +Y is image-DOWN
            c2w = np.eye(4, dtype=np.float32)
            c2w[:3, :3] = np.stack([r, d, f], axis=1)
            c2w[:3, 3] = pos[fi]
            traj.append(np.linalg.inv(c2w).astype(np.float32))
        return traj

    qf = np.stack([_slerp_q(Q, g) for g in gs], 0).astype(np.float32)
    for _ in range(24):                       # kill the kinks at the waypoints
        qf[1:-1] = 0.25 * qf[:-2] + 0.5 * qf[1:-1] + 0.25 * qf[2:]
        qf /= np.linalg.norm(qf, axis=1, keepdims=True).clip(min=1e-8)
    traj = []
    for fi in range(n_frames):
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = _quat_to_mat(qf[fi])
        c2w[:3, 3] = pos[fi]
        traj.append(np.linalg.inv(c2w).astype(np.float32))
    return traj


def light_pos_on_path(t: float, path: str, center, radius_xyz) -> np.ndarray:
    cx, cy, cz = center
    rx, ry, rz = radius_xyz
    if path == "orbit":
        theta = 2.0 * math.pi * t
        return np.array([cx + rx * math.cos(theta),
                         cy + ry * math.sin(theta),
                         cz + rz * math.sin(theta)], dtype=np.float32)
    if path == "line":
        return np.array([cx + (2 * t - 1) * rx,
                         cy + (2 * t - 1) * ry,
                         cz + (2 * t - 1) * rz], dtype=np.float32)
    if path == "lissajous":
        return np.array([cx + rx * math.sin(3.0 * math.pi * t),
                         cy + ry * math.sin(2.0 * math.pi * t),
                         cz + rz * math.sin(2.0 * math.pi * t + math.pi / 2)],
                        dtype=np.float32)
    raise ValueError(path)


def find_ffmpeg() -> str:
    p = next((p for p in [
        shutil.which("ffmpeg"),
    ] if p and Path(p).exists()), None)
    if p is None:
        raise RuntimeError("ffmpeg not found")
    return p


def precompute_chair_indirect_per_vertex(
    chair_v: torch.Tensor, chair_n: torch.Tensor,
    means_t: torch.Tensor, scales_t: torch.Tensor, opa_t: torch.Tensor,
    normals_room: torch.Tensor,
    albedo_lin: torch.Tensor, roughness: torch.Tensor, metallic: torch.Tensor,
    emission_t: torch.Tensor,
    env_sh_path: Path, ply_path: Path,
    n_samples: int = 16, grid_res: int = 48, max_per_voxel: int = 16,
    max_steps: int = 80, offset_scale: float = 0.02,
    ambient_source: str = "envsh",
    colors_dc: torch.Tensor | None = None,
    project_sh: bool = False,
    ambient_emitters: str = "hdr",
    return_sampler: bool = False,
) -> torch.Tensor:
    """Per-vertex incoming radiance for the chair via voxel-grid DDA path trace.

    1. src_rgb (N_room, 3) = direct(env_sh) + emission   ← what each room
       Gaussian emits into space (matches gs_path_tracer.py).
    2. Build a 48³ sparse voxel grid over the room.
    3. For every chair vertex, cosine-hemisphere-sample N rays around chair_n,
       DDA-march each ray, accumulate front-to-back colour, return mean.
    4. Output (V_chair, 3) linear-domain "ambient incoming" at every vertex.

    Chair is static across the sweep, so this is a one-shot precompute.
    """
    xyz_np = means_t.detach().cpu().numpy()
    op_np = opa_t.detach().cpu().numpy()
    keep = op_np > 0.1
    N_room = means_t.shape[0]

    if ambient_source == "slf":
        # --- surface light field: each Gaussian's OWN measured radiance ---
        # The SH DC term is what the cameras actually saw at that surface, so it
        # already carries every bounce -- no need to re-light the room with a
        # single global probe (which hands a dark corner the room-average
        # brightness). Emitters are the one exception: their observed value is
        # clipped by the LDR sensor, so the fitted HDR emission wins there.
        # Same accounting rule as IRIS's SLFEmitter.eval_emitter: a gathered
        # ray is charged to the emitter OR to the cache, never to both.
        if colors_dc is None:
            _, _, _, _, colors_sh_, _ = load_ply_gsplat(ply_path)
            colors_dc = torch.from_numpy(
                colors_sh_[:, 0, :].astype(np.float32)).to(DEVICE)
        rgb_ldr = (colors_dc * SH_C0 + 0.5).clamp(0.0, 1.0)
        with torch.no_grad():
            src_rgb = srgb_to_linear(rgb_ldr).clamp_min(0)
        is_em = emission_t.max(dim=-1).values > 0
        em_val = (emission_t if ambient_emitters == "hdr"
                  else torch.zeros_like(emission_t))
        src_rgb = torch.where(is_em.unsqueeze(-1), em_val, src_rgb)
        print(f"  [per-vertex chair indirect] source: measured SLF "
              f"(SH-DC sRGB"
              f"→linear), {int(is_em.sum()):,} emitter Gaussians -> "
              f"{ambient_emitters.upper()}")
    else:
        # --- legacy: re-light every Gaussian with one room-centre env probe ---
        print(f"  [per-vertex chair indirect] env_sh source: {env_sh_path}")
        if env_sh_path.exists():
            env_sh_np = np.load(env_sh_path).astype(np.float32)
        else:
            # bake fresh from own ply (slower path)
            xyz_, quats_, scales_, opacity_, colors_sh_, sh_deg_ = load_ply_gsplat(ply_path)
            keep_ = opacity_ > 0.1
            ctr_ = 0.5 * (np.percentile(xyz_[keep_], 5, axis=0)
                          + np.percentile(xyz_[keep_], 95, axis=0))
            env_sh_np = bake_envmap_sh(xyz_, quats_, scales_, opacity_, colors_sh_, sh_deg_, ctr_)
        env_sh_t = torch.from_numpy(env_sh_np.astype(np.float32)).to(DEVICE)

        center_w = 0.5 * (np.percentile(xyz_np[keep], 5, axis=0)
                          + np.percentile(xyz_np[keep], 95, axis=0))
        cam_pos_t = torch.from_numpy(center_w.astype(np.float32)).to(DEVICE)

        chunk = 400_000
        src_chunks = []
        for s in range(0, N_room, chunk):
            e = min(N_room, s + chunk)
            direct = shade_per_gaussian(
                means_t[s:e], normals_room[s:e],
                albedo_lin[s:e], roughness[s:e], metallic[s:e],
                cam_pos_t, env_sh_t,
            )
            src_chunks.append((direct + emission_t[s:e]).clamp_min(0))
        src_rgb = torch.cat(src_chunks, dim=0)
    print(f"  [per-vertex chair indirect] src_rgb stats: "
          f"mean={src_rgb.mean(dim=0).tolist()} max={src_rgb.max().item():.3f}")

    # --- voxel grid (one-shot) ---
    bbox_lo = np.percentile(xyz_np[keep], 2, axis=0)
    bbox_hi = np.percentile(xyz_np[keep], 98, axis=0)
    pad = 0.05 * (bbox_hi - bbox_lo)
    bbox_lo = (bbox_lo - pad).astype(np.float32)
    bbox_hi = (bbox_hi + pad).astype(np.float32)
    print(f"  [per-vertex chair indirect] building voxel grid {grid_res}³ "
          f"(top-{max_per_voxel}/cell)...")
    grid = build_voxel_grid(xyz_np, op_np, bbox_lo, bbox_hi, grid_res, max_per_voxel)

    if return_sampler:
        # A moving object needs this gather EVERY frame, but everything above
        # (src radiance + voxel grid) is a property of the ROOM and never
        # changes. Hand back a closure over the static state instead of the
        # one-shot result.
        def _sample(cv: torch.Tensor, cn: torch.Tensor, S: int = 8):
            rays_ = hemisphere_dirs(cn, S, seed=0).reshape(-1, 3).contiguous()
            org_ = (cv.unsqueeze(1) + cn.unsqueeze(1) * offset_scale) \
                .expand(-1, S, -1).reshape(-1, 3).contiguous()
            parts = []
            for a in range(0, org_.shape[0], 262_144):
                b = min(org_.shape[0], a + 262_144)
                parts.append(ray_march(org_[a:b], rays_[a:b], grid,
                                       means_t, scales_t, src_rgb, opa_t,
                                       max_steps=max_steps))
            return torch.cat(parts, 0).view(cv.shape[0], S, 3).mean(dim=1)
        return _sample

    # --- per-vertex ray march ---
    V_chair = chair_v.shape[0]
    print(f"  [per-vertex chair indirect] ray-marching {V_chair:,} vertices × "
          f"{n_samples} samples = {V_chair * n_samples:,} rays "
          f"(max_steps={max_steps})...")
    rays = (hemisphere_dirs_uniform(chair_n, n_samples, seed=0) if project_sh
            else hemisphere_dirs(chair_n, n_samples, seed=0))      # (V, S, 3)
    origins = (chair_v.unsqueeze(1) + chair_n.unsqueeze(1) * offset_scale) \
              .expand(-1, n_samples, -1).reshape(-1, 3).contiguous()
    dirs = rays.reshape(-1, 3).contiguous()
    # Chunked: ray_march builds (R, S) intermediates per voxel step, so a full
    # 64-sample bake over ~18k vertices (1.2 M rays) can peak past 24 GB.
    ray_chunk = 262_144
    inc_parts = []
    for s in range(0, origins.shape[0], ray_chunk):
        e = min(origins.shape[0], s + ray_chunk)
        inc_parts.append(ray_march(origins[s:e], dirs[s:e], grid,
                                   means_t, scales_t, src_rgb, opa_t,
                                   max_steps=max_steps))
    incoming = torch.cat(inc_parts, dim=0)
    L = incoming.view(V_chair, n_samples, 3)
    nz_frac = (L.sum(dim=-1).mean(dim=-1) > 0).float().mean().item()

    if project_sh:
        # MC projection onto SH-L2. Uniform hemisphere → pdf = 1/2π, so
        # c_k = ∫L Y_k dω ≈ (2π/S) Σ L_i Y_k(d_i). Averaging the samples (what
        # the scalar path does) is exactly c_0 with every direction thrown away.
        Y = sh_basis_deg3(rays)[..., :9]                           # (V, S, 9)
        sh = (2.0 * math.pi / n_samples) * torch.einsum("vsk,vsc->vkc", Y, L)
        dc = sh[:, 0, :] * 0.282095                                # ≈ mean radiance
        aniso = sh[:, 1:4, :].norm(dim=1).mean().item() / max(dc.mean().item(), 1e-9)
        print(f"  [per-vertex chair indirect] done (SH-L2, {n_samples} rays). "
              f"DC mean={dc.mean(dim=0).tolist()}  "
              f"L1/L0 anisotropy={aniso:.3f}  non-zero fraction={nz_frac*100:.1f}%")
        return sh

    incoming = L.mean(dim=1)                                       # (V, 3)
    print(f"  [per-vertex chair indirect] done. "
          f"per-vertex mean={incoming.mean(dim=0).tolist()}  "
          f"non-zero fraction={nz_frac*100:.1f}%")
    return incoming


R_MIN_S = 0.02


def _tex_to_gpu(img: np.ndarray) -> torch.Tensor:
    """(H, W, C) numpy map -> (1, C, H, W) tensor, ready for grid_sample."""
    t = torch.from_numpy(np.ascontiguousarray(img.astype(np.float32))).to(DEVICE)
    return t.permute(2, 0, 1).unsqueeze(0).contiguous()


def _sample_tex(tex: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinear-sample (1, C, H, W) at glTF UVs (P, 2) -> (P, C).

    REPEAT wrap and V flipped: glTF puts V=0 at the TOP of the image, which is
    also where an image array starts, so the flip has to happen here rather
    than being absorbed by grid_sample's y convention."""
    u = uv[:, 0] - torch.floor(uv[:, 0])
    v = uv[:, 1] - torch.floor(uv[:, 1])
    g = torch.stack([2.0 * u - 1.0, 2.0 * (1.0 - v) - 1.0], dim=-1)
    out = torch.nn.functional.grid_sample(
        tex, g.view(1, -1, 1, 2), mode="bilinear",
        align_corners=True, padding_mode="border")
    return out[0, :, :, 0].T.contiguous()


def _raster_attrs(v_world: torch.Tensor, faces: torch.Tensor,
                  attr_v: torch.Tensor, w2c_cv: np.ndarray, K: np.ndarray,
                  W: int, H: int, chunk: int = 24):
    """Rasterise the mesh once, interpolate `attr_v` (V, C) AT THE COVERED
    PIXELS ONLY, and return (mask (H, W) bool, A (P, C), depth (H, W)).

    Columns are interpolated in chunks because the intermediate is a dense
    (H, W, C) frame: at 2x SSAA and C ~ 60 that is 600 MB of buffer whose
    silhouette-exterior is discarded immediately afterwards.

    Everything is in nvdiffrast's bottom-up framebuffer order; the caller
    flips once, at the end, exactly like render_mesh_with_colors does."""
    view_gl = torch.from_numpy(opencv_w2c_to_gl_view(w2c_cv)).to(DEVICE)
    proj = torch.from_numpy(proj_from_intrinsics(
        K[0, 0], K[1, 1], K[0, 2], K[1, 2], W, H)).to(DEVICE)
    mvp = proj @ view_gl
    v_h = torch.cat([v_world, torch.ones_like(v_world[:, :1])], dim=1)
    v_clip = (mvp @ v_h.T).T.contiguous().unsqueeze(0)
    if dr is None:
        raise RuntimeError("mesh rasterisation needs nvdiffrast; install it "
                           "(pip install git+https://github.com/NVlabs/nvdiffrast)")
    ctx = getattr(_raster_attrs, "_ctx", None)
    if ctx is None:
        ctx = dr.RasterizeCudaContext()
        _raster_attrs._ctx = ctx
    f_i = faces.int()
    rast, _ = dr.rasterize(ctx, v_clip, f_i, resolution=(H, W))
    mask = rast[0, ..., 3] > 0
    cols = []
    for s0 in range(0, attr_v.shape[1], chunk):
        a, _ = dr.interpolate(
            attr_v[:, s0:s0 + chunk].contiguous().unsqueeze(0), rast, f_i)
        cols.append(a[0][mask])
        del a
    v_cam = (view_gl @ v_h.T).T
    d, _ = dr.interpolate((-v_cam[:, 2:3]).contiguous().unsqueeze(0), rast, f_i)
    return mask, torch.cat(cols, dim=1), d[0, ..., 0]


def _lerp_spec(cache: torch.Tensor, roughness: torch.Tensor) -> torch.Tensor:
    """Interpolate an (N, R, 3) split-sum cache at the current roughness.

    Same as the fit's reader (IIF's lerp_specular): the baked levels span
    [0.02, 1.0], so roughness maps linearly onto the level axis.
    """
    R = cache.shape[1]
    r = (roughness.squeeze(-1) if roughness.ndim > 1 else roughness)
    r = ((r - R_MIN_S) / (1.0 - R_MIN_S) * (R - 1)).clamp(0, R - 1)
    r0 = r.floor().long(); r1 = r.ceil().long()
    w = (r - r0).unsqueeze(-1)
    idx = torch.arange(len(cache), device=cache.device)
    return cache[idx, r0] * (1 - w) + cache[idx, r1] * w


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--glb", default=None,
                    help="single object; omit when --glb-json is given")
    ap.add_argument("--glb-json", default=None,
                    help="JSON list of {glb, place_xz, floor_y, yaw, scale, "
                         "flip_y, roughness, metallic, name} — inserts SEVERAL "
                         "objects at once, merged into one mesh so they share "
                         "the BVH, cast shadows on each other and on the room")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", required=True)
    ap.add_argument("--camera-idx", type=int, default=100)
    ap.add_argument("--camera-tour", type=int, nargs="+", default=None,
                    help="dataset view indices to fly through, in order "
                         "(>=2). Positions follow an arc-length-paced "
                         "Catmull-Rom spline, orientations a smoothed slerp "
                         "chain, so the whole tour is one continuous move.")
    ap.add_argument("--camera-waypoints", type=float, nargs="+", default=None,
                    help="explicit camera eye positions x y z [x y z ...] "
                         "instead of dataset views (same spline pacing)")
    ap.add_argument("--camera-lookat", type=float, nargs="+", default=None,
                    help="x y z [x y z ...]: aim the tour camera at this "
                         "point (or spline of points) instead of "
                         "interpolating the dataset orientations")
    ap.add_argument("--residual-add", action="store_true", default=False,
                    help="Debevec-style DIFFERENTIAL rendering, per Gaussian. "
                         "Shade the room twice -- with and WITHOUT the inserted "
                         "meshes -- and add (3DGS trained colour - shaded_without) "
                         "as a frozen per-Gaussian residual. The room then "
                         "reproduces its trained appearance exactly and only the "
                         "object's DELTA (its cast shadow, its occlusion of the "
                         "GI fill) is simulated. Every modelling error we measured "
                         "-- the 5.5%% global darkening, the wall blotches inherited "
                         "from the GI bake, the baked-in 3DGS artifacts -- cancels "
                         "in the subtraction. Per-Gaussian rather than per-image so "
                         "it stays valid from any camera.")
    ap.add_argument("--bounce-mode", choices=["gather", "vpl"], default="gather",
                    help="'gather' (default): each room Gaussian shoots rays at "
                         "the object and picks up the radiance it hits, and the "
                         "same rays give the occlusion, so blocking and bouncing "
                         "stay one term. 'vpl': the old scatter form -- samples "
                         "the object as N point lights, which needs a 1/r^2 clamp "
                         "and represents a spatially varying surface with N "
                         "points.")
    ap.add_argument("--bounce-range", type=float, default=1.5, metavar="M",
                    help="(gather) how far a receiver looks for the object.")
    ap.add_argument("--object-bounce", type=int, default=0, metavar="N",
                    help="light the room with N virtual point lights sampled over "
                         "the INSERTED object's own lit surface -- the bounce the "
                         "pipeline was missing. The baked GI is frozen and knows "
                         "nothing about the insert, so until now the object could "
                         "only ever SUBTRACT light from the room (its cast shadow, "
                         "its AO) and never add the light it reflects. That is why "
                         "the wall behind a sunlit table read too dark. Area- and "
                         "radiance-weighted samples, Lambertian emitters, traced "
                         "against the object mesh so it cannot light through "
                         "itself. Goes into the WITH-object shading only, so in "
                         "--residual-mode gt the modulation rises above 1 where "
                         "the object brightens the room.")
    ap.add_argument("--room-ao-strength", type=float, default=0.0,
                    help="how much of the insert's ambient occlusion to apply to "
                         "the ROOM. 1.0 is pure AO, which over-darkens because "
                         "nothing bounces light back off the object; 0 (default) "
                         "leaves only the cast shadow of the direct light. "
                         "Measured on the wall above the table -- where neither "
                         "window's centre ray is blocked, so the term is pure "
                         "error there -- the old hard-coded 0.88 pulled it to "
                         "0.519 against the trained 3DGS value of 0.668; at 0 it "
                         "recovers to 0.566, and the rest is genuine occlusion "
                         "of the windows' lower halves.")
    ap.add_argument("--modulation-blur", type=float, default=0.0, metavar="PX",
                    help="(gt) Gaussian-blur the modulation map by this radius "
                         "before multiplying. An object's effect on the room is "
                         "low frequency; the high-frequency speckle in the ratio "
                         "is our own GI-bake noise and 3DGS artifacts leaking "
                         "through, not signal.")
    ap.add_argument("--modulation-mono", action="store_true", default=False,
                    help="(gt) collapse the modulation to luminance. The ratio is "
                         "computed per channel, so the model's spectral error "
                         "tints the shadow; a real shadow does shift colour, but "
                         "our fitted spectra are not trustworthy enough to be "
                         "worth the tint.")
    ap.add_argument("--dump-modulation", action="store_true", default=False,
                    help="save the object-modulation map of frame 0 as a PNG: "
                         "white = the insert changes nothing, dark = it darkens")
    ap.add_argument("--residual-mode", choices=["gt", "mul", "add"], default="gt",
                    help="how the differential term is applied. 'mul' (default): "
                         "final = shaded_with * (gs_trained / shaded_without). "
                         "The model-vs-3DGS gap is dominated by white balance, "
                         "exposure and the camera response -- all per-channel "
                         "GAINS, i.e. multiplicative. Measured on 4.9 M pixels, "
                         "the additive residual runs +0.11 in the shadows and "
                         "-0.016 in the highlights (it changes sign), while the "
                         "ratio is flat; forcing it additive over-lifts the darks "
                         "and desaturates warm surfaces by 10%% -- the cyan "
                         "blotches on the wood floor. 'add' keeps the old "
                         "difference form for comparison. 'gt' (default) is the "
                         "same algebra regrouped -- final = gs_trained * "
                         "(shaded_with / shaded_without) -- and is the numerically "
                         "stable grouping: the ratio is between two of OUR OWN "
                         "shadings that differ only where the object acts, so it "
                         "sits at 1 almost everywhere and needs no clamping, while "
                         "the trained colour is used verbatim. 'mul' instead folds "
                         "the model error into a gain that ranged 0.4-3.0 here "
                         "with 11%% of Gaussians clipped.")
    ap.add_argument("--residual-gain-range", type=float, nargs=2,
                    default=[0.4, 3.0], metavar=("LO", "HI"),
                    help="(mul) clamp the per-Gaussian gain. Guards the divide "
                         "where the model renders a Gaussian near black.")
    ap.add_argument("--residual-floor", type=float, default=0.02,
                    help="(mul) denominator floor for shaded_without.")
    ap.add_argument("--residual-clamp", type=float, default=0.0, metavar="X",
                    help="(add) clamp |residual| to this (0 = no clamp).")
    ap.add_argument("--object-ao-strength", type=float, default=0.5,
                    help="how much of the inserted meshes' own ambient "
                         "occlusion to apply to their gathered ambient. The "
                         "gather knows nothing about the inserted geometry so "
                         "some is needed; 1.0 double-darkens against baked-in "
                         "AO in the glb textures. 0 = off")
    ap.add_argument("--object-max-edge", type=float, default=0.0, metavar="M",
                    help="midpoint-subdivide inserted meshes until no edge is "
                         "longer than this (0 = off). Shadows/AO/ambient live "
                         "PER VERTEX, so a coarse asset (a tabletop shipped as "
                         "two triangles) cannot show a contact shadow at all")
    ap.add_argument("--camera-stills", action="store_true", default=False,
                    help="render ONE frame per --camera-waypoints stop (each "
                         "aimed at the matching --camera-lookat) instead of "
                         "interpolating a path — for look-dev contact sheets")
    ap.add_argument("--camera-turn-weight", type=float, default=1.5,
                    metavar="M_PER_RAD",
                    help="metres of virtual travel charged per radian of "
                         "heading change when pacing the tour, so stops that "
                         "mostly rotate do not whip past (0 = pace on "
                         "translation only)")
    ap.add_argument("--camera-no-ease", action="store_true", default=False,
                    help="constant speed through the tour instead of easing "
                         "out of the first pose and into the last")
    ap.add_argument("--camera-loop", action="store_true", default=False,
                    help="close the camera tour back onto its first pose")
    ap.add_argument("--camera-move", type=int, nargs=2, default=None,
                    metavar=("FROM", "TO"),
                    help="move the camera during the sweep: smooth dolly from "
                         "dataset view FROM to view TO (slerp + eased lerp). "
                         "Overrides the static --camera-idx.")
    ap.add_argument("--prune-floaters", action="store_true",
                    help="zero opacity of large+low-opacity floater Gaussians before render")
    ap.add_argument("--prune-scale-thr", type=float, default=0.05)
    ap.add_argument("--prune-opa-thr", type=float, default=0.7)
    ap.add_argument("--prune-mask", default=None,
                    help="Path to a (N,) bool/float .pt tensor; nonzero entries "
                         "get opacity 0 before rendering. For floater classes "
                         "the scale/opacity heuristic misses -- e.g. haze "
                         "gaussians identified by low backprojection coverage.")
    ap.add_argument("--place-xz", type=float, nargs=2, default=[0.0, 1.2])
    ap.add_argument("--floor-y", type=float, default=1.4)
    ap.add_argument("--indirect-specular-pt", default=None,
                    help="split-sum specular indirect cache from "
                         "gs_bake_specular.py ({L0,L1} each (N,6,3)). Materials "
                         "fitted with this term must be rendered with it too, "
                         "or they are short the energy they were solved to "
                         "expect. Defaults to <materials-dir>/specular.pt.")
    ap.add_argument("--mirror-reflect", action="store_true", default=False,
                    help="Trace a real reflection ray for mirror-like room "
                         "Gaussians (metallic >= --mirror-metallic-thr and "
                         "roughness <= --mirror-rough-thr). Without this a "
                         "physically correct mirror (metallic~1) renders black: "
                         "diffuse and GI are both scaled by (1 - metallic) and "
                         "the GGX lobe is too narrow to catch the light.")
    ap.add_argument("--mirror-metallic-thr", type=float, default=0.5,
                    help="metallic at or above this marks a Gaussian as a mirror")
    ap.add_argument("--mirror-rough-thr", type=float, default=0.15,
                    help="roughness at or below this marks a Gaussian as a mirror")
    ap.add_argument("--mirror-bounces", type=int, default=2,
                    help="specular bounces; 2 lets a mirror see another mirror")
    ap.add_argument("--mirror-strength", type=float, default=1.0,
                    help="blend on the traced reflection (1 = full)")
    ap.add_argument("--mirror-min-t", type=float, default=0.02,
                    help="reject hits closer than this (metres) so co-planar "
                         "neighbours on the same mirror slab don't self-hit")
    ap.add_argument("--metallic-max", type=float, default=1.0,
                    help="upper clamp on room metallic. rgb2x metallic is a "
                         "uniform ~0.5 'unsure' on interiors; 0.05 enforces a "
                         "dielectric scene (use the same value as the relight fit).")
    # flip_y matches the default Y-DOWN scene; use --no-flip-y for a Y-UP scene
    # (floor near y=0) so a standard glTF GLB stays upright above the floor.
    ap.add_argument("--flip-y", dest="flip_y", action="store_true", default=True)
    ap.add_argument("--no-flip-y", dest="flip_y", action="store_false")
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--path", choices=["orbit", "line", "lissajous", "waypoints"],
                    default="orbit")
    ap.add_argument("--waypoints", type=float, nargs="+", default=None,
                    help="(--path waypoints) flat x y z list; the light glides "
                         "through them on a Catmull-Rom spline (arc-length paced).")
    ap.add_argument("--render-size", type=int, nargs=2, default=None,
                    metavar=("W", "H"),
                    help="override the output resolution (e.g. 1024 576 for "
                         "16:9). The principal point recentres and --fov-deg "
                         "sets the horizontal field of view at the new width.")
    ap.add_argument("--frame-start", type=int, default=0,
                    help="first frame index to actually render (trajectory and "
                         "all precomputes are identical across workers, so two "
                         "GPUs can each take half of the same tour)")
    ap.add_argument("--frame-end", type=int, default=-1,
                    help="one past the last frame to render (-1 = n-frames)")
    ap.add_argument("--no-encode", action="store_true", default=False,
                    help="skip mp4/gif encoding (a partial frame range cannot "
                         "be encoded; merge the halves first)")
    ap.add_argument("--fov-deg", type=float, default=60.0,
                    help="horizontal field of view in degrees (default 60, "
                         "matching the dataset intrinsics).")
    ap.add_argument("--camera-follow", type=float, nargs=2, default=None,
                    metavar=("DIST", "HEIGHT"),
                    help="camera trails the light like a person walking: DIST "
                         "metres behind along the path, HEIGHT metres above, "
                         "looking at the light. Overrides camera-idx/--camera-move.")
    ap.add_argument("--rect-sweep-size", type=float, nargs=2, default=[0.15, 0.15],
                    metavar=("HU", "HV"),
                    help="(--vpl-rect-sweep without --vpl-json) half-extents of a "
                         "standalone small area light carried along the path; "
                         "intensity = --light-color x --light-power.")
    ap.add_argument("--path-center", type=float, nargs=3, default=[0.0, 0.3, 1.2],
                    help="Centre of the light orbit/line/lissajous (world coords).")
    ap.add_argument("--path-radius", type=float, nargs=3, default=[0.9, 0.0, 0.5],
                    help="Per-axis amplitude. orbit uses rx for cos(t), rz for sin(t).")
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--light-color", type=float, nargs=3, default=[1.0, 0.95, 0.85])
    ap.add_argument("--light-power", type=float, default=60.0)
    # ---- disco ball: one point light split into N narrow coloured beams ----
    # A mirror-ball facet reflects the lamp into a pencil of light, so the wall
    # sees an ellipse (cone x plane), not a wash. Every facet shares the ball
    # centre as its origin, which means the existing shadow machinery -- which
    # traces receiver -> light_pos -- stays exactly as it is; only the light
    # COLOUR becomes a function of the direction the receiver is seen from.
    ap.add_argument("--disco-ball", action="store_true", default=False,
                    help="Replace the moving point light with a mirror-ball rig: "
                         "--disco-facets coloured beams leaving the light position, "
                         "each --disco-cone-deg wide, the whole set rotating "
                         "--disco-turns times over the clip. Pair with "
                         "--area-light-only (or --indirect-mul) so the ball is the "
                         "only thing lighting the room.")
    ap.add_argument("--disco-facets", type=int, default=28,
                    help="Number of beams, spread over the sphere by a Fibonacci "
                         "lattice so no two land on top of each other.")
    ap.add_argument("--disco-cone-deg", type=float, default=4.5,
                    help="Half-angle of one beam. 4.5 deg puts a ~40 cm spot on a "
                         "wall 2.5 m away.")
    ap.add_argument("--disco-soft", type=float, default=0.45,
                    help="Fraction of the cone spent on the smooth edge (0 = hard "
                         "rim, 1 = the beam is all falloff).")
    ap.add_argument("--disco-turns", type=float, default=1.0,
                    help="Full revolutions of the ball across the whole clip.")
    ap.add_argument("--disco-tilt-deg", type=float, default=20.0,
                    help="Tilt of the spin axis off vertical, so the spots travel "
                         "across the ceiling and the floor instead of only "
                         "circling the walls at one height.")
    ap.add_argument("--disco-sat", type=float, default=0.85,
                    help="Saturation of the beam palette (hues are spread evenly).")
    ap.add_argument("--disco-colors", type=float, nargs="+", default=None,
                    metavar="R G B",
                    help="Explicit beam palette as a flat R G B R G B ... list, "
                         "cycled over the facets. Replaces the even-hue default -- "
                         "e.g. '1 0 0  1 0.85 0  0.1 0.25 1' for a red/yellow/blue "
                         "rig. Keep --disco-facets a multiple of the palette size "
                         "so every colour gets the same number of beams.")
    ap.add_argument("--no-object", action="store_true", default=False,
                    help="Light the room only: the glb is still loaded (the loader "
                         "path is shared) but it is neither drawn nor allowed to "
                         "shadow the room. Use to show the relight on its own.")
    ap.add_argument("--disco-radius", type=float, default=0.14,
                    help="Visual radius of the ball body Gaussian (metres).")
    ap.add_argument("--disco-dot-radius", type=float, default=0.020,
                    help="Visual radius of one coloured facet dot on the body.")
    ap.add_argument("--disco-body-color", type=float, nargs=3,
                    default=[0.02, 0.02, 0.03],
                    help="sRGB of the ball body between the dots (near-black).")
    ap.add_argument("--indirect-mul", type=float, default=1.0,
                    help="Scale the baked indirect (GI) term. --area-light-only "
                         "kills it outright; a small value like 0.06 instead keeps "
                         "a believable ambient floor so the parts of the room the "
                         "beams miss are dark but not pure black.")
    ap.add_argument("--chair-roughness", type=float, default=0.35)
    ap.add_argument("--chair-metallic", type=float, default=0.0)
    ap.add_argument("--object-perpixel", action="store_true", default=False,
                    help="Shade the inserted object PER PIXEL instead of per "
                         "vertex. The vertex path samples baseColor/normal/"
                         "roughness once per vertex and Gouraud-interpolates the "
                         "result, so a 1024^2 map on an 890-triangle cabinet is "
                         "averaged away to a flat colour. Here the rasteriser "
                         "carries position/TBN/uv, the maps are sampled at the "
                         "pixel, and the BRDF runs on that. Light visibility and "
                         "the gathered ambient stay per-vertex (they are smooth) "
                         "and are interpolated.")
    ap.add_argument("--chair-env-specular", action="store_true", default=False,
                    help="Bake the object's split-sum environment specular "
                         "(gs_bake_specular.bake_points from its vertices) even "
                         "when the room has no specular.pt. Without this term an "
                         "authored metal renders black -- diffuse and ambient are "
                         "both scaled by (1 - metallic) and nothing replaces "
                         "them; with it, metal reflects the room and needs no "
                         "--chair-metallic-max clamp.")
    ap.add_argument("--chair-metallic-max", type=float, default=1.0,
                    help="Upper clamp on the OBJECT's per-vertex metallic, the "
                         "counterpart of --metallic-max for the room. A glb whose "
                         "hardware is authored at metallic=1 renders black here: "
                         "diffuse and the gathered ambient are both scaled by "
                         "(1 - metallic) and the GGX lobe is too narrow for a small "
                         "light to land in. Clamping to ~0.2 gives brushed metal "
                         "that still takes a highlight. 1.0 = keep the glb's values.")
    ap.add_argument("--shadow-strength", type=float, default=0.7,
                    help="Soft blend for the r3dg-BVH room self-shadow only "
                         "(0.7 keeps a 30%% ambient floor on walls so floater "
                         "Gaussians along shadow rays don't kill them).")
    ap.add_argument("--chair-shadow-strength", type=float, default=1.0,
                    help="Soft blend for the Warp-mesh-BVH chair cast shadow. "
                         "Default 1.0 = hard — pixels the chair physically blocks "
                         "lose 100%% of direct light → visible cast shadow on the "
                         "floor. Drop below 1.0 if the shadow feels too inky.")
    ap.add_argument("--shadow-samples", type=int, default=1,
                    help="Shadow rays per receiver (area-light samples). 1 = single "
                         "ray to light centre. Use 16–64 with --light-radius > 0 "
                         "for soft penumbra.")
    ap.add_argument("--shadow-cone-deg", type=float, default=3.0,
                    help="Legacy: angular jitter for shadow rays when --light-radius=0. "
                         "Ignored once --light-radius > 0 (sphere area light takes over).")
    ap.add_argument("--light-radius", type=float, default=0.0,
                    help="Radius (metres) of the area light. 0 = point light. "
                         "0.10–0.20 = realistic lamp bulb; larger = softer shadows.")
    ap.add_argument("--shadow-batch", type=int, default=16,
                    help="How many shadow samples to feed to one BVH launch. "
                         "Larger = better GPU saturation but more transient memory. "
                         "Room batch: K * R_gaussians * ~50 bytes. K=16, R=2.2M → ~1.8 GB.")
    ap.add_argument("--denoise", action="store_true", default=False,
                    help="Run Intel Open Image Denoise on each composite frame "
                         "before encoding the MP4 / GIF. Cleans the residual "
                         "speckle from low-sample shadow rays.")
    ap.add_argument("--show-light-marker", action="store_true", default=False,
                    help="Render a bright amber core + warm halo Gaussian at the "
                         "light position each frame (same marker as relight_moving_light). "
                         "OFF by default — pass this flag to opt in.")
    ap.add_argument("--no-light-marker", dest="show_light_marker", action="store_false")
    ap.add_argument("--marker-core-radius", type=float, default=0.05)
    ap.add_argument("--marker-halo-radius", type=float, default=0.14)
    ap.add_argument("--marker-color", type=float, nargs=3, default=[0.70, 0.70, 0.70],
                    help="RGB tint for the marker. Default: passive neutral grey "
                         "(0.7, 0.7, 0.7) — visible but does NOT read as a light "
                         "source, so it doesn't compete with the actual scene "
                         "lighting. Pass e.g. 1 0.95 0.85 to match --light-color, "
                         "or 1 1 1 for a clean white bulb.")
    ap.add_argument("--marker-core-opacity", type=float, default=1.0,
                    help="Opacity of the solid sphere core (1.0 = opaque ball).")
    ap.add_argument("--marker-halo-opacity", type=float, default=0.15,
                    help="Opacity of the soft halo (default 0.15 — barely visible. "
                         "Old behaviour was 0.45 which made the marker glow.)")
    ap.add_argument("--marker-shell", type=int, default=0,
                    help="Draw the light marker as a SHELL of N Gaussians on the "
                         "sphere of radius --marker-core-radius instead of one "
                         "splat. A single Gaussian is a blob with no silhouette, "
                         "which reads as a glow rather than as a ball once the "
                         "radius gets large; 200-300 overlapping shell splats give "
                         "the orb a definite edge. 0 = the classic single splat.")
    ap.add_argument("--no-marker-halo", action="store_true", default=False,
                    help="Drop the halo entirely — just the solid core sphere.")
    ap.add_argument("--chair-indirect-mode", choices=["global", "per-vertex"], default="per-vertex",
                    help="Chair ambient strategy. global: indirect_t.mean() · albedo · (1-metal) "
                         "(legacy, ~0 cost). per-vertex: cast N rays from each chair vertex into the "
                         "room's voxel-grid path tracer at startup, average the first-hit Gaussian "
                         "radiance → per-vertex incoming. Picks up color bleed from nearby walls / "
                         "ambient from emitters. Chair is static, so only one bake at startup.")
    ap.add_argument("--chair-indirect-samples", type=int, default=16,
                    help="(per-vertex mode) cosine-hemisphere rays per chair vertex (default 16).")
    ap.add_argument("--chair-indirect-grid-res", type=int, default=48,
                    help="(per-vertex mode) room voxel grid resolution.")
    ap.add_argument("--chair-indirect-max-steps", type=int, default=80,
                    help="(per-vertex mode) max DDA voxel steps per ray.")
    ap.add_argument("--chair-ambient-sh", action="store_true", default=False,
                    help="(per-vertex mode) keep the gathered ambient DIRECTIONAL: "
                         "project the hemisphere samples onto SH-L2 (9 coefs/vertex) "
                         "instead of averaging them into one RGB. Shading then uses "
                         "the cosine-convolved probe for diffuse and reads it along "
                         "the reflection direction for a rough specular lobe. Without "
                         "this an inserted object gets a constant ambient — no light "
                         "direction, no gradient, no sheen. Pair with a higher "
                         "--chair-indirect-samples (64+): 16 rays is too few for 9 coefs.")
    ap.add_argument("--chair-ambient-emitters", choices=["hdr", "zero"], default="hdr",
                    help="(slf source) emitter Gaussians in the gather: hdr = their "
                         "fitted/GT emission (one-integral accounting — only correct "
                         "WITHOUT a separate --vpl-json direct term, or the window is "
                         "counted twice); zero = excluded (split accounting, pair "
                         "with --vpl-json carrying the direct light).")
    ap.add_argument("--chair-ambient-source", choices=["envsh", "slf"], default="envsh",
                    help="(per-vertex mode) what radiance the gathered rays pick up. "
                         "envsh (legacy): re-light every Gaussian with ONE SH probe "
                         "baked at the room centre — hands a dark corner the room-average "
                         "brightness, so an object placed there gets a flat, too-bright "
                         "ambient. slf: use each Gaussian's own measured SH-DC radiance "
                         "(inverse-sRGB'd to linear), i.e. a surface light field, with "
                         "fitted HDR emission overriding it on emitter Gaussians.")
    ap.add_argument("--no-indirect", action="store_true", default=False,
                    help="Zero out the baked indirect.pt term (multi-bounce GI from "
                         "env SH-L2 + emission). Use to isolate direct illumination "
                         "from the moving area light.")
    ap.add_argument("--no-emission", action="store_true", default=False,
                    help="Zero out per-Gaussian emission.pt (room lamps tagged by "
                         "extract_emitter.py). Use to isolate direct illumination "
                         "from the moving area light.")
    ap.add_argument("--area-light-only", action="store_true", default=False,
                    help="Shortcut: --no-indirect + --no-emission. Only the moving "
                         "area light illuminates the room.")
    ap.add_argument("--env-light-only", action="store_true", default=False,
                    help="No moving point light: shade room AND chair with the baked "
                         "SH-L2 env light (shade_per_gaussian, same model as "
                         "inverse_render_rgbx) plus emission/indirect if present. "
                         "Per-vertex chair ambient is skipped (the env IBL already "
                         "covers it). Lighting is static — use --n-frames 1.")
    ap.add_argument("--env-ao-samples", type=int, default=24,
                    help="(env-light-only) cosine-hemisphere AO rays per chair vertex "
                         "/ per near-chair room Gaussian (default 24).")
    ap.add_argument("--env-ao-range", type=float, default=1.0,
                    help="(env-light-only) AO ray max distance in metres. Local "
                         "blockers only — the env dome IS the room, so distant walls "
                         "must not count as occluders (default 1.0).")
    ap.add_argument("--emitter-light-only", action="store_true", default=False,
                    help="No moving point light: light room AND chair by sampling the "
                         "emitter Gaussians (emission.pt) as area lights, with Warp-BVH "
                         "chair shadows (cast + self). Directional soft shadows from "
                         "the actual scene lights (window, lamps). Static — use "
                         "--n-frames 1.")
    ap.add_argument("--emitter-pt", default=None,
                    help="(emitter-light-only) emission .pt to sample (default "
                         "<materials-dir>/emission.pt). A sibling emitter_mask.pt is "
                         "applied automatically when present.")
    ap.add_argument("--no-emitter-mask", action="store_true", default=False,
                    help="(emitter-light-only) sample the raw emission residual; do "
                         "not apply a sibling emitter_mask.pt even when present.")
    ap.add_argument("--vpl-json", default=None,
                    help="light.json from optimize_point_light.py: shade room+chair "
                         "with the fitted static light(s) (point list or rect area "
                         "light, MC 64 samples) + chair shadows. No moving light — "
                         "use --n-frames 1.")
    ap.add_argument("--earthquake", action="store_true", default=False,
                    help="shake the INSERTED object (rigid earthquake motion: "
                         "horizontal jitter + rocking/yaw) per frame; chair BVH "
                         "is rebuilt each frame so its cast shadow follows. Use "
                         "with --vpl-json <rect> --vpl-rect-sweep (light stays "
                         "fixed at the window).")
    ap.add_argument("--quake-amp", type=float, default=1.0,
                    help="earthquake amplitude scale (1.0 ~ 6cm sway, 6deg rock).")
    ap.add_argument("--quake-physics", action="store_true", default=False,
                    help="REAL rigid-body simulation: the object responds to a "
                         "seismic ground acceleration via contact + Coulomb "
                         "friction (stick/slip/rock/topple), integrated not "
                         "scripted. Wide objects slide; tall ones rock/topple.")
    ap.add_argument("--quake-engine", choices=["drake", "custom"], default="drake",
                    help="(quake-physics) drake = TRI Drake MultibodyPlant "
                         "(SceneSmith-style, accurate contact); custom = built-in "
                         "2D penalty solver. Both simulators are not included in this release.")
    ap.add_argument("--box-tower", action="store_true", default=False,
                    help="Replace the glb object with a 3x3x3 stack of 27 boxes at "
                         "the chair location and throw a ball into it; Drake "
                         "(box_tower_sim) integrates the collision. Ignores --glb; "
                         "the learned area light stays fixed while the boxes scatter. "
                         "The simulator (box_tower_sim) is not included in this release.")
    ap.add_argument("--ball-speed", type=float, default=6.5,
                    help="(box-tower) ball launch speed (m/s) into the stack.")
    ap.add_argument("--box-edge", type=float, default=0.26,
                    help="(box-tower) cube edge length (m); 0.26 = 2x the original.")
    ap.add_argument("--ball-mass", type=float, default=1.8,
                    help="(box-tower) ball mass (kg); higher = more scatter.")
    ap.add_argument("--ball-radius", type=float, default=0.14,
                    help="(box-tower) ball radius (m).")
    ap.add_argument("--box-middle-slice", action="store_true", default=False,
                    help="(box-tower) drop the front and back depth slices, keep "
                         "only the middle 3x3 wall of boxes (9 boxes).")
    ap.add_argument("--vpl-rect-sweep", action="store_true", default=False,
                    help="(with --vpl-json rect) MOVE the fitted area light along "
                         "the sweep path: per frame the rect (orientation/size/"
                         "texture kept) is centred on the path position and the "
                         "room+chair are re-lit with 16 area samples + chair "
                         "shadows. Replaces the moving point light.")
    ap.add_argument("--vpl-room-shadows", action="store_true", default=False,
                    help="(with --vpl-json) trace ROOM-geometry occlusion for "
                         "every static light sample (warp BVH, emitters made "
                         "transparent via --emitter-pt mask when given) — the "
                         "furniture then shadows the window/sun light, matching "
                         "the fit-time shadow matrix. One-off ~15 s.")
    ap.add_argument("--vpl-with-sweep", action="store_true", default=False,
                    help="(with --vpl-json) ADD the moving sweep light on top of "
                         "the static fitted light(s) instead of replacing it.")
    ap.add_argument("--emitter-samples", type=int, default=64,
                    help="(emitter-light-only) light samples drawn from the emitters "
                         "(default 64; more = smoother penumbra).")
    ap.add_argument("--emitter-power", type=float, default=1.0,
                    help="(emitter-light-only) global intensity scale on the sampled "
                         "emitter flux (default 1.0).")
    ap.add_argument("--use-vis-sh", action="store_true", default=True,
                    help="Use the pre-baked per-Gaussian visibility SH "
                         "(visibility_sh.pt in --materials-dir) instead of per-frame "
                         "r3dg BVH trace for room self-shadow. ~600x faster (eval is "
                         "a per-Gaussian SH·L_dir contraction).")
    ap.add_argument("--no-vis-sh", dest="use_vis_sh", action="store_false")
    ap.add_argument("--deferred", action="store_true", default=False,
                    help="Shade per PIXEL instead of per Gaussian. The rasteriser "
                         "carries a G-buffer (albedo/normal/roughness/metallic/"
                         "irradiance/specular), materials are alpha-composited "
                         "first, the BRDF runs once on the resolved surface, and "
                         "the tonemap happens last. Removes the shading speckle "
                         "that comes from giving 2M splats independent colours, "
                         "and fixes the sRGB curve being applied before the "
                         "(linear) alpha blend.")
    ap.add_argument("--ssaa", type=int, default=1,
                    help="Supersampling factor. Renders room AND mesh at N x the "
                         "output resolution and box-downsamples the composite, so "
                         "splat speckle and the object silhouette are both "
                         "antialiased. Cost scales as N^2 in raster time only; "
                         "shading/tracing per Gaussian is unchanged.")
    ap.add_argument("--render-bounces", type=int, default=0,
                    help="Trace this many indirect bounces LIVE at render time "
                         "instead of using the baked single-bounce GI. IIF fits "
                         "materials at one bounce but renders at depth 4; this is "
                         "the render-side half. >1 lets an inserted object return "
                         "light to the room, which a frozen bake cannot. 0 = keep "
                         "the baked GI.")
    ap.add_argument("--render-bounce-samples", type=int, default=16,
                    help="Rays per receiver for --render-bounces.")
    ap.add_argument("--room-occ-mesh", default=None,
                    help="Proxy mesh (.ply) for emitter-shadow visibility. "
                         "Replaces per-Gaussian transmittance with a binary "
                         "mesh hit, removing the mottled occlusion noise that "
                         "fuzzy splats cast on the direct channel. Use the "
                         "1cm TSDF proxy (00_ply/proxy_mesh.ply); the 5mm one "
                         "fuses window glass shut and kills all daylight.")
    ap.add_argument("--dump-gbuffer", action="store_true", default=False,
                    help="With --deferred: save each resolved G-buffer channel "
                         "(albedo/normal/rough/metal/gi/spec/direct) to the "
                         "out-dir as .npy on the first frame, so blotches in the "
                         "final image can be attributed to the channel that "
                         "actually carries them.")
    ap.add_argument("--gi-differential", action="store_true", default=False,
                    help="With --render-bounces: trace the scene twice, with and "
                         "without the inserted object, and add only the DIFFERENCE "
                         "to the baked GI (Debevec-style differential rendering). "
                         "The baked GI comes from the MEASURED light field, so it "
                         "is exact for the room; replacing it with a simulation "
                         "built on our fitted albedo throws that away and lets "
                         "albedo error compound once per bounce. The difference "
                         "keeps the measurement and adds only the object's real "
                         "contribution -- and the shared bias cancels in the "
                         "subtraction. Both traces share a seed so their Monte-"
                         "Carlo noise correlates and largely cancels too.")
    ap.add_argument("--gi-filter", type=int, default=0, metavar="ITERS",
                    help="Edge-aware a-trous passes over the GI channel of the "
                         "G-buffer (needs --deferred). Buying the same variance "
                         "reduction with rays costs 4x per halving; irradiance "
                         "is low-frequency, so filtering it is nearly free and "
                         "loses nothing a viewer can see. Only valid because "
                         "shading is deferred -- albedo detail is added back "
                         "after the blur. 0 = off, 4 is a good default.")
    ap.add_argument("--normals-pt", default=None,
                    help="Override the room normals. By default we np.load "
                         "<dataset>/normals.npy (shortest-axis). Pass a path to a "
                         ".pt (N, 3) float32 tensor (e.g. normal_rgbx.pt produced "
                         "by normals_from_rgbx.py) to compare a different normal "
                         "source. Loaded via torch.load(...).numpy().")
    ap.add_argument("--export-ply", default=None, metavar="OUT.PLY",
                    help="Also bake the first frame into a single 3DGS .ply: the "
                         "room with its relit per-Gaussian radiance in SH band 0, "
                         "plus the inserted mesh scattered into Gaussians of its "
                         "own. Unlike the rendered frames this can be flown "
                         "through in any splat viewer (SuperSplat), at the cost "
                         "of freezing the lighting at that frame.")
    ap.add_argument("--export-splat-size", type=float, default=0.012,
                    help="(--export-ply) target spacing in metres for the "
                         "Gaussians scattered over the inserted mesh; smaller = "
                         "crisper and heavier (default 0.012).")
    ap.add_argument("--export-keep-sh", action="store_true", default=False,
                    help="(--export-ply) keep the room's higher SH bands. They "
                         "encode the ORIGINAL view-dependent look and fight a "
                         "freshly baked band 0, so they are dropped by default.")
    ap.add_argument("--webp", action="store_true", default=False,
                    help="also encode an animated WebP (off by default: the "
                         "single-threaded libwebp_anim pass costs minutes on a "
                         "few hundred frames and the mp4 is the deliverable)")
    ap.add_argument("--keep-frames", action="store_true", default=False,
                    help="also copy the per-frame PNGs to <out-dir>/frames "
                         "(the encoder's temp dir is deleted otherwise) — needed "
                         "for any post-pass, e.g. Real-ESRGAN upscaling")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vpl-lobe-widen", action="store_true", default=False,
                    help="widen each VPL's specular lobe to the solid angle "
                         "the patch it stands for actually subtends. 129 POINT "
                         "lights standing in for two area windows put 129 sharp "
                         "highlights on a glossy floor where a window would lay "
                         "down one broad soft reflection; that streak pattern is "
                         "what drove the specular term above the observed "
                         "radiance and solved the albedo negative (black "
                         "streaks). Standard many-light practice: roughness is "
                         "floored at the patch's angular radius.")
    ap.add_argument("--spec-le-obs", type=float, default=0.0, metavar="BETA",
                    help="cap the specular term at BETA x the observed radiance "
                         "when exporting solve buffers (try 0.5). Guarantees "
                         "(C - fs) > 0, so the diffuse albedo can never solve "
                         "negative no matter what the specular model does.")
    ap.add_argument("--export-solve-buffers", default=None, metavar="PT",
                    help="save the pieces a closed-form albedo solve needs, "
                         "under the FITTED light with no object: Sd (diffuse "
                         "shading WITHOUT albedo -- direct (1-F)(1-m)E/pi plus "
                         "the scaled GI) and fs (the specular term, which does "
                         "not scale with albedo at metallic~0). Then "
                         "a* = (sRGB^-1(gs_colour) - fs) / Sd.")
    ap.add_argument("--export-noobj-shading", default=None, metavar="PT",
                    help="save the per-Gaussian shading under the FITTED light "
                         "with no object (N,3). This is the denominator a "
                         "quotient relight needs: final = gs_trained * "
                         "(shaded_new_light / this).")
    ap.add_argument("--object-motion", default=None, metavar="JSON",
                    help="animate ONE object along a per-frame path: JSON with "
                         "{glb, scale, floor_y, flip_y, fps, frames:[{x,z,yaw,"
                         "cam_eye,cam_lookat}]}. Overrides --glb/--n-frames/"
                         "--fps and the camera. Everything the object touches "
                         "-- its cast shadow per light, its self-shadow, its "
                         "gathered ambient -- is recomputed per frame; the "
                         "room-side per-light occlusion is static and cached.")
    args = ap.parse_args()
    motion = None
    motion_sampler = None
    motion_move = None            # names of the objects that move (glb-json mode)
    if args.object_motion:
        motion = json.load(open(args.object_motion))
        if motion.get("glb_json"):
            # Animate a SUBSET of a multi-object insert: the TV and its stand
            # slide while the table, chairs and plant stay put. The single-glb
            # path below replaces the whole scene, which would drop them.
            args.glb_json = motion["glb_json"]
            motion_move = list(motion.get("move", []))
            args.n_frames = len(motion["frames"])
            args.fps = int(motion.get("fps", args.fps))
            print(f"Object motion (subset): {args.n_frames} poses, moving "
                  f"{motion_move} inside {args.glb_json}")
            motion = {**motion, "_subset": True}
        else:
            args.glb = motion["glb"]; args.glb_json = None
        if not motion.get("_subset"):
            args.scale = float(motion.get("scale", 1.0))
            args.floor_y = float(motion.get("floor_y", 0.0))
            args.flip_y = bool(motion.get("flip_y", False))
            args.n_frames = len(motion["frames"])
            args.fps = int(motion.get("fps", args.fps))
            f0 = motion["frames"][0]
            args.place_xz = [f0["x"], f0["z"]]; args.yaw = f0["yaw"]
            print(f"Object motion: {args.n_frames} poses from {args.object_motion}")
    if args.no_object:
        # The room must come out exactly as if nothing had been inserted, so the
        # object's cast shadow is switched off here rather than at the compositor:
        # sh_chair_room collapses to 1.0 and the room shading is untouched.
        args.chair_shadow_strength = 0.0

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cams = json.load(open(Path(args.dataset) / "cameras.json"))
    _cam0 = args.camera_idx
    if args.camera_move:
        _cam0 = args.camera_move[0]
    elif args.camera_tour:
        _cam0 = args.camera_tour[0]
    fr = cams["frames"][_cam0]
    w2c = np.array(fr["w2c"], dtype=np.float32)
    c2w = np.linalg.inv(w2c)
    light_path_pts, light_path_tan = None, None
    if args.path == "waypoints":
        if not args.waypoints or len(args.waypoints) % 3:
            sys.exit("--path waypoints needs --waypoints x y z [x y z ...]")
        wps = np.array(args.waypoints, dtype=np.float32).reshape(-1, 3)
        light_path_pts, light_path_tan = waypoint_path(wps, args.n_frames)
        print(f"Waypoint tour: {len(wps)} stops, "
              f"{np.linalg.norm(np.diff(wps, axis=0), axis=1).sum():.1f} m")
    cam_traj = None
    if args.camera_follow is not None:
        if light_path_pts is None:
            sys.exit("--camera-follow needs --path waypoints")
        from graftray.io.gs_to_cubemap_gsplat import look_at_view
        d_f, h_f = args.camera_follow
        # smooth the follow tangent so the camera doesn't jitter on bends
        tan_s = light_path_tan.copy()
        for _ in range(20):
            tan_s[1:-1] = 0.25 * tan_s[:-2] + 0.5 * tan_s[1:-1] + 0.25 * tan_s[2:]
            tan_s /= np.linalg.norm(tan_s, axis=1, keepdims=True).clip(min=1e-6)
        cam_traj = []
        for fi in range(args.n_frames):
            t_h = tan_s[fi].copy(); t_h[1] = 0.0
            t_h /= max(np.linalg.norm(t_h), 1e-6)
            eye = light_path_pts[fi] - t_h * d_f + np.array([0, -h_f, 0], np.float32)
            cam_traj.append(look_at_view(eye, light_path_pts[fi],
                                         np.array([0, -1, 0], np.float32))
                            .astype(np.float32))
        print(f"Camera follow: {d_f} m behind, {h_f} m above the light")
    if motion is not None and cam_traj is None \
            and "cam_eye" in motion["frames"][0]:
        cam_traj = [np.linalg.inv(_still_pose(np.array(f["cam_eye"], np.float32),
                                              np.array(f["cam_lookat"], np.float32)))
                    for f in motion["frames"]]
        print(f"Camera: per-frame chase poses from motion file")
    if (args.camera_tour or args.camera_waypoints) and cam_traj is None:
        if args.camera_waypoints:
            if len(args.camera_waypoints) % 3:
                sys.exit("--camera-waypoints needs x y z triplets")
            eyes = np.array(args.camera_waypoints, np.float32).reshape(-1, 3)
            key_c2w = []
            for e in eyes:                 # orientation is filled in by lookat
                m = np.eye(4, dtype=np.float32); m[:3, 3] = e
                key_c2w.append(m)
            if args.camera_lookat is None:
                sys.exit("--camera-waypoints needs --camera-lookat")
            src = f"{len(eyes)} explicit eye position(s)"
        else:
            key_c2w = [np.linalg.inv(np.array(cams["frames"][i]["w2c"], np.float32))
                       for i in args.camera_tour]
            src = f"views {args.camera_tour}"
        if len(key_c2w) < 2:
            sys.exit("--camera-tour/--camera-waypoints need >= 2 stops")
        la = (np.array(args.camera_lookat, np.float32).reshape(-1, 3)
              if args.camera_lookat else None)
        if la is not None and len(args.camera_lookat) % 3:
            sys.exit("--camera-lookat needs x y z triplets")
        if args.camera_stills:
            # One frame per stop, no interpolation: contact sheets of an insert
            # from several angles cost one worker start-up instead of N.
            if la is None or len(la) != len(key_c2w):
                sys.exit("--camera-stills needs one --camera-lookat per eye stop")
            cam_traj = [np.linalg.inv(_still_pose(np.asarray(k)[:3, 3], t))
                        for k, t in zip(key_c2w, la)]
            args.n_frames = len(cam_traj)
            print(f"Camera stills: {len(cam_traj)} fixed views (no interpolation)")
        else:
            cam_traj = camera_tour(key_c2w, args.n_frames, loop=args.camera_loop,
                                   lookat=la, ease=not args.camera_no_ease,
                                   turn_weight=args.camera_turn_weight)
        print(f"Camera tour: {src} over {args.n_frames} frames"
              + (" (looped)" if args.camera_loop else "")
              + (f", aimed at {la.tolist()}" if la is not None else ""))
    if cam_traj is not None and (args.camera_tour or args.camera_waypoints):
        # the view-dependent one-shot bakes (static VPL specular, env AO) read
        # c2w; take the MIDDLE of the tour so the frozen highlight is the least
        # wrong across the whole move rather than exact only at frame 0.
        w2c = np.asarray(cam_traj[len(cam_traj) // 2], dtype=np.float32)
        c2w = np.linalg.inv(w2c)
    if args.camera_move is not None and cam_traj is None:
        a, b = args.camera_move
        cam_traj = camera_trajectory(
            np.linalg.inv(np.array(cams["frames"][a]["w2c"], dtype=np.float32)),
            np.linalg.inv(np.array(cams["frames"][b]["w2c"], dtype=np.float32)),
            args.n_frames)
        print(f"Camera dolly: view {a} -> view {b} over {args.n_frames} frames")
    W = int(cams["intrinsics"]["w"]); H = int(cams["intrinsics"]["h"])
    if args.render_size is not None:
        W, H = int(args.render_size[0]), int(args.render_size[1])
        print(f"Render size override: {W}x{H}")
    if args.fov_deg is not None:
        f_pix = (W / 2.0) / math.tan(math.radians(args.fov_deg) / 2.0)
        K = np.array([[f_pix, 0, W / 2.0],
                      [0, f_pix, H / 2.0],
                      [0, 0, 1.0]], dtype=np.float32)
        print(f"FOV override: {args.fov_deg} deg horizontal (f={f_pix:.1f}px)")
    else:
        K = np.array([
            [cams["intrinsics"]["fx"], 0, cams["intrinsics"]["cx"]],
            [0, cams["intrinsics"]["fy"], cams["intrinsics"]["cy"]],
            [0, 0, 1.0],
        ], dtype=np.float32)

    # ---- room data (load once) ----
    print(f"Loading {args.ply}")
    xyz, quats, scales, opa, colors_sh, _ = load_ply_gsplat(Path(args.ply))
    colors_dc_t = torch.from_numpy(colors_sh[:, 0, :].astype(np.float32)).to(DEVICE)
    colors_sh_t = torch.from_numpy(colors_sh.astype(np.float32)).to(DEVICE)  # (N,K,3)
    means_t  = torch.from_numpy(xyz).to(DEVICE)
    quats_t  = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t    = torch.from_numpy(opa).to(DEVICE)
    if args.prune_mask:
        pm = torch.load(args.prune_mask, weights_only=False).reshape(-1).to(DEVICE)
        pm = pm.bool() if pm.dtype == torch.bool else (pm != 0)
        opa_t[pm] = 0.0
        print(f"PRUNED {int(pm.sum())} gaussians via mask {args.prune_mask}")
    if args.prune_floaters:
        flo = (scales_t.max(dim=1).values > args.prune_scale_thr) & (opa_t < args.prune_opa_thr)
        opa_t[flo] = 0.0          # zero opacity => gone from raster AND BVH visibility
        print(f"PRUNED {int(flo.sum())} floater gaussians "
              f"(scale>{args.prune_scale_thr}, opa<{args.prune_opa_thr})")
    if args.normals_pt is not None:
        normals_room = torch.load(args.normals_pt).float().to(DEVICE)
        print(f"Loaded room normals from {args.normals_pt}  shape={tuple(normals_room.shape)}")
    else:
        normals_room = torch.from_numpy(
            np.load(Path(args.dataset) / "normals.npy").astype(np.float32)).to(DEVICE)
        print(f"Loaded room normals from {Path(args.dataset) / 'normals.npy'} (shortest-axis)")

    mat_dir = Path(args.materials_dir)
    albedo_lin = srgb_to_linear(torch.load(mat_dir / "albedo.pt").float().clamp(0, 1)).to(DEVICE)
    roughness  = torch.load(mat_dir / "roughness.pt").float().mean(dim=1).clamp(0.02, 1.0).to(DEVICE)
    metallic   = torch.load(mat_dir / "metallic.pt").float().mean(dim=1) \
        .clamp(0.0, args.metallic_max).to(DEVICE)
    spec_L0 = spec_L1 = None
    _sp_path = Path(args.indirect_specular_pt) if args.indirect_specular_pt \
        else (mat_dir / "specular.pt")
    if _sp_path.exists():
        _sp = torch.load(_sp_path, weights_only=False)
        spec_L0 = _sp["L0"].float().to(DEVICE)
        spec_L1 = _sp["L1"].float().to(DEVICE)
        print(f"Specular indirect from {_sp_path}: {tuple(spec_L0.shape)}")

    emission_t = (torch.load(mat_dir / "emission.pt").float()
                  if (mat_dir / "emission.pt").exists() else torch.zeros_like(albedo_lin)).to(DEVICE)
    env_sh_only_t = None
    if args.env_light_only:
        env_sh_p = mat_dir / "env_sh.npy"
        if not env_sh_p.exists():
            sys.exit(f"--env-light-only needs {env_sh_p}")
        env_sh_only_t = torch.from_numpy(np.load(env_sh_p).astype(np.float32)).to(DEVICE)
        print(f"ENV-LIGHT-ONLY: SH-L2 env from {env_sh_p}; point light disabled")
    indirect_t = (torch.load(mat_dir / "indirect.pt").float()
                  if (mat_dir / "indirect.pt").exists() else torch.zeros_like(albedo_lin)).to(DEVICE)

    if args.no_indirect or args.area_light_only:
        indirect_t = torch.zeros_like(indirect_t)
        print("  indirect_t DISABLED (env-baked GI off)")
    if args.no_emission or args.area_light_only:
        emission_t = torch.zeros_like(emission_t)
        print("  emission_t DISABLED (per-Gaussian emitters off)")
    if abs(float(args.indirect_mul) - 1.0) > 1e-6:
        indirect_t = indirect_t * float(args.indirect_mul)
        print(f"  indirect_t scaled by --indirect-mul {args.indirect_mul}")

    # ---- box-tower mode: 27 boxes + a thrown ball (Drake), no glb ----
    tower_frames = None
    obj_tex = None
    pbr = None
    chair_ng = chair_tg = chair_bg = chair_uv = chair_matid = None
    if args.box_tower:
        try:
            import graftray.composite.box_tower_sim as box_tower_sim
        except ImportError:
            raise SystemExit("--box-tower needs graftray.composite.box_tower_sim (Drake), not included in this release")
        print("Box-tower: simulating 3x3x3 stack + thrown ball (Drake)…")
        tw = box_tower_sim.simulate(
            place_xz=tuple(args.place_xz), floor_y=args.floor_y,
            n_frames=args.n_frames, fps=args.fps, ball_speed=args.ball_speed,
            box_edge=args.box_edge, ball_mass=args.ball_mass, ball_r=args.ball_radius,
            iy_keep=((1,) if args.box_middle_slice else (0, 1, 2)))
        print(f"  {tw['info']}")
        tower_frames = tw["frames"]
        chair_f = torch.from_numpy(tw["faces"]).to(DEVICE)
        chair_albedo = torch.from_numpy(tw["albedo"]).to(DEVICE)
        chair_rough = torch.from_numpy(tw["roughness"]).to(DEVICE)
        chair_metal = torch.from_numpy(tw["metallic"]).to(DEVICE)
        chair_v = torch.from_numpy(tower_frames[0][0]).to(DEVICE)
        chair_n = torch.from_numpy(tower_frames[0][1]).to(DEVICE)
        print(f"  tower: V={chair_v.shape[0]:,} F={chair_f.shape[0]:,} (27 boxes + ball)")

    # ---- chair geometry placed in the room (load once) ----
    if not args.box_tower:
        if args.glb_json:
            # SEVERAL objects: each spec is placed inside the loader, so the
            # merged soup is already in world space (identity transform here).
            specs = json.load(open(args.glb_json))
            print(f"Loading {len(specs)} objects from {args.glb_json}")
            pbr = load_glb_pbr_multi(specs, flip_y_default=args.flip_y,
                                     base_dir=Path.cwd(),
                                     max_edge=args.object_max_edge)
            Rmat = R_only = np.eye(3, dtype=np.float32)
            place_xz_, floor_y_ = (0.0, 0.0), 0.0
        else:
            if not args.glb:
                sys.exit("need --glb or --glb-json")
            print(f"Loading {args.glb}")
            pbr = load_glb_pbr(Path(args.glb), flip_y=args.flip_y)
            Rmat = rotation_y(args.yaw) * float(args.scale)
            R_only = rotation_y(args.yaw)
            place_xz_, floor_y_ = tuple(args.place_xz), float(args.floor_y)
        verts_local = pbr["verts"]; faces_np = pbr["faces"]
        vcols_np = pbr["vcols"]
        vnrms_local = pbr["vnrms"]; vtan_local = pbr["vtangent"]; vbit_local = pbr["vbitangent"]
        vnrm_ts_np = pbr["vnrm_ts"]
        verts_world = verts_local @ Rmat.T
        verts_world[:, 0] += place_xz_[0]
        verts_world[:, 1] += floor_y_
        verts_world[:, 2] += place_xz_[1]
        # Rotate the TBN basis with the chair (no scaling — they're unit vectors).
        nrms_world = vnrms_local @ R_only.T
        tan_world  = vtan_local  @ R_only.T
        bit_world  = vbit_local  @ R_only.T
        for arr in (nrms_world, tan_world, bit_world):
            arr /= np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-8)

        # Apply the normal map: world n_perturbed = T·nx + B·ny + N·nz
        # (tangent-space sample is in vnrm_ts_np; ≈ (0,0,1) where no normal map).
        nrm_perturbed = (vnrm_ts_np[:, 0:1] * tan_world
                         + vnrm_ts_np[:, 1:2] * bit_world
                         + vnrm_ts_np[:, 2:3] * nrms_world)
        nrm_perturbed /= np.linalg.norm(nrm_perturbed, axis=1, keepdims=True).clip(min=1e-8)

        chair_v = torch.from_numpy(verts_world.astype(np.float32)).to(DEVICE)
        chair_f = torch.from_numpy(faces_np.astype(np.int32)).to(DEVICE)
        chair_n = torch.from_numpy(nrm_perturbed.astype(np.float32)).to(DEVICE)
        # Kept for the per-pixel path: the GEOMETRIC frame (the normal map is
        # re-applied at the pixel, so chair_n -- which already has the
        # vertex-sampled perturbation baked in -- must not be reused here).
        chair_ng = torch.from_numpy(nrms_world.astype(np.float32)).to(DEVICE)
        chair_tg = torch.from_numpy(tan_world.astype(np.float32)).to(DEVICE)
        chair_bg = torch.from_numpy(bit_world.astype(np.float32)).to(DEVICE)
        chair_uv = torch.from_numpy(pbr["vuv"].astype(np.float32)).to(DEVICE)
        chair_matid = torch.from_numpy(pbr["vmat"].astype(np.int64)).to(DEVICE)
        chair_albedo = torch.from_numpy(vcols_np.astype(np.float32)).to(DEVICE)
        # Per-vertex roughness/metallic from the glb (per-submesh by name; e.g.
        # leather=0.40, wood=0.65 — see NAME_RM_FALLBACK). CLI overrides force
        # constants if requested.
        if args.chair_roughness != 0.35:
            chair_rough = torch.full((chair_v.shape[0],), float(args.chair_roughness), device=DEVICE)
        else:
            chair_rough = torch.from_numpy(pbr["vrough"].astype(np.float32)).to(DEVICE)
        if args.chair_metallic != 0.0:
            chair_metal = torch.full((chair_v.shape[0],), float(args.chair_metallic), device=DEVICE)
        else:
            chair_metal = torch.from_numpy(pbr["vmetal"].astype(np.float32)).to(DEVICE)
        if float(args.chair_metallic_max) < 1.0:
            chair_metal = chair_metal.clamp(max=float(args.chair_metallic_max))
        obj_tex = None
        if args.object_perpixel:
            obj_tex = []
            for m in pbr["materials"]:
                obj_tex.append({
                    "base": None if m["basecolor"] is None else _tex_to_gpu(m["basecolor"]),
                    "nrm": None if m["normal"] is None else _tex_to_gpu(m["normal"]),
                    "mr": None if m.get("metalrough") is None else _tex_to_gpu(m["metalrough"]),
                    "fb": torch.tensor(m["fallback_rgb"], dtype=torch.float32, device=DEVICE),
                    "rough": float(m["roughness"]), "metal": float(m["metallic"]),
                })
            n_bc = sum(t["base"] is not None for t in obj_tex)
            n_nm = sum(t["nrm"] is not None for t in obj_tex)
            n_mr = sum(t["mr"] is not None for t in obj_tex)
            print(f"  per-pixel object shading ON: {len(obj_tex)} submesh(es), "
                  f"{n_bc} baseColor / {n_nm} normal / {n_mr} metalRough map(s)")
        motion_geo = None
        if motion is not None and motion.get("_subset"):
            mask = torch.zeros(chair_v.shape[0], dtype=torch.bool, device=DEVICE)
            for nm, a, b in pbr["obj_ranges"]:
                if nm in motion_move:
                    mask[a:b] = True
            motion_geo = {"v0": chair_v.clone(), "mask": mask}
            print(f"  motion subset: {int(mask.sum()):,} / {mask.numel():,} vertices move")
        elif motion is not None:
            # local-frame copies for the per-frame rigid transform
            motion_geo = {
                "v": torch.from_numpy((verts_local * float(args.scale)).astype(np.float32)).to(DEVICE),
                "n": torch.from_numpy(vnrms_local.astype(np.float32)).to(DEVICE),
                "t": torch.from_numpy(vtan_local.astype(np.float32)).to(DEVICE),
                "b": torch.from_numpy(vbit_local.astype(np.float32)).to(DEVICE),
                "ts": torch.from_numpy(vnrm_ts_np.astype(np.float32)).to(DEVICE),
            }
        print(f"  chair: V={chair_v.shape[0]:,} F={chair_f.shape[0]:,}  "
              f"normal-map: {'yes' if np.linalg.norm(vnrm_ts_np - np.array([0,0,1]), axis=1).max() > 0.01 else 'flat'}  "
              f"rough range=[{chair_rough.min().item():.2f},{chair_rough.max().item():.2f}]  "
              f"metal range=[{chair_metal.min().item():.2f},{chair_metal.max().item():.2f}]")

    # ---- BVHs + pre-baked visibility SH ----
    # rt_room is built either way: even with vis_sh we still need r3dg BVH
    # for chair-vertex shadow rays (chair verts aren't part of the SH bake).
    print("Building r3dg LBVH (room)…")
    rt_room = RayTracer(means_t, scales_t, quats_t)
    bvh_symm_inv = covariance_packed(scales_t, quats_t, inverse=True)

    # r3dg's trace_visibility only returns a transmittance, so it cannot answer
    # "which Gaussian does the reflection ray land on". Build a second BVH that can.
    mirror_tracer = None
    mirror_idx = None
    if args.mirror_reflect:
        from graftray.tracer.gs_mirror_trace import MirrorTracer, mirror_rays  # noqa: F401
        is_mirror = (metallic >= args.mirror_metallic_thr) & \
                    (roughness <= args.mirror_rough_thr)
        n_mirror = int(is_mirror.sum().item())
        if n_mirror == 0:
            print(f"--mirror-reflect: no Gaussian has metallic>={args.mirror_metallic_thr} "
                  f"and roughness<={args.mirror_rough_thr} "
                  f"(metallic max={metallic.max().item():.3f}, "
                  f"roughness min={roughness.min().item():.3f}) — nothing to trace. "
                  f"Note --metallic-max clamps metallic before this test.")
        else:
            mirror_idx = torch.nonzero(is_mirror, as_tuple=False).squeeze(-1).int().contiguous()
            print(f"Building mirror BVH (Warp) for {n_mirror:,} mirror Gaussians "
                  f"({100.0 * n_mirror / metallic.shape[0]:.2f}% of room)…")
            mirror_tracer = MirrorTracer(
                means_t.detach().cpu().numpy(), quats_t.detach().cpu().numpy(),
                scales_t.detach().cpu().numpy(), opa_t.detach().cpu().numpy().reshape(-1))
    vis_sh = None
    vis_sh_path = mat_dir / "visibility_sh.pt"
    if args.use_vis_sh:
        if vis_sh_path.exists():
            print(f"Loading pre-baked visibility SH ← {vis_sh_path}")
            vis_sh = torch.load(vis_sh_path, weights_only=False).float().to(DEVICE)
            assert vis_sh.shape == (means_t.shape[0], 16), f"unexpected SH shape {vis_sh.shape}"
        else:
            print(f"WARNING: --use-vis-sh requested but {vis_sh_path} missing; "
                  f"falling back to per-frame r3dg BVH trace.")
    print("Building Warp wp.Mesh (chair)…")
    chair_mesh = wp.Mesh(
        points=wp.from_torch(chair_v.contiguous(), dtype=wp.vec3),
        indices=wp.from_torch(chair_f.contiguous().view(-1), dtype=wp.int32))

    # ---- Env-light ambient occlusion (one-shot; geometry + lighting static) ----
    # Range-limited on purpose: the SH env dome IS the room seen from its centre,
    # so only LOCAL blockers (chair self, floor contact, chair over floor) may
    # occlude it — counting the walls would darken everything to black.
    env_ao_chair = None      # (V_chair, 1) in [0, 1], object + floor plane
    env_ao_chair_obj = None  # (V_chair, 1) in [0, 1], inserted meshes only
    env_ao_room = None    # (N_room, 1) in [0, 1]
    near_chair_idx = None  # room Gaussians within --env-ao-range of the chair
    chair_ambient_sh = None  # (V_chair, 9, 3) directional ambient probe
    # Also needed for static fitted lights (--vpl-json): the GI fill is ~half the
    # floor brightness there and would otherwise wash out the chair's shadow.
    if args.env_light_only or (args.vpl_json and not args.vpl_with_sweep):
        S_ao = int(args.env_ao_samples)
        rng_ao = float(args.env_ao_range)
        t0_ao = time.time()
        # Chair AO: self-occlusion (Warp BVH) + analytic floor-plane blocker.
        dirs = hemisphere_dirs(chair_n, S_ao, seed=3).reshape(-1, 3).contiguous()
        orig = (chair_v.unsqueeze(1) + chair_n.unsqueeze(1) * 5e-3) \
            .expand(-1, S_ao, -1).reshape(-1, 3).contiguous()
        max_np = np.full(orig.shape[0], rng_ao, dtype=np.float32)
        vis = chair_visibility(chair_mesh.id, orig.cpu().numpy(),
                               dirs.cpu().numpy(), max_np).squeeze(-1)
        # Ray/plane hit against y = floor_y. Testing t > 0 (instead of the old
        # dirs_y > 0, which assumed the +Y-DOWN convention) makes this work for
        # --no-flip-y Y-UP scenes too, where the floor is at -Y and the blocker
        # was silently inert.
        floor_y_ = float(args.floor_y) if not args.glb_json else float(
            min(sp.get("floor_y", 0.0) for sp in specs))
        d_y = torch.where(dirs[:, 1].abs() < 1e-6,
                          torch.full_like(dirs[:, 1], 1e-6), dirs[:, 1])
        t_floor = (floor_y_ - orig[:, 1]) / d_y
        floor_block = (dirs[:, 1].abs() > 1e-4) & (t_floor > 0) & (t_floor < rng_ao)
        # OBJECT-ONLY occlusion, before the floor plane is folded in. The
        # per-vertex ambient gather below marches a voxel grid built from the
        # ROOM's gaussians, so the floor is already an occluder there -- folding
        # the analytic floor plane in again would double-count it. What that
        # gather has no idea about is the other INSERTED meshes, which is why a
        # bouquet standing on the table cast nothing onto it: the tabletop saw
        # the full hemisphere as if the bouquet were not there.
        env_ao_chair_obj = vis.view(chair_v.shape[0], S_ao).mean(dim=1, keepdim=True)
        vis = vis * (~floor_block).float()
        env_ao_chair = vis.view(chair_v.shape[0], S_ao).mean(dim=1, keepdim=True)
        # Room AO: only Gaussians near the chair can be shadowed by it (contact
        # shadow on the floor); everything else keeps AO = 1.
        # One box around ALL inserts spans the whole room once the objects are
        # spread out -- it selected 1.67 M of 2.05 M Gaussians here, so the AO
        # term dimmed walls no insert can reach and showed up as a global 8%
        # darkening in the modulation map. Union the PER-OBJECT boxes instead.
        _boxes = ([(chair_v[a:b].min(dim=0).values - rng_ao,
                    chair_v[a:b].max(dim=0).values + rng_ao)
                   for _, a, b in pbr["obj_ranges"]]
                  if (pbr is not None and pbr.get("obj_ranges"))
                  else [(chair_v.min(dim=0).values - rng_ao,
                         chair_v.max(dim=0).values + rng_ao)])
        _sel = torch.zeros(means_t.shape[0], dtype=torch.bool, device=DEVICE)
        for _lo, _hi in _boxes:
            _sel |= ((means_t >= _lo) & (means_t <= _hi)).all(dim=1)
        near_idx = _sel.nonzero(as_tuple=True)[0]
        print(f"  room-AO scope: {near_idx.numel():,} / {means_t.shape[0]:,} "
              f"Gaussians ({near_idx.numel() / means_t.shape[0] * 100:.1f}%) "
              f"from {len(_boxes)} per-object box(es)")
        near_chair_idx = near_idx   # kept for the direct/ambient balance report
        env_ao_room = torch.ones((means_t.shape[0], 1), device=DEVICE)
        if near_idx.numel():
            # Flip each room normal toward the object that can actually shadow
            # it. With --glb-json the objects are spread over the whole room,
            # so one global centroid points half the floor the wrong way; use
            # the NEAREST object's centroid instead (one centroid per glb).
            if pbr is not None and pbr.get("obj_ranges"):
                ctrs = torch.stack([chair_v[a:b].mean(dim=0)
                                    for _, a, b in pbr["obj_ranges"]], 0)   # (K,3)
            else:
                ctrs = chair_v.mean(dim=0, keepdim=True)
            near_pos = means_t[near_idx]
            nearest = torch.cdist(near_pos, ctrs).argmin(dim=1)             # (M,)
            ctr_chair = ctrs[nearest]                                       # (M,3)
            nrm = normals_room[near_idx]
            flip = ((ctr_chair - near_pos) * nrm).sum(-1, keepdim=True) < 0
            nrm = torch.where(flip, -nrm, nrm)        # face the chair, not the void
            dirs = hemisphere_dirs(nrm, S_ao, seed=5).reshape(-1, 3).contiguous()
            orig = (means_t[near_idx].unsqueeze(1) + nrm.unsqueeze(1) * 1e-2) \
                .expand(-1, S_ao, -1).reshape(-1, 3).contiguous()
            vis_parts = []
            for s in range(0, orig.shape[0], 4_000_000):
                e = min(orig.shape[0], s + 4_000_000)
                max_np = np.full(e - s, rng_ao, dtype=np.float32)
                vis_parts.append(chair_visibility(
                    chair_mesh.id, orig[s:e].cpu().numpy(),
                    dirs[s:e].cpu().numpy(), max_np).squeeze(-1))
            vis = torch.cat(vis_parts)
            env_ao_room[near_idx] = vis.view(near_idx.numel(), S_ao).mean(dim=1, keepdim=True)
        # NOTE: tried modulating env_ao_room by the visibility-SH DC term for
        # room self-AO — rejected. The bake measures escape-to-infinity (tiny
        # everywhere indoors → global crush) and its per-Gaussian MC variance
        # shows up as salt-and-pepper mottling. Contact AO above is enough.
        print(f"  env AO ready in {time.time() - t0_ao:.1f}s  "
              f"(chair mean {env_ao_chair.mean().item():.3f}, "
              f"object-only {env_ao_chair_obj.mean().item():.3f}, "
              f"{near_idx.numel():,} near-chair room Gaussians, "
              f"room min {env_ao_room.min().item():.3f})")

    # Per-vertex chair indirect (one-shot precompute; chair is static across sweep)
    chair_ambient_pv = None
    chair_spec_L0 = chair_spec_L1 = chair_diffuse_bvh = None
    if args.chair_indirect_mode == "per-vertex" and not args.env_light_only \
            and not args.emitter_light_only:
        print("Precomputing per-vertex chair indirect (path-traced incoming "
              "radiance from room geometry)...")
        t_chair_ind = time.time()
        _amb_kwargs = dict(
            env_sh_path=mat_dir / "env_sh.npy",
            ply_path=Path(args.ply),
            n_samples=args.chair_indirect_samples,
            grid_res=args.chair_indirect_grid_res,
            max_steps=args.chair_indirect_max_steps,
            ambient_source=args.chair_ambient_source,
            colors_dc=colors_dc_t,
            project_sh=args.chair_ambient_sh,
            ambient_emitters=args.chair_ambient_emitters,
        )
        if motion is not None:
            motion_sampler = precompute_chair_indirect_per_vertex(
                chair_v, chair_n,
                means_t, scales_t, opa_t, normals_room,
                albedo_lin, roughness, metallic, emission_t,
                return_sampler=True, **_amb_kwargs)
            chair_incoming_pv = motion_sampler(chair_v, chair_n, 8)
        else:
            chair_incoming_pv = precompute_chair_indirect_per_vertex(
                chair_v, chair_n,
                means_t, scales_t, opa_t, normals_room,
                albedo_lin, roughness, metallic, emission_t,
                **_amb_kwargs)
        if spec_L0 is not None or args.chair_env_specular:
            # The room's cache is indexed by gaussian, so the chair cannot read
            # it; trace the same estimator from its vertices instead. One pass
            # per placement, ~7M rays, a couple of seconds.
            from graftray.tracer.gs_bake_specular import bake_points
            # c2w is resolved well before cam_pos_t is packed; the bake runs
            # once here, before the frame loop, so it uses the fixed camera.
            _cam = torch.from_numpy(c2w[:3, 3].copy()).to(DEVICE)
            _v = _cam.view(1, 3) - chair_v
            _v = (_v / _v.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            _src = src_slf_lin if 'src_slf_lin' in dir() else None
            if _src is None:
                _rgb = (colors_dc_t * 0.2820948 + 0.5).clamp(0, 1)
                _src = srgb_to_linear(_rgb)
                _em = emission_t.max(dim=-1).values > 0
                _src = torch.where(_em.unsqueeze(-1), emission_t, _src)
            _L0, _L1, _, _Ld = bake_points(
                chair_v.detach().cpu().numpy(), chair_n.detach().cpu().numpy(),
                _v.detach().cpu().numpy(), xyz, quats, scales, opa,
                _src.detach().cpu().numpy(), samples=args.chair_indirect_samples)
            chair_spec_L0 = _L0.to(DEVICE)
            chair_spec_L1 = _L1.to(DEVICE)
            chair_diffuse_bvh = _Ld.to(DEVICE)                    # (V,3) irradiance
            print(f"  chair specular indirect: {tuple(chair_spec_L0.shape)} "
                  f"({args.chair_indirect_samples} samples x 6 levels)")
            print(f"  chair diffuse indirect (BVH): mean "
                  f"{chair_diffuse_bvh.mean(0).cpu().numpy().round(4)}")

        if args.chair_ambient_sh:
            chair_ambient_sh = chair_incoming_pv                  # (V, 9, 3)
            # DC-only equivalent of the scalar path, for the balance report
            chair_ambient_pv = (chair_ambient_sh[:, 0, :] * 0.282095
                                * chair_albedo
                                * (1 - chair_metal).unsqueeze(-1))
        else:
            chair_ambient_pv = (chair_incoming_pv
                                * chair_albedo
                                * (1 - chair_metal).unsqueeze(-1))
        print(f"  per-vertex chair ambient ready in {time.time() - t_chair_ind:.1f}s")
        print(f"  [ambient audit] incoming {chair_incoming_pv.mean().item():.4f}"
              f"  albedo {chair_albedo.mean().item():.4f}"
              f"  (1-metal) {(1 - chair_metal).mean().item():.4f}"
              f"  -> chair_ambient_pv {chair_ambient_pv.mean().item():.4f}")

    # ---- shared constants ----
    cam_pos_t = torch.from_numpy(c2w[:3, 3]).to(DEVICE)
    light_color_t = torch.tensor(args.light_color, dtype=torch.float32, device=DEVICE)

    # ---- disco-ball rig ----------------------------------------------------
    # dirs0: one unit vector per facet, spread by a Fibonacci lattice.
    # cols:  evenly spaced hues at --disco-sat, so the beams read as separate
    #        colours rather than as one tinted wash.
    # The rig spins about an axis tilted off vertical; per frame we rotate the
    # facet directions, never the receivers, so the gate below is a single
    # (N, F) x (F, 3) contraction.
    disco_dirs0 = disco_cols = disco_axis = None
    if args.disco_ball:
        import colorsys
        Fd = max(1, int(args.disco_facets))
        idx = np.arange(Fd) + 0.5
        zz = 1.0 - 2.0 * idx / Fd
        rr = np.sqrt(np.clip(1.0 - zz * zz, 0.0, 1.0))
        ph = np.pi * (1.0 + 5.0 ** 0.5) * idx
        disco_dirs0 = torch.from_numpy(np.stack(
            [rr * np.cos(ph), zz, rr * np.sin(ph)], 1).astype(np.float32)).to(DEVICE)
        if args.disco_colors:
            pal = np.asarray(args.disco_colors, dtype=np.float32)
            if pal.size % 3:
                sys.exit("--disco-colors needs a multiple of 3 values (R G B ...)")
            pal = pal.reshape(-1, 3)
            # Cycle with a stride coprime to the palette length so adjacent
            # facets on the lattice do not all come out the same colour.
            cols_np = pal[(np.arange(Fd) * 1) % len(pal)]
        else:
            hue = (idx / Fd + 0.37 * idx) % 1.0    # scrambled so neighbours differ
            cols_np = np.array([colorsys.hsv_to_rgb(float(h), float(args.disco_sat), 1.0)
                                for h in hue], dtype=np.float32)
        disco_cols = torch.from_numpy(cols_np).to(DEVICE)
        tl = math.radians(float(args.disco_tilt_deg))
        disco_axis = torch.tensor([math.sin(tl), math.cos(tl), 0.0],
                                  dtype=torch.float32, device=DEVICE)
        disco_axis = disco_axis / disco_axis.norm()
        print(f"DISCO BALL: {Fd} beams, {args.disco_cone_deg:.1f} deg half-angle, "
              f"{args.disco_turns:g} turn(s) over the clip, axis tilt "
              f"{args.disco_tilt_deg:g} deg")

    def disco_rotate(theta: float) -> torch.Tensor:
        """Facet directions after spinning the ball by `theta` radians (Rodrigues)."""
        k = disco_axis
        c, s_ = math.cos(theta), math.sin(theta)
        kx = torch.tensor([[0.0, -k[2], k[1]],
                           [k[2], 0.0, -k[0]],
                           [-k[1], k[0], 0.0]], device=DEVICE)
        R = (torch.eye(3, device=DEVICE) + s_ * kx
             + (1.0 - c) * (kx @ kx))
        return disco_dirs0 @ R.T

    def disco_gate(pts: torch.Tensor, origin: torch.Tensor,
                   dirs: torch.Tensor) -> torch.Tensor:
        """Per-receiver light colour: which beam(s) it sits in, and in what hue.

        Returns (N, 3) to MULTIPLY into a white point-light shading result. The
        cones are narrow and disjoint, so this is ~0 for most receivers and one
        saturated colour inside a spot; the smoothstep rim keeps the ellipse
        edge from aliasing on a 2 M-splat wall.
        """
        w = pts - origin.view(1, 3)
        w = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        c = w @ dirs.T                                            # (N, F)
        a_out = math.radians(float(args.disco_cone_deg))
        a_in = a_out * (1.0 - float(args.disco_soft))
        co, ci = math.cos(a_out), math.cos(a_in)
        m = ((c - co) / max(ci - co, 1e-6)).clamp(0.0, 1.0)
        m = m * m * (3.0 - 2.0 * m)
        return m @ disco_cols                                     # (N, 3)
    viewmat_t = torch.from_numpy(w2c).to(DEVICE).unsqueeze(0)
    K_t = torch.from_numpy(K).to(DEVICE).unsqueeze(0)
    S_sh = int(args.shadow_samples)
    eps = 1e-3

    # Per-frame light-position marker (matches relight_moving_light): a tiny
    # bright amber core Gaussian + a soft warm halo, appended to the gsplat
    # rasterise call. Identity quat / isotropic scale, full opacity for the
    # core, low opacity for the halo.
    marker_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE).unsqueeze(0)
    marker_core_scale = torch.full((1, 3), float(args.marker_core_radius), device=DEVICE)
    marker_halo_scale = torch.full((1, 3), float(args.marker_halo_radius), device=DEVICE)
    marker_core_opa = torch.tensor([float(args.marker_core_opacity)], device=DEVICE)
    marker_halo_opa = torch.tensor(
        [0.0 if args.no_marker_halo else float(args.marker_halo_opacity)], device=DEVICE)
    marker_rgb = list(args.marker_color)
    marker_core_color = torch.tensor([marker_rgb], dtype=torch.float32, device=DEVICE)
    # Halo: same tint as core. Don't bias toward white — that made the legacy
    # halo read as a glow when the core was already bright.
    marker_halo_color = torch.tensor([marker_rgb], dtype=torch.float32, device=DEVICE)

    denoiser = OidnDenoiser() if args.denoise else None
    if denoiser is not None:
        print("  OIDN denoiser ON (RT filter, color-only)")

    # ---- Emitter-as-area-light precompute (one-shot; lights + camera static) ----
    # Monte-Carlo over the emitter Gaussians: draw K samples with probability
    # proportional to flux w_g = luminance(emission) * opacity * ellipse area,
    # shade Cook-Torrance per sample with light_color = chromaticity and
    # light_power = emitter_power * Σw / K (importance-sampling estimator).
    # Shadows per sample come from the chair mesh BVH only (cast + self) —
    # room-geometry blocking is skipped because rays toward an emitter would be
    # blocked by the emitter's own Gaussians sitting in the scene.
    emitter_room_direct = None   # (N_room, 3)
    emitter_room_direct_noobj = None   # same, with the object removed (--residual-add)
    gs_residual = None                 # (N_room, 3) frozen additive differential
    gs_gain = None                     # (N_room, 3) frozen multiplicative gain
    gather_bounce = None               # (N_room, 3) radiance picked up off the insert
    gather_block = None                # (N_room, 1) fraction of hemisphere it covers
    gs_trained_lin = None              # (N_room, 3) the 3DGS's own linear colour
    shaded_noobj_ref = None            # (N_room, 3) our shading with no object
    sh_deg_room = int(np.sqrt(colors_sh.shape[1]) - 1) if colors_sh.ndim == 3 else 0
    emitter_chair_direct = None  # (V_chair, 3)
    # (pos, colour, power, per-vertex visibility, r2_min, light_normal) for every
    # static sample, so the per-pixel path can re-evaluate the same lights on
    # pixel geometry instead of interpolating a vertex-shaded result.
    static_chair_samples = []
    rect_sweep = None            # moving fitted area light (vpl-rect-sweep)
    static_lights = None         # list of (pos_t, color_t, power)
    if args.vpl_rect_sweep and not args.vpl_json:
        # standalone small handheld area light (fitted light NOT used)
        hu, hv = args.rect_sweep_size
        rect_sweep = {
            "u": torch.tensor([1.0, 0.0, 0.0], device=DEVICE),
            "v": torch.tensor([0.0, 0.0, 1.0], device=DEVICE),   # horizontal panel
            "hs": [float(hu), float(hv)],
            "I": (torch.tensor(args.light_color, dtype=torch.float32, device=DEVICE)
                  * float(args.light_power)),
            "tex": None, "r2m": 0.35 ** 2}
        print(f"Standalone small area light: {2*hu:.2f}x{2*hv:.2f} m, "
              f"I={args.light_power}")
    r2_min_static = 1e-4         # raised for gs lights (instant-radiosity clamp)
    if args.vpl_json:
        spec = json.load(open(args.vpl_json))
        # the fit renders GI as indirect_scale · indirect · albedo · (1-metal);
        # without the learned per-channel scale the relit room comes out dim/warm.
        isc = spec.get("indirect_scale")
        if isc is not None and float(indirect_t.abs().sum()) > 0:
            indirect_t = indirect_t * torch.tensor(isc, dtype=torch.float32,
                                                   device=DEVICE)
            print(f"  indirect_t scaled by fitted indirect_scale "
                  f"{[round(float(x), 2) for x in isc]}")
        static_lights = []
        rect_sweep = None
        if spec.get("type") in ("rect", "portal"):
            c_r = torch.tensor(spec["center"], dtype=torch.float32, device=DEVICE)
            u_r = torch.tensor(spec["u"], dtype=torch.float32, device=DEVICE)
            v_r = torch.tensor(spec["v"], dtype=torch.float32, device=DEVICE)
            hs_r = spec["half_size"]
            I_r = torch.tensor(spec["intensity_rgb_linear_total"],
                               dtype=torch.float32, device=DEVICE)
            if args.vpl_rect_sweep:
                tex0 = spec.get("texture_rgb_linear")
                rect_sweep = {
                    "u": u_r, "v": v_r, "hs": hs_r, "I": I_r,
                    "tex": (torch.tensor(tex0, dtype=torch.float32, device=DEVICE)
                            .permute(2, 0, 1).unsqueeze(0) if tex0 else None)}
                # --vpl-with-sweep keeps the fitted static light(s) as base
                # lighting; the moving panel is ADDED on top of them.
                if not args.vpl_with_sweep:
                    static_lights = None
                print(f"VPL rect-sweep: fitted area light "
                      f"({hs_r[0]:.2f}x{hs_r[1]:.2f} m) rides the light path"
                      + (" on top of the static fitted light(s)"
                         if args.vpl_with_sweep else ""))
            M_r = 0 if static_lights is None else 64
            gen_r = torch.Generator(device=DEVICE).manual_seed(11)
            ab = torch.rand(max(M_r, 1), 2, generator=gen_r, device=DEVICE) * 2 - 1
            ln_p = (torch.tensor(spec["normal"], dtype=torch.float32, device=DEVICE)
                    if spec.get("type") == "portal" else None)
            if spec.get("type") == "portal":
                r2_min_static = max(float(spec.get("min_dist", 0.0)) ** 2, 1e-4)
            tex = spec.get("texture_rgb_linear")
            if tex is not None:
                # spatially-varying intensity: bilinear lookup per sample
                tex_t = torch.tensor(tex, dtype=torch.float32, device=DEVICE) \
                    .permute(2, 0, 1).unsqueeze(0)                        # (1,3,R,R)
                I_tex = torch.nn.functional.grid_sample(
                    tex_t, ab.view(1, -1, 1, 2),
                    mode="bilinear", align_corners=True)[0, :, :, 0].T    # (M,3)
            # portal: sample every VLM-grounded window plane like the fit did
            # (M_r samples per window, shared local-uv texture, weight 1/P total);
            # the top-level mean plane sits on the WALL BETWEEN the windows and
            # would cast shadows from the wrong place.
            wins = spec.get("windows") if spec.get("type") == "portal" else None
            if not wins:
                wins = [{"center": spec["center"], "u": spec["u"], "v": spec["v"],
                         "normal": spec.get("normal"), "half_size": hs_r}]
            P_tot = M_r * len(wins)
            for w_i_ in (wins if M_r else []):
                cw = torch.tensor(w_i_["center"], dtype=torch.float32, device=DEVICE)
                uw = torch.tensor(w_i_["u"], dtype=torch.float32, device=DEVICE)
                vw = torch.tensor(w_i_["v"], dtype=torch.float32, device=DEVICE)
                nw = (torch.tensor(w_i_["normal"], dtype=torch.float32, device=DEVICE)
                      if w_i_.get("normal") is not None else ln_p)
                hsw = w_i_["half_size"]
                # radius of the window patch each sample stands for:
                # sqrt(area / M) / 2, used to widen its specular lobe.
                _patch_r = math.sqrt(
                    (4.0 * hsw[0] * hsw[1]) / max(M_r, 1)) * 0.5
                # a free-param fit gives every rect its own total intensity;
                # the shared texture cannot represent two rects with different
                # L_e * A, so prefer the per-window field when it is present
                # (and then the MC weight is 1/M_r, not 1/P_tot).
                I_w = w_i_.get("intensity_rgb_linear_total")
                I_wt = (torch.tensor(I_w, dtype=torch.float32, device=DEVICE)
                        if I_w is not None else None)
                w_j = (1.0 / M_r) if I_wt is not None else (1.0 / P_tot)
                for j in range(M_r):
                    p = cw + ab[j, 0] * hsw[0] * uw + ab[j, 1] * hsw[1] * vw
                    static_lights.append(
                        (p, I_wt if I_wt is not None
                            else (I_tex[j] if tex is not None else I_r),
                         w_j, nw, _patch_r))
            if spec.get("type") == "portal" and spec.get("sun_dir") \
                    and static_lights is not None:
                d_sun = torch.tensor(spec["sun_dir"], dtype=torch.float32, device=DEVICE)
                I_sun = torch.tensor(spec["sun_intensity_rgb"], dtype=torch.float32,
                                     device=DEVICE) * (50.0 ** 2)
                static_lights.append((c_r - d_sun * 50.0, I_sun, 1.0, None, None))
            # interior emissive Gaussians (portal+gs hybrid): importance-sample
            ie = spec.get("interior_emission_pt")
            if ie and static_lights is not None:
                em_i = torch.load(Path(args.vpl_json).parent / ie,
                                  weights_only=False).float().to(DEVICE)
                w_i = em_i.sum(dim=1)
                K_i = int(args.emitter_samples)
                gi = torch.Generator(device=DEVICE).manual_seed(11)
                samp_i = torch.multinomial(w_i, K_i, replacement=True, generator=gi)
                Wsum = float(w_i.sum().item())
                for g in samp_i.tolist():
                    static_lights.append((
                        means_t[g], em_i[g] / w_i[g].clamp_min(1e-12) * Wsum / K_i,
                        1.0, normals_room[g], None))
                print(f"VPL-JSON (portal+gs): {int((w_i > 0).sum())} interior "
                      f"emitters, {K_i} samples")
        elif spec.get("type") == "gs":
            # emissive Gaussians: importance-sample the fitted per-Gaussian
            # intensities (absolute units — opacity/area already folded in)
            em_gs = torch.load(Path(args.vpl_json).parent / spec["emission_pt"],
                               weights_only=False).float().to(DEVICE)     # (N,3)
            w_gs = em_gs.sum(dim=1)
            K_gs = int(args.emitter_samples)
            gen_g = torch.Generator(device=DEVICE).manual_seed(7)
            samp_g = torch.multinomial(w_gs, K_gs, replacement=True, generator=gen_g)
            W_sum = float(w_gs.sum().item())
            r2_min_static = max(float(spec.get("min_dist", 0.0)) ** 2, 1e-4)
            disk_gs = bool(spec.get("disk", False))
            for g in samp_g.tolist():
                static_lights.append((
                    means_t[g], em_gs[g] / w_gs[g].clamp_min(1e-12) * W_sum / K_gs,
                    1.0, normals_room[g] if disk_gs else None, None))
            print(f"VPL-JSON (gs): {int((w_gs > 0).sum())} emissive Gaussians, "
                  f"{K_gs} samples")
        elif "lights" in spec:
            for l in spec["lights"]:
                static_lights.append((
                    torch.tensor(l["position"], dtype=torch.float32, device=DEVICE),
                    torch.tensor(l["intensity_rgb_linear"], dtype=torch.float32, device=DEVICE),
                    1.0, None, None))
        else:  # legacy single-light format
            static_lights.append((
                torch.tensor(spec["position"], dtype=torch.float32, device=DEVICE),
                torch.tensor(spec["intensity_rgb_linear"], dtype=torch.float32, device=DEVICE),
                1.0, None, None))
        if static_lights is not None:
            print(f"VPL-JSON: {len(static_lights)} static light sample(s) from {args.vpl_json}")
    if args.emitter_light_only or static_lights is not None:
        if static_lights is None:
            em_path = Path(args.emitter_pt) if args.emitter_pt else (mat_dir / "emission.pt")
            if not em_path.exists():
                sys.exit(f"--emitter-light-only needs {em_path}")
            em = torch.load(em_path, weights_only=False).float().to(DEVICE)
            mask_p = em_path.parent / "emitter_mask.pt"
            if mask_p.exists() and not args.no_emitter_mask:
                em = em * torch.load(mask_p, weights_only=False).to(DEVICE).unsqueeze(1)
                print(f"EMITTER-LIGHT-ONLY: {em_path} masked by {mask_p.name}")
            lum = em.max(dim=1).values
            s_sorted = scales_t.sort(dim=1).values
            area = math.pi * s_sorted[:, 1] * s_sorted[:, 2]      # two largest axes
            w = lum * opa_t * area
            n_emit = int((w > 0).sum())
            if n_emit == 0:
                sys.exit("--emitter-light-only: no Gaussians with positive emission flux")
            K_em = int(args.emitter_samples)
            gen = torch.Generator(device=DEVICE).manual_seed(7)
            samp = torch.multinomial(w, K_em, replacement=True, generator=gen)
            P_k = float(args.emitter_power) * float(w.sum().item()) / K_em
            print(f"EMITTER-LIGHT-ONLY: {n_emit:,} emitters, {K_em} samples, "
                  f"per-sample power {P_k:.3f}")
            static_lights = [(means_t[int(g)],
                              em[int(g)] / lum[int(g)].clamp_min(1e-6), P_k, None)
                             for g in samp]
        t0_em = time.time()
        room_occ = None
        if args.vpl_room_shadows:
            # room bbox: distant lights (the sun) only count occluders until
            # the shadow ray exits the room. Needed by both visibility backends.
            blo_o = torch.tensor(np.percentile(xyz[opa > 0.3], 3, axis=0) - 0.3,
                                 dtype=torch.float32, device=DEVICE)
            bhi_o = torch.tensor(np.percentile(xyz[opa > 0.3], 97, axis=0) + 0.3,
                                 dtype=torch.float32, device=DEVICE)
        if args.vpl_room_shadows and args.room_occ_mesh:
            # Binary mesh visibility instead of gaussian transmittance. The
            # gaussian version attenuates every shadow ray through the fuzz of
            # nearby splats, and each receiver sees a different partial
            # transmittance -- that is the mottled dark clouds on the wardrobe
            # in the direct channel, and it does not average away with more
            # emitter samples because it is the medium, not the sampling.
            # IIF's renders are clean here precisely because its visibility is
            # traced against the proxy mesh; use the same mesh.
            import trimesh as _tm
            _pm = _tm.load(args.room_occ_mesh, force='mesh')
            _pm_v = torch.from_numpy(np.asarray(_pm.vertices, np.float32)).to(DEVICE)
            _pm_f = torch.from_numpy(np.asarray(_pm.faces, np.int32)).to(DEVICE)
            _pm_mesh = wp.Mesh(
                points=wp.from_torch(_pm_v.contiguous(), dtype=wp.vec3),
                indices=wp.from_torch(_pm_f.contiguous().view(-1), dtype=wp.int32))

            class _MeshOcc:
                # keep GaussianOcclusion's interface so both call sites below
                # stay unchanged; origins get a slightly larger epsilon because
                # gaussian centres sit within ~1 voxel of the proxy surface.
                def visibility(self, origins_t, dirs_t, max_ts_t):
                    v = chair_visibility(
                        _pm_mesh.id,
                        (origins_t + dirs_t * 0.02).detach().cpu().numpy(),
                        dirs_t.detach().cpu().numpy(),
                        (max_ts_t - 0.02).clamp_min(0.0).detach().cpu().numpy())
                    return v.squeeze(-1)
            room_occ = _MeshOcc()
            print(f"  room shadows: proxy mesh {len(_pm_v):,}v/{len(_pm_f):,}f "
                  f"(binary visibility)")
        elif args.vpl_room_shadows:
            from graftray.tracer.gs_path_tracer_bvh import GaussianOcclusion
            opa_occ = opa.copy()
            if args.emitter_pt and Path(args.emitter_pt).exists():
                em_m = torch.load(args.emitter_pt, weights_only=False).float()
                opa_occ[(em_m.max(dim=1).values > 0).numpy()] = 0.0
                print("  room shadows: emitter Gaussians made transparent")
            room_occ = GaussianOcclusion(xyz, quats, scales, opa_occ)
        emitter_room_direct = torch.zeros_like(albedo_lin)
        emitter_room_direct_noobj = (torch.zeros_like(albedo_lin)
                                     if args.residual_add else None)
        emitter_chair_direct = torch.zeros((chair_v.shape[0], 3), device=DEVICE)
        eps_em = 1e-3
        motion_cache = [] if motion is not None else None   # (d_room*vis_r).half() per light
        motion_lights = [] if motion is not None else None
        _sd_acc = torch.zeros_like(albedo_lin) if args.export_solve_buffers else None
        _fs_acc = torch.zeros_like(albedo_lin) if args.export_solve_buffers else None
        _ones3 = torch.ones_like(albedo_lin)
        for _li in static_lights:
            lp, lc, P_k, ln = _li[0], _li[1], _li[2], _li[3]
            patch_r = _li[4] if len(_li) > 4 else None
            _visr = None
            # angular radius of the patch as seen from each receiver ->
            # GGX alpha floor. Distance-dependent, so it is a tensor.
            rf = 0.0
            if patch_r is not None and args.vpl_lobe_widen:
                _d = (lp.view(1, 3) - means_t).norm(dim=-1, keepdim=True)
                rf = (patch_r / _d.clamp_min(1e-3)).clamp(0.0, 1.0)
            # room receivers: chair casts the shadow
            d_room = shade_point_light_pbr(
                means_t, normals_room, albedo_lin, roughness, metallic,
                cam_pos_t, lp, lc, P_k, r2_min=r2_min_static, light_normal=ln, rough_floor=rf)
            L_vec = lp.view(1, 3) - means_t
            L_dist = L_vec.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            L_dir = L_vec / L_dist
            vis_c = chair_visibility(
                chair_mesh.id,
                (means_t + L_dir * eps_em).detach().cpu().numpy(),
                L_dir.detach().cpu().numpy(),
                L_dist.squeeze(-1).detach().cpu().numpy())
            if room_occ is not None:
                Lv_o = lp.view(1, 3) - means_t
                Ld_o = Lv_o.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                Ldir_o = Lv_o / Ld_o
                # distant lights (e.g. the sun, 50 m away): occluders only
                # count until the ray exits the room bbox
                t1 = (blo_o[None] - means_t) / torch.where(
                    Ldir_o.abs() < 1e-6, torch.full_like(Ldir_o, 1e-6), Ldir_o)
                t2 = (bhi_o[None] - means_t) / torch.where(
                    Ldir_o.abs() < 1e-6, torch.full_like(Ldir_o, 1e-6), Ldir_o)
                t_exit = torch.maximum(t1, t2).min(dim=1).values
                max_o = torch.minimum(Ld_o.squeeze(-1) - 0.06,
                                      t_exit + 0.1).clamp_min(0.0)
                vis_r = room_occ.visibility(
                    means_t + Ldir_o * 0.03, Ldir_o, max_o).unsqueeze(-1)
                d_room = d_room * vis_r
                _visr = vis_r
            if _sd_acc is not None:
                # same light, same occlusion, but with albedo := 1 and := 0.
                # d(a=1) - d(a=0) is the pure diffuse shading (albedo's linear
                # coefficient); d(a=0) is the dielectric specular (F0=0.04, and
                # metallic is capped at 0.05 so its albedo coupling is noise).
                _d1 = shade_point_light_pbr(
                    means_t, normals_room, _ones3, roughness, metallic,
                    cam_pos_t, lp, lc, P_k, r2_min=r2_min_static,
                    light_normal=ln, rough_floor=rf)
                _d0 = shade_point_light_pbr(
                    means_t, normals_room, torch.zeros_like(albedo_lin),
                    roughness, metallic,
                    cam_pos_t, lp, lc, P_k, r2_min=r2_min_static,
                    light_normal=ln, rough_floor=rf)
                if _visr is not None:
                    _d1 = _d1 * _visr; _d0 = _d0 * _visr
                _sd_acc += _d1 - _d0
                _fs_acc += _d0
            if motion is not None:
                # room-side radiance x room occlusion is STATIC while the chair
                # moves -- cache it per light; the chair's cut (vis_c) is
                # re-traced every frame against the refit BVH.
                dv = d_room                     # room occlusion already folded in above
                motion_cache.append(dv.half())
                motion_lights.append((lp, lc, P_k, ln))
                emitter_room_direct += dv                    # = no-object sum
                if emitter_room_direct_noobj is not None:
                    emitter_room_direct_noobj += dv
                continue
            emitter_room_direct += d_room * vis_c
            if emitter_room_direct_noobj is not None:
                emitter_room_direct_noobj += d_room          # same light, no object
            # chair receivers: self-shadow
            d_chair = shade_point_light_pbr(
                chair_v, chair_n, chair_albedo, chair_rough, chair_metal,
                cam_pos_t, lp, lc, P_k, r2_min=r2_min_static, light_normal=ln)
            Lc_vec = lp.view(1, 3) - chair_v
            Lc_dist = Lc_vec.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            Lc_dir = Lc_vec / Lc_dist
            vis_s = chair_visibility(
                chair_mesh.id,
                (chair_v + chair_n * 5e-3).detach().cpu().numpy(),
                Lc_dir.detach().cpu().numpy(),
                Lc_dist.squeeze(-1).detach().cpu().numpy())
            if room_occ is not None:
                Lvc_o = lp.view(1, 3) - chair_v
                Ldc_o = Lvc_o.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                Ldirc_o = Lvc_o / Ldc_o
                t1c = (blo_o[None] - chair_v) / torch.where(
                    Ldirc_o.abs() < 1e-6, torch.full_like(Ldirc_o, 1e-6), Ldirc_o)
                t2c = (bhi_o[None] - chair_v) / torch.where(
                    Ldirc_o.abs() < 1e-6, torch.full_like(Ldirc_o, 1e-6), Ldirc_o)
                t_exitc = torch.maximum(t1c, t2c).min(dim=1).values
                max_oc = torch.minimum(Ldc_o.squeeze(-1) - 0.06,
                                       t_exitc + 0.1).clamp_min(0.0)
                vis_rc = room_occ.visibility(
                    chair_v + Ldirc_o * 0.03, Ldirc_o, max_oc).unsqueeze(-1)
                d_chair = d_chair * vis_rc
            emitter_chair_direct += d_chair * vis_s
            static_chair_samples.append(
                (lp, lc, P_k, vis_s * (vis_rc if room_occ is not None else 1.0),
                 r2_min_static, ln))
        print(f"  emitter lighting ready in {time.time() - t0_em:.1f}s  "
              f"(room mean {emitter_room_direct.mean().item():.4f}, "
              f"chair mean {emitter_chair_direct.mean().item():.4f})")
        if _sd_acc is not None:
            if args.spec_le_obs > 0:
                _rgb_obs = (colors_dc_t * 0.2820948 + 0.5).clamp(0, 1)
                _C = srgb_to_linear(_rgb_obs)
                _cap = args.spec_le_obs * _C
                _over = (_fs_acc > _cap)
                print(f"  spec cap beta={args.spec_le_obs}: {int(_over.any(-1).sum()):,} "
                      f"Gaussians had specular above {args.spec_le_obs}x the "
                      f"observed radiance (these are what solved to a negative "
                      f"-- i.e. black -- albedo)")
                _fs_acc = torch.minimum(_fs_acc, _cap)
            _sd_full = _sd_acc + indirect_t * (1.0 - metallic).unsqueeze(-1)
            torch.save({"Sd": _sd_full.detach().cpu(),
                        "Sd_direct": _sd_acc.detach().cpu(),
                        "fs": _fs_acc.detach().cpu()},
                       args.export_solve_buffers)
            print(f"  solve buffers -> {args.export_solve_buffers}  "
                  f"Sd mean {_sd_full.mean().item():.4f} "
                  f"(direct {_sd_acc.mean().item():.4f}) "
                  f"fs mean {_fs_acc.mean().item():.5f}")
        if args.residual_add:
            # The room's radiance with NO object: same lights, no cast shadow, no
            # AO on the GI fill. Whatever this misses versus the appearance the
            # 3DGS was trained to produce is exactly our model error, and it is
            # the same error the with-object render carries -- so freezing it as
            # an additive per-Gaussian term cancels it out of the final image.
            _E_noobj = indirect_t
            _L_noobj = emitter_room_direct_noobj + emission_t
            _shaded_noobj = _L_noobj + _E_noobj * albedo_lin \
                * (1.0 - metallic).unsqueeze(-1)
            if spec_L0 is not None:
                _r = roughness.clamp(0.02, 1.0)
                _m = metallic.clamp(0.0, 1.0).unsqueeze(-1)
                _ks = 0.04 * (1 - _m) + albedo_lin * _m
                _shaded_noobj = _shaded_noobj + _ks * _lerp_spec(spec_L0, _r) \
                    + _lerp_spec(spec_L1, _r)
            # what the splats were trained to emit (SH DC -> linear)
            _gs_rgb = srgb_to_linear((colors_dc_t * 0.2820948 + 0.5).clamp(0, 1))
            gs_trained_lin = _gs_rgb
            shaded_noobj_ref = _shaded_noobj
            if args.export_noobj_shading:
                torch.save(_shaded_noobj.detach().cpu(),
                           args.export_noobj_shading)
                print(f"  exported no-object fitted-light shading -> "
                      f"{args.export_noobj_shading}")
            if args.residual_mode == "gt":
                print(f"  RESIDUAL-GT: room = gs_trained ({_gs_rgb.mean().item():.4f}) "
                      f"x (shaded_with / shaded_without) -- trained appearance "
                      f"verbatim wherever the object does nothing")
            elif args.residual_mode == "mul":
                lo, hi = args.residual_gain_range
                gs_gain = (_gs_rgb / _shaded_noobj.clamp_min(args.residual_floor)
                           ).clamp(lo, hi)
                print(f"  RESIDUAL-MUL: gs {_gs_rgb.mean().item():.4f} / model "
                      f"{_shaded_noobj.mean().item():.4f} -> gain per channel "
                      f"{[round(float(x), 3) for x in gs_gain.mean(0)]} "
                      f"(clamped at [{lo}, {hi}]: "
                      f"{float((gs_gain <= lo).float().mean() + (gs_gain >= hi).float().mean()) * 100:.1f}%)")
            else:
                gs_residual = _gs_rgb - _shaded_noobj
                if args.residual_clamp > 0:
                    gs_residual = gs_residual.clamp(-args.residual_clamp,
                                                    args.residual_clamp)
                print(f"  RESIDUAL-ADD: gs {_gs_rgb.mean().item():.4f} - model "
                      f"{_shaded_noobj.mean().item():.4f} = residual "
                      f"{gs_residual.mean().item():+.4f} "
                      f"(|r| mean {gs_residual.abs().mean().item():.4f})")

        if args.object_bounce > 0 and args.bounce_mode == "gather":
            t0_b = time.time()
            # GATHER, not scatter. Each near-object room Gaussian shoots K
            # cosine-weighted rays and picks up the radiance of whatever object
            # triangle it hits. Scattering the object as N virtual point lights
            # forces a 1/r^2 clamp (a floor 3 cm under a table sits inside the
            # singularity) and can only approximate a surface whose radiance and
            # colour vary -- 48 points standing in for an orange leather chair,
            # a green plant and a wooden top. Gathering integrates over solid
            # angle instead: no singularity, and every receiver sees the actual
            # variation in the directions that matter to it.
            #
            # It also makes the two halves one term. Occlusion and bounce are
            # the same event: a ray that hits the object loses the room's GI
            # along that direction and gains the object's radiance. Splitting
            # them into --room-ao-strength and a separate VPL pass is what made
            # them fight -- turning AO off to fix the wall also killed the
            # bouquet's contact shadow on the table.
            L_obj = emitter_chair_direct.clone()
            if chair_ambient_pv is not None:
                L_obj = L_obj + chair_ambient_pv
            K_b = int(args.object_bounce)
            idx_b = near_chair_idx if near_chair_idx is not None else \
                torch.arange(means_t.shape[0], device=DEVICE)
            nb = idx_b.numel()
            nrm_b = normals_room[idx_b]
            ctrs_b = torch.stack([chair_v[a:b].mean(dim=0)
                                  for _, a, b in pbr["obj_ranges"]], 0) \
                if (pbr is not None and pbr.get("obj_ranges")) else \
                chair_v.mean(dim=0, keepdim=True)
            near_pos = means_t[idx_b]
            nearest = torch.cdist(near_pos, ctrs_b).argmin(dim=1)
            flip = ((ctrs_b[nearest] - near_pos) * nrm_b).sum(-1, keepdim=True) < 0
            nrm_b = torch.where(flip, -nrm_b, nrm_b)
            dirs_b = hemisphere_dirs(nrm_b, K_b, seed=17).reshape(-1, 3).contiguous()
            orig_b = (near_pos.unsqueeze(1) + nrm_b.unsqueeze(1) * 1e-2) \
                .expand(-1, K_b, -1).reshape(-1, 3).contiguous()
            rng_b = float(args.bounce_range)
            face_b, uv_b = chair_hit(
                chair_mesh.id, orig_b.cpu().numpy(), dirs_b.cpu().numpy(),
                np.full(orig_b.shape[0], rng_b, dtype=np.float32))
            hit_b = face_b >= 0
            fc = chair_f[face_b.clamp_min(0)].long()          # (R, 3)
            w0 = (1.0 - uv_b[:, 0:1] - uv_b[:, 1:2]).clamp(0, 1)
            L_hit = (w0 * L_obj[fc[:, 0]] + uv_b[:, 0:1] * L_obj[fc[:, 1]]
                     + uv_b[:, 1:2] * L_obj[fc[:, 2]]) * hit_b.unsqueeze(-1)
            # cosine sampling already carries cos/pi, so the mean IS the
            # irradiance-over-pi the Lambert term wants
            E_b = L_hit.view(nb, K_b, 3).mean(dim=1)
            blocked = hit_b.view(nb, K_b).float().mean(dim=1, keepdim=True)
            gather_bounce = torch.zeros_like(albedo_lin)
            gather_bounce[idx_b] = E_b
            gather_block = torch.zeros((means_t.shape[0], 1), device=DEVICE)
            gather_block[idx_b] = blocked
            print(f"  object bounce (gather): {nb:,} receivers x {K_b} rays in "
                  f"{time.time() - t0_b:.1f}s  |  blocked {float(blocked.mean())*100:.1f}% "
                  f"of the hemisphere on average, bounce radiance "
                  f"{float(E_b.mean()):.5f}")
        elif args.object_bounce > 0:
            t0_b = time.time()
            # The object's own outgoing radiance: what the static lights put on
            # it, plus the ambient it gathered. Both are already per vertex.
            L_obj = emitter_chair_direct.clone()
            if chair_ambient_pv is not None:
                L_obj = L_obj + chair_ambient_pv
            # area-weight the triangles, then importance-sample by area x radiance
            _v0 = chair_v[chair_f[:, 0].long()]
            _v1 = chair_v[chair_f[:, 1].long()]
            _v2 = chair_v[chair_f[:, 2].long()]
            _cr = torch.linalg.cross(_v1 - _v0, _v2 - _v0)
            _area = 0.5 * _cr.norm(dim=-1)
            _tn = _cr / _cr.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            _tL = (L_obj[chair_f[:, 0].long()] + L_obj[chair_f[:, 1].long()]
                   + L_obj[chair_f[:, 2].long()]) / 3.0
            _w = _area * _tL.mean(dim=-1)
            K_b = int(args.object_bounce)
            if float(_w.sum()) > 0:
                _g = torch.Generator(device=DEVICE).manual_seed(23)
                _sel = torch.multinomial(_w, K_b, replacement=True, generator=_g)
                _Wsum = float(_w.sum())
                _c = (_v0[_sel] + _v1[_sel] + _v2[_sel]) / 3.0
                _n = _tn[_sel]
                # each sample stands for Wsum/K of the total area x radiance;
                # a Lambertian patch of area A radiating L has intensity L*A/pi
                # No 1/pi here: emitter_chair_direct holds RADIANCE, and a
                # Lambertian patch of area A radiating L has intensity L*A --
                # the earlier /pi under-counted this bounce by 3.14x.
                _I = (_tL[_sel] / _tL[_sel].mean(dim=-1, keepdim=True).clamp_min(1e-8)
                      * (_Wsum / K_b))
                _add = torch.zeros_like(emitter_room_direct)
                for j in range(K_b):
                    d_b = shade_point_light_pbr(
                        means_t, normals_room, albedo_lin, roughness, metallic,
                        cam_pos_t, _c[j], _I[j], 1.0, r2_min=1e-3,
                        light_normal=_n[j])
                    Lv = _c[j].view(1, 3) - means_t
                    Ld = Lv.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                    Ldir = Lv / Ld
                    vis_b = chair_visibility(
                        chair_mesh.id,
                        (means_t + Ldir * 1e-3).detach().cpu().numpy(),
                        Ldir.detach().cpu().numpy(),
                        (Ld.squeeze(-1) - 0.02).clamp_min(0.0).detach().cpu().numpy())
                    _add += d_b * vis_b
                emitter_room_direct = emitter_room_direct + _add
                print(f"  object bounce: {K_b} VPLs off the insert in "
                      f"{time.time() - t0_b:.1f}s  (adds {_add.mean().item():.5f} "
                      f"vs direct {emitter_room_direct.mean().item():.5f})")

        # Balance report: the inserted object should sit at the same direct/ambient
        # ratio as the room surfaces AROUND it. Comparing against the whole-room
        # mean is misleading — that averages over walls the chair never sees.
        if near_chair_idx is not None and near_chair_idx.numel():
            d_near = emitter_room_direct[near_chair_idx].mean().item()
            a_near = (indirect_t[near_chair_idx] * albedo_lin[near_chair_idx]
                      * (1 - metallic[near_chair_idx]).unsqueeze(-1)).mean().item()
            d_ch = emitter_chair_direct.mean().item()
            a_ch = (chair_ambient_pv.mean().item() if chair_ambient_pv is not None
                    else float("nan"))
            print(f"  direct:ambient balance — near-chair room 1:{a_near/max(d_near,1e-9):.1f}"
                  f"  (d {d_near:.4f} a {a_near:.4f});  chair 1:{a_ch/max(d_ch,1e-9):.1f}"
                  f"  (d {d_ch:.4f} a {a_ch:.4f})")

    # ---- earthquake: base chair geometry + rocking pivot (base centre) ----
    quake_v0 = chair_v.clone(); quake_n0 = chair_n.clone()
    quake_pivot = torch.tensor([chair_v[:, 0].mean(), chair_v[:, 1].max(),
                                chair_v[:, 2].mean()], device=DEVICE)  # +y down: base
    quake_com = chair_v.mean(dim=0)
    quake_on = args.earthquake or args.quake_physics
    tower_on = args.box_tower
    static_light = quake_on or tower_on   # object moves, learned area light fixed
    quake_center = c_r.clone() if (static_light and rect_sweep is not None) else None
    phys_xforms = None
    if args.quake_physics:
        import numpy as _np
        try:
            from graftray.composite.drake_earthquake import simulate as _qsim
            from graftray.composite.earthquake_sim import frame_transforms_3d
        except ImportError:
            raise SystemExit("--quake-physics needs the earthquake simulators, not included in this release")
        if args.quake_engine == "drake":
            phys_xforms, geom = _qsim(quake_v0.cpu().numpy(), amp=args.quake_amp,
                                      n_frames=args.n_frames, fps=args.fps)
        else:
            phys_xforms, geom = frame_transforms_3d(
                quake_v0.cpu().numpy(), amp=args.quake_amp,
                n_frames=args.n_frames, fps=args.fps)
        slide = max(abs(t[0]) for _, t in phys_xforms)
        rock = max(abs(_np.degrees(_np.arctan2(R[1, 0], R[0, 0]))) for R, _ in phys_xforms)
        print(f"Earthquake physics [{args.quake_engine}]: {geom} -> "
              f"max slide {slide*100:.1f}cm, max rock {rock:.1f}deg")

    def quake_xform(fi):
        ts = fi / max(args.fps, 1)
        tt = fi / max(args.n_frames - 1, 1)
        env = min(1.0, tt / 0.12) * (1.0 if tt < 0.78 else max(0.0, (1.0 - tt) / 0.22))
        A = 0.06 * args.quake_amp * env
        dx = A * (math.sin(2*math.pi*3.1*ts) + 0.4*math.sin(2*math.pi*5.7*ts+1.3))
        dz = A * (math.sin(2*math.pi*2.6*ts+0.7) + 0.5*math.sin(2*math.pi*6.3*ts))
        til = math.radians(6*args.quake_amp)*env*math.sin(2*math.pi*3.4*ts)
        yaw = math.radians(3*args.quake_amp)*env*math.sin(2*math.pi*2.9*ts+0.5)
        cy, sy = math.cos(yaw), math.sin(yaw); ct, st = math.cos(til), math.sin(til)
        Ry = torch.tensor([[cy,0,sy],[0,1,0],[-sy,0,cy]], device=DEVICE)
        Rx = torch.tensor([[1,0,0],[0,ct,-st],[0,st,ct]], device=DEVICE)
        R = Ry @ Rx
        trans = torch.tensor([dx, 0.0, dz], device=DEVICE)
        return R, trans

    # ---- live multi-bounce transport ----
    # Room Gaussians and the inserted mesh go into ONE BVH so the walk carries
    # transport both ways: the room lights and shadows the object, and the
    # object bounces light back onto the room -- which a GI cache baked before
    # the object existed can never do. Geometry is static across a light sweep,
    # so this is built once and only the source radiance changes per frame.
    mb_gi = None
    if args.render_bounces > 0:
        mb_gi = MultiBounceGI(
            means_t.detach().cpu().numpy(), quats_t.detach().cpu().numpy(),
            scales_t.detach().cpu().numpy(), opa_t.detach().cpu().numpy(),
            normals_room.detach().cpu().numpy(),
            mesh_verts=chair_v.detach().cpu().numpy(),
            mesh_faces=chair_f.detach().cpu().numpy().reshape(-1, 3),
            mesh_normals=chair_n.detach().cpu().numpy(),
            samples=args.render_bounce_samples,
            max_bounces=args.render_bounces)
        mb_albedo = mb_gi.join(albedo_lin, chair_albedo)
        mb_metal = mb_gi.join(metallic.reshape(-1, 1), chair_metal.reshape(-1, 1))
        mb_room_only = None
        if args.gi_differential:
            # Identical tracer minus the object, so the two gathers differ ONLY
            # by the object's presence and everything else -- albedo error,
            # normal error, sampling noise -- appears in both and cancels.
            mb_room_only = MultiBounceGI(
                means_t.detach().cpu().numpy(), quats_t.detach().cpu().numpy(),
                scales_t.detach().cpu().numpy(), opa_t.detach().cpu().numpy(),
                normals_room.detach().cpu().numpy(),
                samples=args.render_bounce_samples,
                max_bounces=args.render_bounces)

    ssaa = max(1, int(args.ssaa))
    W_r, H_r = W * ssaa, H * ssaa
    K_r = gs_deferred.scale_intrinsics(K, ssaa)
    K_rt = torch.from_numpy(K_r.astype(np.float32)).to(DEVICE).unsqueeze(0)
    if ssaa > 1 or args.deferred:
        print(f"render: {'deferred per-pixel' if args.deferred else 'per-Gaussian'} "
              f"shading, {ssaa}x SSAA ({W_r}x{H_r} -> {W}x{H})"
              + (f", {args.render_bounces} live bounces" if mb_gi else ""))

    # ---- frame loop ----
    frames_dir = Path(tempfile.mkdtemp(prefix="sweep_"))
    print(f"\nRendering {args.n_frames} frames → {out_dir}")
    t_start = time.time()
    try:
        _f_end = args.frame_end if args.frame_end >= 0 else args.n_frames
        for fi in range(args.n_frames):
            if fi < args.frame_start or fi >= _f_end:
                continue
            if motion is not None and motion.get("_subset"):
                mf = motion["frames"][fi]
                dvec = torch.tensor([mf.get("dx", 0.0), mf.get("dy", 0.0),
                                     mf.get("dz", 0.0)],
                                    dtype=torch.float32, device=DEVICE)
                chair_v.copy_(motion_geo["v0"])
                chair_v[motion_geo["mask"]] += dvec
                chair_mesh.refit()
                # the moved object's own ambient gather has to follow it
                if motion_sampler is not None:
                    chair_incoming_pv = motion_sampler(chair_v, chair_n, 8)
                    chair_ambient_pv = (chair_incoming_pv * chair_albedo
                                        * (1 - chair_metal).unsqueeze(-1))
            elif motion is not None:
                mf = motion["frames"][fi]
                Rm = torch.from_numpy(rotation_y(mf["yaw"]).astype(np.float32)).to(DEVICE)
                tvec = torch.tensor([mf["x"], args.floor_y, mf["z"]],
                                    dtype=torch.float32, device=DEVICE)
                chair_v.copy_(motion_geo["v"] @ Rm.T + tvec)
                ng = torch.nn.functional.normalize(motion_geo["n"] @ Rm.T, dim=-1)
                tg = torch.nn.functional.normalize(motion_geo["t"] @ Rm.T, dim=-1)
                bg = torch.nn.functional.normalize(motion_geo["b"] @ Rm.T, dim=-1)
                ts = motion_geo["ts"]
                chair_n.copy_(torch.nn.functional.normalize(
                    ts[:, 0:1] * tg + ts[:, 1:2] * bg + ts[:, 2:3] * ng, dim=-1))
                chair_ng.copy_(ng); chair_tg.copy_(tg); chair_bg.copy_(bg)
                chair_mesh.refit()
                # object self-AO for its own ambient (--object-ao-strength)
                _d = hemisphere_dirs(chair_n, 16, seed=3).reshape(-1, 3).contiguous()
                _o = (chair_v.unsqueeze(1) + chair_n.unsqueeze(1) * 5e-3)                     .expand(-1, 16, -1).reshape(-1, 3).contiguous()
                env_ao_chair_obj = chair_visibility_gpu(
                    chair_mesh.id, _o, _d,
                    torch.full((_o.shape[0],), 1.0, device=DEVICE)).view(chair_v.shape[0], 16).mean(dim=1, keepdim=True)
                # gathered ambient at the new pose (room grid is static)
                chair_incoming_pv = motion_sampler(chair_v, chair_n, 8)
                chair_ambient_pv = (chair_incoming_pv * chair_albedo
                                    * (1 - chair_metal).unsqueeze(-1))
                # per-light: chair self-shadow + the chair's cut of the room
                emitter_chair_direct = torch.zeros((chair_v.shape[0], 3), device=DEVICE)
                emitter_room_direct = torch.zeros_like(albedo_lin)
                static_chair_samples = []
                for (lp, lc, P_k, ln), dv in zip(motion_lights, motion_cache):
                    Lv = lp.view(1, 3) - means_t
                    Ld = Lv.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                    Ldir = Lv / Ld
                    vis_c = chair_visibility_gpu(
                        chair_mesh.id, means_t + Ldir * eps_em, Ldir,
                        Ld.squeeze(-1))
                    emitter_room_direct += dv.float() * vis_c
                    d_ch = shade_point_light_pbr(
                        chair_v, chair_n, chair_albedo, chair_rough, chair_metal,
                        cam_pos_t, lp, lc, P_k, r2_min=r2_min_static, light_normal=ln)
                    Lvc = lp.view(1, 3) - chair_v
                    Ldc = Lvc.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                    vis_s = chair_visibility_gpu(
                        chair_mesh.id, chair_v + (Lvc / Ldc) * eps_em,
                        Lvc / Ldc, (Ldc.squeeze(-1) - 0.01).clamp_min(0))
                    # room->chair occlusion skipped for the moving pose: the
                    # chase floor is open to both windows, and re-tracing 129
                    # lights through 2M gaussians per frame would dominate the
                    # frame time for a term that is ~1 there.
                    emitter_chair_direct += d_ch * vis_s
                    static_chair_samples.append((lp, lc, P_k, vis_s,
                                                 r2_min_static, ln))
            t = fi / args.n_frames
            if tower_on:                                     # 27 boxes + ball (Drake)
                chair_v = torch.from_numpy(tower_frames[fi][0]).to(DEVICE)
                chair_n = torch.from_numpy(tower_frames[fi][1]).to(DEVICE)
                chair_mesh = wp.Mesh(
                    points=wp.from_torch(chair_v.contiguous(), dtype=wp.vec3),
                    indices=wp.from_torch(chair_f.contiguous().view(-1), dtype=wp.int32))
            elif quake_on:
                if phys_xforms is not None:                  # real physics sim
                    R = torch.tensor(phys_xforms[fi][0], device=DEVICE)
                    trans = torch.tensor(phys_xforms[fi][1], device=DEVICE)
                    chair_v = (quake_v0 - quake_com) @ R.T + quake_com + trans
                else:                                        # kinematic
                    R, trans = quake_xform(fi)
                    chair_v = (quake_v0 - quake_pivot) @ R.T + quake_pivot + trans
                chair_n = quake_n0 @ R.T
                chair_mesh = wp.Mesh(
                    points=wp.from_torch(chair_v.contiguous(), dtype=wp.vec3),
                    indices=wp.from_torch(chair_f.contiguous().view(-1), dtype=wp.int32))
            if cam_traj is not None:
                w2c = cam_traj[fi]
                c2w = np.linalg.inv(w2c)
                cam_pos_t = torch.from_numpy(c2w[:3, 3].copy()).to(DEVICE)
                viewmat_t = torch.from_numpy(w2c).to(DEVICE).unsqueeze(0)
            if light_path_pts is not None:
                light_pos_np = light_path_pts[fi]
            else:
                light_pos_np = light_pos_on_path(t, args.path, args.path_center, args.path_radius)
            light_pos_t = torch.from_numpy(np.ascontiguousarray(light_pos_np)).to(DEVICE)
            if static_light and quake_center is not None:
                light_pos_t = quake_center            # light fixed; only the object moves
            disco_dirs_t = None
            if args.disco_ball:
                disco_dirs_t = disco_rotate(2.0 * math.pi * float(args.disco_turns) * t)
            # Marker geometry for this frame: either the legacy core+halo pair,
            # or the ball itself -- a near-black body with one bright dot per
            # facet, so what the viewer sees on the ball matches the direction
            # each beam actually leaves in.
            if args.show_light_marker:
                if disco_dirs_t is not None:
                    Fd_ = disco_dirs_t.shape[0]
                    mk_pos = torch.cat(
                        [light_pos_t.view(1, 3).float(),
                         light_pos_t.view(1, 3).float()
                         + disco_dirs_t * (float(args.disco_radius) * 0.94)], 0)
                    mk_scl = torch.cat(
                        [torch.full((1, 3), float(args.disco_radius), device=DEVICE),
                         torch.full((Fd_, 3), float(args.disco_dot_radius), device=DEVICE)], 0)
                    mk_opa = torch.ones(Fd_ + 1, device=DEVICE)
                    mk_col = torch.cat(
                        [torch.tensor([args.disco_body_color], dtype=torch.float32,
                                      device=DEVICE), disco_cols], 0)
                elif int(args.marker_shell) > 0:
                    Ns = int(args.marker_shell)
                    ii = np.arange(Ns) + 0.5
                    zs = 1.0 - 2.0 * ii / Ns
                    rs = np.sqrt(np.clip(1.0 - zs * zs, 0.0, 1.0))
                    ps = np.pi * (1.0 + 5.0 ** 0.5) * ii
                    shell = torch.from_numpy(np.stack(
                        [rs * np.cos(ps), zs, rs * np.sin(ps)], 1).astype(np.float32)).to(DEVICE)
                    R_b = float(args.marker_core_radius)
                    mk_pos = light_pos_t.view(1, 3).float() + shell * R_b
                    # neighbour spacing on the shell is ~2R sqrt(pi/N); half that
                    # as sigma makes the splats just overlap, so the surface is
                    # continuous but the rim stays tight
                    sig = max(1e-3, 1.1 * R_b * math.sqrt(math.pi / Ns))
                    mk_scl = torch.full((Ns, 3), sig, device=DEVICE)
                    mk_opa = torch.ones(Ns, device=DEVICE)
                    mk_col = marker_core_color.expand(Ns, -1).contiguous()
                else:
                    mk_pos = torch.stack([light_pos_t, light_pos_t], 0).float()
                    mk_scl = torch.cat([marker_core_scale, marker_halo_scale], 0)
                    mk_opa = torch.cat([marker_core_opa, marker_halo_opa], 0)
                    mk_col = torch.cat([marker_core_color, marker_halo_color], 0)

            # --- ROOM shading + shadow ---
            box_occ_room = None
            if args.env_light_only:
                direct_room = shade_per_gaussian(
                    means_t, normals_room, albedo_lin, roughness, metallic,
                    cam_pos_t, env_sh_only_t) * env_ao_room
            elif rect_sweep is not None:
                # moving fitted area light: re-light per frame, 16 area samples
                # with per-sample chair shadow rays
                if static_light:
                    # fixed stratified samples reused every frame -> the LEARNED
                    # area light stays stable (no Monte-Carlo flicker / sweep look);
                    # only the chair and its shadow change
                    M_s = 64
                    gq = torch.Generator(device=DEVICE).manual_seed(0)
                    gx = torch.arange(8, device=DEVICE).repeat_interleave(8)
                    gy = torch.arange(8, device=DEVICE).repeat(8)
                    ab_s = torch.stack([
                        (gx + torch.rand(64, generator=gq, device=DEVICE)) / 8 * 2 - 1,
                        (gy + torch.rand(64, generator=gq, device=DEVICE)) / 8 * 2 - 1], 1)
                else:
                    M_s = 16
                    ab_s = torch.rand(M_s, 2, device=DEVICE) * 2 - 1
                if rect_sweep["tex"] is not None:
                    I_s = torch.nn.functional.grid_sample(
                        rect_sweep["tex"], ab_s.view(1, -1, 1, 2),
                        mode="bilinear", align_corners=True)[0, :, :, 0].T / M_s
                else:
                    I_s = rect_sweep["I"].unsqueeze(0).expand(M_s, -1) / M_s
                pts_s = (light_pos_t[None]
                         + ab_s[:, 0:1] * rect_sweep["hs"][0] * rect_sweep["u"][None]
                         + ab_s[:, 1:2] * rect_sweep["hs"][1] * rect_sweep["v"][None])
                direct_room = torch.zeros_like(albedo_lin)
                box_vis_acc = torch.zeros((means_t.shape[0], 1), device=DEVICE)
                for j_s in range(M_s):
                    dr_s = shade_point_light_pbr(
                        means_t, normals_room, albedo_lin, roughness, metallic,
                        cam_pos_t, pts_s[j_s], I_s[j_s], 1.0,
                        r2_min=rect_sweep.get("r2m", 1e-4))
                    Lv_s = pts_s[j_s].view(1, 3) - means_t
                    Ld_s = Lv_s.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                    Ldir_s = Lv_s / Ld_s
                    vis_s2 = chair_visibility(
                        chair_mesh.id,
                        (means_t + Ldir_s * 1e-3).detach().cpu().numpy(),
                        Ldir_s.detach().cpu().numpy(),
                        Ld_s.squeeze(-1).detach().cpu().numpy())
                    direct_room = direct_room + dr_s * vis_s2
                    box_vis_acc = box_vis_acc + vis_s2
                if tower_on:
                    # fraction of the area light the object lets through, reused to
                    # darken the (otherwise unshadowed) ambient/GI fill so the boxes
                    # cast a readable contact shadow on the floor.
                    box_occ_room = box_vis_acc / float(M_s)
            elif args.emitter_light_only or (args.vpl_json and not args.vpl_with_sweep):
                direct_room = emitter_room_direct   # shadows already baked in
            else:
                direct_room = shade_point_light_pbr(
                    means_t, normals_room, albedo_lin, roughness, metallic,
                    cam_pos_t, light_pos_t, light_color_t, args.light_power,
                )
                if disco_dirs_t is not None:
                    # white point light -> coloured pencils. The 1/r^2 falloff,
                    # the BRDF and the shadow rays below are all untouched; only
                    # the light's chromaticity now depends on which facet the
                    # receiver is looking back into.
                    direct_room = direct_room * disco_gate(
                        means_t, light_pos_t, disco_dirs_t)
            L_vec_r = light_pos_t.view(1, 3) - means_t
            L_dist_r = L_vec_r.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            L_dir_r = L_vec_r / L_dist_r
            Nr = means_t.shape[0]
            K_room = max(1, int(args.shadow_batch))

            if args.env_light_only or args.emitter_light_only \
                    or rect_sweep is not None \
                    or (args.vpl_json and not args.vpl_with_sweep):
                # Env light is omnidirectional; emitter shadows are pre-baked.
                vis_room_self = torch.ones((Nr, 1), device=DEVICE)
                vis_chair_room = torch.ones((Nr, 1), device=DEVICE)
            elif vis_sh is not None:
                # FAST PATH: per-frame room self-shadow comes from pre-baked SH
                # eval'd at L_dir. Cost: one (Nr,16) @ (Nr,16) row-wise dot
                # → microseconds. Single sample = no penumbra from this term,
                # but the chair-cast term below still benefits from area sampling.
                if args.light_radius > 0.0:
                    # Average SH(direction_to_sample) over K_room sphere samples
                    # for a soft-shadow-equivalent on the room geometry.
                    vis_self_acc = torch.zeros(Nr, 1, device=DEVICE)
                    K_avg = min(K_room, S_sh)
                    dirs_b, _ = sphere_light_dir_batch(
                        light_pos_t, args.light_radius, means_t, K_avg, seed=fi * 7919)
                    dirs_b = dirs_b.view(K_avg, Nr, 3)
                    for sj in range(K_avg):
                        basis = sh_basis_deg3(dirs_b[sj])                     # (Nr, 16)
                        vis_j = (vis_sh * basis).sum(dim=-1, keepdim=True)    # (Nr, 1)
                        vis_self_acc = vis_self_acc + vis_j.clamp(0.0, 1.0)
                    vis_room_self = vis_self_acc / K_avg
                else:
                    basis = sh_basis_deg3(L_dir_r)                            # (Nr, 16)
                    vis_room_self = (vis_sh * basis).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                # Chair occluder still needs per-frame BVH against the mesh.
                vis_chair_block_acc = torch.zeros(Nr, 1, device=DEVICE)
                for sj_start in range(0, S_sh, K_room):
                    K_b = min(K_room, S_sh - sj_start)
                    if args.light_radius > 0.0:
                        dirs_flat, dists_flat = sphere_light_dir_batch(
                            light_pos_t, args.light_radius, means_t, K_b, seed=fi * 9973 + sj_start)
                    else:
                        dirs_flat = L_dir_r.unsqueeze(0).expand(K_b, -1, -1).reshape(-1, 3).contiguous()
                        dists_flat = L_dist_r.squeeze(-1).unsqueeze(0).expand(K_b, -1).reshape(-1).contiguous()
                    means_tile = means_t.unsqueeze(0).expand(K_b, -1, -1).reshape(-1, 3).contiguous()
                    rays_o_np = (means_tile + dirs_flat * eps).detach().cpu().numpy()
                    rays_d_np = dirs_flat.detach().cpu().numpy()
                    max_t_np = dists_flat.detach().cpu().numpy()
                    vis_b_flat = chair_visibility(chair_mesh.id, rays_o_np, rays_d_np, max_t_np)
                    vis_chair_block_acc = vis_chair_block_acc + vis_b_flat.view(K_b, Nr, 1).sum(dim=0)
                    del dirs_flat, dists_flat, means_tile, vis_b_flat, rays_o_np, rays_d_np, max_t_np
                vis_chair_room = vis_chair_block_acc / S_sh
            else:
                vis_room_self_acc = torch.zeros(Nr, 1, device=DEVICE)
                vis_chair_block_acc = torch.zeros(Nr, 1, device=DEVICE)
                for sj_start in range(0, S_sh, K_room):
                    K_b = min(K_room, S_sh - sj_start)
                    if args.light_radius > 0.0:
                        dirs_flat, dists_flat = sphere_light_dir_batch(
                            light_pos_t, args.light_radius, means_t, K_b, seed=fi * 9973 + sj_start)
                    else:
                        cone = cone_sample_dirs(L_dir_r, K_b, args.shadow_cone_deg,
                                                seed=11 + fi * 100 + sj_start)
                        dirs_flat = cone.reshape(-1, 3).contiguous()
                        dists_flat = L_dist_r.squeeze(-1).unsqueeze(0).expand(K_b, -1).reshape(-1).contiguous()
                    means_tile = means_t.unsqueeze(0).expand(K_b, -1, -1).reshape(-1, 3).contiguous()
                    # r3dg's trace_visibility expects normals/opacity indexed by HIT GAUSSIAN id
                    # (size = N_gaussians), not by ray id. Pass the originals directly.
                    vis_a_flat = rt_room.trace_visibility(
                        means_tile, dirs_flat, means_t, bvh_symm_inv, opa_t, normals_room,
                    )["visibility"]
                    rays_o_np = (means_tile + dirs_flat * eps).detach().cpu().numpy()
                    rays_d_np = dirs_flat.detach().cpu().numpy()
                    max_t_np = dists_flat.detach().cpu().numpy()
                    vis_b_flat = chair_visibility(chair_mesh.id, rays_o_np, rays_d_np, max_t_np)
                    vis_room_self_acc   = vis_room_self_acc   + vis_a_flat.view(K_b, Nr, 1).sum(dim=0)
                    vis_chair_block_acc = vis_chair_block_acc + vis_b_flat.view(K_b, Nr, 1).sum(dim=0)
                    del dirs_flat, dists_flat, means_tile
                    del vis_a_flat, vis_b_flat, rays_o_np, rays_d_np, max_t_np
                vis_room_self  = vis_room_self_acc  / S_sh
                vis_chair_room = vis_chair_block_acc / S_sh
            sh_room_self  = (1.0 - args.shadow_strength)        + args.shadow_strength        * vis_room_self
            sh_chair_room = (1.0 - args.chair_shadow_strength)  + args.chair_shadow_strength  * vis_chair_room
            sh_room = sh_room_self * sh_chair_room
            # Room shading is assembled from separable components rather than a
            # single colour, because both the deferred path and the live bounce
            # need them apart: the G-buffer splats irradiance and albedo as
            # different channels so their product can be formed per pixel, and
            # the bounce walk needs DIRECT-only radiance as its source (feeding
            # it the full shading would re-count the indirect it already holds).
            L_direct_room = direct_room * sh_room + emission_t
            if args.vpl_json and args.vpl_with_sweep:
                L_direct_room = L_direct_room + emitter_room_direct

            # irradiance, still WITHOUT albedo -- the product is formed later
            E_room = indirect_t
            if box_occ_room is not None:
                # boxes occlude the ambient fill too -> visible contact shadow
                # (keep 12% so the shadow core isn't pure black)
                E_room = E_room * (0.12 + 0.88 * box_occ_room)
            if gather_bounce is not None:
                # Energy-consistent form: along the directions the object covers,
                # the room's own GI is replaced by the object's radiance instead
                # of merely being subtracted. Occlusion and inter-reflection are
                # the same event, so a bright object darkens its surroundings far
                # less than pure AO predicts -- which is exactly the error that
                # made the wall behind the table read too dark.
                # gather_bounce is incoming irradiance/pi, the same quantity
                # E_room holds, so it adds directly -- the albedo response is
                # applied once, downstream, by E_room * albedo * (1 - metallic).
                E_room = E_room * (1.0 - gather_block) + gather_bounce
            elif env_ao_room is not None and args.vpl_json:
                # The insert occludes the GI fill too -> readable contact shadow.
                # Strength is a knob because pure AO OVER-darkens: it subtracts
                # what the object blocks and never adds back what it bounces.
                # A 1.9 x 0.9 m table 1.2 m from a wall covers ~18% of that
                # wall's hemisphere, but a lit wooden top also throws light back
                # at it, and this pipeline has no second bounce to carry that.
                # Verified on the wall behind the table: neither window's direct
                # ray is blocked there, so every bit of that darkening is this
                # term.
                k_ao = float(args.room_ao_strength)
                E_room = E_room * (1.0 - k_ao * (1.0 - env_ao_room))

            if spec_L0 is not None:
                # Split-sum specular indirect, matching what the material fit
                # saw. The diffuse term is albedo*(1-metallic)*irradiance -- a
                # Lambert lobe only -- so a material fitted WITH this term and
                # rendered without it is missing energy it was solved to expect,
                # and comes out dark or off-colour. Lerp by per-Gaussian
                # roughness here (roughness is spatially smooth so this costs
                # little); the Fresnel weight uses resolved albedo/metallic.
                r_c = roughness.clamp(0.02, 1.0)
                spec0_room = _lerp_spec(spec_L0, r_c)
                spec1_room = _lerp_spec(spec_L1, r_c)
            else:
                spec0_room = spec1_room = None
            # The room is NOT rasterised here any more. The live bounce needs
            # the chair's direct radiance as part of its source (that is what
            # makes chair -> room transport exist at all), so the room's
            # indirect, its mirror -- which reflects whatever the room and the
            # chair are emitting this frame -- and the raster pass all happen
            # after the chair block below.

            # --- CHAIR shading + shadow ---
            # (pos, colour, power, per-vertex vis, r2_min, light_normal, use_sh)
            # -- the same samples the vertex shading below sums, kept so the
            # per-pixel pass can re-evaluate them on pixel geometry. use_sh
            # marks the ones the sh_chair shadow term applies to; the static
            # samples carry their own visibility instead.
            chair_samples = []
            if args.env_light_only:
                direct_chair = shade_per_gaussian(
                    chair_v, chair_n, chair_albedo, chair_rough, chair_metal,
                    cam_pos_t, env_sh_only_t) * env_ao_chair
            elif rect_sweep is not None:
                direct_chair = torch.zeros((chair_v.shape[0], 3), device=DEVICE)
                for j_s in range(pts_s.shape[0]):
                    dc_s = shade_point_light_pbr(
                        chair_v, chair_n, chair_albedo, chair_rough, chair_metal,
                        cam_pos_t, pts_s[j_s], I_s[j_s], 1.0,
                        r2_min=rect_sweep.get("r2m", 1e-4))
                    Lv_s = pts_s[j_s].view(1, 3) - chair_v
                    Ld_s = Lv_s.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                    Ldir_s = Lv_s / Ld_s
                    vis_s2 = chair_visibility(
                        chair_mesh.id,
                        (chair_v + chair_n * 5e-3).detach().cpu().numpy(),
                        Ldir_s.detach().cpu().numpy(),
                        Ld_s.squeeze(-1).detach().cpu().numpy())
                    direct_chair = direct_chair + dc_s * vis_s2
                    chair_samples.append((pts_s[j_s], I_s[j_s], 1.0, vis_s2,
                                          rect_sweep.get("r2m", 1e-4), None, True))
            elif args.emitter_light_only or (args.vpl_json and not args.vpl_with_sweep):
                direct_chair = emitter_chair_direct   # self-shadow baked in
                chair_samples = [(lp_, lc_, pw_, vs_, r2_, ln_, False)
                                 for (lp_, lc_, pw_, vs_, r2_, ln_) in static_chair_samples]
            else:
                direct_chair = shade_point_light_pbr(
                    chair_v, chair_n, chair_albedo, chair_rough, chair_metal,
                    cam_pos_t, light_pos_t, light_color_t, args.light_power,
                )
                chair_samples.append((light_pos_t, light_color_t,
                                      float(args.light_power), None, 1e-4, None, True))
                if disco_dirs_t is not None:
                    direct_chair = direct_chair * disco_gate(
                        chair_v, light_pos_t, disco_dirs_t)
            if args.vpl_json and args.vpl_with_sweep and static_chair_samples:
                # added to shaded_chair further down, outside the sh_chair blend
                chair_samples += [(lp_, lc_, pw_, vs_, r2_, ln_, False)
                                  for (lp_, lc_, pw_, vs_, r2_, ln_) in static_chair_samples]
            L_vec_c = light_pos_t.view(1, 3) - chair_v
            L_dist_c = L_vec_c.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            L_dir_c = L_vec_c / L_dist_c
            Nc = chair_v.shape[0]
            vis_room_on_chair_acc = torch.zeros(Nc, 1, device=DEVICE)
            vis_chair_self_acc    = torch.zeros(Nc, 1, device=DEVICE)
            # Chair has ~18 k verts so we can batch all S samples in one go.
            K_chair = S_sh
            if args.light_radius > 0.0:
                dirs_flat, dists_flat = sphere_light_dir_batch(
                    light_pos_t, args.light_radius, chair_v, K_chair, seed=fi * 4789 + 1)
            else:
                cone = cone_sample_dirs(L_dir_c, K_chair, args.shadow_cone_deg,
                                        seed=29 + fi)
                dirs_flat = cone.reshape(-1, 3).contiguous()
                dists_flat = L_dist_c.squeeze(-1).unsqueeze(0).expand(K_chair, -1).reshape(-1).contiguous()
            chair_v_tile = chair_v.unsqueeze(0).expand(K_chair, -1, -1).reshape(-1, 3).contiguous()
            # r3dg's normals param is indexed by HIT Gaussian id, not by ray id, so pass
            # the room's per-Gaussian normals (size = N_room), not chair normals tiled.
            vis_a_flat = rt_room.trace_visibility(
                chair_v_tile, dirs_flat, means_t, bvh_symm_inv, opa_t, normals_room,
            )["visibility"]
            rays_o_np = (chair_v_tile + dirs_flat * eps).detach().cpu().numpy()
            rays_d_np = dirs_flat.detach().cpu().numpy()
            max_t_np = dists_flat.detach().cpu().numpy()
            vis_b_flat = chair_visibility(chair_mesh.id, rays_o_np, rays_d_np, max_t_np)
            vis_room_on_chair_acc = vis_a_flat.view(K_chair, Nc, 1).sum(dim=0)
            vis_chair_self_acc    = vis_b_flat.view(K_chair, Nc, 1).sum(dim=0)
            del dirs_flat, dists_flat, chair_v_tile
            del vis_a_flat, vis_b_flat, rays_o_np, rays_d_np, max_t_np
            vis_room_on_chair = vis_room_on_chair_acc / S_sh
            vis_chair_self    = vis_chair_self_acc    / S_sh
            sh_chair_room = (1.0 - args.shadow_strength)       + args.shadow_strength       * vis_room_on_chair
            sh_chair_self = (1.0 - args.chair_shadow_strength) + args.chair_shadow_strength * vis_chair_self
            sh_chair = sh_chair_room * sh_chair_self
            if args.env_light_only or args.emitter_light_only \
                    or rect_sweep is not None \
                    or (args.vpl_json and not args.vpl_with_sweep):
                sh_chair = torch.ones((Nc, 1), device=DEVICE)
            # ---- live multi-bounce: one walk, both directions of transport ----
            # Source is DIRECT-only radiance over the joint room+chair index
            # space. The kernel expands the Neumann series internally, so the
            # result already contains bounces 1..B; feeding it the full shading
            # (or the measured SLF) instead would count them twice.
            E_room_live = E_chair_live = None
            chair_ambient = torch.zeros_like(chair_albedo)
            if mb_gi is not None:
                L_direct_chair = direct_chair * sh_chair
                if args.vpl_json and args.vpl_with_sweep:
                    L_direct_chair = L_direct_chair + emitter_chair_direct
                mb_src = mb_gi.join(L_direct_room, L_direct_chair)
                E_room_live = mb_gi.gather(mb_src, mb_albedo, mb_metal,
                                           mb_gi.room_idx, seed=fi * 7717 + 3)
                # The room's variance is filtered in screen space after
                # splatting; the mesh has no such recourse, so buy its accuracy
                # with rays instead -- 18k vertices against 2M Gaussians makes
                # 16x the sample count round to free.
                E_chair_live = mb_gi.gather(
                    mb_src, mb_albedo, mb_metal, mb_gi.mesh_idx,
                    seed=fi * 7717 + 977,
                    samples=max(args.render_bounce_samples, 256))
                if mb_room_only is not None:
                    # Same seed -> the two walks take the same directions and
                    # diverge only where the object actually intervenes, so the
                    # difference carries the object's shadow and bounced light
                    # without carrying the variance of either trace.
                    E_no_obj = mb_room_only.gather(
                        L_direct_room, albedo_lin, metallic.reshape(-1, 1),
                        mb_room_only.room_idx, seed=fi * 7717 + 3)
                    E_room = indirect_t + (E_room_live - E_no_obj)
                    # The object's OWN ambient stays on the measured estimator
                    # (chair_diffuse_bvh, sourced from the surface light field)
                    # rather than the simulation. Measured beat simulated here
                    # by a wide margin against IIF's path-traced reference, and
                    # the differential is only needed for the term the
                    # measurement cannot contain: the object's effect on the
                    # room, which is exactly what this delta is.
                    if fi == 0:
                        d = (E_room_live - E_no_obj)
                        print(f"  GI differential: object delta mean "
                              f"{d.mean().item():+.5f} "
                              f"(occlusion {100*(d < 0).float().mean():.0f}% of "
                              f"gaussians, bounce {100*(d > 0).float().mean():.0f}%)")
                else:
                    E_room = E_room_live

            if mb_gi is not None and not args.gi_differential:
                # Chair and room read the same live estimator, so the object is
                # lit by the room it was dropped into AND returns light to it.
                chair_ambient = (E_chair_live * chair_albedo
                                 * (1 - chair_metal).unsqueeze(-1))
            elif chair_ambient_sh is not None:
                # directional probe: needs the view dir, so it is per-frame
                v_dir = cam_pos_t.view(1, 3) - chair_v
                v_dir = v_dir / v_dir.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                if chair_diffuse_bvh is not None:
                    # The SH probe was filled by a 128^3 voxel marcher capped at
                    # 80 steps -- a third of the grid diagonal -- and came out
                    # 8-12x under the room's BVH-traced GI at the same points,
                    # which is why an inserted object read as too dark. Use the
                    # BVH gather instead, so both sides share one estimator.
                    chair_ambient = (chair_diffuse_bvh * chair_albedo
                                     * (1 - chair_metal).unsqueeze(-1))
                else:
                    chair_ambient = sh_ambient_shade(
                        chair_ambient_sh, chair_n, v_dir,
                        chair_albedo, chair_metal,
                        torch.ones_like(chair_rough) if chair_spec_L0 is not None
                        else chair_rough)
            elif chair_ambient_pv is not None and mb_gi is None:
                chair_ambient = chair_ambient_pv          # path-traced per-vertex
                if env_ao_chair_obj is not None and args.object_ao_strength > 0:
                    # ...and attenuate it by how much of the hemisphere the
                    # inserted meshes block. Applied at full strength this
                    # double-darkens: most glb baseColor textures already have
                    # ambient occlusion painted in (the armchair's leather
                    # creases), so the geometric term lands on top of a map that
                    # already has it. --object-ao-strength lerps toward "no AO".
                    ao = 0.12 + 0.88 * env_ao_chair_obj
                    k = float(args.object_ao_strength)
                    chair_ambient = chair_ambient * (1.0 - k + k * ao)
            elif mb_gi is None:
                chair_ambient = (indirect_t.mean(dim=0, keepdim=True)
                                 * chair_albedo
                                 * (1 - chair_metal).unsqueeze(-1))   # legacy global
            chair_amb_diff = chair_ambient      # diffuse part, kept for per-pixel
            chair_amb_spec = None
            if chair_spec_L0 is not None:
                # Same estimator the room uses, traced from the chair vertices,
                # so an inserted object is not shaded on a different indirect
                # model than the scene it is being inserted into. This used to
                # be the head of the same if/elif chain as the diffuse branches
                # above, which meant that whenever the specular cache existed
                # the diffuse gather was skipped and the object kept only its
                # reflection -- the two are separate terms of the split, not
                # alternatives.
                m_c = chair_metal.clamp(0.0, 1.0).unsqueeze(-1)
                ks_c = 0.04 * (1 - m_c) + chair_albedo * m_c
                r_c = chair_rough.clamp(0.02, 1.0)
                chair_amb_spec = (ks_c * _lerp_spec(chair_spec_L0, r_c)
                                  + _lerp_spec(chair_spec_L1, r_c))
                chair_ambient = chair_ambient + chair_amb_spec
            if abs(float(args.indirect_mul) - 1.0) > 1e-6:
                # The object's gathered ambient is the same daylight bounce the
                # room's indirect carries. Dimming one without the other leaves
                # the insert lit for a different scene than the one around it --
                # a bright chest floating in a dark room.
                chair_ambient = chair_ambient * float(args.indirect_mul)
                chair_amb_diff = chair_amb_diff * float(args.indirect_mul)
                if chair_amb_spec is not None:
                    chair_amb_spec = chair_amb_spec * float(args.indirect_mul)
            shaded_chair = direct_chair * sh_chair + chair_ambient
            if args.vpl_json and args.vpl_with_sweep:
                shaded_chair = shaded_chair + emitter_chair_direct

            # ---- ROOM: assemble, mirror, rasterise ----
            # Per-Gaussian radiance is still needed here even in the deferred
            # path, because it is what the mirror reflects -- and now it holds
            # the chair's contribution too.
            m_c = metallic.clamp(0.0, 1.0).unsqueeze(-1)
            ks_room = 0.04 * (1 - m_c) + albedo_lin * m_c
            shaded_room = L_direct_room + E_room * albedo_lin * (1.0 - metallic).unsqueeze(-1)
            if spec0_room is not None:
                shaded_room = shaded_room + ks_room * spec0_room + spec1_room
            gs_mod = None
            if args.residual_mode == "gt" and shaded_noobj_ref is not None:
                # the object's effect ALONE: 1 where the insert changes nothing,
                # <1 in its cast shadow / AO, >1 where it bounces light back.
                # Applied to the trained SH render at rasterisation time.
                gs_mod = (shaded_room
                          / shaded_noobj_ref.clamp_min(args.residual_floor)
                          ).clamp(*args.residual_gain_range).contiguous()
                if fi == 0:
                    _q = gs_mod.flatten()
                    print(f"  [mod] mean {gs_mod.mean().item():.3f} "
                          f"median {_q.median().item():.3f} "
                          f"p01 {_q.kthvalue(max(1,int(0.01*_q.numel())))[0].item():.3f} "
                          f"p99 {_q.kthvalue(int(0.99*_q.numel()))[0].item():.3f} "
                          f"| shaded_with {shaded_room.mean().item():.4f} "
                          f"shaded_without {shaded_noobj_ref.mean().item():.4f}")
            elif gs_gain is not None:
                # final = shaded_with * (gs_trained / shaded_without): the room
                # reproduces its trained appearance, the object's delta survives
                # as a RATIO, and a white-balance error cancels instead of
                # being smeared on as a constant offset.
                shaded_room = (shaded_room * gs_gain).clamp_min(0.0)
            elif gs_residual is not None:
                # final = gs_trained_colour + (shaded_with_object - shaded_without)
                shaded_room = (shaded_room + gs_residual).clamp_min(0.0)

            mirror_L = None
            if mirror_tracer is not None:
                # shaded_room is the radiance every non-mirror Gaussian emits
                # this frame, which is exactly what a mirror should see. Trace R
                # and overwrite the mirror Gaussians, whose current value is ~0
                # by construction (metallic ~ 1 zeroed diffuse and GI above).
                m_o, m_d, m_n, m_v = mirror_rays(
                    means_t, normals_room, cam_pos_t, mirror_idx.long(),
                    offset_scale=2.0, scales=scales_t)
                L_refl = mirror_tracer.reflect(
                    mirror_idx, m_o, m_d, shaded_room, normals_room,
                    albedo_lin, metallic,
                    miss_rgb=(0.0, 0.0, 0.0),
                    min_t=args.mirror_min_t,
                    mirror_metallic_thr=args.mirror_metallic_thr,
                    max_bounces=args.mirror_bounces)
                # Schlick with F0 = albedo: for a metal the albedo *is* the
                # specular tint, which is why IIF stores the mirror as a
                # near-white F0 rather than a baked-in reflection image.
                F0 = albedo_lin[mirror_idx.long()]
                NoV = (m_n * m_v).sum(-1, keepdim=True).clamp(0.0, 1.0)
                F = F0 + (1.0 - F0) * (1.0 - NoV).pow(5)
                mirror_L = (shaded_room[mirror_idx.long()] * (1.0 - args.mirror_strength)
                            + F * L_refl * args.mirror_strength)
                shaded_room = shaded_room.index_copy(0, mirror_idx.long(), mirror_L)

            def _tonemap(lin):
                return linear_to_srgb(lin.clamp_min(0)).clamp(0, 1)

            if args.export_ply and fi == 0:
                import graftray.composite.gs_export_insert as gxi
                # shaded_room / shaded_chair are the same radiances the raster
                # passes are about to draw, so the .ply and the frame agree.
                mesh_g = gxi.mesh_to_gaussians(
                    chair_v.detach().cpu().numpy(), chair_f.detach().cpu().numpy(),
                    chair_n.detach().cpu().numpy(),
                    _tonemap(shaded_chair).detach().cpu().numpy(),
                    splat_size=args.export_splat_size)
                info = gxi.export_composite_ply(
                    Path(args.ply), Path(args.export_ply),
                    _tonemap(shaded_room).detach().cpu().numpy(),
                    room_opacity=opa_t.detach().cpu().numpy(),
                    mesh=mesh_g, keep_sh=args.export_keep_sh)
                if args.deferred:
                    print("  NOTE: --deferred shades per PIXEL; the .ply can only "
                          "hold per-GAUSSIAN radiance, so the bake is the forward "
                          "shading and will differ slightly from the frames.")
                print(f"  Baked .ply -> {info['path']}  "
                      f"({info['room']:,} room + {info['mesh']:,} object splats "
                      f"@ {mesh_g['splat_size'] * 1e3:.1f} mm)")

            if args.deferred:
                mat = {"albedo": albedo_lin, "normal": normals_room,
                       "rough": roughness.reshape(-1, 1),
                       "metal": metallic.reshape(-1, 1), "gi": E_room}
                if spec0_room is not None:
                    mat["spec0"] = spec0_room; mat["spec1"] = spec1_room
                rad = {"direct": L_direct_room}
                if mirror_L is not None:
                    # A mirror is pure radiance: its reflection must not be run
                    # through the diffuse/specular terms a second time, so its
                    # material channels are zeroed and the traced value is moved
                    # into the radiance channel.
                    mi_l = mirror_idx.long()
                    rad["direct"] = rad["direct"].index_copy(0, mi_l, mirror_L)
                    for k, v in mat.items():
                        mat[k] = v.index_fill(0, mi_l, 0.0)
                mr, qr, sr, orr = means_t, quats_t, scales_t, opa_t
                if args.show_light_marker:
                    M_mk = mk_pos.shape[0]
                    mr = torch.cat([means_t, mk_pos], 0)
                    qr = torch.cat([quats_t, marker_quat.expand(M_mk, -1)], 0)
                    sr = torch.cat([scales_t, mk_scl], 0)
                    orr = torch.cat([opa_t, mk_opa], 0)
                    # marker colours are authored in sRGB; the tonemap now runs
                    # per pixel at the end, so undo it here
                    mk_lin = srgb_to_linear(mk_col.clamp(0, 1))
                    rad["direct"] = torch.cat([rad["direct"], mk_lin], 0)
                    for k, v in mat.items():
                        mat[k] = torch.cat([v, torch.zeros(M_mk, v.shape[1], device=DEVICE)], 0)
                buf = gs_deferred.splat_gbuffer(
                    mr, qr, sr, orr, viewmat_t, K_rt, W_r, H_r, mat, rad)
                gs_deferred.normalize_normals(buf)
                if args.gi_filter > 0:
                    gs_deferred.filter_irradiance(buf, iters=args.gi_filter)
                gs_lin = gs_deferred.shade_pixels(buf, None)
                if args.dump_gbuffer and fi == 0:
                    np.savez_compressed(
                        out_dir / "gbuffer.npz",
                        **{k: v.detach().cpu().numpy() for k, v in buf.items()},
                        shaded=gs_lin.detach().cpu().numpy())
                    # per-gaussian shading field S (linear, WITHOUT albedo):
                    # S = direct/albedo-independent part is not separable for
                    # the direct term (PBR diffuse already multiplied albedo),
                    # so store shaded_room and albedo so downstream can form
                    # S = shaded/albedo per gaussian for intrinsic residual work
                    torch.save({"shaded_room": shaded_room.detach().cpu(),
                                "L_direct": L_direct_room.detach().cpu(),
                                "E_room": E_room.detach().cpu()},
                               out_dir / "pergauss_shading.pt")
                    print(f"  G-buffer dumped -> {out_dir/'gbuffer.npz'}")
                gs_img = (_tonemap(gs_lin).cpu().numpy() * 255).astype(np.uint8)
                gs_depth = buf["depth"].cpu().numpy()
            elif gs_mod is not None:
                # --residual-mode gt: draw the 3DGS EXACTLY as it was trained --
                # full SH, view dependent -- and multiply by the object's
                # modulation, rasterised as its own channel so it is resolved
                # with the same alpha weights. Where the insert does nothing the
                # modulation is 1 and the room is bit-for-bit the trained render;
                # no colour shift, no desaturation, no inherited model error.
                mr, qr, sr, orr = means_t, quats_t, scales_t, opa_t
                out_sh, _, _ = rasterization(
                    means=mr, quats=qr, scales=sr, opacities=orr,
                    colors=colors_sh_t, viewmats=viewmat_t, Ks=K_rt,
                    width=W_r, height=H_r, sh_degree=sh_deg_room,
                    near_plane=0.01, render_mode="RGB+ED")
                if args.dump_modulation and fi == 0:
                    _o, _a, _ = rasterization(
                        means=mr, quats=qr, scales=sr, opacities=orr,
                        colors=gs_mod, viewmats=viewmat_t, Ks=K_rt,
                        width=W_r, height=H_r, sh_degree=None,
                        near_plane=0.01, render_mode="RGB")
                    _aa = (_a[0] if _a.dim() == 4 else _a[0].unsqueeze(-1)).clamp_min(1e-6)
                    _mm = _post_modulation(
                        _o[0] / _aa, args.modulation_blur, args.modulation_mono,
                        *args.residual_gain_range).clamp(0, 1)
                    Image.fromarray((_mm.cpu().numpy() * 255).astype(np.uint8)) \
                        .save(out_dir / "modulation.png")
                    print(f"  modulation map -> {out_dir/'modulation.png'}")
                out_md, a_md, _ = rasterization(
                    means=mr, quats=qr, scales=sr, opacities=orr,
                    colors=gs_mod, viewmats=viewmat_t, Ks=K_rt,
                    width=W_r, height=H_r, sh_degree=None,
                    near_plane=0.01, render_mode="RGB")
                _a = (a_md[0] if a_md.dim() == 4 else a_md[0].unsqueeze(-1)).clamp_min(1e-6)
                mod_img = _post_modulation(
                    out_md[0] / _a, args.modulation_blur, args.modulation_mono,
                    *args.residual_gain_range)
                gs_img = ((out_sh[0, ..., :3] * mod_img).clamp(0, 1)
                          .cpu().numpy() * 255).astype(np.uint8)
                gs_depth = out_sh[0, ..., 3].cpu().numpy()
                if args.show_light_marker:
                    print("  NOTE: --show-light-marker is ignored in --residual-mode gt")
                shaded_srgb = None
            else:
                shaded_srgb = _tonemap(shaded_room)
                mr, qr, sr, orr = means_t, quats_t, scales_t, opa_t
                cr = shaded_srgb
                if args.show_light_marker:
                    M_mk = mk_pos.shape[0]
                    mr = torch.cat([means_t, mk_pos], 0)
                    qr = torch.cat([quats_t, marker_quat.expand(M_mk, -1)], 0)
                    sr = torch.cat([scales_t, mk_scl], 0)
                    orr = torch.cat([opa_t, mk_opa], 0)
                    cr = torch.cat([shaded_srgb, mk_col], 0)
                out_g, _, _ = rasterization(
                    means=mr, quats=qr, scales=sr, opacities=orr, colors=cr,
                    viewmats=viewmat_t, Ks=K_rt, width=W_r, height=H_r,
                    sh_degree=None, near_plane=0.01, render_mode="RGB+ED",
                )
                gs_img = (out_g[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                gs_depth = out_g[0, ..., 3].cpu().numpy()

            pp_on = (obj_tex is not None and not tower_on and not quake_on
                     and not args.env_light_only)
            if pp_on:
                # ---- per-pixel object shading ----------------------------
                # Smooth, light-dependent quantities (shadow, gathered ambient,
                # the split-sum specular cache) stay per vertex and ride the
                # rasteriser's interpolation; the material -- which is where the
                # high frequency actually lives -- is sampled at the pixel.
                V_c = chair_v.shape[0]
                ones_v = torch.ones((V_c, 1), device=DEVICE)
                amb_E_v = chair_amb_diff / (
                    chair_albedo * (1 - chair_metal).unsqueeze(-1)).clamp_min(1e-3)
                cols = [chair_v, chair_ng, chair_tg, chair_bg, chair_uv,
                        chair_matid.view(-1, 1).float(),
                        sh_chair.view(-1, 1).expand(V_c, 1), amb_E_v]
                has_spec = chair_spec_L0 is not None
                if has_spec:
                    cols += [chair_spec_L0.reshape(V_c, -1),
                             chair_spec_L1.reshape(V_c, -1)]
                for smp in chair_samples:
                    cols.append(smp[3] if smp[3] is not None else ones_v)
                attr_v = torch.cat([c.float() for c in cols], dim=1)
                mask_px, A, depth_px = _raster_attrs(
                    chair_v, chair_f, attr_v, w2c, K_r, W_r, H_r)
                P_px = A.shape[0]
                mesh_alpha = mask_px.detach().cpu().numpy()
                mesh_depth = depth_px.detach().cpu().numpy()
                mesh_img = np.zeros((H_r, W_r, 3), np.uint8)
                if P_px > 0:
                    pos_px = A[:, 0:3]
                    F_n = torch.nn.functional.normalize
                    ng = F_n(A[:, 3:6], dim=-1)
                    tg = F_n(A[:, 6:9], dim=-1)
                    bg = F_n(A[:, 9:12], dim=-1)
                    uv_px = A[:, 12:14]
                    mid = A[:, 14].round().long().clamp(0, len(obj_tex) - 1)
                    sh_px = A[:, 15:16]
                    ambE_px = A[:, 16:19]
                    off = 19
                    if has_spec:
                        L0_px = A[:, off:off + 18].reshape(P_px, 6, 3); off += 18
                        L1_px = A[:, off:off + 18].reshape(P_px, 6, 3); off += 18
                    alb = torch.zeros((P_px, 3), device=DEVICE)
                    rgh = torch.zeros((P_px,), device=DEVICE)
                    mtl = torch.zeros((P_px,), device=DEVICE)
                    nts = torch.zeros((P_px, 3), device=DEVICE); nts[:, 2] = 1.0
                    for i_m, tx in enumerate(obj_tex):
                        selm = mid == i_m
                        n_sel = int(selm.sum())
                        if n_sel == 0:
                            continue
                        uvm = uv_px[selm]
                        alb[selm] = (_sample_tex(tx["base"], uvm) if tx["base"] is not None
                                     else tx["fb"].view(1, 3).expand(n_sel, 3))
                        if tx["nrm"] is not None:
                            nm = _sample_tex(tx["nrm"], uvm)
                            nm = torch.cat([nm[:, :2], nm[:, 2:3].clamp_min(0.01)], 1)
                            nts[selm] = F_n(nm, dim=-1)
                        if tx["mr"] is not None:
                            mr = _sample_tex(tx["mr"], uvm)
                            rgh[selm] = mr[:, 0]; mtl[selm] = mr[:, 1]
                        else:
                            rgh[selm] = tx["rough"]; mtl[selm] = tx["metal"]
                    if args.chair_roughness != 0.35:
                        rgh = torch.full_like(rgh, float(args.chair_roughness))
                    if args.chair_metallic != 0.0:
                        mtl = torch.full_like(mtl, float(args.chair_metallic))
                    if float(args.chair_metallic_max) < 1.0:
                        mtl = mtl.clamp(max=float(args.chair_metallic_max))
                    rgh = rgh.clamp(0.02, 1.0)
                    n_px = F_n(nts[:, 0:1] * tg + nts[:, 1:2] * bg
                               + nts[:, 2:3] * ng, dim=-1)
                    d_sh = torch.zeros((P_px, 3), device=DEVICE)
                    d_no = torch.zeros((P_px, 3), device=DEVICE)
                    for k_s, smp in enumerate(chair_samples):
                        lp_s, lc_s, pw_s, _v, r2_s, ln_s, use_sh = smp
                        val = shade_point_light_pbr(
                            pos_px, n_px, alb, rgh, mtl, cam_pos_t,
                            lp_s, lc_s, pw_s, r2_min=r2_s, light_normal=ln_s)
                        val = val * A[:, off + k_s:off + k_s + 1]
                        if use_sh:
                            d_sh = d_sh + val
                        else:
                            d_no = d_no + val
                    if disco_dirs_t is not None:
                        d_sh = d_sh * disco_gate(pos_px, light_pos_t, disco_dirs_t)
                    lin_px = (d_sh * sh_px + d_no
                              + ambE_px * alb * (1 - mtl).unsqueeze(-1))
                    if has_spec:
                        m_p = mtl.clamp(0.0, 1.0).unsqueeze(-1)
                        ks_p = 0.04 * (1 - m_p) + alb * m_p
                        spec_p = (ks_p * _lerp_spec(L0_px, rgh)
                                  + _lerp_spec(L1_px, rgh))
                        lin_px = lin_px + spec_p * float(args.indirect_mul)
                    # same tonemap as the room
                    img_t = torch.zeros((H_r, W_r, 3), device=DEVICE)
                    img_t[mask_px] = _tonemap(lin_px.clamp_min(0))
                    mesh_img = (img_t.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
                mesh_img = np.ascontiguousarray(mesh_img[::-1])
                mesh_depth = np.ascontiguousarray(mesh_depth[::-1])
                mesh_alpha = np.ascontiguousarray(mesh_alpha[::-1])
            else:
                mesh_img, mesh_depth, mesh_alpha = render_mesh_with_colors(
                    chair_v, chair_f, shaded_chair.clamp_min(0), w2c, K_r, W_r, H_r,
                )
            if args.no_object:
                mesh_alpha = np.zeros_like(mesh_alpha)

            # composite
            gs_d_filled = np.where(gs_depth > 1e-3, gs_depth, np.inf).astype(np.float32)
            mesh_d_filled = np.where(mesh_alpha, mesh_depth, np.inf).astype(np.float32)
            mesh_on_top = mesh_alpha & (mesh_d_filled < gs_d_filled)
            composite = np.where(mesh_on_top[..., None], mesh_img, gs_img).astype(np.uint8)
            if ssaa > 1:
                # Resolve in LINEAR light: averaging sRGB values darkens edges
                # and tints them, which is the opposite of what antialiasing is
                # supposed to do.
                c = composite.astype(np.float32) / 255.0
                c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
                # Gaussian prefilter before the decimation: the box average
                # alone lets sub-pixel structure (the rattan weave, the 3DGS
                # wood-grain stipple) alias through and CRAWL when the camera
                # pans -- the trembling readable in the inter-frame difference.
                from scipy.ndimage import gaussian_filter1d
                _sig = 0.5 * ssaa
                c = gaussian_filter1d(c, _sig, axis=0, mode="nearest")
                c = gaussian_filter1d(c, _sig, axis=1, mode="nearest")
                c = c.reshape(H, ssaa, W, ssaa, 3).mean(axis=(1, 3))
                c = np.where(c <= 0.0031308, c * 12.92,
                             1.055 * np.power(c.clip(min=0), 1 / 2.4) - 0.055)
                composite = (c.clip(0, 1) * 255).astype(np.uint8)
            if denoiser is not None:
                composite = denoiser(composite)
            Image.fromarray(composite).save(frames_dir / f"f_{fi:04d}.png")

            if (fi + 1) % 5 == 0 or fi + 1 == args.n_frames:
                el = time.time() - t_start
                eta = el / (fi + 1) * (args.n_frames - (fi + 1))
                print(f"  {fi + 1}/{args.n_frames}  light={light_pos_np.tolist()}  "
                      f"elapsed={el:.0f}s  ETA={eta:.0f}s")

        # ---- encode MP4 + GIF ----
        ffmpeg = find_ffmpeg()
        if args.no_encode:
            if args.keep_frames:
                keep = out_dir / "frames"
                if keep.exists():
                    shutil.rmtree(keep)
                shutil.copytree(frames_dir, keep)
                print(f"  kept {len(list(keep.glob('f_*.png')))} frames in {keep} (no encode)")
            return
        mp4 = out_dir / "shadow_sweep.mp4"
        gif = out_dir / "shadow_sweep.gif"
        print(f"\nEncoding MP4 → {mp4}")
        subprocess.run([
            ffmpeg, "-y", "-loglevel", "error",
            "-framerate", str(args.fps),
            "-i", str(frames_dir / "f_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            str(mp4),
        ], check=True)
        # Palette-based GIF for clean colours.
        print(f"Encoding GIF → {gif}")
        palette = frames_dir / "palette.png"
        subprocess.run([
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(frames_dir / "f_%04d.png"),
            "-vf", "palettegen=max_colors=256:stats_mode=full",
            str(palette),
        ], check=True)
        # subtle ordered (bayer) dither: keeps flat boxes/ball solid (unlike
        # error-diffusion stipple) while avoiding the colour banding dither=none
        # gives on the smooth wall/floor gradients.
        subprocess.run([
            ffmpeg, "-y", "-loglevel", "error",
            "-framerate", str(args.fps),
            "-i", str(frames_dir / "f_%04d.png"),
            "-i", str(palette),
            "-lavfi", f"fps={args.fps},paletteuse=dither=bayer:bayer_scale=5",
            str(gif),
        ], check=True)
        # Full-colour animated WebP: ~16M colours (vs GIF's 256), so the smooth
        # wall/floor gradients and shading survive; usually smaller than the GIF.
        # OFF by default -- libwebp_anim is single-threaded and takes minutes on
        # a few hundred frames, which is dead time when the mp4 is the deliverable.
        if args.webp:
            webp = out_dir / "shadow_sweep.webp"
            print(f"Encoding WebP → {webp}")
            try:
                subprocess.run([
                    ffmpeg, "-y", "-loglevel", "error",
                    "-framerate", str(args.fps),
                    "-i", str(frames_dir / "f_%04d.png"),
                    "-vcodec", "libwebp_anim", "-lossless", "0", "-q:v", "88",
                    "-compression_level", "6", "-loop", "0", "-an",
                    str(webp),
                ], check=True)
            except subprocess.CalledProcessError:
                print("  (libwebp_anim unavailable; skipped WebP)")
        # Last frame as representative still
        Image.fromarray(composite).save(out_dir / "last_frame.png")
        if args.keep_frames:
            keep = out_dir / "frames"
            if keep.exists():
                shutil.rmtree(keep)
            shutil.copytree(frames_dir, keep)
            print(f"  kept {len(list(keep.glob('f_*.png')))} PNG frames in {keep}")
        print(f"Done. {mp4}  +  {gif}")
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)
        if denoiser is not None:
            denoiser.close()


if __name__ == "__main__":
    main()
