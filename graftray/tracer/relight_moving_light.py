"""Relight a 3DGS scene with a MOVING point light — IIF-style demo video.

Fixed camera (or a few), a point light traversing a parametric path, output
a frame sequence + MP4 showing how the room responds to the light's motion.
This is the "see the relighting working" deliverable, distinct from the
static-envmap multi-view comparison.

Shading per Gaussian (linear domain, summed):
    direct     = albedo·(1 - metal)·max(0,N·L)·I·C / r²        Lambertian
               + F_schlick·max(0,N·H)^k·I·C / r²                Phong specular
    ambient    = optional SH-L2 envmap (cheap)                  (default off)
    indirect   = static baked indirect.pt (no per-frame relight)
    emission   = static per-Gaussian emission.pt

Then linear → sRGB → gsplat rasterise → ffmpeg.

Light paths:
    orbit      circular path at ceiling height around scene XZ-centre
    line       linear sweep along the room's long axis at eye level
    lissajous  Lissajous figure across the room (smooth, covers more ground)

Usage:
    python -m graftray.tracer.relight_moving_light \\
        --ply inputs/rooms/ply/Academic_Dorm_Room_Set.ply \\
        --dataset inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set \\
        --materials-dir inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set/refined_gi_v2 \\
        --camera-idx 100 --n-frames 60
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402
from graftray.tracer.train_pbr_gsplat import bake_envmap_sh, DEVICE  # noqa: E402


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(0).pow(1 / 2.4) - 0.055)


def sh_l2_eval(n: torch.Tensor, sh: torch.Tensor) -> torch.Tensor:
    """Eval 9-coef SH-L2 at directions n (..., 3). sh: (9, 3). Returns (..., 3)."""
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    b = torch.stack([
        torch.ones_like(x) * 0.282095,
        0.488603 * y,
        0.488603 * z,
        0.488603 * x,
        1.092548 * x * y,
        1.092548 * y * z,
        0.315392 * (3 * z * z - 1),
        1.092548 * x * z,
        0.546274 * (x * x - y * y),
    ], dim=-1)  # (..., 9)
    return b @ sh  # (..., 3)


def light_path_position(t: float, path: str, center: np.ndarray,
                        half_extent: np.ndarray) -> np.ndarray:
    """t ∈ [0, 1] returns world position. `center` is the path centre (typically
    derived from camera positions so it lies inside the room); `half_extent` is
    the per-axis half-range of motion (also camera-derived)."""
    light_y = center[1]  # caller pre-applies any Y offset (see derive_path_frame)
    if path == "orbit":
        theta = 2.0 * math.pi * t
        r = 0.6 * 0.5 * (half_extent[0] + half_extent[2])
        return np.array([center[0] + r * math.cos(theta),
                         light_y,
                         center[2] + r * math.sin(theta)], dtype=np.float32)
    if path == "line":
        # Sweep along Z (longest axis is usually Z in these scenes)
        z = center[2] + (2 * t - 1) * 0.8 * half_extent[2]
        return np.array([center[0], light_y, z], dtype=np.float32)
    if path == "lissajous":
        # 3:2 Lissajous in XZ plane
        x = center[0] + 0.8 * half_extent[0] * math.sin(3.0 * math.pi * t)
        z = center[2] + 0.8 * half_extent[2] * math.sin(2.0 * math.pi * t)
        return np.array([x, light_y, z], dtype=np.float32)
    raise ValueError(f"unknown path: {path}")


def derive_path_frame(cams_json: dict, override_center, y_offset: float):
    """Light-path centre + half-extent, derived from camera positions so the
    light stays inside the room. Bbox-of-Gaussians is unreliable here because
    floater Gaussians outside the room dominate the percentile bounds.

    Returns:
        center      (3,) world-space path centre (light Y already offset)
        half_extent (3,) per-axis radius for orbit / line / lissajous paths
    """
    cam_pos = np.array([
        np.linalg.inv(np.array(f["w2c"], dtype=np.float32))[:3, 3]
        for f in cams_json["frames"]
    ], dtype=np.float32)
    if override_center is not None:
        cc = np.array(override_center, dtype=np.float32)
    else:
        cc = np.median(cam_pos, axis=0)
    half = 0.5 * (cam_pos.max(axis=0) - cam_pos.min(axis=0))
    # Tighten Y: cameras are eye-level so cam-Y spread is small (≈head-bob);
    # use mean cam-Y as path-Y baseline, then user-controlled offset.
    cc = cc.copy()
    cc[1] = cam_pos[:, 1].mean() + y_offset
    # Floor on XZ half: at least 0.3m so orbit isn't a dot when all cameras
    # are clustered near one corner.
    half[0] = max(half[0], 0.3)
    half[2] = max(half[2], 0.3)
    return cc.astype(np.float32), half.astype(np.float32)


def shade_point_light(means_t, normals_t, albedo_t, rough_t, metal_t,
                      cam_pos: torch.Tensor, light_pos: torch.Tensor,
                      light_color: torch.Tensor, light_power: float,
                      spec_exp: float = 64.0):
    """Direct point-light shading (Lambertian + Phong) at each Gaussian centre."""
    V = cam_pos.view(1, 3) - means_t                                # (N, 3)
    V = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    NoV = (normals_t * V).sum(dim=-1, keepdim=True)
    N = torch.where(NoV < 0, -normals_t, normals_t)
    NoV = NoV.abs().clamp_min(1e-4)

    L_vec = light_pos.view(1, 3) - means_t
    r2 = (L_vec * L_vec).sum(dim=-1, keepdim=True).clamp_min(1e-4)
    L = L_vec / r2.sqrt()
    NoL = (N * L).sum(dim=-1, keepdim=True).clamp_min(0)

    H = V + L
    H = H / H.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    NoH = (N * H).sum(dim=-1, keepdim=True).clamp_min(0)

    light_rgb = light_color.view(1, 3) * (light_power / r2)         # (N, 3)
    F0 = 0.04 * (1 - metal_t).unsqueeze(-1) + albedo_t * metal_t.unsqueeze(-1)
    F = F0 + (1 - F0) * (1 - NoL).pow(5)

    diffuse = albedo_t * (1 - metal_t.unsqueeze(-1)) * NoL * light_rgb
    specular = F * NoH.pow(spec_exp) * light_rgb * (1 - rough_t.unsqueeze(-1))
    return diffuse + specular


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", default=None,
                    help="Where the .pt material files live (default --dataset)")
    ap.add_argument("--out", default=None,
                    help="Output dir (default <dataset>/relit_moving/<path>_<material_dir>)")
    ap.add_argument("--camera-idx", type=int, nargs="+", default=[100],
                    help="One or more camera indices from cameras.json (each → its own video)")
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--path", choices=["orbit", "line", "lissajous"], default="orbit")
    ap.add_argument("--light-color", type=float, nargs=3, default=[1.0, 0.95, 0.85],
                    help="RGB tint of the light (default warm-white)")
    ap.add_argument("--light-power", type=float, default=8.0,
                    help="Intensity scaling (units roughly = candela)")
    ap.add_argument("--spec-exp", type=float, default=64.0, help="Phong specular exponent")
    ap.add_argument("--with-env", action="store_true", default=False,
                    help="Also bake own-scene env SH-L2 as a faint ambient term")
    ap.add_argument("--with-indirect", action="store_true", default=True,
                    help="Add static baked indirect.pt (default ON if present)")
    ap.add_argument("--no-indirect", dest="with_indirect", action="store_false")
    ap.add_argument("--with-emission", action="store_true", default=True,
                    help="Add static emission.pt (default ON if present)")
    ap.add_argument("--no-emission", dest="with_emission", action="store_false")
    ap.add_argument("--light-center", type=float, nargs=3, default=None,
                    help="Manual XYZ override for the light-path centre (world coords). "
                         "Default: derived from cameras.json so the light stays inside the room.")
    ap.add_argument("--light-y-offset", type=float, default=-0.4,
                    help="Vertical offset applied to the camera-derived light centre. "
                         "Negative pushes the light towards the ceiling in this dataset "
                         "(camera Y is roughly eye level; -0.4 ≈ ~40cm above eye).")
    ap.add_argument("--show-light-marker", action="store_true", default=True,
                    help="Render a small bright sphere (+halo) at the light position so it's visible.")
    ap.add_argument("--no-light-marker", dest="show_light_marker", action="store_false")
    ap.add_argument("--marker-core-radius", type=float, default=0.05,
                    help="Bright-core Gaussian scale (world units, ≈ metres). Default 5 cm.")
    ap.add_argument("--marker-halo-radius", type=float, default=0.18,
                    help="Soft-halo Gaussian scale (world units). Default 18 cm.")
    ap.add_argument("--shadow-bvh", action="store_true", default=False,
                    help="Per-frame ray-traced shadows from the point light via r3dg's "
                         "CUDA LBVH (one ray per Gaussian to the light, ~1-2 s/frame).")
    ap.add_argument("--shadow-strength", type=float, default=0.7,
                    help="Soft-blend the binary BVH visibility into the direct term: "
                         "direct *= (1 - strength) + strength * vis. 1.0 = hard shadows; "
                         "0.7 keeps some ambient floor so floater Gaussians along the ray "
                         "don't kill the whole wall when the BVH transmittance flips below 0.9.")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    mat_dir = Path(args.materials_dir) if args.materials_dir else dataset
    out_root = Path(args.out) if args.out else (dataset / "relit_moving" / f"{args.path}_{mat_dir.name}")
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Materials dir: {mat_dir}")
    xyz, quats, scales, opacity, colors_sh, sh_deg = load_ply_gsplat(Path(args.ply))
    albedo_srgb = torch.load(mat_dir / "albedo.pt").float()
    rough_srgb = torch.load(mat_dir / "roughness.pt").float()
    metal_srgb = torch.load(mat_dir / "metallic.pt").float()
    normals = np.load(dataset / "normals.npy")
    albedo_lin = srgb_to_linear(albedo_srgb.clamp(0, 1)).to(DEVICE)
    roughness = rough_srgb.mean(dim=1).clamp(0.02, 1.0).to(DEVICE)
    metallic = metal_srgb.mean(dim=1).clamp(0.0, 1.0).to(DEVICE)

    emission_t = (torch.load(mat_dir / "emission.pt").float()
                  if args.with_emission and (mat_dir / "emission.pt").exists()
                  else torch.zeros_like(albedo_lin)).to(DEVICE)
    indirect_t = (torch.load(mat_dir / "indirect.pt").float()
                  if args.with_indirect and (mat_dir / "indirect.pt").exists()
                  else torch.zeros_like(albedo_lin)).to(DEVICE)
    print(f"  emission active={emission_t.any().item()}  indirect active={indirect_t.any().item()}")

    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)
    normals_t = torch.from_numpy(normals).to(DEVICE)

    # Env SH centre still from Gaussian percentile bbox; only the light-path
    # frame needs to be inside the room (see derive_path_frame below).
    keep = opacity > 0.1
    bbox_lo = np.percentile(xyz[keep], 2, axis=0)
    bbox_hi = np.percentile(xyz[keep], 98, axis=0)
    env_sh_center = 0.5 * (bbox_lo + bbox_hi)
    env_sh_t = None
    if args.with_env:
        env_sh_np = bake_envmap_sh(xyz, quats, scales, opacity, colors_sh, sh_deg, env_sh_center)
        env_sh_t = torch.from_numpy(env_sh_np).to(DEVICE) * 0.15  # faint ambient

    # cameras
    cams = json.load(open(dataset / "cameras.json"))
    center, half_extent = derive_path_frame(
        cams, args.light_center, args.light_y_offset,
    )
    print(f"  light-path centre: {center.tolist()}  half_extent: {half_extent.tolist()}")
    K_np = np.array([
        [cams["intrinsics"]["fx"], 0, cams["intrinsics"]["cx"]],
        [0, cams["intrinsics"]["fy"], cams["intrinsics"]["cy"]],
        [0, 0, 1.0],
    ], dtype=np.float32)
    W = int(cams["intrinsics"]["w"])
    H = int(cams["intrinsics"]["h"])
    K_t = torch.from_numpy(K_np).to(DEVICE).unsqueeze(0)

    light_color_t = torch.tensor(args.light_color, dtype=torch.float32, device=DEVICE)

    # Optional BVH for per-frame point-light shadows. Built once over all
    # Gaussians; each frame shoots one ray from every Gaussian centre toward
    # the moving light position and queries transmittance to attenuate direct.
    raytracer = None
    bvh_symm_inv = None
    if args.shadow_bvh:
        from graftray.tracer.r3dg_bvh import RayTracer, covariance_packed
        print("  building r3dg LBVH for ray-traced shadows…")
        raytracer = RayTracer(means_t, scales_t, quats_t)
        bvh_symm_inv = covariance_packed(scales_t, quats_t, inverse=True)

    # Light-marker Gaussians: a bright core + a soft warm halo at the light position.
    # Built per-frame inside the loop by concatenating two extra Gaussians onto
    # the scene tensors. Identity quat, isotropic scale, full opacity for the
    # core / lower opacity for the halo.
    marker_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE).unsqueeze(0)  # wxyz identity
    marker_core_scale = torch.full((1, 3), float(args.marker_core_radius), device=DEVICE)
    marker_halo_scale = torch.full((1, 3), float(args.marker_halo_radius), device=DEVICE)
    marker_core_opa = torch.tensor([1.0], device=DEVICE)
    marker_halo_opa = torch.tensor([0.45], device=DEVICE)
    # Incandescent-bulb aesthetic: saturated yellow-orange core, warm-amber halo.
    # These contrast against white walls and white ceiling so the bulb is
    # always visible against the (white) illumination it casts.
    marker_core_color = torch.tensor([[1.0, 0.78, 0.20]], device=DEVICE)
    marker_halo_color = torch.tensor([[1.0, 0.55, 0.10]], device=DEVICE)

    ffmpeg = next((p for p in [
        shutil.which("ffmpeg"),
    ] if p and Path(p).exists()), None)
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found")

    for ci in args.camera_idx:
        if ci < 0 or ci >= len(cams["frames"]):
            print(f"  skip camera {ci} (out of range)")
            continue
        fr = cams["frames"][ci]
        w2c = np.array(fr["w2c"], dtype=np.float32)
        c2w = np.linalg.inv(w2c)
        cam_pos_t = torch.from_numpy(c2w[:3, 3]).to(DEVICE)
        viewmat_t = torch.from_numpy(w2c).to(DEVICE).unsqueeze(0)
        cam_dir = out_root / f"cam{ci:04d}"
        cam_dir.mkdir(exist_ok=True)
        frames_dir = Path(tempfile.mkdtemp(prefix=f"mv_cam{ci}_"))
        print(f"camera {ci}: rendering {args.n_frames} frames → {cam_dir}")

        try:
            for fi in range(args.n_frames):
                t = fi / args.n_frames
                light_pos_np = light_path_position(t, args.path, center, half_extent)
                light_pos_t = torch.from_numpy(light_pos_np).to(DEVICE)

                direct = shade_point_light(
                    means_t, normals_t, albedo_lin, roughness, metallic,
                    cam_pos_t, light_pos_t, light_color_t, args.light_power,
                    spec_exp=args.spec_exp,
                )
                if raytracer is not None:
                    # One ray per Gaussian toward the light; visibility ∈ {0, 1}.
                    L_vec = light_pos_t.view(1, 3) - means_t
                    L_dist = L_vec.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                    L_dir = L_vec / L_dist
                    sh = raytracer.trace_visibility(
                        means_t, L_dir, means_t, bvh_symm_inv, opa_t, normals_t,
                    )["visibility"]
                    sh_soft = (1.0 - args.shadow_strength) + args.shadow_strength * sh
                    direct = direct * sh_soft
                shaded = direct + emission_t + \
                    indirect_t * albedo_lin * (1 - metallic).unsqueeze(-1)
                if env_sh_t is not None:
                    n_for_env = normals_t  # unsigned; small ambient is OK
                    shaded = shaded + sh_l2_eval(n_for_env, env_sh_t) * albedo_lin \
                        * (1 - metallic).unsqueeze(-1)

                shaded_srgb = linear_to_srgb(shaded.clamp_min(0)).clamp(0, 1)

                if args.show_light_marker:
                    marker_means = torch.stack([light_pos_t, light_pos_t], dim=0)
                    means_render = torch.cat([means_t, marker_means], dim=0)
                    quats_render = torch.cat(
                        [quats_t, marker_quat.expand(2, -1)], dim=0)
                    scales_render = torch.cat(
                        [scales_t, marker_core_scale, marker_halo_scale], dim=0)
                    opa_render = torch.cat(
                        [opa_t, marker_core_opa, marker_halo_opa], dim=0)
                    colors_render = torch.cat(
                        [shaded_srgb, marker_core_color, marker_halo_color], dim=0)
                else:
                    means_render = means_t
                    quats_render = quats_t
                    scales_render = scales_t
                    opa_render = opa_t
                    colors_render = shaded_srgb

                rgb, _, _ = rasterization(
                    means=means_render, quats=quats_render, scales=scales_render,
                    opacities=opa_render, colors=colors_render,
                    viewmats=viewmat_t, Ks=K_t, width=W, height=H,
                    sh_degree=None, near_plane=0.01, render_mode="RGB",
                )
                img = (rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                Image.fromarray(img, "RGB").save(frames_dir / f"f_{fi:04d}.png")
                if (fi + 1) % 20 == 0 or fi + 1 == args.n_frames:
                    print(f"  frame {fi + 1}/{args.n_frames}")

            mp4 = cam_dir / f"moving_{args.path}.mp4"
            subprocess.run([
                ffmpeg, "-y", "-loglevel", "error",
                "-framerate", str(args.fps),
                "-i", str(frames_dir / "f_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                str(mp4),
            ], check=True)
            # Also save a representative still
            Image.fromarray(img, "RGB").save(cam_dir / "last_frame.png")
            print(f"  wrote {mp4}")
        finally:
            shutil.rmtree(frames_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
