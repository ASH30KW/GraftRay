"""Insert a .glb mesh into a 3DGS scene WITH cross-shadows:
  - chair receives shadows from room geometry            (r3dg LBVH over room Gaussians)
  - chair self-shadows                                    (Warp wp.Mesh BVH over chair tris)
  - room receives shadow cast by the chair                (Warp wp.Mesh BVH over chair tris)

Both objects are shaded with the SAME single point light (Lambert + Phong),
matching graftray/tracer/relight_moving_light.py's shading model so the chair stops
looking pasted-on.

Output PNG via depth-composited gsplat (room) + nvdiffrast (chair) passes.

Usage:
    python -m graftray.composite.insert_object_shadowed \\
        --ply inputs/rooms/ply/Academic_Dorm_Room_Set.ply \\
        --glb inputs/objects/orange_armchair.glb \\
        --dataset inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set \\
        --materials-dir inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set/refined_gi_bvh \\
        --camera-idx 100 \\
        --place-xz 0 2.0 --floor-y 1.4 --yaw 0 --scale 1.0 \\
        --light-pos 0.5 -1.4 2.5 --light-power 12.0 \\
        --out outputs/insert/dorm_armchair_shadowed.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import warp as wp
try:
    import nvdiffrast.torch as dr
except ImportError:            # only render_mesh_with_colors needs it; importers
    dr = None                  # such as optimize_point_light never call it

from PIL import Image
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402
from graftray.tracer.relight_moving_light import (srgb_to_linear, linear_to_srgb,  # noqa: E402
                                    shade_point_light)
from graftray.composite.insert_object import (load_glb_as_one_mesh, rotation_y,  # noqa: E402
                             opencv_w2c_to_gl_view, proj_from_intrinsics)
from graftray.tracer.r3dg_bvh import RayTracer, covariance_packed  # noqa: E402
from graftray.materials.normals_from_depth import depth_to_normals  # noqa: E402

DEVICE = "cuda"
wp.init()

import math  # noqa: E402


def cone_sample_dirs(L_dir: torch.Tensor, n_samples: int, half_angle_deg: float,
                     seed: int = 0) -> torch.Tensor:
    """Jitter rays inside a cone of half-angle `half_angle_deg` around L_dir.
    Returns (R, S, 3) unit vectors; S=1 case is exactly L_dir."""
    if n_samples <= 1:
        return L_dir.unsqueeze(1)
    R = L_dir.shape[0]
    angle = math.radians(half_angle_deg)
    cos_max = math.cos(angle)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.rand(R, n_samples, 2, generator=gen).to(L_dir.device)
    cos_t = 1.0 - u[..., 0] * (1.0 - cos_max)          # ∈ [cos_max, 1]
    sin_t = (1.0 - cos_t * cos_t).clamp_min(0).sqrt()
    phi = 2.0 * math.pi * u[..., 1]
    local = torch.stack([sin_t * phi.cos(), sin_t * phi.sin(), cos_t], dim=-1)  # (R,S,3)

    n = L_dir.unsqueeze(1)                              # (R, 1, 3)
    helper = torch.where(n[..., 1:2].abs() < 0.9,
                         torch.tensor([0.0, 1.0, 0.0], device=L_dir.device),
                         torch.tensor([1.0, 0.0, 0.0], device=L_dir.device))
    t = torch.linalg.cross(n.expand_as(local), helper.expand_as(local), dim=-1)
    t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = torch.linalg.cross(n.expand_as(local), t, dim=-1)
    world = (local[..., 0:1] * t + local[..., 1:2] * b
             + local[..., 2:3] * n.expand_as(local))
    return world / world.norm(dim=-1, keepdim=True).clamp_min(1e-8)


# ---------- Warp shadow kernel against the chair mesh ----------

@wp.kernel
def chair_blocks_shadow(
    mesh_id: wp.uint64,
    rays_o: wp.array(dtype=wp.vec3),
    rays_d: wp.array(dtype=wp.vec3),
    max_t: wp.array(dtype=wp.float32),
    out_vis: wp.array(dtype=wp.float32),  # 1 if free path, 0 if chair blocks
):
    tid = wp.tid()
    hit = wp.mesh_query_ray_anyhit(mesh_id, rays_o[tid], rays_d[tid], max_t[tid], -1)
    if hit:
        out_vis[tid] = 0.0
    else:
        out_vis[tid] = 1.0


@wp.kernel
def chair_hit_face(
    mesh_id: wp.uint64,
    rays_o: wp.array(dtype=wp.vec3),
    rays_d: wp.array(dtype=wp.vec3),
    max_t: wp.array(dtype=wp.float32),
    out_face: wp.array(dtype=wp.int32),   # -1 when the ray misses
    out_uv: wp.array(dtype=wp.vec2),      # barycentrics of the hit
):
    tid = wp.tid()
    t = float(0.0); u = float(0.0); v = float(0.0)
    sign = float(0.0); n = wp.vec3(); f = int(0)
    if wp.mesh_query_ray(mesh_id, rays_o[tid], rays_d[tid], max_t[tid],
                         t, u, v, sign, n, f):
        out_face[tid] = f
        out_uv[tid] = wp.vec2(u, v)
    else:
        out_face[tid] = -1
        out_uv[tid] = wp.vec2(0.0, 0.0)


def chair_hit(mesh_id: int, rays_o_np: np.ndarray, rays_d_np: np.ndarray,
              max_t_np: np.ndarray):
    """Which object triangle each ray hits, and where. (-1 = miss.)

    chair_visibility answers only "was I blocked"; a bounce needs to know WHAT
    blocked it, so the receiver can pick up that patch's colour instead of just
    losing light. Same rays, same BVH -- one kernel instead of two passes.
    """
    n = rays_o_np.shape[0]
    rays_o = wp.array(rays_o_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")
    rays_d = wp.array(rays_d_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")
    max_t = wp.array(max_t_np.astype(np.float32), dtype=wp.float32, device="cuda:0")
    face = torch.empty(n, dtype=torch.int32, device=DEVICE)
    uv = torch.empty(n, 2, dtype=torch.float32, device=DEVICE)
    wp.launch(chair_hit_face, dim=n,
              inputs=[mesh_id, rays_o, rays_d, max_t,
                      wp.from_torch(face, dtype=wp.int32),
                      wp.from_torch(uv, dtype=wp.vec2)],
              device="cuda:0")
    wp.synchronize_device("cuda:0")
    return face.long(), uv


def chair_visibility_gpu(mesh_id: int, rays_o: torch.Tensor, rays_d: torch.Tensor,
                         max_t: torch.Tensor) -> torch.Tensor:
    """chair_visibility without the host round-trip: inputs stay on CUDA.

    The animated-object loop shoots 129 lights x 2M receivers = 258M rays per
    FRAME; the numpy version's cpu()->numpy->wp.array staging moves ~6 GB per
    frame before a single ray is traced. wp.from_torch aliases the CUDA
    tensors instead."""
    n = rays_o.shape[0]
    vis = torch.empty(n, dtype=torch.float32, device=rays_o.device)
    wp.launch(chair_blocks_shadow, dim=n,
              inputs=[mesh_id,
                      wp.from_torch(rays_o.contiguous(), dtype=wp.vec3),
                      wp.from_torch(rays_d.contiguous(), dtype=wp.vec3),
                      wp.from_torch(max_t.contiguous(), dtype=wp.float32),
                      wp.from_torch(vis, dtype=wp.float32)],
              device="cuda:0")
    return vis.unsqueeze(-1)


def chair_visibility(mesh_id: int, rays_o_np: np.ndarray, rays_d_np: np.ndarray,
                     max_t_np: np.ndarray) -> torch.Tensor:
    """Returns (R, 1) float visibility in {0, 1}: 1 if the ray reaches max_t
    without intersecting the chair mesh, 0 if blocked."""
    n = rays_o_np.shape[0]
    rays_o = wp.array(rays_o_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")
    rays_d = wp.array(rays_d_np.astype(np.float32), dtype=wp.vec3, device="cuda:0")
    max_t = wp.array(max_t_np.astype(np.float32), dtype=wp.float32, device="cuda:0")
    vis_buf = torch.empty(n, dtype=torch.float32, device=DEVICE)
    vis_wp = wp.from_torch(vis_buf, dtype=wp.float32)
    wp.launch(chair_blocks_shadow, dim=n,
              inputs=[mesh_id, rays_o, rays_d, max_t, vis_wp],
              device="cuda:0")
    wp.synchronize_device("cuda:0")
    return vis_buf.unsqueeze(-1)


# ---------- nvdiffrast mesh pass with externally supplied vertex colors ----------

def render_mesh_with_colors(verts_world: torch.Tensor, faces: torch.Tensor,
                            vcols_lit_lin: torch.Tensor,
                            w2c_cv: np.ndarray, K: np.ndarray, W: int, H: int):
    """Mesh raster + interpolation of caller-shaded per-vertex colours (linear).

    Returns (rgb_u8 (H,W,3), depth_eye (H,W) float32, alpha (H,W) bool).
    """
    view_gl = torch.from_numpy(opencv_w2c_to_gl_view(w2c_cv)).to(DEVICE)
    proj = torch.from_numpy(
        proj_from_intrinsics(K[0, 0], K[1, 1], K[0, 2], K[1, 2], W, H)
    ).to(DEVICE)
    mvp = proj @ view_gl

    v_h = torch.cat([verts_world, torch.ones_like(verts_world[:, :1])], dim=1)
    v_clip = (mvp @ v_h.T).T.contiguous().unsqueeze(0)

    if dr is None:
        raise RuntimeError("mesh rasterisation needs nvdiffrast; install it "
                           "(pip install git+https://github.com/NVlabs/nvdiffrast)")
    glctx = getattr(render_mesh_with_colors, "_ctx", None)
    if glctx is None:
        glctx = dr.RasterizeCudaContext()
        render_mesh_with_colors._ctx = glctx
    rast, _ = dr.rasterize(glctx, v_clip, faces.int(), resolution=(H, W))
    valid = rast[..., 3] > 0

    rgb_lin, _ = dr.interpolate(vcols_lit_lin.unsqueeze(0), rast, faces.int())
    rgb_lin = rgb_lin.clamp(0, 1).squeeze(0)

    v_cam = (view_gl @ v_h.T).T
    eye_z_per_vert = -v_cam[:, 2:3].contiguous()
    depth_eye, _ = dr.interpolate(eye_z_per_vert.unsqueeze(0), rast, faces.int())
    depth_eye = depth_eye.squeeze(-1).squeeze(0)

    rgb_lin_np = rgb_lin.detach().cpu().numpy()
    rgb_srgb = np.where(rgb_lin_np <= 0.0031308, rgb_lin_np * 12.92,
                        1.055 * np.power(rgb_lin_np.clip(min=0), 1 / 2.4) - 0.055)
    rgb_u8 = (rgb_srgb.clip(0, 1) * 255).astype(np.uint8)
    depth_np = depth_eye.detach().cpu().numpy()
    alpha = valid.squeeze(0).detach().cpu().numpy()

    # nvdiffrast framebuffer convention -> top-down image
    return (np.ascontiguousarray(rgb_u8[::-1]),
            np.ascontiguousarray(depth_np[::-1]),
            np.ascontiguousarray(alpha[::-1]))


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", required=True,
                    help="Dir with albedo/roughness/metallic/emission/indirect .pt")
    ap.add_argument("--camera-idx", type=int, default=100)
    ap.add_argument("--place-xz", type=float, nargs=2, default=[0.0, 2.0])
    ap.add_argument("--floor-y", type=float, default=1.4)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--light-pos", type=float, nargs=3, default=[0.5, -1.4, 2.5],
                    help="Point light world position (Y-down). Default above and slightly behind chair.")
    ap.add_argument("--light-color", type=float, nargs=3, default=[1.0, 0.95, 0.85])
    ap.add_argument("--light-power", type=float, default=12.0)
    ap.add_argument("--spec-exp", type=float, default=64.0)
    ap.add_argument("--chair-roughness", type=float, default=0.55)
    ap.add_argument("--chair-metallic", type=float, default=0.0)
    ap.add_argument("--shadow-strength", type=float, default=0.8,
                    help="Soft blend of binary shadow vs ambient floor (avoid floater Gaussians "
                         "along the room→light ray killing whole walls).")
    ap.add_argument("--shadow-samples", type=int, default=1,
                    help="Soft-shadow cone samples per receiver. 1 = hard shadow; "
                         "8–16 = soft penumbra. Cost scales linearly.")
    ap.add_argument("--shadow-cone-deg", type=float, default=4.0,
                    help="Half-angle of the cone (degrees) around the light direction "
                         "to jitter shadow rays in. Bigger = softer penumbra.")
    ap.add_argument("--normals-from-depth", action="store_true",
                    help="Override per-Gaussian normals by sampling normals derived from "
                         "the rendered depth at each Gaussian's projected pixel.")
    ap.add_argument("--depth-smooth-sigma", type=float, default=2.5,
                    help="Gaussian blur sigma applied to depth before gradient.")
    ap.add_argument("--depth-stride", type=int, default=3,
                    help="Finite-difference stencil width for depth gradient.")
    ap.add_argument("--depth-match-tol", type=float, default=0.1,
                    help="Relative |z_gauss - z_pixel| / z_pixel below which the depth-derived "
                         "normal is trusted for that Gaussian.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dataset = Path(args.dataset)
    mat_dir = Path(args.materials_dir)
    cams = json.load(open(dataset / "cameras.json"))
    fr = cams["frames"][args.camera_idx]
    w2c = np.array(fr["w2c"], dtype=np.float32)
    c2w = np.linalg.inv(w2c)
    K = np.array([
        [cams["intrinsics"]["fx"], 0, cams["intrinsics"]["cx"]],
        [0, cams["intrinsics"]["fy"], cams["intrinsics"]["cy"]],
        [0, 0, 1.0],
    ], dtype=np.float32)
    W = int(cams["intrinsics"]["w"]); H = int(cams["intrinsics"]["h"])

    # ---- room data ----
    print(f"Loading {args.ply}")
    xyz, quats, scales, opa, _colors_sh, _sh_deg = load_ply_gsplat(Path(args.ply))
    N_room = xyz.shape[0]
    means_t  = torch.from_numpy(xyz).to(DEVICE)
    quats_t  = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t    = torch.from_numpy(opa).to(DEVICE)
    normals_room = torch.from_numpy(
        np.load(dataset / "normals.npy").astype(np.float32)).to(DEVICE)

    if args.normals_from_depth:
        print("Overriding per-Gaussian normals from rendered-depth gradient…")
        K_inner_t = torch.from_numpy(K).to(DEVICE)
        viewmat_pre = torch.from_numpy(w2c).to(DEVICE).unsqueeze(0)
        K_pre = torch.from_numpy(K).to(DEVICE).unsqueeze(0)
        dummy_colors = torch.ones((means_t.shape[0], 1), device=DEVICE)
        out_d, _, _ = rasterization(
            means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
            colors=dummy_colors,
            viewmats=viewmat_pre, Ks=K_pre, width=W, height=H,
            sh_degree=None, near_plane=0.01, render_mode="RGB+ED",
        )
        depth_pre = out_d[0, ..., -1]  # (H, W)
        n_cam, n_valid = depth_to_normals(
            depth_pre, K_inner_t,
            smooth_sigma=float(args.depth_smooth_sigma),
            stride=int(args.depth_stride),
        )
        R_c2w = torch.from_numpy(c2w[:3, :3].astype(np.float32)).to(DEVICE)
        n_world = torch.einsum("ij,hwj->hwi", R_c2w, n_cam)
        n_world = F.normalize(n_world, dim=-1, eps=1e-6)

        w2c_t = torch.from_numpy(w2c.astype(np.float32)).to(DEVICE)
        means_h = torch.cat([means_t, torch.ones_like(means_t[:, :1])], dim=1)
        cam_xyz = (w2c_t @ means_h.T).T[:, :3]
        z_g = cam_xyz[:, 2]
        fx_v = K_inner_t[0, 0]; fy_v = K_inner_t[1, 1]
        cx_v = K_inner_t[0, 2]; cy_v = K_inner_t[1, 2]
        u_g = (cam_xyz[:, 0] * fx_v / z_g.clamp(min=1e-3) + cx_v).round().long()
        v_g = (cam_xyz[:, 1] * fy_v / z_g.clamp(min=1e-3) + cy_v).round().long()
        in_bounds = (z_g > 0.01) & (u_g >= 0) & (u_g < W) & (v_g >= 0) & (v_g < H)
        u_c = u_g.clamp(0, W - 1); v_c = v_g.clamp(0, H - 1)

        sampled_n = n_world[v_c, u_c]               # (Nr, 3)
        pix_d = depth_pre[v_c, u_c]
        pix_v = n_valid[v_c, u_c]
        depth_ok = ((pix_d - z_g).abs() / pix_d.clamp(min=1e-3)) < float(args.depth_match_tol)
        use_new = in_bounds & pix_v & depth_ok

        normals_room = normals_room.clone()
        normals_room[use_new] = sampled_n[use_new]
        frac = float(use_new.float().mean())
        print(f"  overrode {frac * 100:.1f}% of room Gaussians "
              f"(in_bounds={in_bounds.float().mean()*100:.1f}%, "
              f"pix_valid={pix_v.float().mean()*100:.1f}%, "
              f"depth_match={depth_ok.float().mean()*100:.1f}%)")

    albedo_lin = srgb_to_linear(torch.load(mat_dir / "albedo.pt").float().clamp(0, 1)).to(DEVICE)
    roughness  = torch.load(mat_dir / "roughness.pt").float().mean(dim=1).clamp(0.02, 1.0).to(DEVICE)
    metallic   = torch.load(mat_dir / "metallic.pt").float().mean(dim=1).clamp(0.0, 1.0).to(DEVICE)
    emission_t = (torch.load(mat_dir / "emission.pt").float()
                  if (mat_dir / "emission.pt").exists()
                  else torch.zeros_like(albedo_lin)).to(DEVICE)
    indirect_t = (torch.load(mat_dir / "indirect.pt").float()
                  if (mat_dir / "indirect.pt").exists()
                  else torch.zeros_like(albedo_lin)).to(DEVICE)

    # ---- chair geometry placed in the room ----
    print(f"Loading {args.glb}")
    verts_local, faces_np, vcols_np, vnrms_local = load_glb_as_one_mesh(Path(args.glb), flip_y=True)
    Rmat = rotation_y(args.yaw) * float(args.scale)
    verts_world = verts_local @ Rmat.T
    verts_world[:, 0] += args.place_xz[0]
    verts_world[:, 1] += args.floor_y
    verts_world[:, 2] += args.place_xz[1]
    nrms_world = vnrms_local @ rotation_y(args.yaw).T
    nrms_world /= np.linalg.norm(nrms_world, axis=1, keepdims=True).clip(min=1e-8)

    chair_v = torch.from_numpy(verts_world.astype(np.float32)).to(DEVICE)
    chair_f = torch.from_numpy(faces_np.astype(np.int32)).to(DEVICE)
    chair_n = torch.from_numpy(nrms_world.astype(np.float32)).to(DEVICE)
    chair_albedo = torch.from_numpy(vcols_np.astype(np.float32)).to(DEVICE)  # already linear
    chair_rough = torch.full((chair_v.shape[0],), float(args.chair_roughness), device=DEVICE)
    chair_metal = torch.full((chair_v.shape[0],), float(args.chair_metallic), device=DEVICE)
    print(f"  chair: V={chair_v.shape[0]:,} F={chair_f.shape[0]:,}")

    # ---- BVHs ----
    print("Building r3dg LBVH (room Gaussians)…")
    rt_room = RayTracer(means_t, scales_t, quats_t)
    bvh_symm_inv = covariance_packed(scales_t, quats_t, inverse=True)

    print("Building Warp wp.Mesh BVH (chair triangles)…")
    chair_v_wp = wp.from_torch(chair_v.contiguous(), dtype=wp.vec3)
    chair_f_wp = wp.from_torch(chair_f.contiguous().view(-1), dtype=wp.int32)
    chair_mesh = wp.Mesh(points=chair_v_wp, indices=chair_f_wp)

    # ---- lighting ----
    cam_pos_t = torch.from_numpy(c2w[:3, 3]).to(DEVICE)
    light_pos_t = torch.tensor(args.light_pos, dtype=torch.float32, device=DEVICE)
    light_color_t = torch.tensor(args.light_color, dtype=torch.float32, device=DEVICE)
    print(f"  light at {args.light_pos}, color {args.light_color}, power {args.light_power}")

    # ============================================================
    # ROOM SHADING (gsplat path)
    # ============================================================
    print("Shading room Gaussians…")
    direct_room = shade_point_light(
        means_t, normals_room, albedo_lin, roughness, metallic,
        cam_pos_t, light_pos_t, light_color_t, args.light_power,
        spec_exp=args.spec_exp,
    )

    # Shadow ray from each room Gaussian to the light. With shadow_samples > 1
    # we jitter inside a small cone around L_dir and average → soft penumbra.
    L_vec_room = light_pos_t.view(1, 3) - means_t
    L_dist_room = L_vec_room.norm(dim=-1, keepdim=True).clamp_min(1e-4)
    L_dir_room = L_vec_room / L_dist_room

    S_sh = int(args.shadow_samples)
    cone_rays_room = cone_sample_dirs(L_dir_room, S_sh, args.shadow_cone_deg, seed=11)  # (N, S, 3)
    Nr = means_t.shape[0]

    print(f"  shadow rays: room→light, {S_sh} sample(s)/Gaussian "
          f"(r3dg BVH + chair mesh BVH)…")
    eps = 1e-3
    vis_room_acc = torch.zeros(Nr, 1, device=DEVICE)
    for sj in range(S_sh):
        d_j = cone_rays_room[:, sj, :].contiguous()
        vis_a = rt_room.trace_visibility(
            means_t, d_j, means_t, bvh_symm_inv, opa_t, normals_room,
        )["visibility"]
        rays_o = (means_t + d_j * eps).detach().cpu().numpy()
        rays_d = d_j.detach().cpu().numpy()
        max_t = L_dist_room.squeeze(-1).detach().cpu().numpy()
        vis_b = chair_visibility(chair_mesh.id, rays_o, rays_d, max_t)
        vis_room_acc = vis_room_acc + vis_a * vis_b
    vis_room_total = vis_room_acc / S_sh
    sh_room = (1.0 - args.shadow_strength) + args.shadow_strength * vis_room_total
    direct_room = direct_room * sh_room

    shaded_room = direct_room + emission_t + \
        indirect_t * albedo_lin * (1.0 - metallic).unsqueeze(-1)
    shaded_srgb = linear_to_srgb(shaded_room.clamp_min(0)).clamp(0, 1)

    # ---- rasterize room ----
    print("Rasterizing room via gsplat (RGB + ED)…")
    viewmat_t = torch.from_numpy(w2c).to(DEVICE).unsqueeze(0)
    K_t = torch.from_numpy(K).to(DEVICE).unsqueeze(0)
    out, _, _ = rasterization(
        means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
        colors=shaded_srgb,
        viewmats=viewmat_t, Ks=K_t, width=W, height=H,
        sh_degree=None, near_plane=0.01, render_mode="RGB+ED",
    )
    gs_img = (out[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    gs_depth = out[0, ..., 3].cpu().numpy()

    # ============================================================
    # CHAIR SHADING (nvdiffrast path)
    # ============================================================
    print("Shading chair vertices…")
    direct_chair = shade_point_light(
        chair_v, chair_n, chair_albedo, chair_rough, chair_metal,
        cam_pos_t, light_pos_t, light_color_t, args.light_power,
        spec_exp=args.spec_exp,
    )

    L_vec_chair = light_pos_t.view(1, 3) - chair_v
    L_dist_chair = L_vec_chair.norm(dim=-1, keepdim=True).clamp_min(1e-4)
    L_dir_chair = L_vec_chair / L_dist_chair

    Nc = chair_v.shape[0]
    cone_rays_chair = cone_sample_dirs(L_dir_chair, S_sh, args.shadow_cone_deg, seed=29)
    print(f"  shadow rays: chair→light, {S_sh} sample(s)/vertex "
          f"(r3dg BVH for room shadow, Warp mesh BVH for self-shadow)…")
    vis_chair_acc = torch.zeros(Nc, 1, device=DEVICE)
    for sj in range(S_sh):
        d_j = cone_rays_chair[:, sj, :].contiguous()
        vis_a = rt_room.trace_visibility(
            chair_v, d_j, means_t, bvh_symm_inv, opa_t, normals_room,
        )["visibility"]
        rays_o = (chair_v + d_j * eps).detach().cpu().numpy()
        rays_d = d_j.detach().cpu().numpy()
        max_t = L_dist_chair.squeeze(-1).detach().cpu().numpy()
        vis_b = chair_visibility(chair_mesh.id, rays_o, rays_d, max_t)
        vis_chair_acc = vis_chair_acc + vis_a * vis_b
    vis_chair_total = vis_chair_acc / S_sh
    sh_chair = (1.0 - args.shadow_strength) + args.shadow_strength * vis_chair_total
    direct_chair = direct_chair * sh_chair

    # Indirect: cheap copy of room's bouncy ambient applied uniformly to chair
    # so it's not pitch black where the point light doesn't reach.
    chair_ambient = indirect_t.mean(dim=0, keepdim=True) * chair_albedo * (1 - chair_metal).unsqueeze(-1)
    shaded_chair = direct_chair + chair_ambient

    # ---- rasterize chair ----
    print("Rasterizing chair via nvdiffrast…")
    mesh_img, mesh_depth, mesh_alpha = render_mesh_with_colors(
        chair_v, chair_f, shaded_chair.clamp_min(0),
        w2c, K, W, H,
    )
    print(f"  chair pixels covered: {int(mesh_alpha.sum()):,} / {W*H:,}")

    # ============================================================
    # COMPOSITE
    # ============================================================
    gs_d_filled = np.where(gs_depth > 1e-3, gs_depth, np.inf).astype(np.float32)
    mesh_d_filled = np.where(mesh_alpha, mesh_depth, np.inf).astype(np.float32)
    mesh_on_top = mesh_alpha & (mesh_d_filled < gs_d_filled)
    composite = np.where(mesh_on_top[..., None], mesh_img, gs_img).astype(np.uint8)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(composite).save(out_path)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
