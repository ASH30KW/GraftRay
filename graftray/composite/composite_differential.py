"""Differential composite: the objects' own shading and the light they change
in the room come from the OptiX path tracer, everything else stays the
original 3DGS rasterisation.

    out = M * k*I_with  +  (1-M) * I_3dgs * (I_with / I_without)

M is the object coverage, k the exposure that puts the tracer's radiance on
the 3DGS image's scale, and the ratio is what the object added: < 1 where it
casts a shadow, > 1 where it bounces light back.
"""
import numpy as np, torch, json, sys, os, argparse
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from pathlib import Path
from PIL import Image
import warp as wp
from gsplat import rasterization
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat
from graftray.tracer.relight_moving_light import srgb_to_linear, linear_to_srgb
from graftray.composite.insert_object import load_glb_pbr_multi
from graftray.composite.insert_object_sweep import _still_pose

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ply", required=True)
ap.add_argument("--materials-dir", required=True, help="albedo/normal, for the denoiser guides")
ap.add_argument("--hdr-with", required=True, help="gs_pt_video --save-hdr, objects in")
ap.add_argument("--hdr-without", required=True, help="the same camera with no objects")
ap.add_argument("--glb-json", default=None, help="the objects, for the coverage mask")
ap.add_argument("--object-motion", default=None,
                help="insert_object_sweep motion.json: per-frame cameras AND a "
                     "per-frame rigid object pose (replaces --glb-json and the "
                     "--camera-* args)")
ap.add_argument("--camera-waypoints", type=float, nargs="+", default=None)
ap.add_argument("--camera-lookat", type=float, nargs="+", default=None)
ap.add_argument("--tour-frames", type=int, default=0,
                help="0: one still at the first waypoint (gs_pt_video "
                     "--camera-stills). > 0: the N-frame camera tour over all "
                     "the waypoints, --frame picks the pose")
ap.add_argument("--camera-turn-weight", type=float, default=1.5)
ap.add_argument("--world-up", type=float, nargs=3, default=[0.0, 1.0, 0.0],
                help="world up for the tour camera (use 0 -1 0 for Y-down scenes)")
ap.add_argument("--frame", type=int, default=0)
ap.add_argument("--frame-end", type=int, default=None,
                help="composite every --frame-step-th frame from --frame up to "
                     "(excluding) this one; hdr files are then looked up as "
                     "<dir>/hdr_fNNNN.npy with --hdr-with/--hdr-without as DIRS")
ap.add_argument("--frame-step", type=int, default=1)
ap.add_argument("--fps", type=int, default=30, help="for --video")
ap.add_argument("--video", action="store_true",
                help="also write composite.mp4 from the frame composites")
ap.add_argument("--render-size", type=int, nargs=2, default=[2048, 1152])
ap.add_argument("--fov-deg", type=float, default=70.0)
ap.add_argument("--ratio-clip", type=float, default=3.0,
                help="cap on the per-pixel change the objects may make")
ap.add_argument("--ratio-chroma", type=float, default=1.0,
                help="how much of the ratio's COLOUR reaches the room: 1 = the "
                     "full per-channel ratio (bounce colour included, but also "
                     "any colour bias of the fitted light and materials), 0 = "
                     "luminance only, the 3DGS keeps its own colours and the "
                     "objects only darken or brighten")
ap.add_argument("--no-denoise", action="store_true")
ap.add_argument("--room-mode", choices=["ratio", "none", "direct"], default="ratio",
                help="ablations: ratio = the differential composite; none = the room is left as the 3DGS "
                     "image (the object casts and bounces nothing into it); direct = no 3DGS at all, the "
                     "whole frame is the tracer's k*I_with")
ap.add_argument("--lock-k", action="store_true",
                help="compute the exposure match k on the first frame and reuse "
                     "it for the whole sequence (kills brightness breathing in "
                     "videos; per-frame k stays the default for stills)")
ap.add_argument("--k-fixed", type=float, default=None,
                help="use this exposure k (e.g. 1: the tracer's radiance as is) "
                     "instead of matching it per frame; the matched k is still "
                     "printed, as a diagnostic of the light fit")
ap.add_argument("--out", required=True)
A = ap.parse_args()

OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
W, H = A.render_size
MO = json.load(open(A.object_motion)) if A.object_motion else None
if MO is None:
    if A.camera_waypoints is None or A.camera_lookat is None or A.glb_json is None:
        sys.exit("need --glb-json + --camera-waypoints/--camera-lookat, or --object-motion")
    EYES = np.array(A.camera_waypoints, np.float32).reshape(-1, 3)
    LOOKS = np.array(A.camera_lookat, np.float32).reshape(-1, 3)
else:
    EYES = np.array([f["cam_eye"] for f in MO["frames"]], np.float32)
    LOOKS = np.array([f["cam_lookat"] for f in MO["frames"]], np.float32)
FOV = A.fov_deg
dev = 'cuda:0'
wp.init()

# ---- the same camera gs_pt_video built ----
# stills: TOUR holds inv(_still_pose) and the frame loop inverts it again, so
# the c2w the render used is _still_pose itself. Tour: camera_tour returns
# per-frame w2c and the loop takes its inverse.
TOUR = None
if A.tour_frames > 0:
    from graftray.composite.insert_object_sweep import camera_tour
    key = []
    for e in EYES:
        m = np.eye(4, dtype=np.float32); m[:3, 3] = e; key.append(m)
    TOUR = camera_tour(key, A.tour_frames, lookat=LOOKS,
                       turn_weight=A.camera_turn_weight,
                       up_world=np.array(A.world_up, np.float32))

def frame_c2w(fr):
    if MO is not None:
        return _still_pose(EYES[fr], LOOKS[fr],
                           up_world=np.array(A.world_up, np.float32)).astype(np.float32)
    if TOUR is not None:
        return np.linalg.inv(TOUR[fr]).astype(np.float32)
    k = min(fr, len(EYES) - 1)          # stills: frame i = waypoint i (one still: always the first)
    return _still_pose(EYES[k], LOOKS[k], up_world=np.array(A.world_up, np.float32)).astype(np.float32)

fx = fy = (W / 2.0) / np.tan(np.radians(FOV) / 2.0)
cx, cy = W / 2.0, H / 2.0
K = torch.tensor([[[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]], dtype=torch.float32, device=dev)

# ---- the original 3DGS appearance, SH and all ----
xyz, quats, scales, opacity, sh, sh_deg = load_ply_gsplat(A.ply)
M_ = torch.from_numpy(xyz).float().to(dev)
Q_ = torch.from_numpy(quats).float().to(dev)
S_ = torch.from_numpy(scales).float().to(dev)
O_ = torch.from_numpy(opacity.reshape(-1)).float().to(dev)
SH = torch.from_numpy(np.ascontiguousarray(sh)).float().to(dev)
def raster_3dgs(w2c):
    with torch.no_grad():
        rgb, alpha, _ = rasterization(means=M_, quats=Q_, scales=S_, opacities=O_,
                                      colors=SH, viewmats=w2c[None], Ks=K, width=W, height=H,
                                      sh_degree=sh_deg, near_plane=0.01, render_mode="RGB+ED")
    return (rgb[0, ..., :3].clamp(0, 1).cpu().numpy().astype(np.float64),
            rgb[0, ..., -1].cpu().numpy().astype(np.float32))

# ---- denoise both passes the way gs_pt_video does before it tonemaps ----
# the HDR on disk is the raw 64 spp estimate; the guides come from one
# rasterisation of the gaussians' own albedo and normal
if not A.no_denoise:
    from graftray.tracer.surfel_pt_render import make_denoiser
    from graftray.tracer.gbuffer_forward import build_gbuffer
    MD = Path(A.materials_dir)
    _alb = srgb_to_linear(torch.load(MD / 'albedo.pt', weights_only=False).float().clamp(0, 1))
    _nrm = torch.load(MD / 'normal_world.pt', weights_only=False).float()
    _nrm = _nrm / _nrm.norm(dim=1, keepdim=True).clamp_min(1e-8)
    _rgh = torch.load(MD / 'roughness.pt', weights_only=False).float().mean(1, keepdim=True).clamp(0.02, 1)
    _met = torch.load(MD / 'metallic.pt', weights_only=False).float().mean(1, keepdim=True).clamp(0, 0.05)
    packed = torch.cat([_alb, _nrm, _rgh, _met], 1).to(dev)
    dn = make_denoiser()

def denoise_pair(I_with, I_wo, w2c):
    if A.no_denoise:
        return I_with, I_wo
    with torch.no_grad():
        gb = build_gbuffer(M_, Q_, S_, O_, packed, w2c, K, W, H)
    g_alb = gb['alb'].reshape(H, W, 3).cpu().numpy()
    g_nrm = gb['nrm'].reshape(H, W, 3).cpu().numpy()
    return (dn(np.clip(I_with, 0, None).astype(np.float32), g_alb, g_nrm).astype(np.float64),
            dn(np.clip(I_wo, 0, None).astype(np.float32), g_alb, g_nrm).astype(np.float64))

# ---- object coverage: ray-cast the glbs, keep the pixels in front of the gaussians ----
MO_geo = None
if MO is not None:
    from graftray.composite.insert_object import load_glb_pbr, motion_pose
    g = load_glb_pbr(Path(MO["glb"]), flip_y=bool(MO.get("flip_y", False)))
    Vl = g["verts"].astype(np.float32) * float(MO.get("scale", 1.0))
    F = g["faces"].astype(np.int32).reshape(-1)
    MO_geo = {"Vl": Vl, "floor_y": float(MO.get("floor_y", 0.0)),
              "anim": (np.load(MO["anim"])["V"] * float(MO.get("scale", 1.0))) if MO.get("anim") else None}
    f0 = MO["frames"][0]
    R0, t0 = motion_pose(f0, MO_geo["floor_y"])
    V = Vl @ R0.T + t0
else:
    specs = json.load(open(A.glb_json))
    g = load_glb_pbr_multi(specs, flip_y_default=False, base_dir=Path.cwd(), max_edge=0.0)
    V = g["verts"].astype(np.float32); F = g["faces"].astype(np.int32).reshape(-1)
mesh = wp.Mesh(wp.array(V, dtype=wp.vec3, device=dev), wp.array(F, dtype=wp.int32, device=dev))
print(f'objects: {len(V):,} verts, {len(F)//3:,} tris')

def move_object(fr):
    if MO_geo is None:
        return
    from graftray.composite.insert_object import motion_pose
    mf = MO["frames"][fr]
    Rm, tv = motion_pose(mf, MO_geo["floor_y"])
    Vl = MO_geo["Vl"] if MO_geo["anim"] is None else \
        MO_geo["anim"][int(mf.get("anim_frame", 0)) % len(MO_geo["anim"])]
    Vf = Vl @ Rm.T + tv
    mesh.points.assign(np.ascontiguousarray(Vf))
    mesh.refit()

@wp.kernel
def cast(mesh_id: wp.uint64, o: wp.vec3, cx_: wp.vec3, cy_: wp.vec3, cz_: wp.vec3,
         fx_: float, fy_: float, px_: float, py_: float, W_: int,
         t_out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    x = float(i % W_) + 0.5
    y = float(i // W_) + 0.5
    d = wp.normalize(cx_ * ((x - px_) / fx_) + cy_ * ((y - py_) / fy_) + cz_)
    t = float(0.0); u = float(0.0); v = float(0.0); sg = float(0.0)
    n = wp.vec3(); f = int(0)
    if wp.mesh_query_ray(mesh_id, o, d, 1.0e6, t, u, v, sg, n, f):
        t_out[i] = t
    else:
        t_out[i] = 1.0e30

# the rasteriser's ED is the expected depth along the view axis; the ray
# parameter below is along a unit ray, so put both on the view axis
ys, xs = np.mgrid[0:H, 0:W]
dirn = np.stack([(xs + 0.5 - cx) / fx, (ys + 0.5 - cy) / fy, np.ones_like(xs, np.float64)], -1)
cosang = 1.0 / np.linalg.norm(dirn, axis=-1)
t_obj = wp.zeros(W * H, dtype=wp.float32, device=dev)

def object_mask(c2w, depth_gs):
    wp.launch(cast, dim=W * H, device=dev, inputs=[
        mesh.id, wp.vec3(*c2w[:3, 3].tolist()), wp.vec3(*c2w[:3, 0].tolist()),
        wp.vec3(*c2w[:3, 1].tolist()), wp.vec3(*c2w[:3, 2].tolist()),
        float(fx), float(fy), float(cx), float(cy), W, t_obj])
    wp.synchronize()
    t = t_obj.numpy().reshape(H, W)
    return (t < 1e29) & (t * cosang < depth_gs + 1e-3)

# ---- display transforms ----
# The tracer radiance and the 3DGS image meet in linear sRGB: exposure k is matched there, the object pixels are
# encoded with linear_to_srgb, and the ROOM pixels, which are only ever multiplied by a ratio, make the
# sRGB -> linear -> sRGB roundtrip. One curve for all channels keeps their hue under scaling.
def to_display(x):
    x = torch.from_numpy(np.clip(x, 0, None)).float()
    with torch.no_grad():
        y = linear_to_srgb(x)
    return y.clamp(0, 1).numpy()

def to_radiance(x):
    x = torch.from_numpy(x).float()
    with torch.no_grad():
        y = srgb_to_linear(x)
    return y.numpy().astype(np.float64)

_K_LOCK = []

def composite_frame(I_with, I_wo, c2w, out_dir, tag):
    out_dir.mkdir(parents=True, exist_ok=True)
    w2c = torch.from_numpy(np.linalg.inv(c2w)).float().to(dev)
    I_gs, depth_gs = raster_3dgs(w2c)
    I_with, I_wo = denoise_pair(I_with, I_wo, w2c)
    Mask = object_mask(c2w, depth_gs)

    # ---- exposure that puts the tracer on the 3DGS image's scale ----
    I_gs_lin = to_radiance(I_gs)
    bg = ~Mask & (I_wo.min(-1) > 1e-3) & (I_gs_lin.min(-1) > 1e-3)
    k = float(np.median(I_gs_lin[bg] / I_wo[bg]))
    if A.k_fixed is not None:
        print(f'{tag}: matched k would be {k:.4f}, using --k-fixed {A.k_fixed}', flush=True)
        k = A.k_fixed
    elif A.lock_k:
        if _K_LOCK:
            k = _K_LOCK[0]
        else:
            _K_LOCK.append(k)
    print(f'{tag}: object pixels {100*Mask.mean():.2f}%  exposure match k = {k:.4f}', flush=True)

    ratio = np.clip(I_with / np.maximum(I_wo, 1e-4), 0.0, A.ratio_clip)
    # where the tracer sees nothing in either image (opaque back-lit gaussians on
    # the window plane render black) the ratio is noise, not an object effect:
    # leave those room pixels alone
    ratio[I_wo.max(-1) < 1e-3] = 1.0
    if A.ratio_chroma < 1.0:
        lum = ratio.mean(-1, keepdims=True)
        ratio = np.clip(lum * (ratio / np.maximum(lum, 1e-4)) ** A.ratio_chroma,
                        0.0, A.ratio_clip)

    # room: linearise -> multiply -> re-encode, all with the hue-preserving curve;
    # objects: the tracer's radiance through the preview's own curve
    I_gs_room = to_radiance(I_gs)
    if A.room_mode == "none":
        ratio = np.ones_like(ratio)
    if A.room_mode == "direct":
        I_gs_room = k * I_wo; ratio = I_with / np.maximum(I_wo, 1e-6)    # room = k * I_with
    room_disp = to_display(I_gs_room * ratio) if A.room_mode != "direct" else to_display(k * I_with)
    obj_disp = to_display(k * I_with)
    comp_disp = np.where(Mask[..., None], obj_disp, room_disp)
    comp8 = (comp_disp * 255).astype(np.uint8)
    Image.fromarray(comp8).save(out_dir / 'composite.png')
    Image.fromarray((I_gs * 255).astype(np.uint8)).save(out_dir / '3dgs_original.png')
    for name, img in [('pt_with_objects', k * I_with), ('pt_without_objects', k * I_wo)]:
        Image.fromarray((to_display(img) * 255).astype(np.uint8)).save(out_dir / f'{name}.png')
    comp = np.where(Mask[..., None], k * I_with, I_gs_room * ratio)
    np.save(out_dir / 'composite_hdr.npy', comp.astype(np.float32))
    # what the objects changed, as a visible map
    r = np.clip(ratio.mean(-1), 0, 2)
    vis = np.stack([np.clip(1 - r, 0, 1), np.zeros_like(r), np.clip(r - 1, 0, 1)], -1)
    vis[Mask] = [0, 1, 0]
    Image.fromarray((vis * 255).astype(np.uint8)).save(out_dir / 'ratio_map.png')
    return comp8


if A.frame_end is None:
    I_with = np.load(A.hdr_with).astype(np.float64)
    I_wo = np.load(A.hdr_without).astype(np.float64)
    composite_frame(I_with, I_wo, frame_c2w(A.frame), OUT, f'f{A.frame:04d}')
else:
    frames = list(range(A.frame, A.frame_end, A.frame_step))
    writer = None
    if A.video:
        import imageio
        writer = imageio.get_writer(OUT / 'composite.mp4', fps=A.fps, codec='libx264',
                                    quality=8, macro_block_size=1)
    for fr in frames:
        tag = f'f{fr:04d}'
        I_with = np.load(Path(A.hdr_with) / f'hdr_{tag}.npy').astype(np.float64)
        I_wo = np.load(Path(A.hdr_without) / f'hdr_{tag}.npy').astype(np.float64)
        move_object(fr)
        comp8 = composite_frame(I_with, I_wo, frame_c2w(fr), OUT / tag, tag)
        if writer is not None:
            writer.append_data(comp8)
    if writer is not None:
        writer.close()
        print('wrote', OUT / 'composite.mp4', f'({len(frames)} frames @ {A.fps} fps)')
print('wrote', OUT)
