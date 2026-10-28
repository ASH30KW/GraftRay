"""Insert a glb into a 3DGS scene with PER-PIXEL textures (not baked vertex colours).

load_glb_pbr bakes each 1024^2 texture down to one colour per vertex, so wood
grain / fabric weave / duvet pattern are lost. Here every sub-mesh keeps its
texture: nvdiffrast rasterises it, interpolates UV, and samples the texture
per pixel (dr.texture); shading is per-pixel Cook-Torrance under the learned
area light + ambient. Room is rendered with native SH and depth-composited.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
import nvdiffrast.torch as dr
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat                       # noqa: E402
from graftray.composite.insert_object import (opencv_w2c_to_gl_view, proj_from_intrinsics,  # noqa: E402
                           rotation_y, _compute_tangents_vec)
from graftray.composite.insert_object_sweep import shade_point_light_pbr, srgb_to_linear, linear_to_srgb  # noqa: E402

DEVICE = "cuda"
_CTX = None


def ctx():
    global _CTX
    if _CTX is None:
        _CTX = dr.RasterizeCudaContext()
    return _CTX


def load_submeshes(glb, yaw, scale, place_xz, floor_y, flip_y=True):
    scene = trimesh.load(glb, process=False)
    if not isinstance(scene, trimesh.Scene):
        scene = trimesh.Scene(scene)
    R = (rotation_y(yaw) * float(scale)).astype(np.float32)
    Rn = rotation_y(yaw).astype(np.float32)
    off = np.array([place_xz[0], floor_y, place_xz[1]], np.float32)
    subs = []
    # map geometry name -> graph node (names differ); fall back to identity
    geom2node = {}
    for node in scene.graph.nodes_geometry:
        try:
            geom2node[scene.graph[node][1]] = node
        except Exception:
            pass
    for name, g in scene.geometry.items():
        T = np.eye(4, dtype=np.float32)
        if name in geom2node:
            try:
                T = scene.graph.get(geom2node[name])[0].astype(np.float32)
            except Exception:
                pass
        v = (np.asarray(g.vertices, np.float32) @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
        n = (np.asarray(g.vertex_normals, np.float32) @ T[:3, :3].T).astype(np.float32)
        if flip_y:
            v[:, 1] *= -1; n[:, 1] *= -1                   # flip_y (matches load_glb_pbr)
        vw = v @ R.T + off
        nw = n @ Rn.T
        nw /= np.linalg.norm(nw, axis=1, keepdims=True).clip(min=1e-8)
        mat = getattr(g.visual, "material", None)
        uv = np.asarray(g.visual.uv, np.float32) if getattr(g.visual, "uv", None) is not None else None
        tex = getattr(mat, "baseColorTexture", None) if mat else None
        ntex = getattr(mat, "normalTexture", None) if mat else None
        rough = getattr(mat, "roughnessFactor", None) if mat else None
        metal = getattr(mat, "metallicFactor", None) if mat else None
        bcf = getattr(mat, "baseColorFactor", None) if mat else None
        faces = np.asarray(g.faces, np.int32)
        tan = bit = None
        if uv is not None and ntex is not None:
            tan, bit = _compute_tangents_vec(vw, faces.astype(np.int64), uv)  # world TBN
        subs.append(dict(name=name, v=vw, n=nw, f=faces, uv=uv, tex=tex, ntex=ntex,
                         tan=tan, bit=bit, rough=rough, metal=metal, bcf=bcf))
    return subs


def render_submesh(sub, mvp, view, K, W, H, cam_pos, light, ambient, lscale, mesh_id=None):
    v = torch.from_numpy(sub["v"]).to(DEVICE)
    n = torch.from_numpy(sub["n"]).to(DEVICE)
    f = torch.from_numpy(sub["f"]).to(DEVICE).int()
    vh = torch.cat([v, torch.ones_like(v[:, :1])], 1)
    vclip = (torch.from_numpy(mvp).to(DEVICE) @ vh.T).T[None].contiguous()
    rast, _ = dr.rasterize(ctx(), vclip, f, (H, W))
    valid = rast[0, ..., 3] > 0
    if valid.sum() == 0:
        return None
    # albedo (linear)
    if sub["tex"] is not None and sub["uv"] is not None:
        uv = torch.from_numpy(sub["uv"]).to(DEVICE)
        uv = torch.stack([uv[:, 0], 1.0 - uv[:, 1]], 1).contiguous()    # glTF V flip
        uvp, _ = dr.interpolate(uv[None], rast, f)
        timg = np.asarray(sub["tex"].convert("RGB"), np.float32) / 255.0
        tt = srgb_to_linear(torch.from_numpy(timg).to(DEVICE))[None].contiguous()
        alb = dr.texture(tt, uvp, filter_mode="linear")[0].clamp(0, 1)
    else:
        c = sub["bcf"][:3] if sub["bcf"] is not None else [0.6, 0.6, 0.6]
        c = srgb_to_linear(torch.tensor(c, dtype=torch.float32, device=DEVICE))
        alb = c[None, None].expand(H, W, 3).contiguous()
    nrm, _ = dr.interpolate(n[None].contiguous(), rast, f); nrm = nrm[0]
    pos, _ = dr.interpolate(v[None].contiguous(), rast, f); pos = pos[0]
    # normal map: perturb the geometric normal in the per-pixel TBN frame
    if sub["ntex"] is not None and sub["tan"] is not None and sub["uv"] is not None:
        uv2 = torch.from_numpy(sub["uv"]).to(DEVICE)
        uv2 = torch.stack([uv2[:, 0], 1.0 - uv2[:, 1]], 1).contiguous()
        uvp2, _ = dr.interpolate(uv2[None], rast, f)
        nimg = np.asarray(sub["ntex"].convert("RGB"), np.float32) / 255.0   # linear per glTF
        nt = torch.from_numpy(nimg).to(DEVICE)[None].contiguous()
        nts = dr.texture(nt, uvp2, filter_mode="linear")[0] * 2.0 - 1.0
        nts[..., 2] = nts[..., 2].clamp_min(0.05)
        T, _ = dr.interpolate(torch.from_numpy(sub["tan"]).to(DEVICE)[None].contiguous(), rast, f)
        B, _ = dr.interpolate(torch.from_numpy(sub["bit"]).to(DEVICE)[None].contiguous(), rast, f)
        Tn = torch.nn.functional.normalize(T[0], dim=-1)
        Bn = torch.nn.functional.normalize(B[0], dim=-1)
        Nn = torch.nn.functional.normalize(nrm, dim=-1)
        nrm = (Tn * nts[..., 0:1] + Bn * nts[..., 1:2] + Nn * nts[..., 2:3])
    vcam = (torch.from_numpy(view).to(DEVICE) @ vh.T).T
    ez = (-vcam[:, 2:3]).contiguous()
    depth, _ = dr.interpolate(ez[None], rast, f); depth = depth[0, ..., 0]

    rough = float(sub["rough"]) if sub["rough"] is not None else 0.6
    metal = float(sub["metal"]) if sub["metal"] is not None else 0.0
    m = valid
    P = pos[m]; N = torch.nn.functional.normalize(nrm[m], dim=-1); A = alb[m]
    rg = torch.full((P.shape[0],), rough, device=DEVICE)
    mt = torch.full((P.shape[0],), metal, device=DEVICE)
    shaded = ambient * A
    for pt, I in light:
        contrib = lscale * shade_point_light_pbr(P, N, A, rg, mt, cam_pos, pt, I, 1.0, r2_min=1e-4)
        if mesh_id is not None:                      # ray-traced self/cast shadow (like the chair)
            from graftray.composite.insert_object_shadowed import chair_visibility
            vec = (pt.view(1, 3) - P)
            dist = vec.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            dr_ = vec / dist
            vis = chair_visibility(mesh_id, (P + dr_ * 2e-3).detach().cpu().numpy(),
                                   dr_.detach().cpu().numpy(), (dist[:, 0] - 4e-3).detach().cpu().numpy())
            contrib = contrib * vis
        shaded = shaded + contrib
    img = torch.zeros(H, W, 3, device=DEVICE)
    img[m] = linear_to_srgb(shaded.clamp(0, 1)).clamp(0, 1)
    d = torch.full((H, W), 1e9, device=DEVICE); d[m] = depth[m]
    # nvdiffrast framebuffer is bottom-up
    return (torch.flip(img, [0]).cpu().numpy(), torch.flip(d, [0]).cpu().numpy(),
            torch.flip(valid, [0]).cpu().numpy())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ply", required=True); ap.add_argument("--glb", required=True)
    ap.add_argument("--dataset", required=True); ap.add_argument("--view", type=int, default=50)
    ap.add_argument("--place-xz", type=float, nargs=2, required=True)
    ap.add_argument("--floor-y", type=float, required=True)
    ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--light-json", default=None); ap.add_argument("--ambient", type=float, default=0.0,
                    help="extra constant fill; default 0 = rely on the calibrated area light only")
    ap.add_argument("--light-scale", type=float, default=1.0); ap.add_argument("--out", required=True)
    ap.add_argument("--bg-image", default=None,
                    help="relit scene render (same view) to use as the room background; "
                         "PLY depth is still used for occlusion + cast shadow")
    ap.add_argument("--shadow", action="store_true", default=True)
    ap.add_argument("--no-shadow", dest="shadow", action="store_false")
    ap.add_argument("--shadow-strength", type=float, default=0.6)
    # flip_y matches load_glb_pbr for Y-DOWN scenes; disable for a Y-UP scene
    # (floor at low y), else a standard glTF GLB lands upside-down below the floor.
    ap.add_argument("--flip-y", dest="flip_y", action="store_true", default=True)
    ap.add_argument("--no-flip-y", dest="flip_y", action="store_false")
    args = ap.parse_args()

    cams = json.load(open(Path(args.dataset) / "cameras.json")); it = cams["intrinsics"]
    W, H = int(it["w"]), int(it["h"])
    K = np.array([[it["fx"], 0, it["cx"]], [0, it["fy"], it["cy"]], [0, 0, 1]], np.float32)
    fr = cams["frames"][args.view]; w2c = np.array(fr["w2c"], np.float32); c2w = np.linalg.inv(w2c)
    cam_pos = torch.from_numpy(c2w[:3, 3].copy()).to(DEVICE)
    view = opencv_w2c_to_gl_view(w2c); proj = proj_from_intrinsics(K[0, 0], K[1, 1], K[0, 2], K[1, 2], W, H)
    mvp = proj @ view

    xyz, q, s, o, sh, deg = load_ply_gsplat(Path(args.ply))
    t = lambda a: torch.from_numpy(a).to(DEVICE)
    out, _, _ = rasterization(means=t(xyz), quats=t(q), scales=t(s), opacities=t(o), colors=t(sh),
                              viewmats=t(w2c)[None], Ks=t(K)[None], width=W, height=H,
                              sh_degree=deg, near_plane=0.01, render_mode="RGB+ED")
    room_rgb = out[0, ..., :3].clamp(0, 1).cpu().numpy(); room_depth = out[0, ..., 3].cpu().numpy()

    # Use a relit scene render as the room appearance (updated albedo/materials),
    # but keep room_depth from the PLY so the chair occludes/shadows correctly.
    if args.bg_image:
        from PIL import Image as _I
        bg = np.asarray(_I.open(args.bg_image).convert("RGB").resize((W, H), _I.LANCZOS))
        room_rgb = (bg.astype(np.float32) / 255.0)

    light = []
    if args.light_json:
        L = json.load(open(args.light_json))
        c = torch.tensor(L["center"], device=DEVICE)
        u = torch.tensor(L["u"], device=DEVICE); v = torch.tensor(L["v"], device=DEVICE)
        hs = L["half_size"]; I = torch.tensor(L["intensity_rgb_linear_total"], device=DEVICE)
        M = 16; g = torch.Generator(device=DEVICE).manual_seed(0)
        ab = torch.rand(M, 2, generator=g, device=DEVICE) * 2 - 1
        for j in range(M):
            light.append((c + ab[j, 0] * hs[0] * u + ab[j, 1] * hs[1] * v, I / M))

    subs = load_submeshes(args.glb, args.yaw, args.scale, args.place_xz, args.floor_y, args.flip_y)
    # combined bed BVH for ray-traced self-shadow + cast shadow (like the chair)
    import warp as wp
    bv = np.concatenate([s["v"] for s in subs]).astype(np.float32)
    voff = np.cumsum([0] + [len(s["v"]) for s in subs])
    bf = np.concatenate([s["f"] + voff[i] for i, s in enumerate(subs)]).astype(np.int32)
    bed_mesh = wp.Mesh(points=wp.from_numpy(bv, dtype=wp.vec3),
                       indices=wp.from_numpy(bf.reshape(-1), dtype=wp.int32))
    mesh_id = bed_mesh.id if args.shadow else None

    comp = room_rgb.copy(); cdepth = room_depth.copy()
    bed_mask = np.zeros((H, W), bool)
    npix = 0
    for sub in subs:
        r = render_submesh(sub, mvp, view, K, W, H, cam_pos, light, args.ambient,
                           args.light_scale, mesh_id=mesh_id)
        if r is None:
            continue
        img, d, val = r
        front = val & ((d < cdepth) | (cdepth <= 0.05))
        comp = np.where(front[..., None], img, comp)
        cdepth = np.where(front, d, cdepth)
        bed_mask |= front
        npix += int(front.sum())

    # ---- cast shadow: room points occluded from the area light by the bed ----
    if args.shadow and light:
        from graftray.composite.insert_object_shadowed import chair_visibility
        ys, xs = np.mgrid[0:H, 0:W]
        d = room_depth
        camp = np.stack([(xs - K[0, 2]) / K[0, 0] * d, (ys - K[1, 2]) / K[1, 1] * d, d], -1)
        world = camp @ c2w[:3, :3].T.astype(np.float32) + c2w[:3, 3].astype(np.float32)
        recv = (d > 0.05) & (~bed_mask)
        pts = world[recv].astype(np.float32)
        Ls = np.stack([l[0].cpu().numpy() for l in light]).astype(np.float32)   # area samples
        samp = Ls[:: max(1, len(Ls) // 6)]                                      # ~6 = soft
        vis_acc = np.zeros(len(pts), np.float32)
        for Lp in samp:
            vec = Lp[None] - pts; dist = np.linalg.norm(vec, axis=1, keepdims=True)
            dirs = (vec / np.clip(dist, 1e-6, None)).astype(np.float32)
            v = chair_visibility(mesh_id, (pts + dirs * 2e-3), dirs, (dist[:, 0] - 4e-3).astype(np.float32))
            vis_acc += v[:, 0].cpu().numpy()
        vis = vis_acc / len(samp)
        sf = (1.0 - args.shadow_strength) + args.shadow_strength * vis            # per-recv-pixel
        shimg = np.ones((H, W), np.float32); shimg[recv] = sf
        lin = srgb_to_linear(torch.from_numpy(comp)).numpy()
        lin *= shimg[..., None]
        comp = linear_to_srgb(torch.from_numpy(lin).clamp(0, 1)).numpy()
        print(f"  shadow: {int((sf < 0.99).sum())} room px darkened")
    from PIL import Image
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((comp.clip(0, 1) * 255).astype(np.uint8)).save(args.out)
    Image.fromarray((np.concatenate([room_rgb, comp], 1).clip(0, 1) * 255).astype(np.uint8)
                    ).save(str(Path(args.out).with_suffix("")) + "_cmp.png")
    print(f"Wrote {args.out}  ({npix} textured object px)")


if __name__ == "__main__":
    main()
