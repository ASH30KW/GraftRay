"""G-buffer from the ORIGINAL Mitsuba mesh: an oracle for the whole pipeline.

Everything our reconstruction estimates -- geometry, normals, albedo,
roughness, metallic -- is read here straight out of the scene the dataset was
rendered from. Ray-triangle intersection replaces the probabilistic Gaussian
hit, and the materials come from the scene's own BSDF declarations (with the
bitmap textures sampled through the mesh UVs).

Feeding this G-buffer to our transport code isolates the last unknown: with
the inputs made exact, whatever error remains is the transport model's, not
the reconstruction's.

BSDF mapping into our single Cook-Torrance lobe:

    diffuse           -> albedo = reflectance (or texture), rough 1.0, metal 0
    roughplastic      -> albedo = diffuse_reflectance, rough = sqrt(alpha), metal 0
    conductor         -> albedo = specular_reflectance (default 1), rough 0.05, metal 1
    roughconductor    -> same, rough = sqrt(alpha)
    dielectric        -> no transmissive lobe here: treated as a smooth,
                         near-black specular surface (flagged so callers can
                         exclude those pixels rather than trust them)

Usage:
    python -m graftray.tracer.mesh_gbuffer --scene <scene_v3.xml> --dataset <dir> \\
        --views 50 100 --res 800 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# BSDF class -> (roughness, metallic) when the scene does not give alpha
_ROUGH_DEFAULT = {"diffuse": 1.0, "conductor": 0.05, "dielectric": 0.05,
                  "roughplastic": 0.4, "roughconductor": 0.3,
                  "roughdielectric": 0.3, "mask": 1.0, "twosided": 1.0}
_METAL = {"conductor": 1.0, "roughconductor": 1.0}


def _rgb(s, default=(0.5, 0.5, 0.5)):
    if s is None:
        return np.array(default, np.float32)
    v = [float(x) for x in re.split(r"[,\s]+", s.strip()) if x]
    return np.array(v * 3 if len(v) == 1 else v, np.float32)[:3]


def parse_scene(xml_path):
    """-> (shapes, bsdfs): every obj with its resolved material record."""
    root = ET.parse(xml_path).getroot()

    def flatten(b):
        """Unwrap twosided/mask down to the shading BSDF, keep the outer type."""
        outer = b.get("type")
        inner = b
        while inner.find("bsdf") is not None:
            inner = inner.find("bsdf")
        rec = {"type": inner.get("type"), "outer": outer,
               "rgb": {c.get("name"): c.get("value") for c in inner.findall("rgb")},
               "float": {c.get("name"): float(c.get("value"))
                         for c in inner.findall("float")},
               "tex": {}}
        for t in inner.findall("texture"):
            fn = t.find("string[@name='filename']")
            if fn is not None:
                rec["tex"][t.get("name")] = fn.get("value")
        return rec

    bsdfs = {b.get("id"): flatten(b) for b in root.findall("bsdf")}
    shapes = []
    for sh in root.findall("shape"):
        fn = sh.find("string[@name='filename']")
        if fn is None:                       # the emitter rectangles
            continue
        ref = sh.find("ref")
        mat = bsdfs.get(ref.get("id")) if ref is not None else \
            (flatten(sh.find("bsdf")) if sh.find("bsdf") is not None else None)
        mt = sh.find(".//matrix")
        M = (np.array(mt.get("value").split(), np.float32).reshape(4, 4)
             if mt is not None else np.eye(4, dtype=np.float32))
        shapes.append({"file": fn.get("value"),
                       "id": ref.get("id") if ref is not None else "inline",
                       "xform": M,          # several shapes reuse one obj at
                                            # different offsets -- ignoring this
                                            # stacks the instances on top of
                                            # each other (the missing 3rd panel)
                       "mat": mat or {"type": "diffuse", "outer": "diffuse",
                                      "rgb": {}, "float": {}, "tex": {}}})
    return shapes, bsdfs


def load_texture(tex_file, tex_cache, scene_dir):
    """Linear-space RGB texture, cached."""
    if tex_file not in tex_cache:
        a = np.asarray(Image.open(scene_dir / tex_file).convert("RGB"),
                       np.float32) / 255.0
        tex_cache[tex_file] = np.where(a <= 0.04045, a / 12.92,
                                       ((a + 0.055) / 1.055) ** 2.4)
    return tex_cache[tex_file]


def sample_texture(img, uv):
    """Bilinear lookup; uv wrapped, v flipped (OBJ convention)."""
    h, w = img.shape[:2]
    u = (uv[:, 0] % 1.0) * (w - 1)
    v = (1.0 - uv[:, 1] % 1.0) * (h - 1)
    x0 = np.floor(u).astype(np.int32); y0 = np.floor(v).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1); y1 = np.clip(y0 + 1, 0, h - 1)
    fx = (u - x0)[:, None]; fy = (v - y0)[:, None]
    x0 = np.clip(x0, 0, w - 1); y0 = np.clip(y0, 0, h - 1)
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy)
            + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


def material_of(mat, uv, tex_cache, scene_dir):
    """(albedo, roughness, metallic) for one shape; albedo may be textured."""
    t = mat["type"]
    metal = _METAL.get(t, 0.0)
    if "alpha" in mat["float"]:
        rough = float(np.sqrt(max(mat["float"]["alpha"], 1e-4)))
    else:
        rough = _ROUGH_DEFAULT.get(t, 1.0)

    tex_file = mat["tex"].get("reflectance") or mat["tex"].get("diffuse_reflectance")
    if tex_file is not None:
        # NOTE: sampling here is PER VERTEX -- fine as a fallback, but a floor
        # with 24 vertices then carries 24 colours. Callers that can defer the
        # lookup to the hit point should use load_texture/sample_texture with
        # the interpolated uv instead.
        alb = sample_texture(load_texture(tex_file, tex_cache, scene_dir), uv)
    else:
        key = ("specular_reflectance" if t in ("conductor", "roughconductor")
               else "reflectance")
        base = _rgb(mat["rgb"].get(key),
                    (1.0, 1.0, 1.0) if metal > 0 else (0.5, 0.5, 0.5))
        alb = np.tile(base, (uv.shape[0], 1))
    return alb.astype(np.float32), np.float32(rough), np.float32(metal)


def build_scene(xml_path):
    """Merge every shape into one indexed mesh with per-vertex attributes.

    Shared by mesh_gbuffer and mesh_pt_render so both see the same geometry:
    instance transforms applied (several shapes reuse one obj at different
    offsets), vertex normals rotated with them, and textured shapes carrying
    their uv + texture id so the lookup can be deferred to the hit point.
    """
    import trimesh
    scene_dir = Path(xml_path).parent
    shapes, _ = parse_scene(xml_path)
    V, F, N, ALB, RGH, MET, UV, TEXID = [], [], [], [], [], [], [], []
    tex_cache, tex_ids, off = {}, {}, 0
    for sh in shapes:
        m = trimesh.load(scene_dir / sh["file"], process=False, force="mesh")
        M = sh["xform"]
        v = np.asarray(m.vertices, np.float32) @ M[:3, :3].T + M[:3, 3]
        vn = np.asarray(m.vertex_normals, np.float32) @ M[:3, :3].T
        vn = vn / np.linalg.norm(vn, axis=1, keepdims=True).clip(1e-8)
        uv = (np.asarray(m.visual.uv, np.float32)
              if getattr(m.visual, "uv", None) is not None
              else np.zeros((len(v), 2), np.float32))
        alb, rg, mt = material_of(sh["mat"], uv, tex_cache, scene_dir)
        tf = sh["mat"]["tex"].get("reflectance") or \
            sh["mat"]["tex"].get("diffuse_reflectance")
        V.append(v); F.append(np.asarray(m.faces, np.int32) + off)
        N.append(vn); ALB.append(alb); UV.append(uv)
        RGH.append(np.full(len(v), rg, np.float32))
        MET.append(np.full(len(v), mt, np.float32))
        TEXID.append(np.full(len(v), tex_ids.setdefault(tf, len(tex_ids))
                             if tf else -1, np.int32))
        off += len(v)
    out = {"V": np.concatenate(V), "F": np.concatenate(F),
           "N": np.concatenate(N), "ALB": np.concatenate(ALB),
           "RGH": np.concatenate(RGH), "MET": np.concatenate(MET),
           "UV": np.concatenate(UV), "TEXID": np.concatenate(TEXID),
           "TEX": {i: load_texture(f, tex_cache, scene_dir)
                   for f, i in tex_ids.items() if f}}
    print(f"mesh: {len(out['V']):,} verts / {len(out['F']):,} tris, "
          f"{len(out['TEX'])} textures, {len(shapes)} shapes")
    return out


@wp.kernel
def primary_hit(mesh: wp.uint64,
                cam_pos: wp.vec3, cam_x: wp.vec3, cam_y: wp.vec3, cam_z: wp.vec3,
                fx: wp.float32, fy: wp.float32, cx: wp.float32, cy: wp.float32,
                width: wp.int32,
                out_t: wp.array(dtype=wp.float32),
                out_f: wp.array(dtype=wp.int32),
                out_uv: wp.array(dtype=wp.vec2)):
    """Camera ray -> nearest triangle. Exact, no alpha, no stochastics."""
    tid = wp.tid()
    px = tid % width
    py = tid / width
    d = wp.normalize(cam_x * ((wp.float32(px) + 0.5 - cx) / fx)
                     + cam_y * ((wp.float32(py) + 0.5 - cy) / fy) + cam_z)
    q = wp.mesh_query_ray(mesh, cam_pos, d, 1.0e6)
    if q.result:
        out_t[tid] = q.t
        out_f[tid] = q.face
        out_uv[tid] = wp.vec2(q.u, q.v)
    else:
        out_t[tid] = -1.0
        out_f[tid] = -1
        out_uv[tid] = wp.vec2(0.0, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="scene_v3.xml")
    ap.add_argument("--dataset", required=True, help="our dataset (cameras.json)")
    ap.add_argument("--views", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--res", type=int, default=800)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    wp.init()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    scene_dir = Path(args.scene).parent
    shapes, _ = parse_scene(args.scene)
    print(f"{len(shapes)} meshes from {args.scene}")

    import trimesh
    V, F, N, ALB, RGH, MET, UV, TEXID = [], [], [], [], [], [], [], []
    tex_cache, tex_ids, off = {}, {}, 0
    t0 = time.time()
    for sh in shapes:
        m = trimesh.load(scene_dir / sh["file"], process=False, force="mesh")
        v = np.asarray(m.vertices, np.float32)
        M = sh["xform"]
        v = v @ M[:3, :3].T + M[:3, 3]                       # instance transform
        f = np.asarray(m.faces, np.int32)
        vn = np.asarray(m.vertex_normals, np.float32) @ M[:3, :3].T
        vn = vn / np.linalg.norm(vn, axis=1, keepdims=True).clip(1e-8)
        uv = (np.asarray(m.visual.uv, np.float32)
              if getattr(m.visual, "uv", None) is not None
              else np.zeros((len(v), 2), np.float32))
        alb, rgh, met = material_of(sh["mat"], uv, tex_cache, scene_dir)
        UV.append(uv)
        tf = sh["mat"]["tex"].get("reflectance") or \
            sh["mat"]["tex"].get("diffuse_reflectance")
        TEXID.append(np.full(len(v), tex_ids.setdefault(tf, len(tex_ids))
                             if tf else -1, np.int32))
        V.append(v); F.append(f + off); N.append(vn); ALB.append(alb)
        RGH.append(np.full(len(v), rgh, np.float32))
        MET.append(np.full(len(v), met, np.float32))
        off += len(v)
    V = np.concatenate(V); F = np.concatenate(F); N = np.concatenate(N)
    ALB = np.concatenate(ALB); RGH = np.concatenate(RGH); MET = np.concatenate(MET)
    UV = np.concatenate(UV); TEXID = np.concatenate(TEXID)
    tex_arr = {i: load_texture(f, tex_cache, scene_dir)
               for f, i in tex_ids.items() if f}
    print(f"merged: {len(V):,} verts / {len(F):,} tris in {time.time()-t0:.0f}s")

    dev = "cuda:0"
    mesh = wp.Mesh(wp.array(V, dtype=wp.vec3, device=dev),
                   wp.array(F.reshape(-1), dtype=wp.int32, device=dev))

    cj = json.load(open(Path(args.dataset) / "cameras.json"))
    W0 = int(cj["intrinsics"]["w"]); R = args.res; s = R / W0
    fx, fy = cj["intrinsics"]["fx"] * s, cj["intrinsics"]["fy"] * s
    cx, cy = cj["intrinsics"]["cx"] * s, cj["intrinsics"]["cy"] * s

    Vt, Ft, Nt = V, F, N
    for v in args.views:
        c2w = np.array(cj["frames"][v]["c2w"], np.float32)
        t_buf = wp.zeros(R * R, dtype=wp.float32, device=dev)
        f_buf = wp.zeros(R * R, dtype=wp.int32, device=dev)
        uv_buf = wp.zeros(R * R, dtype=wp.vec2, device=dev)
        wp.launch(primary_hit, dim=R * R,
                  inputs=[mesh.id, wp.vec3(*c2w[:3, 3].tolist()),
                          wp.vec3(*c2w[:3, 0].tolist()),
                          wp.vec3(*c2w[:3, 1].tolist()),
                          wp.vec3(*c2w[:3, 2].tolist()),
                          wp.float32(fx), wp.float32(fy),
                          wp.float32(cx), wp.float32(cy), R,
                          t_buf, f_buf, uv_buf], device=dev)
        wp.synchronize()
        t = t_buf.numpy(); fi = f_buf.numpy(); bc = uv_buf.numpy()
        hit = fi >= 0
        tri = Ft[np.clip(fi, 0, len(Ft) - 1)]
        # warp's mesh_query_ray returns p = u*v0 + v*v1 + (1-u-v)*v2, not the
        # (1-u-v, u, v) most tracers use -- verified against a known triangle in
        # tests_warp_barycentric.py: weights 0.2/0.5/0.3 come back as u=0.2, v=0.5.
        # Blending in the usual order rotates every attribute one vertex round the
        # triangle, so the normal and uv gradients break at each edge and the object
        # renders visibly faceted however smooth its vertex normals are.
        w = np.stack([bc[:, 0], bc[:, 1], 1 - bc[:, 0] - bc[:, 1]], 1)[..., None]

        def interp(attr):
            a = attr[tri] if attr.ndim > 1 else attr[tri][..., None]
            return (a * w).sum(1)

        pos = interp(Vt); nrm = interp(Nt)
        nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-8)
        alb = interp(ALB); rgh = interp(RGH)[:, 0]; met = interp(MET)[:, 0]
        # textured shapes: redo the lookup at the HIT point's uv, so a 24-vertex
        # floor still gets full-resolution wood grain
        uv_px = interp(UV)
        tid_px = TEXID[tri[:, 0]]
        for ti, img in tex_arr.items():
            sel = (tid_px == ti) & hit
            if sel.any():
                alb[sel] = sample_texture(img, uv_px[sel])
        for name, arr in (("pos", pos), ("normal", nrm), ("albedo", alb),
                          ("roughness", rgh), ("metallic", met)):
            a = arr.reshape(R, R, -1).astype(np.float32)
            a[~hit.reshape(R, R)] = 0
            np.save(out_dir / f"{name}_view{v:04d}.npy", a)
        np.save(out_dir / f"hit_view{v:04d}.npy", hit.reshape(R, R))
        # previews
        def _srgb(x):
            return np.where(x <= 0.0031308, x * 12.92,
                            1.055 * np.clip(x, 0, None) ** (1 / 2.4) - 0.055)
        Image.fromarray((np.clip(_srgb(alb.reshape(R, R, 3)), 0, 1) * 255)
                        .astype(np.uint8)).save(out_dir / f"albedo_view{v:04d}.png")
        Image.fromarray(((nrm.reshape(R, R, 3) * 0.5 + 0.5) * 255)
                        .astype(np.uint8)).save(out_dir / f"normal_view{v:04d}.png")
        print(f"view {v}: {hit.mean()*100:.1f}% pixels hit the mesh, "
              f"albedo mean {alb[hit].mean():.3f}")
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
