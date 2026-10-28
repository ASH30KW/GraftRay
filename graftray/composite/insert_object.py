"""Insert a .glb mesh into a 3DGS scene without converting it to Gaussians.

Two passes from the same camera, then depth-composited per pixel:
  1. gsplat rasterizes the 3DGS room scene → (H, W, RGB + expected-depth).
  2. nvdiffrast rasterizes the .glb mesh in world coordinates → (H, W, RGB
     via simple Lambert + face/vertex colors) and per-pixel depth.

Per pixel: keep whichever surface is closer along the ray (where mesh is
visible, mesh wins if mesh_depth < gs_depth — otherwise the gs background
shows through).

GLB convention (+Y up) → room convention (+Y down) handled with a
Y-flip on the mesh vertices.

Usage:
    python -m graftray.composite.insert_object \\
        --ply inputs/rooms/ply/Academic_Dorm_Room_Set.ply \\
        --glb inputs/objects/orange_armchair.glb \\
        --dataset inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set \\
        --camera-idx 100 \\
        --place-xz 0 2.0 \\
        --floor-y 1.4 \\
        --yaw 180 \\
        --out outputs/insert/dorm_armchair_cam100.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
try:
    import nvdiffrast.torch as dr
except ImportError:            # only render_mesh_nvdiffrast needs it; importers
    dr = None                  # such as optimize_point_light never call it

from PIL import Image
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402

DEVICE = "cuda"


# ---------- mesh loading ----------

# Per-material fallback colors (linear sRGB) when the .glb has no usable
# baseColorFactor and we don't bother sampling textures. Matched to the
# orange_armchair meshes — extend the dict as needed.
NAME_FALLBACK_COLORS = {
    "leather":  (0.85, 0.45, 0.18),   # warm tan-orange
    "wood":     (0.40, 0.25, 0.12),
    "fabric":   (0.78, 0.40, 0.18),
    "metal":    (0.55, 0.55, 0.55),
    "default":  (0.75, 0.40, 0.18),
}


def _base_color_factor(mat) -> np.ndarray | None:
    """glTF baseColorFactor as float32 RGB in [0, 1], or None.

    trimesh hands this back as uint8 0-255 for some materials (it mirrors
    whatever the asset stored) and as float 0-1 for others. Used raw, a
    0-255 factor becomes an albedo of ~251 -- the object then swamps every
    shading term it appears in, which is what made laundry_basket and
    flower_bouquet render as white blobs and dragged the whole insert's mean
    albedo to 12.7. Per the glTF spec the factor is LINEAR, so it only needs
    the range fixed, never an sRGB transfer.
    """
    if mat is None:
        return None
    bcf = getattr(mat, "baseColorFactor", None)
    if bcf is None:
        return None
    f = np.asarray(bcf, dtype=np.float32)[:3]
    if np.issubdtype(np.asarray(bcf).dtype, np.integer) or f.max() > 1.0 + 1e-4:
        f = f / 255.0
    return f.astype(np.float32)


def color_for_geom(name: str, mat) -> np.ndarray:
    bcf = _base_color_factor(mat)
    if bcf is not None:
        return bcf
    n = name.lower()
    for k, v in NAME_FALLBACK_COLORS.items():
        if k in n:
            return np.asarray(v, dtype=np.float32)
    return np.asarray(NAME_FALLBACK_COLORS["default"], dtype=np.float32)


def _srgb_to_linear_np(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# 8-bit texture -> float lookup tables: a 4k map is 16M texels, per-texel float
# math (the sRGB power) was seconds per texture; a table lookup is the same values
_LUT_UNIT = (np.arange(256, dtype=np.float32) / 255.0).astype(np.float32)
_LUT_SRGB_LIN = _srgb_to_linear_np(_LUT_UNIT).astype(np.float32)
_LUT_SNORM = (2.0 * _LUT_UNIT - 1.0).astype(np.float32)


def _u8_rgb(tex_pil) -> np.ndarray:
    return np.asarray(tex_pil.convert("RGB"), dtype=np.uint8)


def sample_texture_bilinear(tex_pil, uvs: np.ndarray) -> np.ndarray:
    """Bilinear-sample a PIL RGB(A) texture at glTF UV coords. glTF places
    V=0 at the top of the texture; numpy images are also top-down, so we
    just have to flip V before indexing as image-y. Wraps with REPEAT."""
    tex8 = _u8_rgb(tex_pil)                                            # (TH, TW, 3) uint8
    TH, TW = tex8.shape[:2]
    u = (uvs[:, 0] % 1.0 + 1.0) % 1.0
    v = (uvs[:, 1] % 1.0 + 1.0) % 1.0
    upx = u * (TW - 1)
    vpx = (1.0 - v) * (TH - 1)
    u0 = np.floor(upx).astype(np.int64); u1 = np.clip(u0 + 1, 0, TW - 1)
    v0 = np.floor(vpx).astype(np.int64); v1 = np.clip(v0 + 1, 0, TH - 1)
    du = (upx - u0)[:, None]; dv = (vpx - v0)[:, None]
    tex = lambda yy, xx: _LUT_UNIT[tex8[yy, xx]]                       # gather, then to [0, 1]
    c = ((1 - du) * (1 - dv) * tex(v0, u0)
         + du * (1 - dv) * tex(v0, u1)
         + (1 - du) * dv * tex(v1, u0)
         + du * dv * tex(v1, u1))
    return c.astype(np.float32)


def _compute_tangents_vec(verts: np.ndarray, faces: np.ndarray,
                           uvs: np.ndarray):
    """Per-vertex tangent + bitangent accumulated from face contributions
    (uv → object-space TBN derivation; standard textbook formula).

    Returns (V, 3) tangent and (V, 3) bitangent — both renormalised per vertex
    but NOT orthogonalised against the normal (caller can do Gram-Schmidt if
    they care; the small non-orthogonality from averaging is fine for normal-
    map perturbation at vertex granularity).
    """
    V = verts.shape[0]
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    uv0, uv1, uv2 = uvs[faces[:, 0]], uvs[faces[:, 1]], uvs[faces[:, 2]]
    E1, E2 = p1 - p0, p2 - p0
    dUV1, dUV2 = uv1 - uv0, uv2 - uv0
    det = dUV1[:, 0] * dUV2[:, 1] - dUV1[:, 1] * dUV2[:, 0]
    inv_det = np.where(np.abs(det) < 1e-8, 0.0, 1.0 / det).astype(np.float32)
    T_face = inv_det[:, None] * (dUV2[:, 1:2] * E1 - dUV1[:, 1:2] * E2)
    B_face = inv_det[:, None] * (-dUV2[:, 0:1] * E1 + dUV1[:, 0:1] * E2)
    T = np.zeros((V, 3), dtype=np.float32)
    B = np.zeros((V, 3), dtype=np.float32)
    np.add.at(T, faces[:, 0], T_face); np.add.at(T, faces[:, 1], T_face); np.add.at(T, faces[:, 2], T_face)
    np.add.at(B, faces[:, 0], B_face); np.add.at(B, faces[:, 1], B_face); np.add.at(B, faces[:, 2], B_face)
    nT = np.linalg.norm(T, axis=1, keepdims=True).clip(min=1e-8)
    nB = np.linalg.norm(B, axis=1, keepdims=True).clip(min=1e-8)
    return T / nT, B / nB


# Per-submesh roughness/metallic when the glb lacks a metallicRoughnessTexture.
# Tuned for the orange_armchair: leather glossy, wood matte, all dielectric.
NAME_RM_FALLBACK = {
    "leather":  (0.40, 0.0),
    "wood":     (0.65, 0.0),
    "fabric":   (0.80, 0.0),
    "metal":    (0.30, 1.0),
    "default":  (0.50, 0.0),
}


def _rough_metal_for_geom(name: str, mat) -> tuple:
    """Pick (roughness, metallic) for a sub-mesh. Prefer baked factors if the
    glb defines them; otherwise per-name leather/wood fallback."""
    n = name.lower()
    if mat is not None:
        rf = getattr(mat, "roughnessFactor", None)
        mf = getattr(mat, "metallicFactor", None)
        if rf is not None and mf is not None:
            return float(rf), float(mf)
    for k, v in NAME_RM_FALLBACK.items():
        if k in n:
            return v
    return NAME_RM_FALLBACK["default"]


def load_glb_pbr(glb_path: Path, flip_y: bool = True, flip_mode: str = "mirror") -> dict:
    """Extended glb loader returning every per-vertex PBR attribute we need:

        verts, faces:    geometry (mesh-local; flip_y applied to Y axis)
        vcols:           linear-domain baseColor sampled at vertex UV
        vnrms:           geometric per-vertex normal
        vtangent, vbitangent: TBN basis derived from face UVs
        vnrm_ts:         tangent-space normal-map sample, unpacked to [-1, 1]
                         (∼+Z when there's no normal map)
        vrough, vmetal:  per-vertex scalars (per-submesh roughness/metallic
                         fallback used when the glb has no metallicRoughness
                         texture; matches the leather/wood split for the
                         orange_armchair).
    """
    scene = trimesh.load(glb_path, process=False)
    if not isinstance(scene, trimesh.Scene):
        scene = trimesh.Scene(scene)

    bufs = {k: [] for k in
            "v f c n t b nrm_ts rough metal uv mat".split()}
    # Per-submesh texture images, kept as arrays so a caller that rasterises the
    # mesh can sample them PER PIXEL. Sampling them at vertices (which is what
    # vcols/vnrm_ts are) throws away most of a 1024^2 map: the armchair carries
    # four of them across 18k vertices, so its leather grain and the relief in
    # its normal map survive only as a vertex average.
    materials: list = []
    vert_offset = 0
    for name, geom in scene.geometry.items():
        T_node = None
        try:
            T_node = scene.graph.get(name)[0]
        except Exception:
            pass
        v = np.asarray(geom.vertices, dtype=np.float32)
        if T_node is not None:
            v_h = np.concatenate([v, np.ones((v.shape[0], 1), dtype=np.float32)], axis=1)
            v = (v_h @ T_node.T)[:, :3].astype(np.float32)
        n = np.asarray(geom.vertex_normals, dtype=np.float32)
        if T_node is not None:
            n = (n @ T_node[:3, :3].T).astype(np.float32)
        n = n / np.linalg.norm(n, axis=1, keepdims=True).clip(min=1e-8)
        f_local = np.asarray(geom.faces, dtype=np.int64)
        f_global = (f_local + vert_offset).astype(np.int32)
        uv = np.asarray(geom.visual.uv, dtype=np.float32) if geom.visual.uv is not None else None
        mat = getattr(geom.visual, "material", None)

        # baseColor → linear
        if uv is not None and mat is not None and getattr(mat, "baseColorTexture", None) is not None:
            c_srgb = sample_texture_bilinear(mat.baseColorTexture, uv)
            bcf = _base_color_factor(mat)
            if bcf is not None:
                c_srgb = c_srgb * bcf[None, :]
            c_lin = _srgb_to_linear_np(c_srgb).astype(np.float32)
        else:
            c_lin = np.tile(color_for_geom(name, mat)[None, :], (v.shape[0], 1)).astype(np.float32)

        # normal map (LINEAR per glTF) → tangent-space offset in [-1, 1]
        if uv is not None and mat is not None and getattr(mat, "normalTexture", None) is not None:
            nrm_raw = sample_texture_bilinear(mat.normalTexture, uv)            # [0, 1]
            nrm_ts = 2.0 * nrm_raw - 1.0
            # Re-normalize and force Z >= 0 (tangent-space normal points along +Z).
            nrm_ts[:, 2] = np.maximum(nrm_ts[:, 2], 0.01)
            nrm_ts = nrm_ts / np.linalg.norm(nrm_ts, axis=1, keepdims=True).clip(min=1e-8)
        else:
            nrm_ts = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (v.shape[0], 1))

        # Tangent + bitangent
        if uv is not None:
            t_v, b_v = _compute_tangents_vec(v, f_local, uv)
        else:
            helper = np.where(np.abs(n[:, 1:2]) < 0.9,
                              np.array([[0, 1, 0]], dtype=np.float32),
                              np.array([[1, 0, 0]], dtype=np.float32))
            t_v = np.cross(n, helper)
            t_v = t_v / np.linalg.norm(t_v, axis=1, keepdims=True).clip(min=1e-8)
            b_v = np.cross(n, t_v)

        # Roughness/metallic (scalar fallback because the chair glb has no
        # metallicRoughnessTexture). Per-submesh by name so the wood base
        # reads matte vs the leather body glossy.
        rough_s, metal_s = _rough_metal_for_geom(name, mat)
        rough_v = np.full(v.shape[0], rough_s, dtype=np.float32)
        metal_v = np.full(v.shape[0], metal_s, dtype=np.float32)

        bufs["v"].append(v); bufs["f"].append(f_global); bufs["c"].append(c_lin)
        bufs["n"].append(n); bufs["t"].append(t_v); bufs["b"].append(b_v)
        bufs["nrm_ts"].append(nrm_ts); bufs["rough"].append(rough_v); bufs["metal"].append(metal_v)
        bufs["uv"].append(uv if uv is not None
                          else np.zeros((v.shape[0], 2), dtype=np.float32))
        bufs["mat"].append(np.full(v.shape[0], len(materials), dtype=np.int32))
        bc_img = nm_img = None
        if uv is not None and mat is not None:
            if getattr(mat, "baseColorTexture", None) is not None:
                bc_img = _LUT_SRGB_LIN[_u8_rgb(mat.baseColorTexture)]
                bcf = _base_color_factor(mat)
                if bcf is not None:
                    bc_img = bc_img * bcf[None, None, :]
            if getattr(mat, "normalTexture", None) is not None:
                nm_img = _LUT_SNORM[_u8_rgb(mat.normalTexture)]
        # metallicRoughness map, glTF packing: G = roughness, B = metallic,
        # each scaled by its factor. Kept as (H, W, 2) = [rough, metal] so a
        # per-pixel renderer can read the real variation instead of the
        # per-submesh scalar fallback below (which is all the vertex path uses).
        mr_img = None
        if uv is not None and mat is not None \
                and getattr(mat, "metallicRoughnessTexture", None) is not None:
            mr_raw = _LUT_UNIT[_u8_rgb(mat.metallicRoughnessTexture)[..., 1:3]]
            mr_raw = np.concatenate([np.zeros_like(mr_raw[..., :1]), mr_raw], -1)
            rf = getattr(mat, "roughnessFactor", None)
            mf = getattr(mat, "metallicFactor", None)
            mr_img = np.stack([mr_raw[..., 1] * (1.0 if rf is None else float(rf)),
                               mr_raw[..., 2] * (1.0 if mf is None else float(mf))],
                              axis=-1).astype(np.float32)
        materials.append({"name": name, "mat_name": str(getattr(mat, "name", "") or ""), "basecolor": bc_img, "normal": nm_img,
                          "metalrough": mr_img,
                          "fallback_rgb": color_for_geom(name, mat),
                          "roughness": rough_s, "metallic": metal_s})
        vert_offset += v.shape[0]

    out = {k: np.concatenate(bufs[k], axis=0) for k in bufs}
    if flip_y:
        # "mirror": negate Y only (the historical behaviour -- a reflection: text on
        # the object reads backwards); "rotate": 180 deg about X (Y and Z negated),
        # upside down for a -Y-up world without mirroring
        axes = (1,) if flip_mode == "mirror" else (1, 2)
        for k in ("v", "n", "t", "b"):
            for ax in axes:
                out[k][:, ax] = -out[k][:, ax]
    return {
        "verts": out["v"], "faces": out["f"],
        "vcols": out["c"], "vnrms": out["n"],
        "vtangent": out["t"], "vbitangent": out["b"],
        "vnrm_ts": out["nrm_ts"],
        "vrough": out["rough"], "vmetal": out["metal"],
        # for per-pixel sampling; unchanged callers can ignore these
        "vuv": out["uv"], "vmat": out["mat"], "materials": materials,
    }


def _subdivide_pbr(d: dict, max_edge: float, max_faces: int = 400_000) -> dict:
    """Midpoint-subdivide a loaded glb until no edge is longer than max_edge.

    Every shading term an inserted object carries -- the static-light
    visibility, the object-AO, the path-traced ambient -- is stored PER VERTEX
    and interpolated across the triangle. A shadow smaller than a triangle
    therefore cannot be represented at all: A_Dining_table ships its 1.9 x 0.9 m
    top as a handful of triangles (max edge 1.05 m), so the bouquet standing on
    it could only darken the whole top by one averaged amount, which reads as
    "no shadow". Splitting 4-way with shared edge midpoints keeps the mesh
    watertight (no T-junctions for the BVH or the rasteriser to leak through).

    max_faces caps the growth: 4x per level, so a coarse asset stops when it
    would blow past the budget rather than eating the frame time.
    """
    V = d["verts"]; F = d["faces"].astype(np.int64)
    lin = ("vcols", "vnrms", "vtangent", "vbitangent", "vnrm_ts", "vuv")
    sca = ("vrough", "vmetal")
    A = {k: d[k].copy() for k in lin + sca if k in d}
    mat = d["vmat"].copy()
    lvl = 0
    while True:
        e = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F[:, [0, 1, 2]]], axis=2)
        if e.max() <= max_edge or len(F) * 4 > max_faces:
            break
        pairs = np.sort(np.concatenate(
            [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0), axis=1)
        uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
        mid = len(V) + inv.reshape(3, -1).T                    # (F, 3)
        V = np.vstack([V, 0.5 * (V[uniq[:, 0]] + V[uniq[:, 1]])]).astype(np.float32)
        for k in A:
            A[k] = np.concatenate(
                [A[k], 0.5 * (A[k][uniq[:, 0]] + A[k][uniq[:, 1]])], axis=0)
        mat = np.concatenate([mat, mat[uniq[:, 0]]])           # submeshes never share verts
        a, b, c = F[:, 0], F[:, 1], F[:, 2]
        m0, m1, m2 = mid[:, 0], mid[:, 1], mid[:, 2]
        F = np.concatenate([np.stack([a, m0, m2], 1), np.stack([m0, b, m1], 1),
                            np.stack([m2, m1, c], 1), np.stack([m0, m1, m2], 1)], axis=0)
        lvl += 1
    if lvl == 0:
        return d
    for k in ("vnrms", "vtangent", "vbitangent", "vnrm_ts"):
        if k in A:
            A[k] /= np.linalg.norm(A[k], axis=1, keepdims=True).clip(min=1e-8)
    out = dict(d)
    out["verts"] = V.astype(np.float32)
    out["faces"] = F.astype(np.int32)
    out["vmat"] = mat.astype(np.int32)
    for k in A:
        out[k] = A[k].astype(np.float32)
    return out


def load_glb_pbr_multi(specs: list, flip_y_default: bool = True,
                       base_dir=None, max_edge: float = 0.0) -> dict:
    """Load N glbs and merge them into ONE pbr dict, each already PLACED in
    world coordinates, so every downstream consumer (BVH, nvdiffrast raster,
    per-vertex shading) keeps treating the arrangement as a single "chair".

    Each spec is a dict:
        {"glb": path, "place_xz": [x, z], "floor_y": y, "yaw": deg,
         "scale": s, "flip_y": bool, "roughness": r, "metallic": m,
         "name": str}
    Placement matches the single-object path: v_world = R_y(yaw)*scale @ v_local
    + (x, floor_y, z), so a spec with the CLI's values reproduces --place-xz /
    --floor-y / --yaw / --scale exactly.

    Returns the same keys as load_glb_pbr (faces and vmat re-offset, materials
    concatenated), plus "obj_ranges": [(name, v_start, v_end), ...].
    """
    keys = ("verts", "faces", "vcols", "vnrms", "vtangent", "vbitangent",
            "vnrm_ts", "vrough", "vmetal", "vuv", "vmat")
    acc = {k: [] for k in keys}
    materials: list = []
    obj_ranges: list = []
    v_off = 0
    for sp in specs:
        gp = Path(sp["glb"])
        if base_dir is not None and not gp.is_absolute():
            gp = Path(base_dir) / gp
        p = load_glb_pbr(gp, flip_y=bool(sp.get("flip_y", flip_y_default)),
                         flip_mode=str(sp.get("flip_mode", "mirror")))
        me = float(sp.get("max_edge", max_edge))
        if me > 0:
            n0 = len(p["faces"])
            p = _subdivide_pbr(p, me)
            if len(p["faces"]) != n0:
                print(f"    subdivided {n0} -> {len(p['faces'])} faces "
                      f"(target edge {me} m)")
        yaw = float(sp.get("yaw", 0.0))
        s = float(sp.get("scale", 1.0))
        if "place_xyz" in sp:
            t = np.array([float(v) for v in sp["place_xyz"]], dtype=np.float32)
        else:
            px, pz = sp.get("place_xz", [0.0, 0.0])
            t = np.array([float(px), float(sp.get("floor_y", 0.0)), float(pz)],
                         dtype=np.float32)
        R = rotation_y(yaw)
        rx = float(sp.get("rot_x", 0.0))
        if rx:
            # pre-rotation about world x AFTER yaw: lets a y-up glb stand in a
            # z-vertical world (rot_x=-90 maps +y up onto -z up)
            c, si = np.cos(np.radians(rx)), np.sin(np.radians(rx))
            Rx = np.array([[1, 0, 0], [0, c, -si], [0, si, c]], np.float32)
            R = Rx @ R
        if sp.get("rot_world") is not None:
            # a further world rotation (the PT viewer's tilts): v_world = E Rx Ry s v + t
            R = np.asarray(sp["rot_world"], np.float32).reshape(3, 3) @ R
        v = (p["verts"] @ (R * s).T + t[None, :]).astype(np.float32)
        n, ta, bi = (p["vnrms"] @ R.T, p["vtangent"] @ R.T,
                     p["vbitangent"] @ R.T)
        for a in (n, ta, bi):
            a /= np.linalg.norm(a, axis=1, keepdims=True).clip(min=1e-8)

        nv = v.shape[0]
        rough = p["vrough"].copy()
        metal = p["vmetal"].copy()
        if sp.get("roughness") is not None:
            rough[:] = float(sp["roughness"])
        if sp.get("metallic") is not None:
            metal[:] = float(sp["metallic"])

        acc["verts"].append(v)
        acc["faces"].append((p["faces"].astype(np.int64) + v_off).astype(np.int32))
        acc["vcols"].append(p["vcols"])
        acc["vnrms"].append(n.astype(np.float32))
        acc["vtangent"].append(ta.astype(np.float32))
        acc["vbitangent"].append(bi.astype(np.float32))
        acc["vnrm_ts"].append(p["vnrm_ts"])
        acc["vrough"].append(rough)
        acc["vmetal"].append(metal)
        acc["vuv"].append(p["vuv"])
        acc["vmat"].append((p["vmat"].astype(np.int64) + len(materials)).astype(np.int32))
        for m in p["materials"]:
            m = dict(m)
            if sp.get("roughness") is not None:
                m["roughness"] = float(sp["roughness"])
            if sp.get("metallic") is not None:
                m["metallic"] = float(sp["metallic"])
            materials.append(m)
        name = sp.get("name", gp.stem)
        obj_ranges.append((name, v_off, v_off + nv))
        lo, hi = v.min(axis=0), v.max(axis=0)
        print(f"  + {name:22s} V={nv:6d} F={len(p['faces']):6d} "
              f"bbox x[{lo[0]:.2f},{hi[0]:.2f}] y[{lo[1]:.2f},{hi[1]:.2f}] "
              f"z[{lo[2]:.2f},{hi[2]:.2f}]")
        v_off += nv

    out = {k: np.concatenate(acc[k], axis=0) for k in keys}
    out["materials"] = materials
    out["obj_ranges"] = obj_ranges
    return out


def load_glb_as_one_mesh(glb_path: Path, flip_y: bool = True,
                         sample_textures: bool = True):
    """Concatenate every sub-mesh of a glTF scene into a single (V, F, color)
    soup.

    sample_textures=True: bilinear-sample baseColorTexture at each vertex UV
    and convert sRGB->linear, so the chair gets proper leather grain / wood
    pattern instead of a flat fallback colour.

    Returns:
        verts: (V, 3) float32 (mesh-local coords, Y already flipped if requested)
        faces: (F, 3) int32  (global vertex indices)
        vcols: (V, 3) float32 (linear-domain RGB per vertex)
        vnrms: (V, 3) float32 (per-vertex normals)
    """
    scene = trimesh.load(glb_path, process=False)
    if not isinstance(scene, trimesh.Scene):
        scene = trimesh.Scene(scene)

    all_v, all_f, all_c, all_n = [], [], [], []
    vert_offset = 0
    for name, geom in scene.geometry.items():
        # Apply the scene-graph transform (glb sub-mesh may have its own pose
        # relative to the scene root).
        T = None
        try:
            T = scene.graph.get(name)[0]
        except Exception:
            T = None
        v = np.asarray(geom.vertices, dtype=np.float32)
        if T is not None:
            v_h = np.concatenate([v, np.ones((v.shape[0], 1), dtype=np.float32)], axis=1)
            v = (v_h @ T.T)[:, :3].astype(np.float32)
        n = np.asarray(geom.vertex_normals, dtype=np.float32)
        if T is not None:
            n = (n @ T[:3, :3].T).astype(np.float32)
        n = n / np.linalg.norm(n, axis=1, keepdims=True).clip(min=1e-8)
        f = np.asarray(geom.faces, dtype=np.int32) + vert_offset

        mat = getattr(geom.visual, "material", None)
        c = None
        if sample_textures:
            tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
            uv = getattr(geom.visual, "uv", None)
            if tex is not None and uv is not None:
                col_srgb = sample_texture_bilinear(tex, np.asarray(uv, dtype=np.float32))
                bcf = _base_color_factor(mat)
                if bcf is not None:
                    col_srgb = col_srgb * bcf[None, :]
                # glTF baseColor is sRGB by spec; convert to linear for shading.
                c = _srgb_to_linear_np(col_srgb).astype(np.float32)
        if c is None:
            col = color_for_geom(name, mat)
            c = np.tile(col[None, :], (v.shape[0], 1))

        all_v.append(v); all_f.append(f); all_c.append(c); all_n.append(n)
        vert_offset += v.shape[0]

    verts = np.concatenate(all_v, axis=0)
    faces = np.concatenate(all_f, axis=0)
    vcols = np.concatenate(all_c, axis=0).astype(np.float32)
    vnrms = np.concatenate(all_n, axis=0).astype(np.float32)

    if flip_y:
        verts[:, 1] = -verts[:, 1]
        vnrms[:, 1] = -vnrms[:, 1]
    return verts, faces, vcols, vnrms


# ---------- nvdiffrast pass ----------

def rotation_y(deg: float) -> np.ndarray:
    r = np.deg2rad(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def motion_pose(frame: dict, floor_y: float):
    """Rigid pose of one object-motion frame: R = Ry(yaw) Rx(pitch) Rz(roll)
    (degrees; pitch/roll optional, 0), t = (x, y, z) with y defaulting to
    floor_y -- a frame with its own "y" leaves the floor (a flying object)."""
    def rx(d):
        r = np.deg2rad(d); c, s = np.cos(r), np.sin(r)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)

    def rz(d):
        r = np.deg2rad(d); c, s = np.cos(r), np.sin(r)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    R = rotation_y(frame["yaw"]) @ rx(frame.get("pitch", 0.0)) @ rz(frame.get("roll", 0.0))
    t = np.array([frame["x"], frame.get("y", floor_y), frame["z"]], np.float32)
    return R.astype(np.float32), t


def opencv_w2c_to_gl_view(w2c_cv: np.ndarray) -> np.ndarray:
    """OpenCV camera (X right, Y down, Z forward) -> OpenGL view (X right,
    Y up, Z back). Flip Y and Z."""
    flip = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    return flip @ w2c_cv


def proj_from_intrinsics(fx, fy, cx, cy, W, H, near=0.05, far=50.0) -> np.ndarray:
    """OpenGL-style perspective projection from pinhole intrinsics. Output
    maps OpenGL eye-space -> clip space (NDC after w-divide). Note Y is
    already flipped by the view matrix above so we don't flip again here."""
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = 2.0 * fx / W
    P[0, 2] = 1.0 - 2.0 * cx / W
    P[1, 1] = 2.0 * fy / H
    P[1, 2] = 2.0 * cy / H - 1.0
    P[2, 2] = -(far + near) / (far - near)
    P[2, 3] = -2.0 * far * near / (far - near)
    P[3, 2] = -1.0
    return P


def render_mesh_nvdiffrast(verts_world: np.ndarray, faces: np.ndarray,
                            vcols: np.ndarray, vnrms: np.ndarray,
                            w2c_cv: np.ndarray, K: np.ndarray, W: int, H: int,
                            light_dir_world: np.ndarray,
                            ambient: float = 0.35):
    """Returns (rgb (H, W, 3) uint8, depth (H, W) float32 in world units,
    alpha (H, W) bool)."""
    v = torch.from_numpy(verts_world).to(DEVICE)
    f = torch.from_numpy(faces).to(DEVICE).int()
    c = torch.from_numpy(vcols).to(DEVICE)
    n = torch.from_numpy(vnrms).to(DEVICE)

    view_gl = torch.from_numpy(opencv_w2c_to_gl_view(w2c_cv)).to(DEVICE)
    proj = torch.from_numpy(
        proj_from_intrinsics(K[0, 0], K[1, 1], K[0, 2], K[1, 2], W, H)
    ).to(DEVICE)
    mvp = proj @ view_gl

    v_h = torch.cat([v, torch.ones_like(v[:, :1])], dim=1)             # (V, 4)
    v_clip = (mvp @ v_h.T).T.contiguous().unsqueeze(0)                 # (1, V, 4)

    if dr is None:
        raise RuntimeError("mesh rasterisation needs nvdiffrast; install it "
                           "(pip install git+https://github.com/NVlabs/nvdiffrast)")
    glctx = getattr(render_mesh_nvdiffrast, "_ctx", None)
    if glctx is None:
        glctx = dr.RasterizeCudaContext()
        render_mesh_nvdiffrast._ctx = glctx

    rast, _ = dr.rasterize(glctx, v_clip, f, resolution=(H, W))         # (1, H, W, 4): u, v, z/w, tri_id
    valid = rast[..., 3] > 0                                            # (1, H, W) bool

    # Per-pixel Lambert shading: dot(normal, light) clamped + ambient.
    L = torch.from_numpy(light_dir_world / np.linalg.norm(light_dir_world)).to(DEVICE).float()
    nd_dot = (n @ L).clamp_min(0)                                       # (V,)
    shading_per_vert = (ambient + (1.0 - ambient) * nd_dot).unsqueeze(-1)  # (V, 1)
    lit_vcols = c * shading_per_vert                                    # (V, 3) linear

    rgb, _ = dr.interpolate(lit_vcols.unsqueeze(0), rast, f)
    rgb = rgb.clamp(0, 1) * valid.unsqueeze(-1).float()

    # Per-pixel world-space depth: we need camera-space z, not NDC z.
    # Reproject pixel-space points back through view_gl by interpolating the
    # vertex's camera-space z. OpenGL eye-space z is negative in front of cam,
    # so abs() to get positive distance along camera +Z (matches gsplat).
    v_cam = (view_gl @ v_h.T).T                                         # (V, 4) eye-space
    eye_z_per_vert = -v_cam[:, 2:3].contiguous()                        # (V, 1) positive in front
    depth_eye, _ = dr.interpolate(eye_z_per_vert.unsqueeze(0), rast, f) # (1, H, W, 1)
    depth_eye = depth_eye.squeeze(-1).squeeze(0)                        # (H, W)

    rgb_lin = rgb.squeeze(0).detach().cpu().numpy()                     # (H, W, 3) linear
    # linear -> sRGB encode for PNG
    rgb_srgb = np.where(rgb_lin <= 0.0031308, rgb_lin * 12.92,
                        1.055 * np.power(rgb_lin.clip(min=0), 1 / 2.4) - 0.055)
    rgb_u8 = (rgb_srgb.clip(0, 1) * 255).astype(np.uint8)
    depth_np = depth_eye.detach().cpu().numpy()
    alpha = valid.squeeze(0).detach().cpu().numpy()
    # nvdiffrast uses OpenGL framebuffer convention (row 0 = bottom). Flip to
    # standard top-down image-space so the composite aligns with gsplat's output.
    rgb_u8 = np.ascontiguousarray(rgb_u8[::-1])
    depth_np = np.ascontiguousarray(depth_np[::-1])
    alpha = np.ascontiguousarray(alpha[::-1])
    return rgb_u8, depth_np, alpha


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--dataset", required=True, help="dir with cameras.json")
    ap.add_argument("--camera-idx", type=int, default=100)
    ap.add_argument("--place-xz", type=float, nargs=2, default=[0.0, 2.0],
                    help="Object base centre X Z in world coords. Y is set by --floor-y.")
    ap.add_argument("--floor-y", type=float, default=1.4,
                    help="World Y of the room floor (this room uses Y-down, so floor ≈ +1.4).")
    ap.add_argument("--yaw", type=float, default=0.0, help="Object yaw around its base, degrees.")
    ap.add_argument("--scale", type=float, default=1.0, help="Uniform scale factor on the mesh.")
    ap.add_argument("--out", required=True, help="Output PNG path")
    args = ap.parse_args()

    cams = json.load(open(Path(args.dataset) / "cameras.json"))
    fr = cams["frames"][args.camera_idx]
    w2c = np.array(fr["w2c"], dtype=np.float32)
    K = np.array([
        [cams["intrinsics"]["fx"], 0, cams["intrinsics"]["cx"]],
        [0, cams["intrinsics"]["fy"], cams["intrinsics"]["cy"]],
        [0, 0, 1.0],
    ], dtype=np.float32)
    W = int(cams["intrinsics"]["w"])
    H = int(cams["intrinsics"]["h"])

    # ----- gsplat pass: room RGB + depth -----
    print(f"Loading {args.ply}")
    xyz, quats, scales, opa, colors_sh, sh_deg = load_ply_gsplat(Path(args.ply))
    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opa).to(DEVICE)
    colors_t = torch.from_numpy(colors_sh).to(DEVICE)
    viewmat_t = torch.from_numpy(w2c).to(DEVICE).unsqueeze(0)
    K_t = torch.from_numpy(K).to(DEVICE).unsqueeze(0)

    print("Rasterizing gsplat (RGB + expected depth)…")
    out, _, _ = rasterization(
        means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
        colors=colors_t,
        viewmats=viewmat_t, Ks=K_t, width=W, height=H,
        sh_degree=sh_deg, near_plane=0.01, render_mode="RGB+ED",
    )
    gs_img = (out[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    gs_depth = out[0, ..., 3].cpu().numpy()  # (H, W) expected depth in cam-z
    print(f"  gs depth: min={gs_depth.min():.2f}  max={gs_depth.max():.2f}")

    # ----- mesh pass -----
    print(f"Loading {args.glb}")
    verts_local, faces, vcols, vnrms = load_glb_as_one_mesh(Path(args.glb), flip_y=True)
    print(f"  mesh: V={verts_local.shape[0]:,} F={faces.shape[0]:,}")
    # Local -> world: scale, yaw (around world Y), translate to (x, floor_y, z).
    R = rotation_y(args.yaw) * float(args.scale)
    verts_world = (verts_local @ R.T)
    verts_world[:, 0] += args.place_xz[0]
    verts_world[:, 1] += args.floor_y
    verts_world[:, 2] += args.place_xz[1]
    vnrms_world = (vnrms @ rotation_y(args.yaw).T)
    vnrms_world /= np.linalg.norm(vnrms_world, axis=1, keepdims=True).clip(min=1e-8)

    # Light = soft from "above": world -Y (room Y-down → -Y is up).
    light_dir = np.array([0.2, -1.0, -0.3], dtype=np.float32)

    print("Rasterizing mesh with nvdiffrast…")
    mesh_img, mesh_depth, mesh_alpha = render_mesh_nvdiffrast(
        verts_world.astype(np.float32), faces, vcols, vnrms_world,
        w2c, K, W, H, light_dir, ambient=0.3,
    )
    print(f"  mesh pixels covered: {int(mesh_alpha.sum()):,} / {W*H:,}")
    print(f"  mesh depth (covered): min={mesh_depth[mesh_alpha].min():.2f}  "
          f"max={mesh_depth[mesh_alpha].max():.2f}")

    # ----- depth composite -----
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
