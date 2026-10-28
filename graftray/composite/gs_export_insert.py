"""Bake a relit insert into one 3DGS .ply, so the result can be flown through.

insert_object_sweep.py renders the composite to pixels: gsplat rasterises the
room, a triangle pass rasterises the inserted mesh, and the two are merged per
pixel by depth. That produces a picture (or a video of pictures) from camera
poses chosen up front -- there is nothing left to navigate afterwards.

This module takes the two quantities the sweep already has in hand for a frame,
the per-Gaussian room radiance and the per-vertex mesh radiance, turns the mesh
into Gaussians of its own, and writes both into a single .ply with the lighting
baked into SH band 0. Any splat viewer will open it and let the user move
freely; what it cannot do is relight, since the shading is frozen at the frame
it was exported from. Re-export from a different frame to move the light.

The room rows keep their source geometry untouched -- the .ply is rewritten
in place-order, so a mask or floater prune (which zero opacity rather than
dropping rows) still lines up.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from graftray.io.ply_upright import read_ply, write_ply

# 3DGS stores colour as SH band 0: c = 0.5 + C0 * f_dc.
C0 = 0.28209479177387814
# Raw (pre-sigmoid) opacity for a solid splat: sigmoid(4.6) ~ 0.99.
SOLID_OPACITY_RAW = 4.6
# Raw opacity that reads as gone, for Gaussians the sweep pruned.
GONE_OPACITY_RAW = -20.0


def rgb_to_dc(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1] -> the f_dc_* a 3DGS .ply stores."""
    return (np.asarray(rgb, dtype=np.float32) - 0.5) / C0


def quat_z_to(n: np.ndarray) -> np.ndarray:
    """Shortest-arc quaternions (w, x, y, z) taking +Z onto each unit normal.

    A splat's third scale axis is its thickness, so aligning local +Z with the
    surface normal is what makes the Gaussian lie flat in the surface.
    """
    n = np.asarray(n, dtype=np.float64)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-12)
    d = n[:, 2]                                   # dot((0,0,1), n)
    axis = np.stack([-n[:, 1], n[:, 0], np.zeros_like(d)], axis=-1)   # cross(z, n)
    q = np.concatenate([(1.0 + d)[:, None], axis], axis=-1)
    # n ~ -Z leaves no axis to rotate about; any 180 deg turn will do.
    flipped = (1.0 + d) < 1e-8
    q[flipped] = np.array([0.0, 1.0, 0.0, 0.0])
    q /= np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-12)
    return q.astype(np.float32)


def mesh_to_gaussians(verts, faces, normals, rgb, splat_size=0.012,
                      thickness=0.15, max_splats=2_000_000, seed=0):
    """Scatter flat Gaussians over a shaded triangle mesh.

    Every triangle gets at least one splat at its centroid, and enough extra
    uniformly-sampled ones that a triangle of area A is covered at roughly
    `splat_size` spacing -- a decimated GLB has a handful of large triangles
    that a one-per-face rule would leave as holes. Position, normal and colour
    are barycentric-interpolated, so a Gouraud-shaded mesh stays Gouraud-shaded.

    verts/normals: (V, 3) world-space. rgb: (V, 3) sRGB in [0, 1]. faces: (F, 3).
    Returns a dict of arrays ready for `export_composite_ply`.
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    normals = np.asarray(normals, dtype=np.float64)
    rgb = np.asarray(rgb, dtype=np.float64)

    tri = verts[faces]                                        # (F, 3, 3)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=-1)

    # One pass to size the splats, a second if that would blow the cap. Growing
    # `splat_size` is the right lever: it thins the sampling everywhere rather
    # than truncating the mesh somewhere.
    for _ in range(2):
        n_per = np.ceil(area / max(splat_size, 1e-6) ** 2).astype(np.int64)
        n_per = np.clip(n_per, 1, 4096)
        total = int(n_per.sum())
        if total <= max_splats:
            break
        splat_size *= np.sqrt(total / max_splats)
    total = int(n_per.sum())

    fi = np.repeat(np.arange(len(faces)), n_per)              # (M,) face per splat
    rng = np.random.default_rng(seed)
    u, v = rng.random(total), rng.random(total)
    fold = (u + v) > 1.0                                      # fold into the triangle
    u[fold], v[fold] = 1.0 - u[fold], 1.0 - v[fold]
    bary = np.stack([1.0 - u - v, u, v], axis=-1)
    # First splat of each face sits at the centroid, so a one-splat triangle is
    # covered at its middle rather than at a random corner.
    bary[np.cumsum(n_per) - n_per] = 1.0 / 3.0

    f = faces[fi]                                             # (M, 3)
    means = np.einsum("mk,mkj->mj", bary, verts[f])
    nrm = np.einsum("mk,mkj->mj", bary, normals[f])
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True).clip(1e-12)
    col = np.einsum("mk,mkj->mj", bary, rgb[f]).clip(0.0, 1.0)

    # Radius from the area each splat actually has to cover, so dense regions
    # get small splats and a lone big triangle still gets filled.
    r = np.sqrt(area[fi] / n_per[fi]).clip(1e-5) * 0.8
    scales = np.stack([r, r, r * thickness], axis=-1)

    return {
        "means": means.astype(np.float32),
        "quats": quat_z_to(nrm),
        "scales_raw": np.log(scales).astype(np.float32),
        "opacity_raw": np.full(total, SOLID_OPACITY_RAW, dtype=np.float32),
        "normals": nrm.astype(np.float32),
        "rgb": col.astype(np.float32),
        "splat_size": float(splat_size),
    }


def export_composite_ply(src_ply, out_ply, room_rgb, room_opacity=None,
                         mesh=None, keep_sh=False):
    """Write <room with baked radiance> + <mesh as Gaussians> as one 3DGS .ply.

    room_rgb: (N, 3) sRGB per source Gaussian, in the source file's row order.
    room_opacity: (N,) activated opacity; rows at ~0 (masked or pruned by the
        sweep) are written as invisible so the export matches what was rendered.
    mesh: the dict from `mesh_to_gaussians`, or None for a room-only bake.
    keep_sh: leave the source's higher SH bands alone. Off by default -- they
        encode the ORIGINAL view-dependent appearance, and against a freshly
        baked band 0 they fight it, so the relit look only survives head-on.
    """
    src_ply, out_ply = Path(src_ply), Path(out_ply)
    header, data = read_ply(src_ply)
    room_rgb = np.asarray(room_rgb, dtype=np.float32).reshape(-1, 3)
    if len(room_rgb) != len(data):
        raise ValueError(f"{src_ply.name} has {len(data):,} gaussians but "
                         f"room_rgb has {len(room_rgb):,} rows")
    names = set(data.dtype.names)
    for c in ("f_dc_0", "f_dc_1", "f_dc_2", "opacity", "rot_0", "scale_0"):
        if c not in names:
            raise ValueError(f"{src_ply.name} is not a 3DGS .ply (no {c})")

    out = data.copy()
    dc = rgb_to_dc(room_rgb)
    for i in range(3):
        out[f"f_dc_{i}"] = dc[:, i]
    if not keep_sh:
        for c in (n for n in data.dtype.names if n.startswith("f_rest_")):
            out[c] = 0.0
    if room_opacity is not None:
        gone = np.asarray(room_opacity, dtype=np.float32).reshape(-1) <= 1e-6
        out["opacity"] = np.where(gone, GONE_OPACITY_RAW, out["opacity"])

    if mesh is not None and len(mesh["means"]):
        add = np.zeros(len(mesh["means"]), dtype=data.dtype)
        add["x"], add["y"], add["z"] = mesh["means"].T
        if {"nx", "ny", "nz"} <= names:
            add["nx"], add["ny"], add["nz"] = mesh["normals"].T
        mdc = rgb_to_dc(mesh["rgb"])
        for i in range(3):
            add[f"f_dc_{i}"] = mdc[:, i]
        add["opacity"] = mesh["opacity_raw"]
        # A 2DGS dump carries only scale_0/scale_1; drop the thickness there.
        n_scale = sum(1 for n in data.dtype.names if n.startswith("scale_"))
        for i in range(min(n_scale, 3)):
            add[f"scale_{i}"] = mesh["scales_raw"][:, i]
        for i in range(4):
            add[f"rot_{i}"] = mesh["quats"][:, i]
        out = np.concatenate([out, add])

    header = re.sub(r"element vertex \d+", f"element vertex {len(out)}", header, count=1)
    write_ply(out_ply, header, out)
    return {"room": len(data), "mesh": len(out) - len(data), "total": len(out),
            "path": str(out_ply)}
