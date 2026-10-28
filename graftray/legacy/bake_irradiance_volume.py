"""Bake an Irradiance Volume (L2 SH probe grid) for a 3DGS room PLY.

Drops a regular N_x × N_y × N_z grid over the PLY's bounding box, renders a
small cubemap at every probe position via gsplat, projects each cubemap to
9 spherical-harmonics coefficients per color channel, applies the
Ramamoorthi-Hanrahan cosine-lobe filter so the stored coefficients ARE the
irradiance (shader just dots them with the SH basis at the surface normal),
and writes a small binary blob.

This is the Simon's-Tech-Blog-style Irradiance Volume — same construction the
post describes, just baked from a 3DGS room rather than a triangle mesh.
Static (one bake per room) but the receiver (chair, props) can move freely
inside the volume and pick up correct indirect light at every position.

Output file: inputs/rooms/iv/<basename>_iv.bin

Binary layout (little-endian):
    [4]  magic = b'IVOL'
    [12] gx, gy, gz : u32
    [12] bbmin xyz  : f32
    [12] bbmax xyz  : f32
    [27 * gx*gy*gz * 4] f32 SH coefs   (order: z slow, y, x fast; coefs interleaved per voxel; RGB triplets per coef)
    Total size for 8x4x8 grid ≈ 28 KB.

Usage:
    python -m graftray.legacy.bake_irradiance_volume path/to/scene.ply
    python -m graftray.legacy.bake_irradiance_volume scene.ply --grid 12 6 12 --bbox -3 -1 -3 3 3 3
"""
from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization

# Reuse the PLY loader + per-face camera math from the cubemap script.
from graftray.io.gs_to_cubemap_gsplat import (
    DEVICE, FACE_CAMS, load_ply_gsplat, look_at_view,
)


# 32x32 per face is overkill for L2 SH (9 coefficients) but keeps quantization
# noise low at near-zero bake cost. Six 32x32 faces = 6144 rays per probe.
FACE_RES = 32

# Ramamoorthi-Hanrahan cosine-lobe filter: irradiance_lm = A_l * radiance_lm.
# A_0 = pi (constant band), A_1 = 2pi/3 (linear), A_2 = pi/4 (quadratic).
COS_A = np.array(
    [np.pi, 2 * np.pi / 3, 2 * np.pi / 3, 2 * np.pi / 3,
     np.pi / 4, np.pi / 4, np.pi / 4, np.pi / 4, np.pi / 4],
    dtype=np.float32,
)


def sh_l2_basis(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Real spherical-harmonic basis up to L2 evaluated for unit directions.
    Accepts broadcasted arrays. Returns (..., 9)."""
    return np.stack([
        np.full_like(x, 0.282095),         # Y_0,0
        0.488603 * y,                       # Y_1,-1
        0.488603 * z,                       # Y_1, 0
        0.488603 * x,                       # Y_1, 1
        1.092548 * x * y,                   # Y_2,-2
        1.092548 * y * z,                   # Y_2,-1
        0.315392 * (3 * z * z - 1),         # Y_2, 0
        1.092548 * x * z,                   # Y_2, 1
        0.546274 * (x * x - y * y),         # Y_2, 2
    ], axis=-1)


def face_pixel_directions(face_name: str, eye_offset_irrelevant=True) -> tuple[np.ndarray, np.ndarray]:
    """For one cubemap face rendered with our look_at_view() at FOV 90°, return:
       - dirs: (FACE_RES, FACE_RES, 3) unit world-space ray directions per pixel
       - sa:   (FACE_RES, FACE_RES)    solid angle per pixel
    Independent of the probe position (a translation of the camera doesn't
    change ray DIRECTIONS in world space, so we precompute once per face).
    """
    cfg = FACE_CAMS[face_name]
    forward = np.asarray(cfg["target"], dtype=np.float32)
    up = np.asarray(cfg["up"], dtype=np.float32)
    forward /= np.linalg.norm(forward)
    # Right-handed with image y going DOWN (matches our render output).
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)   # already unit since forward, right unit + orthogonal
    # Pixel centers, mapped from [0, FACE_RES) to [-1, 1] (FOV 90° → tan=1).
    coords = (np.arange(FACE_RES, dtype=np.float32) + 0.5) / FACE_RES * 2.0 - 1.0
    # Image Y axis points DOWN so flip sign on the up component.
    u, v = np.meshgrid(coords, -coords)   # u along x, v along y (flipped)
    dirs = (forward[None, None, :]
            + u[..., None] * right[None, None, :]
            + v[..., None] * true_up[None, None, :])
    norm = np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs = dirs / norm
    # Solid angle for the pixel at (u, v) on a perspective face at unit distance:
    # dA / r^3 with r = sqrt(1 + u^2 + v^2). Pixel area = (2/FACE_RES)^2 at z=1.
    pixel_area = (2.0 / FACE_RES) ** 2
    sa = pixel_area / (norm[..., 0] ** 3)
    return dirs.astype(np.float32), sa.astype(np.float32)


def build_face_sh_weights():
    """Per face, build a (FACE_RES, FACE_RES, 9) weight tensor W where
    W[i, j, k] = Y_k(dir(i, j)) * solid_angle(i, j).  Multiplying the rendered
    radiance image by W and summing over pixels gives the SH projection."""
    W = {}
    for face in FACE_CAMS.keys():
        dirs, sa = face_pixel_directions(face)
        Y = sh_l2_basis(dirs[..., 0], dirs[..., 1], dirs[..., 2])   # (R, R, 9)
        W[face] = (Y * sa[..., None]).astype(np.float32)
    return W


def render_probes_batched(faces_order, eyes, means_t, quats_t, scales_t, opa_t, colors_t, sh_degree):
    """Render every (probe, face) combo in one batched gsplat rasterization()
    call. Returns (P, 6, R, R, 3) float32 numpy."""
    P = eyes.shape[0]
    B = P * 6
    # View matrices: P probes × 6 faces.
    viewmats = np.zeros((B, 4, 4), dtype=np.float32)
    for fi, face in enumerate(faces_order):
        cfg = FACE_CAMS[face]
        target_dir = np.asarray(cfg["target"], dtype=np.float32)
        up = np.asarray(cfg["up"], dtype=np.float32)
        # look_at_view computes a viewmat for one eye; vectorize manually.
        for pi in range(P):
            viewmats[pi * 6 + fi] = look_at_view(eye=eyes[pi], target=eyes[pi] + target_dir, up=up)
    viewmats_t = torch.from_numpy(viewmats).to(DEVICE)
    K = torch.tensor(
        [[FACE_RES / 2, 0, FACE_RES / 2],
         [0, FACE_RES / 2, FACE_RES / 2],
         [0, 0, 1]],
        dtype=torch.float32, device=DEVICE,
    ).unsqueeze(0).repeat(B, 1, 1)
    rgb, _, _ = rasterization(
        means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
        colors=colors_t, viewmats=viewmats_t, Ks=K,
        width=FACE_RES, height=FACE_RES, sh_degree=sh_degree,
        near_plane=0.01, render_mode="RGB",
    )
    rgb_np = rgb.detach().cpu().numpy().astype(np.float32)   # (B, R, R, 3)
    # Keep raw (no clamp) so any over-1 highlights propagate into SH coefs.
    rgb_np = np.maximum(rgb_np, 0.0)
    return rgb_np.reshape(P, 6, FACE_RES, FACE_RES, 3)


def project_to_sh(rendered, face_weights, faces_order) -> np.ndarray:
    """Project (P, 6, R, R, 3) radiance to (P, 9, 3) SH-L2 irradiance coefs."""
    P = rendered.shape[0]
    coefs = np.zeros((P, 9, 3), dtype=np.float32)
    for fi, face in enumerate(faces_order):
        W = face_weights[face]                   # (R, R, 9)
        img = rendered[:, fi]                    # (P, R, R, 3)
        # einsum: per probe, per coef, per color = sum over (i, j) of img * W
        coefs += np.einsum('prsc,rsk->pkc', img, W)
    # Multiply by Ramamoorthi-Hanrahan cosine-lobe filter to get irradiance.
    coefs *= COS_A[None, :, None]
    return coefs


def write_iv(path: Path, coefs, grid, bbmin, bbmax):
    """coefs: (P, 9, 3) in flat probe order (Z slow, Y, X fast). Write blob."""
    with open(path, "wb") as f:
        f.write(b"IVOL")
        f.write(struct.pack("<III", grid[0], grid[1], grid[2]))
        f.write(struct.pack("<fff", *bbmin.astype(np.float32).tolist()))
        f.write(struct.pack("<fff", *bbmax.astype(np.float32).tolist()))
        # Interleave: for each probe, write 9 coefficients × RGB = 27 floats.
        flat = coefs.astype(np.float32).reshape(-1)
        f.write(flat.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply", help="Path to a 3DGS .ply file")
    ap.add_argument("--grid", type=int, nargs=3, default=[8, 4, 8],
                    metavar=("NX", "NY", "NZ"),
                    help="Probe grid resolution (default 8 4 8 = 256 probes)")
    ap.add_argument("--bbox", type=float, nargs=6, default=None,
                    metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                    help="Bounding box (PLY coords). Default: auto-computed from PLY, "
                         "shrunk by 10%% to avoid placing probes inside outer wall splats.")
    ap.add_argument("--sh-degree", type=int, default=None)
    ap.add_argument("--out", help="Output .bin path (default: inputs/rooms/iv/<name>_iv.bin)")
    args = ap.parse_args()

    ply_path = Path(args.ply)
    name = ply_path.stem
    out_path = Path(args.out) if args.out else (
        __import__("graftray.paths", fromlist=["paths"]).REPO_ROOT / "inputs" / "rooms" / "iv" / f"{name}_iv.bin"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"Loading {ply_path}...")
    xyz, quats, scales, opacities, colors_sh, sh_degree = load_ply_gsplat(ply_path)
    if args.sh_degree is not None:
        sh_degree = args.sh_degree

    if args.bbox is None:
        # Auto bbox from splat positions, then shrink 10% so corner probes don't
        # land inside the outer wall splats (which would render mostly-opaque).
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        c = (lo + hi) * 0.5
        ext = (hi - lo) * 0.5 * 0.9
        bbmin = c - ext
        bbmax = c + ext
    else:
        bbmin = np.array(args.bbox[:3], dtype=np.float32)
        bbmax = np.array(args.bbox[3:], dtype=np.float32)
    print(f"BBox: [{bbmin.tolist()}] -> [{bbmax.tolist()}]")

    # Build probe positions. PLY coordinates are typically Y-down; we mirror
    # the gs_to_cubemap_gsplat orientation convention by not flipping here
    # (the face cameras handle the Y-down/Y-up swap).
    gx, gy, gz = args.grid
    xs = np.linspace(bbmin[0], bbmax[0], gx, dtype=np.float32)
    ys = np.linspace(bbmin[1], bbmax[1], gy, dtype=np.float32)
    zs = np.linspace(bbmin[2], bbmax[2], gz, dtype=np.float32)
    # Order: z slow, y, x fast — matches how the JS shader will sample (3D tex).
    ZZ, YY, XX = np.meshgrid(zs, ys, xs, indexing="ij")
    eyes = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=-1).astype(np.float32)
    P = eyes.shape[0]
    print(f"Probes: {gx}×{gy}×{gz} = {P}")

    print("Precomputing per-face SH weights...")
    face_weights = build_face_sh_weights()
    faces_order = list(FACE_CAMS.keys())

    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacities).to(DEVICE)
    colors_t = torch.from_numpy(colors_sh).to(DEVICE)

    # gsplat can choke on B=1500+ viewmats at once on a single forward pass on
    # smaller GPUs. Chunk along the probe axis to keep peak memory bounded.
    CHUNK = 32   # probes per batch → 32 × 6 = 192 viewmats per call
    all_coefs = np.zeros((P, 9, 3), dtype=np.float32)
    for start in range(0, P, CHUNK):
        end = min(P, start + CHUNK)
        t_chunk = time.time()
        rendered = render_probes_batched(
            faces_order, eyes[start:end],
            means_t, quats_t, scales_t, opa_t, colors_t, sh_degree,
        )
        all_coefs[start:end] = project_to_sh(rendered, face_weights, faces_order)
        print(f"  probes {start}-{end}: {time.time() - t_chunk:.2f}s")

    write_iv(out_path, all_coefs, args.grid, bbmin, bbmax)
    print(f"\nDone in {time.time() - t0:.2f}s. Wrote {P} probes -> {out_path}")
    print(f"File size: {out_path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
