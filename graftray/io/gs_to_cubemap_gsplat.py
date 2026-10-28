#!/usr/bin/env python3
"""GPU GS PLY -> cubemap via gsplat (proper EWA splatting, runs in ~seconds).

Reads a 3DGS .ply file and renders 6 cubemap faces by orienting a 90 deg FOV
camera in each axis direction, then saves them as posx/negx/posy/negy/posz/negz
images compatible with three.js's CubeTextureLoader (the pbr_viewer.py viewer).

Output: inputs/rooms/cubemap/<basename>_cubemap/{posx,negx,posy,negy,posz,negz}.<jpg|png>
plus a cross_preview.<ext> for inspection.

Usage:
    python -m graftray.io.gs_to_cubemap_gsplat path/to/scene.ply
    python -m graftray.io.gs_to_cubemap_gsplat path/to/scene.ply --size 2048 --format png
    python -m graftray.io.gs_to_cubemap_gsplat path/to/scene.ply --cam-pos 0 0 0
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData
from gsplat import rasterization

DEVICE = "cuda"

# Face look_at directions for a Y-down PLY (3DGS / COLMAP native convention).
# three.js cubemap uses Y-up, so "up" in image space = PLY -Y for the side faces;
# posy face looks toward PLY -Y (up in three.js); negy looks toward PLY +Y (down).
# With OpenCV viewmats this produces the right image orientation without any
# horizontal flip.
FACE_CAMS = {
    "posx": dict(target=( 1,  0,  0), up=(0, -1,  0)),
    "negx": dict(target=(-1,  0,  0), up=(0, -1,  0)),
    "posy": dict(target=( 0, -1,  0), up=(0,  0, -1)),
    "negy": dict(target=( 0,  1,  0), up=(0,  0,  1)),
    "posz": dict(target=( 0,  0,  1), up=(0, -1,  0)),
    "negz": dict(target=( 0,  0, -1), up=(0, -1,  0)),
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_ply_gsplat(path):
    print(f"Loading {path} ...")
    ply = PlyData.read(str(path))
    v = ply["vertex"]
    n = len(v["x"])

    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    opacity = sigmoid(np.asarray(v["opacity"], dtype=np.float32))
    _pnames = {p.name for p in v.properties}
    if "scale_2" in _pnames:
        scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1).astype(np.float32))
    else:
        # 2DGS surfel (only scale_0/scale_1): add a near-zero thickness so the
        # 3DGS gsplat rasterizer renders each Gaussian as a flat disk.
        s2 = np.exp(np.stack([v["scale_0"], v["scale_1"]], axis=-1).astype(np.float32))
        thin = np.full((s2.shape[0], 1), 1e-6, dtype=np.float32)
        scales = np.concatenate([s2, thin], axis=-1)
    quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=-1).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True).clip(min=1e-8)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(np.float32)

    # f_rest stores higher-order SH bands. 3DGS layout per Gaussian:
    #   [ch0_band0..ch0_bandM-1, ch1_band0..ch1_bandM-1, ch2_band0..ch2_bandM-1]
    # where M = (deg+1)^2 - 1
    props = [p.name for p in v.properties]
    rest_count = sum(1 for p in props if p.startswith("f_rest_"))
    if rest_count == 0:
        sh_degree = 0
        f_rest = None
    else:
        sh_degree = {9: 1, 24: 2, 45: 3}.get(rest_count)
        if sh_degree is None:
            raise ValueError(f"Unrecognised f_rest count {rest_count} -- expected 9/24/45")
        f_rest = np.stack([v[f"f_rest_{i}"] for i in range(rest_count)], axis=-1).astype(np.float32)

    K = (sh_degree + 1) ** 2
    colors_sh = np.zeros((n, K, 3), dtype=np.float32)
    colors_sh[:, 0, :] = f_dc
    if f_rest is not None:
        f_rest_chw = f_rest.reshape(n, 3, K - 1).transpose(0, 2, 1)  # (N, K-1, 3)
        colors_sh[:, 1:, :] = f_rest_chw

    print(f"  {n:,} Gaussians, SH degree {sh_degree} (f_rest dim {rest_count})")
    return xyz, quats, scales, opacity, colors_sh, sh_degree


def look_at_view(eye, target, up):
    """OpenCV-style world->camera matrix (4x4) — what gsplat expects.
    Camera convention: +X right, +Y down, +Z forward. tz > 0 means in front.
    """
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    f = target - eye
    f /= np.linalg.norm(f).clip(min=1e-8)  # forward (cam +Z direction in world)
    right = np.cross(f, up)
    right /= np.linalg.norm(right).clip(min=1e-8)
    down = np.cross(f, right)
    M = np.eye(4, dtype=np.float32)
    M[0, :3] = right
    M[1, :3] = down
    M[2, :3] = f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def render_face(face_name, means_t, quats_t, scales_t, opa_t, colors_t,
                sh_degree, size, eye, return_float=False):
    cfg = FACE_CAMS[face_name]
    viewmat = look_at_view(eye=eye, target=eye + np.array(cfg["target"], dtype=np.float32), up=cfg["up"])
    viewmat_t = torch.from_numpy(viewmat).to(DEVICE).unsqueeze(0)
    K = torch.tensor([[size / 2, 0, size / 2],
                      [0, size / 2, size / 2],
                      [0, 0, 1]], dtype=torch.float32, device=DEVICE).unsqueeze(0)
    rgb, _, _ = rasterization(
        means=means_t,
        quats=quats_t,
        scales=scales_t,
        opacities=opa_t,
        colors=colors_t,
        viewmats=viewmat_t,
        Ks=K,
        width=size,
        height=size,
        sh_degree=sh_degree,
        near_plane=0.01,
        render_mode="RGB",
    )
    img_f = rgb[0].cpu().numpy().astype(np.float32)   # raw linear radiance
    if return_float:
        # Clip just the negatives — keep any over-1 highlights for the HDR path.
        return np.maximum(img_f, 0.0)
    return (np.clip(img_f, 0.0, 1.0) * 255).astype(np.uint8)


def write_rgbe(path, img):
    """Save an HxWx3 float32 image as a Radiance HDR (uncompressed RGBE) file.
    Three.js RGBELoader + HDRCubeTextureLoader read this format directly. Format
    is documented in the Radiance reference; mantissa derived per-pixel from
    max(R,G,B), shared exponent (E = floor(log2(maxRGB)) + 128) stored in alpha.
    """
    img = np.ascontiguousarray(img, dtype=np.float32)
    h, w, _ = img.shape
    mx = img.max(axis=2)
    nz = mx > 1e-32
    # frexp returns (mantissa in [0.5, 1), exponent). For non-positive max,
    # leave the pixel as all zeros — that's the canonical RGBE black.
    m, e = np.frexp(np.where(nz, mx, 1.0))
    scale = np.where(nz, 256.0 * m / mx, 0.0)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., 0] = np.clip(np.floor(img[..., 0] * scale + 0.5), 0, 255)
    out[..., 1] = np.clip(np.floor(img[..., 1] * scale + 0.5), 0, 255)
    out[..., 2] = np.clip(np.floor(img[..., 2] * scale + 0.5), 0, 255)
    out[..., 3] = np.where(nz, e + 128, 0).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {h} +X {w}\n".encode())
        f.write(out.tobytes())


def save_image(img, path, fmt):
    if fmt == "hdr":
        write_rgbe(path, img)
    elif fmt == "jpg":
        Image.fromarray(img).save(path, quality=95)
    else:
        Image.fromarray(img).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply", help="Path to a 3DGS .ply file")
    ap.add_argument("--size", type=int, default=1024, help="Cubemap face size in pixels (default 1024)")
    ap.add_argument("--format", choices=["jpg", "png", "hdr"], default="jpg",
                    help="Output image format (default jpg). 'hdr' preserves linear floats (RGBE).")
    ap.add_argument("--out", help="Output directory (default inputs/rooms/cubemap/<basename>_cubemap)")
    ap.add_argument("--cam-pos", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    metavar=("X", "Y", "Z"),
                    help="Camera position in PLY's coordinate frame (default: origin)")
    ap.add_argument("--skip-if-exists", action="store_true",
                    help="Skip rendering if output dir already has posx face")
    ap.add_argument("--sh-degree", type=int, default=None,
                    help="Override SH degree used for shading (e.g. 0 = DC only)")
    args = ap.parse_args()

    ply_path = Path(args.ply)
    name = ply_path.stem
    out_dir = Path(args.out) if args.out else (
        __import__("graftray.paths", fromlist=["paths"]).REPO_ROOT / "inputs" / "rooms" / "cubemap" / f"{name}_cubemap"
    )

    if args.skip_if_exists and (out_dir / f"posx.{args.format}").exists():
        print(f"SKIP {name}: {out_dir}/posx.{args.format} already exists")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    xyz, quats, scales, opacities, colors_sh, sh_degree = load_ply_gsplat(ply_path)
    if args.sh_degree is not None:
        sh_degree = args.sh_degree
        print(f"  (forcing SH degree {sh_degree} for shading)")

    # No global Y-flip needed: the Y-down -> Y-up conversion lives in the
    # per-face camera up vectors above. cam_pos is given in PLY space.
    eye = np.array(args.cam_pos, dtype=np.float32)

    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacities).to(DEVICE)
    colors_t = torch.from_numpy(colors_sh).to(DEVICE)

    print(f"Rendering 6 faces at {args.size}x{args.size}, format=.{args.format}")
    is_hdr = args.format == "hdr"
    faces = {}
    for face in FACE_CAMS.keys():
        t_face = time.time()
        img = render_face(face, means_t, quats_t, scales_t, opa_t, colors_t,
                          sh_degree, args.size, eye, return_float=is_hdr)
        faces[face] = img
        save_image(img, out_dir / f"{face}.{args.format}", args.format)
        print(f"  {face}: {time.time() - t_face:.2f}s")

    # Cross preview (same layout as the NumPy script for visual diff).
    s = args.size
    cross_dtype = np.float32 if is_hdr else np.uint8
    cross = np.zeros((3 * s, 4 * s, 3), dtype=cross_dtype)
    cross[0:s, s:2 * s] = faces["posy"]
    cross[s:2 * s, 0:s] = faces["negx"]
    cross[s:2 * s, s:2 * s] = faces["posz"]
    cross[s:2 * s, 2 * s:3 * s] = faces["posx"]
    cross[s:2 * s, 3 * s:4 * s] = faces["negz"]
    cross[2 * s:3 * s, s:2 * s] = faces["negy"]
    save_image(cross, out_dir / f"cross_preview.{args.format}", args.format)

    print(f"\nDone in {time.time() - t0:.2f}s. Output: {out_dir}/")


if __name__ == "__main__":
    main()
