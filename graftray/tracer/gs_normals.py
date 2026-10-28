"""Per-Gaussian shortest-axis normals + multi-view normal-map renders.

For each Gaussian we take the shortest principal axis of the ellipsoid as the
local surface normal — standard practice in GS-IR / 2DGS / PGSR. Each Gaussian
has three log-scales and a quaternion: the column of the quaternion's rotation
matrix at argmin(scales) is the world-space normal.

Outputs:
    <dataset>/normals.npy         # (N, 3) float32 world-space unit normals
    <dataset>/normals/<name>.png  # per-view normal-map PNGs (camera space,
                                    OpenGL convention, 0.5·(n+1)·255 encoding)

The view-space + OpenGL encoding matches rgb2x's normal channel: a surface
facing the camera reads as the canonical "blue" normal map. Per-Gaussian sign
is NOT view-disambiguated (the user picked the plain shortest-axis variant),
so some patches may render as the inverted colour — that's faithful to the
method, not a bug.

Usage:
    python -m graftray.tracer.gs_normals <scene.ply> <dataset_dir>
    python -m graftray.tracer.gs_normals <scene.ply> <dataset_dir> --no-render
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402

DEVICE = "cuda"

# OpenCV camera frame → OpenGL convention (flip Y, Z). Lets visible-facing
# surfaces read as canonical "blue" normal-map pixels.
OPENCV_TO_OPENGL = np.array([1.0, -1.0, -1.0], dtype=np.float32)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(N,4) wxyz → (N,3,3). Columns are each Gaussian's world-space local axes."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    n = q.shape[0]
    R = np.empty((n, 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def shortest_axis_normals(quats: np.ndarray, scales_linear: np.ndarray) -> np.ndarray:
    """Returns (N, 3) world-space unit normals (shortest principal axis)."""
    R = quat_to_rotmat(quats)
    idx = np.argmin(scales_linear, axis=1)
    n = R[np.arange(R.shape[0]), :, idx]
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(min=1e-8)
    return n.astype(np.float32)


def render_normal_view(gauss_geom, normals_world: np.ndarray,
                       w2c: np.ndarray, K: np.ndarray, width: int, height: int,
                       view_space: bool, opengl: bool):
    means_t, quats_t, scales_t, opa_t = gauss_geom
    if view_space:
        n = normals_world @ w2c[:3, :3].T  # world → OpenCV camera frame
        if opengl:
            n = n * OPENCV_TO_OPENGL
    else:
        n = normals_world
    encoded = np.clip(0.5 * (n + 1.0), 0.0, 1.0).astype(np.float32)
    colors_t = torch.from_numpy(encoded).to(DEVICE)
    viewmat_t = torch.from_numpy(w2c).to(DEVICE).unsqueeze(0)
    K_t = torch.from_numpy(K).to(DEVICE).unsqueeze(0)
    rgb, _, _ = rasterization(
        means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
        colors=colors_t,
        viewmats=viewmat_t, Ks=K_t, width=width, height=height,
        sh_degree=None, near_plane=0.01, render_mode="RGB",
    )
    return (rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply", help="Path to 3DGS .ply")
    ap.add_argument("dataset", nargs="?",
                    help="Dataset dir containing cameras.json (omit to just write normals.npy)")
    ap.add_argument("--out", help="Override normals.npy output path")
    ap.add_argument("--no-render", action="store_true",
                    help="Skip per-view normal-map rendering")
    ap.add_argument("--world-space", action="store_true",
                    help="Encode rendered normal maps in world space instead of view space")
    ap.add_argument("--no-opengl-flip", action="store_true",
                    help="Skip the OpenCV→OpenGL flip in view space (raw OpenCV camera-space normals)")
    args = ap.parse_args()

    ply_path = Path(args.ply)
    xyz, quats, scales_linear, opacity, _colors_sh, _sh = load_ply_gsplat(ply_path)
    print(f"Computing shortest-axis normals for {len(xyz):,} Gaussians…")
    normals_world = shortest_axis_normals(quats, scales_linear)
    print(f"  |n| ≈ {np.linalg.norm(normals_world, axis=1).mean():.4f}, "
          f"range x:[{normals_world[:,0].min():.2f},{normals_world[:,0].max():.2f}] "
          f"y:[{normals_world[:,1].min():.2f},{normals_world[:,1].max():.2f}] "
          f"z:[{normals_world[:,2].min():.2f},{normals_world[:,2].max():.2f}]")

    if args.dataset:
        dataset = Path(args.dataset)
        out_npy = Path(args.out) if args.out else (dataset / "normals.npy")
    else:
        dataset = None
        out_npy = Path(args.out) if args.out else (
            ply_path.parent / f"{ply_path.stem}_normals.npy")
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, normals_world)
    print(f"Wrote {out_npy}  shape={normals_world.shape}  dtype={normals_world.dtype}")

    if dataset is None or args.no_render:
        return

    cams_path = dataset / "cameras.json"
    if not cams_path.exists():
        print(f"No cameras.json at {cams_path}; skipping per-view renders")
        return

    cams = json.load(open(cams_path))
    K = np.array([
        [cams["intrinsics"]["fx"], 0, cams["intrinsics"]["cx"]],
        [0, cams["intrinsics"]["fy"], cams["intrinsics"]["cy"]],
        [0, 0, 1],
    ], dtype=np.float32)
    W = cams["intrinsics"]["w"]
    H = cams["intrinsics"]["h"]

    norm_dir = dataset / "normals"
    norm_dir.mkdir(exist_ok=True)
    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales_linear).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)
    gauss_geom = (means_t, quats_t, scales_t, opa_t)

    view_space = not args.world_space
    opengl = not args.no_opengl_flip
    space_str = ("world" if not view_space else
                 ("view (OpenGL)" if opengl else "view (OpenCV)"))
    print(f"Rendering normal maps for {len(cams['frames'])} views, encoding={space_str}…")
    t0 = time.time()
    for i, fr in enumerate(cams["frames"]):
        w2c = np.array(fr["w2c"], dtype=np.float32)
        nm = render_normal_view(gauss_geom, normals_world, w2c, K, W, H,
                                view_space=view_space, opengl=opengl)
        name = Path(fr["file_path"]).stem
        Image.fromarray(nm, "RGB").save(norm_dir / f"{name}.png")
        if (i + 1) % 25 == 0 or i + 1 == len(cams["frames"]):
            print(f"  {i + 1}/{len(cams['frames'])} "
                  f"({(i + 1) / (time.time() - t0):.1f} views/s)")
    print(f"Done: {norm_dir}")


if __name__ == "__main__":
    main()
