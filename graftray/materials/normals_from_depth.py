"""Compute screen-space normals from rendered 3DGS depth.

Pipeline:
    1. Render expected z-depth via gsplat (mode='ED').
    2. Back-project each pixel to a 3D camera-space point with K^-1.
    3. Normal = normalize(cross(dP/du, dP/dv))  (camera space)
    4. Optionally rotate to world space using w2c.
    5. Mask depth discontinuities so silhouettes don't become garbage normals.

The point: a 3DGS scene has no per-Gaussian normals, but its rendered depth
is sharp on contact surfaces (floor / wall / table) — that's exactly where
we need normals for object insertion. Cross-product of depth gradients gives
clean planar normals there without retraining anything.

Usage:
    python -m graftray.materials.normals_from_depth <scene.ply> <dataset_dir> \\
        --indices 0 50 100 --space camera
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402

DEVICE = "cuda"


def _gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur on a (H, W) tensor. Reflect-pads at borders."""
    if sigma <= 0:
        return x
    radius = max(1, int(3 * sigma))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    k1 = kernel.view(1, 1, 1, -1)
    k2 = kernel.view(1, 1, -1, 1)
    y = x[None, None]
    y = F.pad(y, (radius, radius, 0, 0), mode="reflect")
    y = F.conv2d(y, k1)
    y = F.pad(y, (0, 0, radius, radius), mode="reflect")
    y = F.conv2d(y, k2)
    return y[0, 0]


def depth_to_normals(depth: torch.Tensor, K: torch.Tensor,
                     edge_thresh: float = 0.05,
                     smooth_sigma: float = 1.5,
                     stride: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """depth: (H, W) expected z-depth in camera space.
       K:     (3, 3) intrinsics.
       smooth_sigma: Gaussian-blur sigma on depth before gradient (0 = off).
       stride: pixel offset used for finite differences (1 = central diff,
               larger = wider stencil → smoother normals, less aliasing).
       Returns (normal_cam (H,W,3), valid_mask (H,W) bool)."""
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    depth_smooth = _gaussian_blur_2d(depth, smooth_sigma)

    vv, uu = torch.meshgrid(
        torch.arange(H, device=depth.device, dtype=depth.dtype),
        torch.arange(W, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    x = (uu - cx) * depth_smooth / fx
    y = (vv - cy) * depth_smooth / fy
    P = torch.stack([x, y, depth_smooth], dim=-1)  # (H, W, 3) camera-space points

    # Wide-stencil finite differences (stride s).
    s = max(1, int(stride))
    dPdu = P[:, 2 * s:] - P[:, :-2 * s]          # (H, W-2s, 3)
    dPdv = P[2 * s:, :] - P[:-2 * s, :]          # (H-2s, W, 3)
    dPdu = dPdu[s:-s, :, :]
    dPdv = dPdv[:, s:-s, :]

    n = torch.cross(dPdu, dPdv, dim=-1)
    n = F.normalize(n, dim=-1, eps=1e-6)
    # Camera-space convention: normals face the camera → z component < 0.
    flip = (n[..., 2:3] > 0).float()
    n = n * (1.0 - 2.0 * flip)

    n_full = torch.zeros(H, W, 3, device=depth.device, dtype=depth.dtype)
    n_full[s:-s, s:-s] = n

    # Discontinuity mask uses the RAW (unsmoothed) depth so edges still reject.
    raw_dPdu_z = depth[s:-s, 2 * s:] - depth[s:-s, :-2 * s]
    raw_dPdv_z = depth[2 * s:, s:-s] - depth[:-2 * s, s:-s]
    local_depth = depth[s:-s, s:-s].clamp(min=1e-3)
    rel = torch.maximum(raw_dPdu_z.abs(), raw_dPdv_z.abs()) / local_depth
    valid_inner = (rel < edge_thresh) & (local_depth > 1e-3)
    valid = torch.zeros(H, W, device=depth.device, dtype=torch.bool)
    valid[s:-s, s:-s] = valid_inner
    return n_full, valid


def normals_to_rgb(n: torch.Tensor, valid: torch.Tensor) -> np.ndarray:
    rgb = (n * 0.5 + 0.5).clamp(0, 1)
    rgb = rgb * valid.unsqueeze(-1).float()
    return (rgb.cpu().numpy() * 255).astype(np.uint8)


def depth_to_gray(depth: torch.Tensor, valid: torch.Tensor) -> np.ndarray:
    d = depth.clone()
    masked = d[valid]
    if masked.numel() == 0:
        return np.zeros((*d.shape, 3), dtype=np.uint8)
    lo, hi = torch.quantile(masked, torch.tensor([0.02, 0.98], device=d.device))
    d = ((d - lo) / (hi - lo + 1e-6)).clamp(0, 1)
    d = d * valid.float()
    g = (d.cpu().numpy() * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    ap.add_argument("dataset")
    ap.add_argument("--indices", type=int, nargs="*", default=[0, 50, 100, 150])
    ap.add_argument("--space", choices=["camera", "world"], default="camera",
                    help="Output normals in camera or world space")
    ap.add_argument("--edge-thresh", type=float, default=0.05,
                    help="Relative depth-jump threshold for masking discontinuities")
    ap.add_argument("--smooth-sigma", type=float, default=1.5,
                    help="Gaussian-blur sigma applied to depth before gradient")
    ap.add_argument("--stride", type=int, default=2,
                    help="Pixel offset for finite-difference stencil")
    ap.add_argument("--out-dir",
                    help="Output dir (default <dataset>/normals_from_depth/)")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    out_dir = Path(args.out_dir) if args.out_dir else dataset / "normals_from_depth"
    out_dir.mkdir(parents=True, exist_ok=True)

    xyz, quats, scales, opacity, colors_sh, sh_degree = load_ply_gsplat(Path(args.ply))
    cams = json.load(open(dataset / "cameras.json"))
    K_np = np.array([
        [cams["intrinsics"]["fx"], 0, cams["intrinsics"]["cx"]],
        [0, cams["intrinsics"]["fy"], cams["intrinsics"]["cy"]],
        [0, 0, 1.0],
    ], dtype=np.float32)
    W = int(cams["intrinsics"]["w"])
    H = int(cams["intrinsics"]["h"])

    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)
    sh_t = torch.from_numpy(colors_sh).to(DEVICE)
    K_t = torch.from_numpy(K_np).to(DEVICE).unsqueeze(0)
    K_inner = torch.from_numpy(K_np).to(DEVICE)

    n_total = len(cams["frames"])
    for vi in args.indices:
        if vi < 0 or vi >= n_total:
            print(f"  skip view {vi} (out of range 0..{n_total - 1})")
            continue
        fr = cams["frames"][vi]
        w2c = np.array(fr["w2c"], dtype=np.float32)
        viewmat_t = torch.from_numpy(w2c).to(DEVICE).unsqueeze(0)

        rgbd, _, _ = rasterization(
            means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
            colors=sh_t,
            viewmats=viewmat_t, Ks=K_t, width=W, height=H,
            sh_degree=sh_degree, near_plane=0.01, render_mode="RGB+ED",
        )
        rgb = rgbd[0, ..., :3].clamp(0, 1)
        depth = rgbd[0, ..., 3]

        n_cam, valid = depth_to_normals(
            depth, K_inner,
            edge_thresh=args.edge_thresh,
            smooth_sigma=args.smooth_sigma,
            stride=args.stride,
        )

        if args.space == "world":
            R = torch.from_numpy(w2c[:3, :3]).to(DEVICE)
            n_out = torch.einsum("ij,hwj->hwi", R.T, n_cam)
            n_out = F.normalize(n_out, dim=-1, eps=1e-6)
        else:
            n_out = n_cam

        rgb_img = (rgb.cpu().numpy() * 255).astype(np.uint8)
        normal_img = normals_to_rgb(n_out, valid)
        depth_img = depth_to_gray(depth, valid)

        # Side-by-side: RGB | depth | normals.
        composite = np.concatenate([rgb_img, depth_img, normal_img], axis=1)
        out_path = out_dir / f"r_{vi:04d}_rgb_depth_normal.png"
        Image.fromarray(composite, "RGB").save(out_path)

        Image.fromarray(normal_img, "RGB").save(
            out_dir / f"r_{vi:04d}_normal_{args.space}.png")
        valid_frac = float(valid.float().mean())
        print(f"  view {vi:4d}  valid pixels: {valid_frac * 100:5.1f}%  "
              f"-> {out_path}")


if __name__ == "__main__":
    main()
