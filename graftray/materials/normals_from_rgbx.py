"""Re-project rgb2x's predicted normal maps from camera-space into world-space per Gaussian.

Why this exists: project_aovs_to_gs.py just averages the PNG byte values, but
those are 0.5·(n+1)·255-encoded *camera-space* normals: the SAME 3D direction
shows different (R, G, B) bytes depending on the viewing camera, so the per-AOV
mean is geometrically meaningless. Result: <dataset>/median/normal.pt is junk.

This script does it the right way:

  1. Decode the PNG:   n_cam_GL = 2 · (rgb/255) − 1
     (rgb2x stores normals in OpenGL camera convention — +X right, +Y up,
     +Z out of the screen — so visible-facing pixels read as blue-ish.)
  2. OpenGL → OpenCV camera flip:   n_cam_CV = n_cam_GL · [1, -1, -1]
     (gsplat / our cameras.json are OpenCV: +X right, +Y down, +Z forward.)
  3. Camera → world rotation:   n_world = R_c2w · n_cam_CV
     using each view's own c2w rotation (top-left 3×3 of inv(w2c)).
  4. Depth-test projection per Gaussian — same routine as
     project_aovs_to_gs.py. Sum n_world from every view where the Gaussian
     is visible; counts++.
  5. Per Gaussian: normalize the sum to a unit vector.
     Zero-coverage Gaussians fall back to the shortest-axis normal from
     normals.npy if present.

Output:
    <dataset>/normal_rgbx.pt   (N, 3) float32 world-space unit normals

Drop-in for downstream: replace `np.load(<dataset>/normals.npy)` with
`torch.load(<dataset>/normal_rgbx.pt).numpy()`.

Usage:
    python -m graftray.materials.normals_from_rgbx <scene.ply> <dataset_dir>
    python -m graftray.materials.normals_from_rgbx <scene.ply> <dataset_dir> \
        --rgbx-subdir rgbx_median --aov normal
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

# rgb2x → OpenGL camera convention; we work in OpenCV camera convention.
OPENGL_TO_OPENCV = np.array([1.0, -1.0, -1.0], dtype=np.float32)


def render_depth(means_t, quats_t, scales_t, opa_t, w2c_np, K_np, W, H):
    viewmat_t = torch.from_numpy(w2c_np).to(DEVICE).unsqueeze(0)
    K_t = torch.from_numpy(K_np).to(DEVICE).unsqueeze(0)
    dummy = torch.zeros((means_t.shape[0], 3), device=DEVICE)
    out, _, _ = rasterization(
        means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
        colors=dummy, viewmats=viewmat_t, Ks=K_t, width=W, height=H,
        sh_degree=None, near_plane=0.01, render_mode="ED",
    )
    return out[0, ..., 0]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    ap.add_argument("dataset")
    ap.add_argument("--rgbx-subdir", default="rgbx_median",
                    help="Subdir under <dataset> holding <aov>/r_NNNN.png (default rgbx_median)")
    ap.add_argument("--aov", default="normal",
                    help="AOV name (subdir of rgbx-subdir) with the normal PNGs")
    ap.add_argument("--out", default=None,
                    help="Output .pt path (default <dataset>/normal_rgbx.pt)")
    ap.add_argument("--fallback-normals", default=None,
                    help="Path to a (N, 3) shortest-axis normals.npy for filling "
                         "zero-coverage Gaussians (default <dataset>/normals.npy if it exists)")
    ap.add_argument("--depth-tol", type=float, default=0.05,
                    help="Depth match tolerance for visibility (5%% default)")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    rgbx_root = dataset / args.rgbx_subdir / args.aov
    out_path = Path(args.out) if args.out else (dataset / "normal_rgbx.pt")

    cams = json.load(open(dataset / "cameras.json"))
    K = np.array([
        [cams["intrinsics"]["fx"], 0, cams["intrinsics"]["cx"]],
        [0, cams["intrinsics"]["fy"], cams["intrinsics"]["cy"]],
        [0, 0, 1.0],
    ], dtype=np.float32)
    W = int(cams["intrinsics"]["w"])
    H = int(cams["intrinsics"]["h"])

    xyz, quats, scales, opacity, _, _ = load_ply_gsplat(Path(args.ply))
    N = xyz.shape[0]
    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)

    n_sum = torch.zeros((N, 3), dtype=torch.float32, device=DEVICE)
    counts = torch.zeros(N, dtype=torch.float32, device=DEVICE)

    print(f"Projecting world-space normals to {N:,} Gaussians from "
          f"{len(cams['frames'])} views (source: {rgbx_root})")
    t0 = time.time()
    n_skipped = 0
    for fi, fr in enumerate(cams["frames"]):
        stem = Path(fr["file_path"]).stem
        normal_path = rgbx_root / f"{stem}.png"
        if not normal_path.exists():
            n_skipped += 1
            continue

        w2c_np = np.array(fr["w2c"], dtype=np.float32)
        c2w_np = np.linalg.inv(w2c_np).astype(np.float32)
        R_c2w_np = c2w_np[:3, :3]                                # OpenCV camera → world

        # 1) PNG → camera-space OpenGL → camera-space OpenCV → world
        rgb = np.asarray(Image.open(normal_path).convert("RGB"),
                         dtype=np.float32) / 255.0
        n_cam_gl = 2.0 * rgb - 1.0
        n_cam_cv = n_cam_gl * OPENGL_TO_OPENCV
        n_world_np = n_cam_cv @ R_c2w_np.T                       # (H, W, 3)
        n_world_t = torch.from_numpy(n_world_np.astype(np.float32)).to(DEVICE)

        # 2) depth-test projection
        depth_t = render_depth(means_t, quats_t, scales_t, opa_t, w2c_np, K, W, H)
        w2c_t = torch.from_numpy(w2c_np).to(DEVICE)
        cam_pts = means_t @ w2c_t[:3, :3].T + w2c_t[:3, 3]
        z = cam_pts[:, 2]
        z_clamp = z.clamp(min=0.01)
        u = K[0, 0] * cam_pts[:, 0] / z_clamp + K[0, 2]
        v = K[1, 1] * cam_pts[:, 1] / z_clamp + K[1, 2]
        u_int = u.long(); v_int = v.long()
        in_front = z > 0.01
        in_img = (u_int >= 0) & (u_int < W) & (v_int >= 0) & (v_int < H)
        valid = in_front & in_img
        u_safe = u_int.clamp(0, W - 1)
        v_safe = v_int.clamp(0, H - 1)
        rendered_z = depth_t[v_safe, u_safe]
        depth_match = (rendered_z - z).abs() / z_clamp < args.depth_tol
        visible = valid & depth_match
        vidx = visible.nonzero(as_tuple=True)[0]
        if vidx.numel() == 0:
            continue
        sampled = n_world_t[v_safe[vidx], u_safe[vidx]]          # (n_vis, 3) world

        # 3) accumulate (sum; final normalize at the end)
        n_sum.index_add_(0, vidx, sampled)
        counts.index_add_(0, vidx, torch.ones(vidx.numel(), device=DEVICE))

        if (fi + 1) % 25 == 0 or fi + 1 == len(cams["frames"]):
            print(f"  {fi + 1}/{len(cams['frames'])}  "
                  f"elapsed={time.time() - t0:.0f}s")

    # 4) per-Gaussian normalize
    norms = n_sum.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    n_world = n_sum / norms

    # 5) fallback for zero-coverage Gaussians
    fallback_path = (Path(args.fallback_normals) if args.fallback_normals
                     else dataset / "normals.npy")
    zero_mask = counts < 0.5
    n_uncovered = int(zero_mask.sum().item())
    if fallback_path.exists() and n_uncovered > 0:
        fb = torch.from_numpy(np.load(fallback_path).astype(np.float32)).to(DEVICE)
        if fb.shape[0] == N:
            n_world[zero_mask] = fb[zero_mask]
            print(f"  filled {n_uncovered:,} zero-coverage Gaussians from "
                  f"{fallback_path.name} (shortest-axis fallback)")
        else:
            print(f"  fallback {fallback_path} has shape {tuple(fb.shape)}, "
                  f"expected ({N}, 3); skipping")
    elif n_uncovered > 0:
        print(f"  WARNING: {n_uncovered:,} zero-coverage Gaussians get (0, 0, 0)")

    cov = counts.cpu().numpy()
    torch.save(n_world.cpu().contiguous(), out_path)
    print(f"\nWrote {out_path}")
    print(f"  shape={tuple(n_world.shape)}  dtype={n_world.dtype}")
    print(f"  coverage: mean={cov.mean():.1f}  median={int(np.median(cov))}  "
          f"max={int(cov.max())}  zero={n_uncovered:,}  skipped views={n_skipped}")
    print(f"  |n| stats: mean={n_world.norm(dim=-1).mean().item():.4f} "
          f"(should be ~1 except for any all-zero entries)")


if __name__ == "__main__":
    main()
