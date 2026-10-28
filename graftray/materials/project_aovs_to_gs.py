"""Project per-view rgb2x AOV maps onto each 3D Gaussian.

For every Gaussian:
    1. Project its centre into every camera in cameras.json.
    2. Visibility = (in front of camera) ∧ (inside image) ∧ (rendered scene
       depth at that pixel ≈ Gaussian's depth, within --depth-tol).
    3. Sample each AOV at the projected pixel; accumulate across visible views.
    4. Aggregate per Gaussian — mean for the first pass; switch to median later
       if needed (mean keeps memory at O(N) per AOV, median needs O(N · K)).

Output (per-AOV PyTorch tensors at <dataset>/<aov>.pt):
    albedo.pt    : (N, 3) float32 in [0, 1]
    normal.pt    : (N, 3) float32 (rgb2x camera-space normal mean — coarse;
                                   per-Gaussian geometric normal lives in
                                   gs_normals.py's normals.npy instead)
    roughness.pt : (N, 3) float32
    metallic.pt  : (N, 3) float32
    irradiance.pt: (N, 3) float32
    coverage.pt  : (N,)   int32   — views where the Gaussian was visible

Load with:
    albedo = torch.load("albedo.pt")        # (N, 3) cpu float32
    coverage = torch.load("coverage.pt")    # (N,)   cpu int32

Usage:
    python -m graftray.materials.project_aovs_to_gs \\
        inputs/rooms/ply/<scene>.ply \\
        inputs/rooms/rgbx_datasets/<scene>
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
AOVS = ["albedo", "normal", "roughness", "metallic", "irradiance"]


def render_depth(means_t, quats_t, scales_t, opa_t, w2c_np, K_np, W, H):
    """Render an expected-depth map for visibility checking."""
    viewmat_t = torch.from_numpy(w2c_np).to(DEVICE).unsqueeze(0)
    K_t = torch.from_numpy(K_np).to(DEVICE).unsqueeze(0)
    dummy_colors = torch.zeros((means_t.shape[0], 3), device=DEVICE)
    out, _, _ = rasterization(
        means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
        colors=dummy_colors,
        viewmats=viewmat_t, Ks=K_t, width=W, height=H,
        sh_degree=None, near_plane=0.01, render_mode="ED",
    )
    # render_mode="ED" returns (1, H, W, 1) expected-depth.
    return out[0, ..., 0]  # (H, W) on GPU


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply", help="Path to 3DGS .ply")
    ap.add_argument("dataset", help="Dataset dir with cameras.json + rgbx/<aov>/<frame>.png")
    ap.add_argument("--out-dir", help="Where to write the per-AOV .pt files (default: <dataset>)")
    ap.add_argument("--depth-tol", type=float, default=0.05,
                    help="Relative depth tolerance for visibility (0.05 = 5%%)")
    ap.add_argument("--aovs", nargs="+", default=AOVS, help=f"AOV subset (default: {AOVS})")
    ap.add_argument("--rgbx-subdir", default="rgbx",
                    help="Subdir under dataset containing <aov>/<frame>.png (default 'rgbx')")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    rgbx_root = dataset / args.rgbx_subdir
    out_dir = Path(args.out_dir) if args.out_dir else dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    cams = json.load(open(dataset / "cameras.json"))
    K = np.array([
        [cams["intrinsics"]["fx"], 0, cams["intrinsics"]["cx"]],
        [0, cams["intrinsics"]["fy"], cams["intrinsics"]["cy"]],
        [0, 0, 1.0],
    ], dtype=np.float32)
    W = int(cams["intrinsics"]["w"])
    H = int(cams["intrinsics"]["h"])

    xyz, quats, scales, opacity, _colors_sh, _sh = load_ply_gsplat(Path(args.ply))
    N = xyz.shape[0]
    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)

    sums = {aov: torch.zeros((N, 3), dtype=torch.float32, device=DEVICE) for aov in args.aovs}
    counts = torch.zeros(N, dtype=torch.float32, device=DEVICE)

    n_views = len(cams["frames"])
    print(f"Projecting {N:,} Gaussians onto {n_views} views (depth-tol={args.depth_tol})")

    t0 = time.time()
    n_done = 0
    n_skipped = 0
    for fi, fr in enumerate(cams["frames"]):
        w2c_np = np.array(fr["w2c"], dtype=np.float32)
        # Quick check: do AOV PNGs exist for this view yet?
        frame_stem = Path(fr["file_path"]).stem
        avail_aovs = [a for a in args.aovs if (rgbx_root / a / f"{frame_stem}.png").exists()]
        if not avail_aovs:
            n_skipped += 1
            continue

        # 1. Depth for visibility
        depth_t = render_depth(means_t, quats_t, scales_t, opa_t, w2c_np, K, W, H)

        # 2. Project all Gaussians
        w2c_t = torch.from_numpy(w2c_np).to(DEVICE)
        cam_pts = means_t @ w2c_t[:3, :3].T + w2c_t[:3, 3]
        z = cam_pts[:, 2]
        z_clamp = z.clamp(min=0.01)
        u = K[0, 0] * cam_pts[:, 0] / z_clamp + K[0, 2]
        v = K[1, 1] * cam_pts[:, 1] / z_clamp + K[1, 2]
        u_int = u.long()
        v_int = v.long()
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
        vu = u_safe[vidx]
        vv = v_safe[vidx]

        # 3. Sample each available AOV at the projected pixels
        for aov in avail_aovs:
            img = np.asarray(Image.open(rgbx_root / aov / f"{frame_stem}.png"),
                             dtype=np.float32) / 255.0
            img_t = torch.from_numpy(img).to(DEVICE)  # (H, W, 3)
            sampled = img_t[vv, vu]  # (n_vis, 3)
            sums[aov].index_add_(0, vidx, sampled)
        counts.index_add_(0, vidx, torch.ones(vidx.numel(), device=DEVICE))
        n_done += 1

        if (fi + 1) % 20 == 0 or fi + 1 == n_views:
            elapsed = time.time() - t0
            print(f"  {fi + 1}/{n_views}  done={n_done} skipped={n_skipped}  "
                  f"elapsed={elapsed:.0f}s")

    counts_safe = counts.clamp(min=1).unsqueeze(1)
    for aov in args.aovs:
        per_g = (sums[aov] / counts_safe).cpu().contiguous()  # (N, 3) float32
        torch.save(per_g, out_dir / f"{aov}.pt")
    coverage_tensor = counts.cpu().to(torch.int32).contiguous()
    torch.save(coverage_tensor, out_dir / "coverage.pt")

    cov = coverage_tensor.numpy()
    print(f"\nWrote per-AOV tensors to {out_dir}:")
    for aov in args.aovs:
        print(f"  {aov}.pt   (N={N:,}, 3) float32")
    print(f"  coverage.pt (N={N:,}) int32")
    print(f"  views used: {n_done}/{n_views}  (skipped, missing AOV PNGs: {n_skipped})")
    print(f"  coverage  : mean={cov.mean():.1f}  median={int(np.median(cov))}  "
          f"max={cov.max()}  zero={int((cov == 0).sum()):,}")


if __name__ == "__main__":
    main()
