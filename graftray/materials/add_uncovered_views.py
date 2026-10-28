"""Synthesize ceiling-looking POVs to give uncovered Gaussians albedo coverage.

The original 200 camera views in cameras.json were all captured at human eye
height (y ∈ [-0.4, 0.0] in this scene's Y-down convention) and never tilt up,
so ~25% of Gaussians (mostly near the ceiling) have coverage == 0 in
project_aovs_to_gs.py's output. Their albedo is therefore unset and they show
as black holes when render_gs_aov.py renders the per-Gaussian albedo.

Pipeline this script slots into:

    1. (this script)   add_uncovered_views.py
       — read coverage.pt, find uncovered Gaussian centroid
       — orbit N cameras at y=orbit_y around it, all look-at the centroid
       — gsplat-render RGB for each pose, save to images/r_NNNN.png
       — append frames to cameras.json (after a timestamped backup)
    2. graftray/materials/run_rgb2x.py <dataset>
       — rgbx-predicts albedo/normal/roughness/metallic/irradiance PNGs for
         every image in images/ (defaults to skipping ones already done).
    3. graftray/materials/project_aovs_to_gs.py <ply> <dataset>
       — re-aggregates per-Gaussian AOVs from the now 200+N views.
    4. graftray/tracer/render_gs_aov.py <ply> <dataset> --aov albedo --indices …
       — re-renders the per-Gaussian albedo viz; the previously-black ceiling
         region should now have meaningful colour.

Usage:
    python -m graftray.materials.add_uncovered_views \\
        --ply inputs/rooms/ply/Academic_Dorm_Room_Set.ply \\
        --dataset inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set \\
        --n-views 30 --orbit-radius 1.8 --orbit-y 0.0
"""
from __future__ import annotations

import argparse
import json
import shutil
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


def lookat_w2c_ydown(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """OpenCV w2c (4×4) for a Y-DOWN world. world_up_virtual = (0, -1, 0).

    Camera convention:
      +X right (image x), +Y down (image y), +Z forward (away from camera).
    Returned matrix maps p_world (homogeneous) → p_cam.
    """
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    fwd = target - eye
    fwd = fwd / max(np.linalg.norm(fwd), 1e-12)
    world_up_virtual = np.array([0, -1, 0], dtype=np.float32)
    right = np.cross(fwd, world_up_virtual)
    rn = np.linalg.norm(right)
    if rn < 1e-6:
        # forward parallel to world up — pick a fallback right.
        right = np.cross(fwd, np.array([1, 0, 0], dtype=np.float32))
        rn = np.linalg.norm(right)
    right = right / rn
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)  # rows
    t = -R @ eye
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    return w2c


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n-views", type=int, default=30)
    ap.add_argument("--orbit-radius", type=float, default=1.8)
    ap.add_argument("--orbit-y", type=float, default=0.0,
                    help="Y of camera eyes (Y-down). 0.0 = original eye height.")
    ap.add_argument("--orbit-center", type=float, nargs=3, default=None,
                    help="Override orbit centre (default = uncovered centroid in x/z).")
    ap.add_argument("--target", type=float, nargs=3, default=None,
                    help="Override look-at target (default = uncovered centroid).")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    cams = json.load(open(dataset / "cameras.json"))
    n_existing = len(cams["frames"])
    print(f"Existing views: {n_existing}")

    # 1. Uncovered Gaussian centroid (look-at target)
    coverage = torch.load(dataset / "coverage.pt", weights_only=False).numpy()
    xyz, quats, scales, opa, colors_sh, sh_deg = load_ply_gsplat(Path(args.ply))
    uncov_xyz = xyz[coverage == 0]
    if uncov_xyz.shape[0] == 0:
        print("No uncovered Gaussians — nothing to do.")
        return
    uncov_centroid = uncov_xyz.mean(0)
    print(f"Uncovered Gaussians: {int((coverage==0).sum()):,}/{len(coverage):,}  "
          f"centroid={uncov_centroid.round(2).tolist()}")

    target = np.array(args.target if args.target else uncov_centroid, dtype=np.float32)
    if args.orbit_center is None:
        center = np.array([target[0], args.orbit_y, target[2]], dtype=np.float32)
    else:
        center = np.array(args.orbit_center, dtype=np.float32)
    print(f"Orbit centre (y={args.orbit_y}): {center.round(2).tolist()}  "
          f"target={target.round(2).tolist()}  N={args.n_views}  R={args.orbit_radius}")

    # 2. Intrinsics from existing cameras.json
    intr = cams["intrinsics"]
    K = np.array([[intr["fx"], 0, intr["cx"]],
                  [0, intr["fy"], intr["cy"]],
                  [0, 0, 1.0]], dtype=np.float32)
    W, H = int(intr["w"]), int(intr["h"])

    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opa).to(DEVICE)
    colors_sh_t = torch.from_numpy(colors_sh).to(DEVICE)
    K_t = torch.from_numpy(K).to(DEVICE).unsqueeze(0)

    img_dir = dataset / "images"
    img_dir.mkdir(exist_ok=True)

    bak = dataset / f"cameras.json.bak.{int(time.time())}"
    shutil.copy(dataset / "cameras.json", bak)
    print(f"Backup of cameras.json -> {bak.name}")

    new_frames = []
    for i in range(args.n_views):
        angle = 2 * np.pi * i / args.n_views
        eye = np.array([
            center[0] + args.orbit_radius * np.cos(angle),
            args.orbit_y,
            center[2] + args.orbit_radius * np.sin(angle),
        ], dtype=np.float32)
        w2c = lookat_w2c_ydown(eye, target)
        c2w = np.linalg.inv(w2c).astype(np.float32)

        viewmat_t = torch.from_numpy(w2c).to(DEVICE).unsqueeze(0)
        rgb, _, _ = rasterization(
            means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
            colors=colors_sh_t,
            viewmats=viewmat_t, Ks=K_t, width=W, height=H,
            sh_degree=sh_deg, near_plane=0.01, render_mode="RGB",
        )
        img = (rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        idx = n_existing + i
        name = f"r_{idx:04d}.png"
        Image.fromarray(img).save(img_dir / name)

        new_frames.append({
            "file_path": f"images/{name}",
            "eye_world": eye.tolist(),
            "target_world": target.tolist(),
            "c2w": c2w.tolist(),
            "w2c": w2c.tolist(),
        })
        if (i + 1) % 5 == 0 or i + 1 == args.n_views:
            print(f"  {i + 1}/{args.n_views}  eye={eye.round(2).tolist()}  -> {name}")

    cams["frames"] = cams["frames"] + new_frames
    with open(dataset / "cameras.json", "w") as f:
        json.dump(cams, f, indent=2)
    print(f"\ncameras.json: {n_existing} -> {len(cams['frames'])} frames")
    print(f"New images: images/r_{n_existing:04d}.png … r_{n_existing + args.n_views - 1:04d}.png")
    print("\nNext steps:")
    print(f"  python -m graftray.materials.run_rgb2x {dataset}")
    print(f"  python -m graftray.materials.project_aovs_to_gs {args.ply} {dataset}")
    print(f"  python -m graftray.tracer.render_gs_aov {args.ply} {dataset} --aov albedo "
          f"--indices $(seq 0 {n_existing + args.n_views - 1})")


if __name__ == "__main__":
    main()
