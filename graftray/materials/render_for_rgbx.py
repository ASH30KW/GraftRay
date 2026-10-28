"""Render perspective multi-view dataset for an RGB-X / IIF material pipeline.

Idea (Intrinsic Image Fusion, Kocsis et al. CVPR 2026): run a single-view
material estimator on N views of a scene, then fuse the per-view predictions
into a consistent multi-view material map. We swap their estimator for RGB→X
(Zeng et al. SIGGRAPH 2024).

This script matches IIF's data shape: pinhole perspective views along a free
walkthrough (not a strict orbit, not a cubemap). Their kitchen scene has ~200
frames at 60° FOV and 512×512 — eye positions spread widely across the room
interior with a narrow vertical band (eye-level) and look directions varying
across all axes. We approximate that with seeded quasi-random sampling.

What IIF's kitchen looks like (for calibration):
    202 frames, fov=60°, K=512², eye XYZ std ≈ (1.3, 0.26, 1.8)
    forward-vector std ≈ (0.59, 0.33, 0.54)

Output:
    <out>/
      images/r_{i:04d}.png ...
      transforms.json   # NeRF-Synthetic (OpenGL c2w) — drop-in for IIF / rgb2x
      cameras.json      # OpenCV K + per-view c2w/w2c — easier for fusion code
      meta.json         # bbox + sampling params + RNG seed

Usage:
    python -m graftray.materials.render_for_rgbx inputs/rooms/ply/<scene>.ply
    python -m graftray.materials.render_for_rgbx <scene>.ply --n-views 200 --fov 60 --size 512
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat, look_at_view  # noqa: E402

DEVICE = "cuda"
DEFAULT_OUT_ROOT = __import__("graftray.paths", fromlist=["paths"]).SRC / "inputs" / "rooms" / "rgbx_datasets"


def scene_bbox(xyz: np.ndarray, opacity: np.ndarray,
               opa_thresh: float = 0.1, pct: float = 5.0):
    keep = opacity > opa_thresh
    pts = xyz[keep]
    lo = np.percentile(pts, pct, axis=0)
    hi = np.percentile(pts, 100.0 - pct, axis=0)
    return lo.astype(np.float32), hi.astype(np.float32)


def _catmull_rom(P0, P1, P2, P3, t):
    return 0.5 * (2 * P1
                  + (-P0 + P2) * t
                  + (2 * P0 - 5 * P1 + 4 * P2 - P3) * t * t
                  + (-P0 + 3 * P1 - 3 * P2 + P3) * t * t * t)


def _interp_closed_loop(anchors: np.ndarray, n_total: int) -> np.ndarray:
    """Closed-loop Catmull-Rom through K anchors → (n_total, 3)."""
    k = len(anchors)
    out = np.empty((n_total, 3), np.float32)
    for i in range(n_total):
        u = (i / n_total) * k
        seg = int(u)
        t = u - seg
        out[i] = _catmull_rom(anchors[(seg - 1) % k],
                              anchors[seg % k],
                              anchors[(seg + 1) % k],
                              anchors[(seg + 2) % k], t)
    return out


def sample_smooth(center: np.ndarray, half_extent: np.ndarray,
                  n_frames: int, n_anchors: int, rng: np.random.Generator,
                  eye_frac, target_frac, min_dist_frac: float = 0.20):
    """Sample K anchor (eye, target) pairs, then Catmull-Rom interpolate them
    into n_frames continuous samples. Smooth walkthrough rather than scattered
    snapshots; matches IIF's anchor-interpolation pattern."""
    eye_anchors, tgt_anchors = [], []
    min_dist = min_dist_frac * 0.5 * (half_extent[0] + half_extent[2])
    eye_frac = np.asarray(eye_frac, np.float32)
    target_frac = np.asarray(target_frac, np.float32)
    for _ in range(n_anchors):
        for _ in range(8):
            eye = center + (rng.random(3).astype(np.float32) * 2.0 - 1.0) * eye_frac * half_extent
            tgt = center + (rng.random(3).astype(np.float32) * 2.0 - 1.0) * target_frac * half_extent
            if np.linalg.norm(tgt - eye) > min_dist:
                break
        eye_anchors.append(eye)
        tgt_anchors.append(tgt)
    eyes = _interp_closed_loop(np.stack(eye_anchors), n_frames)
    targets = _interp_closed_loop(np.stack(tgt_anchors), n_frames)
    return [e for e in eyes], [t for t in targets]


def sample_inward_capture(center: np.ndarray, half_extent: np.ndarray,
                          n: int, rng: np.random.Generator,
                          eye_frac=(0.85, 0.15, 0.85),
                          target_frac=(0.35, 0.40, 0.35),
                          min_dist_frac: float = 0.20):
    """Cameras near the room perimeter looking inward at the contents.

    Matches the "3D Scan + Multi-View Images" capture pattern: eyes are
    scattered close to the walls (wide horizontal box, narrow eye-level Y
    band); targets land in a tight center-biased box so the look-at vector
    points back into the room. Same furniture is seen from many angles.

    Retry per frame if eye and target end up too close (degenerate look-at).
    """
    eyes, targets = [], []
    min_dist = min_dist_frac * 0.5 * (half_extent[0] + half_extent[2])
    for _ in range(n):
        for _ in range(8):
            eye = center + (rng.random(3).astype(np.float32) * 2.0 - 1.0) \
                * np.asarray(eye_frac, np.float32) * half_extent
            tgt = center + (rng.random(3).astype(np.float32) * 2.0 - 1.0) \
                * np.asarray(target_frac, np.float32) * half_extent
            if np.linalg.norm(tgt - eye) > min_dist:
                break
        eyes.append(eye)
        targets.append(tgt)
    return eyes, targets


def sample_outward_walkthrough(center: np.ndarray, half_extent: np.ndarray,
                               n: int, rng: np.random.Generator,
                               eye_frac=(0.6, 0.15, 0.6),
                               target_frac=(1.0, 0.5, 1.0),
                               min_dist_frac: float = 0.15):
    """Earlier mode: eyes in inner box, targets in wider box → cameras tend
    to look outward toward walls/ceiling/floor. Kept as a fallback."""
    eyes, targets = [], []
    min_dist = min_dist_frac * 0.5 * (half_extent[0] + half_extent[2])
    for _ in range(n):
        for _ in range(8):
            eye = center + (rng.random(3).astype(np.float32) * 2.0 - 1.0) \
                * np.asarray(eye_frac, np.float32) * half_extent
            tgt = center + (rng.random(3).astype(np.float32) * 2.0 - 1.0) \
                * np.asarray(target_frac, np.float32) * half_extent
            if np.linalg.norm(tgt - eye) > min_dist:
                break
        eyes.append(eye)
        targets.append(tgt)
    return eyes, targets


WORLD_UP = np.array([0, -1, 0], np.float32)   # scene up axis; set from the CLI


def render_view(eye, target, gauss, width, height, fx, fy, cx, cy, sh_degree):
    means, quats, scales, opa, colors = gauss
    # PLY Y-down ⇒ world up is -Y.
    w2c = look_at_view(eye=eye, target=target, up=WORLD_UP)
    viewmat_t = torch.from_numpy(w2c).to(DEVICE).unsqueeze(0)
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                     dtype=torch.float32, device=DEVICE).unsqueeze(0)
    rgb, _, _ = rasterization(
        means=means, quats=quats, scales=scales, opacities=opa, colors=colors,
        viewmats=viewmat_t, Ks=K, width=width, height=height,
        sh_degree=sh_degree, near_plane=0.01, render_mode="RGB",
    )
    rgb_u8 = (rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return rgb_u8, w2c


def c2w_opengl_from_w2c_opencv(w2c: np.ndarray) -> np.ndarray:
    """OpenCV w2c → OpenGL c2w (flip camera-local Y and Z). World axes unchanged."""
    c2w_cv = np.linalg.inv(w2c)
    flip = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    return (c2w_cv @ flip).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply", help="Path to 3DGS .ply")
    ap.add_argument("--out", help="Output dir (default inputs/rooms/rgbx_datasets/<basename>)")
    ap.add_argument("--n-views", type=int, default=200, help="Number of views (IIF kitchen: 202)")
    ap.add_argument("--size", type=int, default=512, help="Square image size (IIF: 512)")
    ap.add_argument("--fov", type=float, default=60.0, help="Horizontal FOV in degrees (IIF: 60)")
    ap.add_argument("--world-up", type=float, nargs=3, default=(0.0, -1.0, 0.0),
                    help="scene up axis in world coords (Y-down rooms: 0 -1 0; "
                         "the Spaitial captures are Y-up: 0 1 0)")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility")
    ap.add_argument("--trajectory", choices=["inward", "outward"], default="outward",
                    help="outward = cameras near center looking at walls/ceiling/floor "
                         "(default, full room coverage); inward = near walls looking "
                         "at contents")
    ap.add_argument("--ceiling-view", dest="ceiling_view", action="store_true", default=True,
                    help="force r_0000=ceiling, r_0001=floor (face-on); default on")
    ap.add_argument("--no-ceiling-view", dest="ceiling_view", action="store_false")
    ap.add_argument("--smooth", dest="smooth", action="store_true", default=True,
                    help="Sample K anchors and Catmull-Rom interpolate (default ON, continuous walkthrough)")
    ap.add_argument("--no-smooth", dest="smooth", action="store_false",
                    help="Independent random per-frame sampling (scattered, slideshow-like)")
    ap.add_argument("--n-anchors", type=int, default=12,
                    help="Anchor poses for smooth mode (default 12; IIF used 91 for 202 frames)")
    ap.add_argument("--eye-frac", type=float, nargs=3, default=None,
                    help="Eye sampling box as fraction of half-extent (X Y Z). "
                         "Defaults: inward (0.85, 0.15, 0.85), outward (0.6, 0.15, 0.6)")
    ap.add_argument("--target-frac", type=float, nargs=3, default=None,
                    help="Target sampling box as fraction of half-extent. "
                         "Defaults: inward (0.35, 0.4, 0.35), outward (1.0, 0.5, 1.0)")
    ap.add_argument("--clear", action="store_true",
                    help="Remove any existing images/ contents before rendering")
    args = ap.parse_args()
    global WORLD_UP
    wu = np.asarray(args.world_up, np.float32)
    WORLD_UP = wu / max(float(np.linalg.norm(wu)), 1e-12)
    print(f"  world_up = {WORLD_UP.tolist()}")

    ply_path = Path(args.ply)
    out_dir = Path(args.out) if args.out else DEFAULT_OUT_ROOT / ply_path.stem
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    if args.clear:
        for f in img_dir.iterdir():
            f.unlink()

    xyz, quats, scales, opacity, colors_sh, sh_degree = load_ply_gsplat(ply_path)
    lo, hi = scene_bbox(xyz, opacity)
    center = 0.5 * (lo + hi)
    half_extent = 0.5 * (hi - lo)
    print(f"Scene bbox: lo={lo}, hi={hi}, half_extent={half_extent}")

    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)
    colors_t = torch.from_numpy(colors_sh).to(DEVICE)
    gauss = (means_t, quats_t, scales_t, opa_t, colors_t)

    rng = np.random.default_rng(args.seed)
    if args.trajectory == "inward":
        eye_frac = tuple(args.eye_frac) if args.eye_frac else (0.85, 0.15, 0.85)
        target_frac = tuple(args.target_frac) if args.target_frac else (0.35, 0.40, 0.35)
    else:
        eye_frac = tuple(args.eye_frac) if args.eye_frac else (0.6, 0.15, 0.6)
        target_frac = tuple(args.target_frac) if args.target_frac else (1.0, 0.5, 1.0)
    if args.smooth:
        eyes, targets = sample_smooth(center, half_extent, args.n_views,
                                      args.n_anchors, rng,
                                      eye_frac=eye_frac, target_frac=target_frac)
        mode = f"smooth (K={args.n_anchors} anchors → {args.n_views} frames via Catmull-Rom)"
    elif args.trajectory == "inward":
        eyes, targets = sample_inward_capture(center, half_extent, args.n_views, rng,
                                              eye_frac=eye_frac, target_frac=target_frac)
        mode = "inward random"
    else:
        eyes, targets = sample_outward_walkthrough(center, half_extent, args.n_views, rng,
                                                   eye_frac=eye_frac, target_frac=target_frac)
        mode = "outward random"
    # Guarantee a (near-)vertical ceiling view as r_0000 and a floor view as
    # r_0001, so those surfaces are captured face-on rather than only at a tilt.
    # A tiny horizontal offset avoids the degenerate look-at when forward ∥ up.
    if args.ceiling_view and len(eyes) >= 1:
        up = WORLD_UP                                 # world_up -> ceiling
        tilt = np.array([0.05, 0.0, 0.05], np.float32) * half_extent
        eyes[0] = center.copy()
        targets[0] = center + up * (half_extent[1] * 0.9) + tilt      # look up at ceiling
        if len(eyes) >= 2:
            eyes[1] = center.copy()
            targets[1] = center - up * (half_extent[1] * 0.9) + tilt  # look down at floor
        print("  injected r_0000=ceiling, r_0001=floor (face-on)")

    print(f"Sampled {len(eyes)} (eye, target) pairs, mode={mode}, "
          f"trajectory={args.trajectory}, eye_frac={eye_frac}, "
          f"target_frac={target_frac}, seed={args.seed}")

    fx = (args.size / 2.0) / math.tan(math.radians(args.fov) / 2.0)
    fy = fx
    cx, cy = args.size / 2.0, args.size / 2.0
    camera_angle_x = 2.0 * math.atan(args.size / (2.0 * fx))

    cv_frames, gl_frames = [], []
    t0 = time.time()
    for i, (eye, tgt) in enumerate(zip(eyes, targets)):
        name = f"r_{i:04d}"
        rgb, w2c = render_view(eye, tgt, gauss,
                               args.size, args.size, fx, fy, cx, cy, sh_degree)
        Image.fromarray(rgb, "RGB").save(img_dir / f"{name}.png")
        c2w_cv = np.linalg.inv(w2c).astype(np.float32)
        c2w_gl = c2w_opengl_from_w2c_opencv(w2c)
        cv_frames.append({
            "file_path": f"images/{name}.png",
            "eye_world": eye.tolist(),
            "target_world": tgt.tolist(),
            "c2w": c2w_cv.tolist(),
            "w2c": w2c.astype(np.float32).tolist(),
        })
        gl_frames.append({
            "file_path": f"./images/{name}",
            "rotation": 0.0,
            "transform_matrix": c2w_gl.tolist(),
        })
        if (i + 1) % 25 == 0 or i + 1 == len(eyes):
            print(f"  {i + 1}/{len(eyes)}  ({(i + 1) / (time.time() - t0):.1f} views/s)")

    with open(out_dir / "cameras.json", "w") as f:
        json.dump({
            "convention": "opencv",
            "world_up": [float(v) for v in WORLD_UP],
            "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy,
                           "w": args.size, "h": args.size, "fov_deg_x": args.fov},
            "frames": cv_frames,
        }, f, indent=2)
    # extras (NeRF transforms + scene metadata) go under meta/ to keep the
    # scene root clean; only cameras.json stays at the top level.
    meta_dir = out_dir / "meta"; meta_dir.mkdir(exist_ok=True)
    with open(meta_dir / "transforms.json", "w") as f:
        json.dump({
            "camera_angle_x": camera_angle_x,
            "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy,
            "w": args.size, "h": args.size,
            "frames": gl_frames,
        }, f, indent=2)
    with open(meta_dir / "meta.json", "w") as f:
        json.dump({"ply": str(ply_path),
                   "bbox_lo": lo.tolist(), "bbox_hi": hi.tolist(),
                   "center": center.tolist(), "half_extent": half_extent.tolist(),
                   "n_views": args.n_views, "size": args.size, "fov_deg": args.fov,
                   "trajectory": args.trajectory,
                   "smooth": args.smooth,
                   "n_anchors": args.n_anchors if args.smooth else None,
                   "eye_frac": list(eye_frac),
                   "target_frac": list(target_frac),
                   "seed": args.seed}, f, indent=2)
    print(f"Done: {out_dir}")
    print(f"  images:        {img_dir}")
    print(f"  cameras.json    (OpenCV K + c2w + w2c):       {out_dir / 'cameras.json'}")
    print(f"  meta/transforms.json (OpenGL c2w, NeRF-Synthetic) + meta/meta.json")


if __name__ == "__main__":
    main()
