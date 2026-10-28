"""Stratified scene-coverage camera sampler.

Generates N new camera poses distributed across the scene's bounding box,
renders RGB through gsplat, filters out "bad" frames (low Gaussian coverage,
near-uniform colour = camera is outside the geometry / looking at empty space)
and appends the survivors to <dataset>/cameras.json so the downstream rgb2x
pipeline can run on the extended set.

Sampling strategy: stratified grid of `eye` positions inside the bbox (shrunk
to a "habitable" core), at three height strata so that floor / mid / ceiling
are all represented; each eye is paired with a random look-at target sampled
from a sphere around the scene centre, so cameras face room walls / ceiling
from many angles.

Quality filters (cheap, run on the rendered 512² PNG):
  - rendered alpha mass < `--min-alpha-frac` of pixels → discard
  - rendered RGB stddev < `--min-rgb-std` → discard (uniform = boring)
  - any pixel-mean clipping to black/white above `--clip-frac` → discard

Usage:
    python -m graftray.materials.generate_more_views \\
        --ply inputs/rooms/ply/Academic_Dorm_Room_Set.ply \\
        --dataset inputs/rooms/rgbx_datasets/Academic_Dorm_Room_Set \\
        --n-target 230 --max-attempts 500 --seed 42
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

# The scene's up direction in world coordinates. Most of our rooms are exported
# Y-down (up = -Y); the Spaitial captures are Y-up. Set from --world-up.
WORLD_UP = np.array([0, -1, 0], dtype=np.float32)


def lookat_w2c_ydown(eye, target):
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    fwd = target - eye
    fwd = fwd / max(np.linalg.norm(fwd), 1e-12)
    world_up = WORLD_UP
    right = np.cross(fwd, world_up)
    rn = np.linalg.norm(right)
    if rn < 1e-6:
        right = np.cross(fwd, np.array([1, 0, 0], dtype=np.float32))
        rn = np.linalg.norm(right)
    right = right / rn
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ eye
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    return w2c


def render_rgb_alpha(means_t, quats_t, scales_t, opa_t, colors_sh_t, sh_deg,
                    w2c_np, K_np, W, H):
    """RGB, alpha and the per-pixel expected depth (metres) of one view."""
    viewmat_t = torch.from_numpy(w2c_np).to(DEVICE).unsqueeze(0)
    K_t = torch.from_numpy(K_np).to(DEVICE).unsqueeze(0)
    out, alpha, _ = rasterization(
        means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
        colors=colors_sh_t, viewmats=viewmat_t, Ks=K_t,
        width=W, height=H, sh_degree=sh_deg, near_plane=0.01,
        render_mode="RGB+ED",
    )
    rgb = out[0, ..., :3].clamp(0, 1).cpu().numpy()
    depth = out[0, ..., 3].cpu().numpy()
    return rgb, alpha[0, ..., 0].cpu().numpy(), depth


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n-target", type=int, default=230,
                    help="Number of NEW good views to add.")
    ap.add_argument("--max-attempts", type=int, default=500,
                    help="Total candidates to sample before giving up.")
    ap.add_argument("--min-alpha-frac", type=float, default=0.6,
                    help="Reject if fewer than this fraction of pixels have "
                         "alpha > 0.5 (camera outside geometry).")
    ap.add_argument("--min-rgb-std", type=float, default=0.05,
                    help="Reject if rendered RGB std < this (uniform colour).")
    ap.add_argument("--clip-frac", type=float, default=0.35,
                    help="Reject if more than this fraction of pixels is pure "
                         "black or white (blown out / nothing in frame).")
    ap.add_argument("--bbox-shrink", type=float, default=0.20,
                    help="Shrink scene bbox by this fraction on each axis to "
                         "keep eyes inside the habitable interior.")
    ap.add_argument("--target-jitter", type=float, default=0.5,
                    help="Random offset radius for the look-at target around "
                         "the scene centre (in scene_extent units).")
    ap.add_argument("--world-up", type=float, nargs=3, default=None,
                    help="scene up axis in world coords (default: cameras.json's "
                         "world_up, else 0 -1 0)")
    ap.add_argument("--max-pitch-deg", type=float, default=35.0,
                    help="clamp the look direction to this tilt from horizontal (0 = off)")
    ap.add_argument("--min-depth-spread", type=float, default=1.0,
                    help="reject a view whose visible depth range (p95-p5) is below "
                         "this (m) -- i.e. a flat wall filling the frame; 0 = off")
    ap.add_argument("--min-depth-p5", type=float, default=0.4,
                    help="reject a view whose 5th-percentile depth is nearer than this (m); 0 = off")
    ap.add_argument("--min-depth-mean", type=float, default=1.2,
                    help="reject a view whose mean depth is nearer than this (m); 0 = off")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    global WORLD_UP
    wu = args.world_up
    if wu is None:
        with open(Path(args.dataset) / "cameras.json") as f:
            wu = json.load(f).get("world_up", [0.0, -1.0, 0.0])
    wu = np.asarray(wu, np.float32)
    WORLD_UP = wu / max(float(np.linalg.norm(wu)), 1e-12)
    print(f"  world_up = {WORLD_UP.tolist()}")

    rng = np.random.default_rng(args.seed)
    ds = Path(args.dataset)
    cams = json.load(open(ds / "cameras.json"))
    n_existing = len(cams["frames"])
    intr = cams["intrinsics"]
    K = np.array([[intr["fx"], 0, intr["cx"]],
                  [0, intr["fy"], intr["cy"]],
                  [0, 0, 1.0]], dtype=np.float32)
    W, H = int(intr["w"]), int(intr["h"])
    print(f"Existing views: {n_existing}, K=({intr['fx']:.1f}…)  {W}x{H}")

    meta = json.load(open(ds / "meta" / "meta.json"))
    bbox_lo = np.array(meta["bbox_lo"], dtype=np.float32)
    bbox_hi = np.array(meta["bbox_hi"], dtype=np.float32)
    extent = bbox_hi - bbox_lo
    centre = 0.5 * (bbox_lo + bbox_hi)
    shrink = args.bbox_shrink * extent
    habitable_lo = bbox_lo + shrink
    habitable_hi = bbox_hi - shrink
    scene_extent = float(np.linalg.norm(extent) * 0.5)
    print(f"  bbox lo={bbox_lo.tolist()} hi={bbox_hi.tolist()} "
          f"centre={centre.tolist()} scene_extent={scene_extent:.2f}")
    print(f"  habitable bbox lo={habitable_lo.tolist()} hi={habitable_hi.tolist()}")

    xyz, quats, scales, opa, colors_sh, sh_deg = load_ply_gsplat(Path(args.ply))
    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opa).to(DEVICE)
    colors_sh_t = torch.from_numpy(colors_sh).to(DEVICE)
    print(f"  {xyz.shape[0]:,} Gaussians, sh_deg={sh_deg}")

    images_dir = ds / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    backup = ds / f"cameras.json.bak.{int(time.time())}"
    shutil.copy2(ds / "cameras.json", backup)
    print(f"  cameras.json backed up to {backup.name}")

    accepted = 0
    rejected = {"alpha": 0, "rgb_std": 0, "clip": 0, "near": 0, "pitch": 0, "flat": 0}
    next_idx = n_existing
    new_frames = []
    t0 = time.time()

    for attempt in range(args.max_attempts):
        if accepted >= args.n_target:
            break

        # Stratified eye: 3 heights × random horizontal position
        y_strat = attempt % 3
        y_lo, y_hi = habitable_lo[1], habitable_hi[1]
        y_frac = (0.2, 0.5, 0.8)[y_strat]
        eye_y = float(y_lo + y_frac * (y_hi - y_lo)
                       + rng.uniform(-0.05, 0.05) * (y_hi - y_lo))
        eye_xz = rng.uniform(habitable_lo[[0, 2]], habitable_hi[[0, 2]])
        eye = np.array([eye_xz[0], eye_y, eye_xz[1]], dtype=np.float32)

        # Look-at target: jitter around scene centre, slightly biased toward
        # opposite Y (so floor cameras look up, ceiling cameras look down).
        tgt_offset = rng.normal(0, args.target_jitter * scene_extent / 3,
                                size=3).astype(np.float32)
        tgt = centre + tgt_offset
        # Force target not collinear with eye on Y axis.
        tgt[1] = float(np.clip(tgt[1] + 0.5 * (centre[1] - eye_y),
                                habitable_lo[1], habitable_hi[1]))

        if args.max_pitch_deg > 0:
            # a photo-like view: the room's material estimator (rgb2x) was trained on
            # hand-held photos, and a near-vertical look-at also leaves the camera roll
            # undefined (the right vector degenerates) -- that is what flipped frames
            fwd_ = tgt - eye
            n_ = float(np.linalg.norm(fwd_))
            if n_ < 1e-6:
                continue
            fwd_ = fwd_ / n_
            up_c = float(np.dot(fwd_, WORLD_UP))
            pitch = float(np.degrees(np.arcsin(np.clip(up_c, -1.0, 1.0))))
            if abs(pitch) > args.max_pitch_deg:
                lim = np.radians(args.max_pitch_deg) * np.sign(pitch)
                horiz = fwd_ - up_c * WORLD_UP
                hn = float(np.linalg.norm(horiz))
                if hn < 1e-6:
                    rejected["pitch"] += 1
                    continue
                horiz /= hn
                fwd_ = horiz * float(np.cos(lim)) + WORLD_UP * float(np.sin(lim))
                tgt = (eye + fwd_ * max(n_, 1.0)).astype(np.float32)
        w2c = lookat_w2c_ydown(eye, tgt)
        try:
            rgb, alpha, depth = render_rgb_alpha(
                means_t, quats_t, scales_t, opa_t, colors_sh_t, sh_deg,
                w2c, K, W, H)
        except Exception as e:
            print(f"  attempt {attempt} render failed: {e}")
            continue

        # Quality filters
        af = float((alpha > 0.5).mean())
        rgb_std = float(rgb.std())
        clip_frac = float(((rgb < 0.005).all(-1) | (rgb > 0.995).all(-1)).mean())
        if af < args.min_alpha_frac:
            rejected["alpha"] += 1
            continue
        if rgb_std < args.min_rgb_std:
            rejected["rgb_std"] += 1
            continue
        if clip_frac > args.clip_frac:
            rejected["clip"] += 1
            continue
        # distance to the geometry: a camera sitting in a wall, or 20 cm from one,
        # passes every appearance filter above but its rgb2x prediction is useless
        seen = depth[alpha > 0.5]
        if seen.size < 0.3 * depth.size:
            rejected["alpha"] += 1
            continue
        if args.min_depth_p5 > 0 and float(np.percentile(seen, 5)) < args.min_depth_p5:
            rejected["near"] += 1
            continue
        if args.min_depth_mean > 0 and float(seen.mean()) < args.min_depth_mean:
            rejected["near"] += 1
            continue
        # a frame filled by one flat wall has almost no depth relief: its rgb2x
        # prediction is unconstrained and it wastes a slot in the seed budget
        if args.min_depth_spread > 0:
            p5, p95 = np.percentile(seen, [5, 95])
            if float(p95 - p5) < args.min_depth_spread:
                rejected["flat"] += 1
                continue

        # Accept
        stem = f"r_{next_idx:04d}"
        out_png = images_dir / f"{stem}.png"
        Image.fromarray((rgb * 255).astype(np.uint8)).save(out_png)

        c2w = np.linalg.inv(w2c).astype(np.float32)
        new_frames.append({
            "file_path": f"images/{stem}.png",
            "eye_world": eye.tolist(),
            "target_world": tgt.tolist(),
            "c2w": c2w.tolist(),
            "w2c": w2c.tolist(),
        })
        next_idx += 1
        accepted += 1
        if accepted % 20 == 0 or accepted == 1:
            elapsed = time.time() - t0
            print(f"  accepted {accepted}/{args.n_target}  "
                  f"attempts={attempt + 1}  elapsed={elapsed:.0f}s  "
                  "rejects: " + " ".join(f"{k}={v}" for k, v in rejected.items()))

    cams["frames"].extend(new_frames)
    with open(ds / "cameras.json", "w") as f:
        json.dump(cams, f, indent=2)
    print(f"\nFinal: added {accepted} new views "
          f"(now {n_existing + accepted} total). "
          "Rejected: " + ", ".join(f"{k}={v}" for k, v in rejected.items()))
    print(f"cameras.json updated, backup at {backup.name}")


if __name__ == "__main__":
    main()
