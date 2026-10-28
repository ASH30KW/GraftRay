"""G-buffer straight from the dataset's own GT AOVs -- the honest oracle.

Building the oracle from the Mitsuba XML turned out to be unreliable: that XML
is an export of the Blender scene the images were actually rendered from, and
the export does not round-trip. Its uv scaling puts ~3.5 cm floor planks where
the ground truth has ~25 cm ones, and the wardrobe loses its mirror. Both our
tracer and official Mitsuba reproduce the XML faithfully -- and both therefore
disagree with the ground truth.

The AOVs sidestep the whole problem. BaseCol / Roughness / Metallic / Normal /
Depth are per-pixel renders of the real scene, so nothing has to be parsed,
transformed or resampled: the materials arrive already correct, at pixel
resolution, in the camera we want.

Conventions handled here:
  * IIF cameras are Blender-style (y up, z back); ours are OpenCV (y down,
    z forward), so their c2w columns differ by diag(-1, -1, 1).
  * The Normal AOV is in Blender WORLD space, which is z-up: the floor comes
    out as (0, 0, 1). Our world is y-up, so y and z swap. (Rotating it as if
    it were camera-space normals leaves the floor pointing sideways -- the
    tell that it is world space.)
  * Depth is z-depth along the optical axis, not radial distance:
    the ray direction must NOT be normalised before scaling by it
    (normalising floats the floor 15 cm off the ground).
  * BaseCol is linear already (EXR), so no sRGB decode.

Usage:
    python -m graftray.materials.aov_gbuffer --iif <bedroom_dir> --dataset <our_dataset> \\
        --views 50 100 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2                                                        # noqa: E402
import numpy as np                                                # noqa: E402
from PIL import Image                                             # noqa: E402

# Blender world (z-up) -> our world (y-up)
WORLD_SWAP = np.array([0, 2, 1])


def read_exr(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    return a[..., ::-1].astype(np.float32) if a.ndim == 3 else a.astype(np.float32)


def match_frames(iif_dir, dataset_dir, tol=1e-3):
    """Pair our views with the IIF frame at the same camera pose."""
    tr = json.load(open(Path(iif_dir) / "train" / "transforms.json"))
    cj = json.load(open(Path(dataset_dir) / "cameras.json"))
    iif_pos = np.array([np.array(f["transform_matrix"])[:3, 3]
                        for f in tr["frames"]])
    pairs = {}
    for i, f in enumerate(cj["frames"]):
        p = np.array(f["c2w"])[:3, 3]
        d = np.linalg.norm(iif_pos - p, axis=1)
        j = int(d.argmin())
        if d[j] < tol:
            pairs[i] = (j, Path(tr["frames"][j]["file_path"]).name)
    return pairs, tr, cj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iif", required=True, help="IIF bedroom dir (has train/)")
    ap.add_argument("--dataset", required=True, help="our dataset (cameras.json)")
    ap.add_argument("--views", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--res", type=int, default=0,
                    help="output resolution; 0 = the AOVs' own (512)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    iif = Path(args.iif)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    pairs, tr, cj = match_frames(iif, args.dataset)
    print(f"{len(pairs)}/{len(cj['frames'])} of our views have an exact IIF match")

    for v in args.views:
        if v not in pairs:
            print(f"view {v}: no matching IIF frame, skipped")
            continue
        j, name = pairs[v]
        base = read_exr(iif / f"train/BaseCol/{name}.exr")
        rough = read_exr(iif / f"train/Roughness/{name}.exr")[..., 0]
        metal = read_exr(iif / f"train/Metallic/{name}.exr")[..., 0]
        nrm_b = read_exr(iif / f"train/Normal/{name}.exr")
        depth = read_exr(iif / f"train/Depth/{name}.exr")[..., 0]
        emit = read_exr(iif / f"train/Emit/{name}.exr")
        H, W = base.shape[:2]
        R = args.res or H
        if R != H:
            rs = lambda a, m=cv2.INTER_AREA: cv2.resize(a, (R, R), interpolation=m)
            base, rough, metal = rs(base), rs(rough), rs(metal)
            nrm_b, emit = rs(nrm_b), rs(emit)
            depth = rs(depth, cv2.INTER_NEAREST)

        # ---- camera: use OUR c2w so the buffers land in our world frame ----
        c2w = np.array(cj["frames"][v]["c2w"], np.float32)
        fx = cj["intrinsics"]["fx"] * R / cj["intrinsics"]["w"]
        fy = cj["intrinsics"]["fy"] * R / cj["intrinsics"]["h"]
        cx = cj["intrinsics"]["cx"] * R / cj["intrinsics"]["w"]
        cy = cj["intrinsics"]["cy"] * R / cj["intrinsics"]["h"]
        ys, xs = np.mgrid[0:R, 0:R].astype(np.float32)
        d_cam = np.stack([(xs + 0.5 - cx) / fx, (ys + 0.5 - cy) / fy,
                          np.ones_like(xs)], -1)
        # d_cam has z == 1, so scaling it by a z-depth lands on the surface
        d_world = d_cam @ c2w[:3, :3].T
        pos = c2w[:3, 3] + d_world * depth[..., None]
        d_unit = d_world / np.linalg.norm(d_world, axis=-1, keepdims=True)

        # world-space normals: only the up-axis convention differs
        nrm = nrm_b[..., WORLD_SWAP]
        n_len = np.linalg.norm(nrm, axis=-1, keepdims=True)
        hit = (n_len[..., 0] > 1e-3) & (depth > 1e-3)
        nrm = nrm / np.maximum(n_len, 1e-8)
        # face the camera, as our shading expects
        flip = (nrm * d_unit).sum(-1) > 0
        nrm[flip] *= -1

        for nm, arr in (("pos", pos), ("normal", nrm), ("albedo", base),
                        ("roughness", rough), ("metallic", metal),
                        ("emit", emit)):
            a = arr.astype(np.float32)
            a[~hit] = 0
            np.save(out_dir / f"{nm}_view{v:04d}.npy", a)
        np.save(out_dir / f"hit_view{v:04d}.npy", hit)

        def _srgb(x):
            return np.where(x <= 0.0031308, x * 12.92,
                            1.055 * np.clip(x, 0, None) ** (1 / 2.4) - 0.055)
        Image.fromarray((np.clip(_srgb(base), 0, 1) * 255).astype(np.uint8)) \
            .save(out_dir / f"albedo_view{v:04d}.png")
        Image.fromarray(((nrm * 0.5 + 0.5) * 255).astype(np.uint8)) \
            .save(out_dir / f"normal_view{v:04d}.png")
        print(f"view {v} <- IIF {name}: {R}x{R}, hit {hit.mean()*100:.1f}%, "
              f"albedo {base[hit].mean():.3f}, rough {rough[hit].mean():.3f}, "
              f"metal>0.5 {100*(metal[hit] > 0.5).mean():.1f}%, "
              f"emit max {emit.max():.2f}")
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
