"""Load a `cameras.json` written in either of the two schemas this repo sees.

1. **GraftRay schema** (what `render_ply_views.py` / `render_camera_path.py`
   write, and what `inputs/rooms/<scene>/cameras.json` holds)::

       {"convention": ..., "world_up": ...,
        "intrinsics": {"fx","fy","cx","cy","w","h","fov_deg_x"},
        "frames": [{"file_path", "c2w", "w2c", ...}, ...]}

2. **Vanilla 3DGS schema** — the flat list `gaussian-splatting`/`2d-gaussian-
   splatting` dump next to a trained `point_cloud/`, e.g. the ScanNet++ /
   Replica / Hypersim scenes under `projects/<dataset>/<scene>/`::

       [{"id", "img_name", "width", "height", "position", "rotation",
         "fx", "fy"}, ...]

   `position`/`rotation` there are the **camera-to-world** translation and
   rotation (see `camera_to_JSON` upstream), in the OpenCV convention gsplat
   wants, and the principal point is implicitly the image centre.

`load_cameras()` normalises schema 2 into schema 1 so every downstream renderer
only has to understand one layout.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

IMAGE_DIRS = ("images", "image", "rgb", "input", "color")
IMAGE_EXTS = ("", ".jpg", ".JPG", ".jpeg", ".png", ".PNG")


def _find_image(root: Path, img_dir: str | None, name: str) -> str:
    """Project-relative path of the frame's image, if we can spot it on disk.
    Vanilla 3DGS stores `img_name` without an extension, and the images may not
    have been copied next to the poses at all (fine — the renderer only needs
    the extrinsics)."""
    if img_dir is None:
        return f"images/{name}"
    for ext in IMAGE_EXTS:
        if (root / img_dir / f"{name}{ext}").is_file():
            return f"{img_dir}/{name}{ext}"
    return f"{img_dir}/{name}"


def _from_3dgs_list(cams: list, root: Path) -> dict:
    if not cams:
        raise ValueError("cameras.json is an empty list")
    c0 = cams[0]
    w, h = int(c0["width"]), int(c0["height"])
    fx = float(c0["fx"])
    fy = float(c0.get("fy", fx))
    cx = float(c0.get("cx", w / 2.0))          # vanilla 3DGS assumes centred
    cy = float(c0.get("cy", h / 2.0))
    odd = [c["id"] for c in cams
           if int(c["width"]) != w or int(c["height"]) != h][:3]
    if odd:
        print(f"  [cameras_io] warning: frames {odd}… differ in resolution from "
              f"frame 0 ({w}x{h}); using frame 0's intrinsics for all")
    img_dir = next((d for d in IMAGE_DIRS if (root / d).is_dir()), None)

    frames = []
    for i, c in enumerate(cams):
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = np.asarray(c["rotation"], dtype=np.float64)
        c2w[:3, 3] = np.asarray(c["position"], dtype=np.float64)
        w2c = np.linalg.inv(c2w)
        frames.append({
            "file_path": _find_image(root, img_dir, str(c.get("img_name", i))),
            "view_index": i,
            "eye_world": c2w[:3, 3].tolist(),
            "c2w": c2w.tolist(),
            "w2c": w2c.tolist(),
        })
    return {
        "convention": "opencv",
        "world_up": None,
        "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "w": w, "h": h,
                       "fov_deg_x": math.degrees(2 * math.atan(w / (2 * fx)))},
        "frames": frames,
        "_source_schema": "3dgs_list",
    }


def cameras_path(path) -> Path:
    """Resolve a dir (or the file itself) to its cameras.json / camera.json."""
    p = Path(path)
    if p.is_file():
        return p
    for name in ("cameras.json", "camera.json"):
        if (p / name).is_file():
            return p / name
    raise FileNotFoundError(f"no cameras.json / camera.json in {p}")


def load_cameras(path) -> dict:
    """Normalised camera dict for a dataset dir (or a cameras.json path)."""
    p = cameras_path(path)
    obj = json.load(open(p))
    if isinstance(obj, dict) and "frames" in obj:
        return obj
    if isinstance(obj, list):
        return _from_3dgs_list(obj, p.parent)
    raise ValueError(f"unrecognised cameras.json schema in {p}: {type(obj)}")


# --- world orientation ------------------------------------------------------
# Every renderer here is OpenCV-convention (camera +Y points down), so the mean
# of the cameras' world-space down-vectors is a robust estimate of which way is
# down in the scene. Datasets disagree: our own inputs/rooms scenes are -Y up,
# FIPT-Real/classroom is +Y up, Replica/Hypersim are +Z up, ScanNet++ is -Z up.

AXES = {(0, 1): "+x", (0, -1): "-x", (1, 1): "+y", (1, -1): "-y",
        (2, 1): "+z", (2, -1): "-z"}


def scene_up(cams, snap=True):
    """Unit world-up vector for a normalised camera dict. `snap` rounds to the
    nearest signed coordinate axis (these datasets are all axis-aligned; the raw
    mean is tilted a few degrees by the cameras' own pitch)."""
    c2w = np.array([f["c2w"] for f in cams["frames"]], dtype=np.float64)
    up = -c2w[:, :3, 1].mean(axis=0)          # cam +Y is down -> world down
    n = np.linalg.norm(up)
    if n < 1e-6:                              # degenerate (e.g. a pure orbit)
        return np.array([0.0, 1.0, 0.0])
    up /= n
    if not snap:
        return up
    i = int(np.argmax(np.abs(up)))
    out = np.zeros(3)
    out[i] = np.sign(up[i])
    return out


def up_axis_name(cams) -> str:
    up = scene_up(cams)
    i = int(np.argmax(np.abs(up)))
    return AXES[(i, int(np.sign(up[i])))]


# SuperSplat (via @playcanvas/splat-transform's `Transform.PLY`) rotates every
# loaded .ply by 180° about Z before displaying it. That is exactly the right
# correction for the -Y-up convention a stock COLMAP/3DGS scene is trained in —
# and exactly why the +Z-up (Replica, Hypersim) and -Z-up (ScanNet++) scenes
# show up lying on their side. Anything baked for the editor has to pre-divide
# this out.
VIEWER_PLY_ROTATION = np.diag([-1.0, -1.0, 1.0])   # 180° about Z


def upright_rotation(up) -> np.ndarray:
    """3x3 rotation taking the scene's up vector onto +Y (what SuperSplat and
    every other Y-up viewer assumes). Identity when already +Y; for exactly -Y
    the axis is arbitrary, so use the same 180°-about-Z the viewer itself
    applies — that makes the bake a no-op for the scenes already displaying
    correctly."""
    up = np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    tgt = np.array([0.0, 1.0, 0.0])
    v = np.cross(up, tgt)
    c = float(np.dot(up, tgt))
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3) if c > 0 else VIEWER_PLY_ROTATION.copy()
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))
