"""Make an 03_backproject case renderable: GT images + usable cameras.json.

dr_backproject_batch.py wrote cameras.json with extension-less stems
("train/Image/0000") because the AOV back-projection only needed the stem —
but every downstream tool (extract_emitter, optimize_point_light,
eval_light_fit) opens dataset/file_path directly. This resamples the 2048-wide
GT images down to the AOV resolution the intrinsics describe and rewrites
file_path to point at them, leaving cameras.json.bak behind.

Nothing else in the case is touched: the back-projected materials are reused
as they are.

    python -m graftray.materials.prep_backproject_case --family ScanNet++ --scene 09c1414f1b
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

# Env-overridable (GRAFTRAY_BACKPROJECT, GRAFTRAY_IMG_2048); defaults are relative to the working directory.
BP = Path(os.environ.get("GRAFTRAY_BACKPROJECT", "data/03_backproject"))
IMG = Path(os.environ.get("GRAFTRAY_IMG_2048",
                          "data/01_image-data-2048"))
FAM2DIR = {"ScanNet++": "ScanNet++_2048", "Replica": "Replica_2048",
           "Hypersim": "Hypersim_2048", "FIPT-Real": "FIPT-Real_2048",
           "FIPT-Synthetic": "FIPT-Synthetic_2048"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    W = BP / args.family / args.scene
    src_root = IMG / FAM2DIR[args.family] / args.scene
    cams = json.load(open(W / "cameras.json"))
    it = cams["intrinsics"]
    TW, TH = int(it["w"]), int(it["h"])
    (W / "images").mkdir(exist_ok=True)

    missing = []

    def one(fr):
        stem = Path(fr["file_path"]).stem
        src = src_root / "train" / "Image" / f"{stem}.png"
        if not src.is_file():
            missing.append(stem)
            return
        dst = W / "images" / f"{stem}.png"
        if not dst.exists():
            Image.open(src).resize((TW, TH), Image.LANCZOS).save(dst)
        fr["file_path"] = f"images/{stem}.png"

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, cams["frames"]))

    if missing:
        # a frame whose GT image is absent would be opened as a path that does
        # not exist mid-fit; drop it here instead, and say so.
        cams["frames"] = [f for f in cams["frames"]
                          if not f["file_path"].startswith("train/")]
        print(f"  ! {len(missing)} frames have no GT image, dropped "
              f"(e.g. {missing[:3]})")
    if not (W / "cameras.json.bak").exists():
        shutil.copy(W / "cameras.json", W / "cameras.json.bak")
    json.dump(cams, open(W / "cameras.json", "w"))
    n = len(list((W / "images").glob("*.png")))
    print(f"{args.family}/{args.scene}: {n} images at {TW}x{TH}, "
          f"{len(cams['frames'])} frames")


if __name__ == "__main__":
    main()
