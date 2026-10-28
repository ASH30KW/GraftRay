"""Drop the near-transparent gaussians of a scene, with its per-gaussian files kept index-aligned.

The OptiX path tracer rejects every gaussian hit with alpha < 0.01 (alpha <= opacity),
so gaussians under --min-opacity never show in a PT render -- but every ray still
tests them. Some scenes are mostly such gaussians (FIPT kitchen 64%, bathroom 58%);
removing them cuts ms/pass 2-3x with the same image.

Writes <ply stem>_op01.ply (+ _keep.npy, the kept indices), <materials>_op01/
(every .pt / .npy whose first dim is the gaussian count is subset, the rest
copied) and <emitter stem>_op01.pt next to the originals. Originals are untouched.

Usage (GraftRay env):
    python -m graftray.materials.prune_transparent PLY MATERIALS_DIR [--emitter EMITTER_PT ...] [--min-opacity 0.01]
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement


def subset(src: Path, dst: Path, keep: np.ndarray, n: int):
    if src.suffix == ".pt":
        t = torch.load(src, weights_only=False)
        if torch.is_tensor(t) and t.shape[:1] == (n,):
            torch.save(t[torch.from_numpy(keep)].clone(), dst); return "subset"
    elif src.suffix == ".npy":
        a = np.load(src, allow_pickle=True)
        if a.shape[:1] == (n,):
            np.save(dst, a[keep]); return "subset"
    shutil.copy(src, dst); return "copied"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply", type=Path)
    ap.add_argument("materials", type=Path)
    ap.add_argument("--emitter", type=Path, action="append", default=[])
    ap.add_argument("--min-opacity", type=float, default=0.01)
    ap.add_argument("--suffix", default="_op01")
    A = ap.parse_args()

    V = PlyData.read(A.ply)["vertex"].data
    op = 1 / (1 + np.exp(-V["opacity"].astype(np.float64)))
    keep = op >= A.min_opacity; n = len(V)
    print(f"{A.ply.name}: keep {keep.sum():,} of {n:,} ({100 * keep.mean():.1f}%)")
    out_ply = A.ply.with_name(A.ply.stem + A.suffix + ".ply")
    PlyData([PlyElement.describe(V[keep], "vertex")], text=False).write(out_ply)
    np.save(A.ply.with_name(A.ply.stem + A.suffix + "_keep.npy"), np.nonzero(keep)[0])

    out_mat = A.materials.with_name(A.materials.name + A.suffix); out_mat.mkdir(exist_ok=True)
    for f in sorted(A.materials.iterdir()):
        if f.is_file():
            print(f"  {f.name}: {subset(f, out_mat / f.name, keep, n)}")
    json.dump({"from_ply": str(A.ply), "from_materials": str(A.materials), "rule": f"opacity >= {A.min_opacity}",
               "kept": int(keep.sum()), "of": n}, open(out_mat / "pruned_info.json", "w"), indent=1)
    for e in A.emitter:
        d = e.with_name(e.stem + A.suffix + e.suffix)
        assert subset(e, d, keep, n) == "subset", f"{e}: not one row per gaussian"
        print(f"  {d}")
    print(f"wrote {out_ply}\n      {out_mat}")


if __name__ == "__main__":
    main()
