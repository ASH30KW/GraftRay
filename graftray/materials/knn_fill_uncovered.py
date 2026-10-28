"""Fill uncovered-Gaussian AOVs by k-NN from their nearest covered neighbour.

After project_aovs_to_gs.py + add_uncovered_views.py, a residual fraction of
Gaussians still have coverage == 0 because they sit inside walls / furniture
and no camera ray can reach them from any synthesised POV — they have real
opacity but their SH was never gradient-trained, so any new POV that "sees"
them just produces mush that fails project_aovs_to_gs.py's depth tolerance
check.

For those orphans we give up on rgbx and instead borrow material values from
their nearest covered neighbour in 3D space. The neighbour is almost always
the wall/floor patch immediately surrounding them, so the inherited albedo
matches the surface they belong to.

Behaviour:
  * Loads per-AOV .pt and coverage.pt from <dataset>.
  * Builds a cKDTree over the covered Gaussians' xyz.
  * For each uncovered Gaussian, finds the k nearest covered neighbours.
  * Replaces its AOV values with the k-mean (k=1 → straight copy).
  * Updates coverage[uncov] = 1 so render_gs_aov.py's --hide-uncovered no
    longer zeroes them, and writes a sibling filled_mask.pt (bool, True for
    every Gaussian that got k-NN filled) so the provenance stays traceable.
  * Backs up the original .pt files to <dataset>/.knn_fill_backup/ on the
    first run so re-runs don't lose ground truth.

Usage:
    python -m graftray.materials.knn_fill_uncovered \\
        --ply inputs/rooms/ply/<scene>.ply \\
        --dataset inputs/rooms/rgbx_datasets/<scene>
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402


# AOVs that exist as per-Gaussian (N, 3) float tensors in the dataset.
AOVS = ["albedo", "roughness", "metallic", "emission", "irradiance", "normal"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--k", type=int, default=1,
                    help="Neighbour count. k=1 = nearest copy; k>1 = mean of "
                         "k nearest. Default 1 (sharpest material boundaries).")
    args = ap.parse_args()

    ds = Path(args.dataset)

    cov = torch.load(ds / "coverage.pt", weights_only=False).numpy()
    needs_fill = (cov <= 0)        # untouched uncov OR previously-filled with FILL_MARK
    has_data = (cov >= 1)
    print(f"Coverage: total={len(cov):,}  has_data={int(has_data.sum()):,}  "
          f"needs_fill={int(needs_fill.sum()):,}")

    if needs_fill.sum() == 0:
        print("Nothing to fill.")
        return

    xyz, *_ = load_ply_gsplat(Path(args.ply))
    if xyz.shape[0] != cov.shape[0]:
        raise SystemExit(f"PLY ({xyz.shape[0]:,}) and coverage ({cov.shape[0]:,}) "
                         f"have different Gaussian counts.")

    print(f"Building KDTree on {int(has_data.sum()):,} covered Gaussians …")
    t0 = time.time()
    tree = cKDTree(xyz[has_data])
    print(f"  built in {time.time() - t0:.1f}s")

    print(f"Querying k={args.k}-NN for {int(needs_fill.sum()):,} uncov Gaussians …")
    t0 = time.time()
    _, knn_local = tree.query(xyz[needs_fill], k=args.k)
    if args.k == 1:
        knn_local = knn_local[:, None]
    print(f"  queried in {time.time() - t0:.1f}s")

    covered_global = np.nonzero(has_data)[0]
    knn_global = covered_global[knn_local]                   # (n_uncov, k)
    fill_idx = np.nonzero(needs_fill)[0]                     # (n_uncov,)

    # Back up only on first run (don't overwrite ground-truth backup).
    backup_dir = ds / ".knn_fill_backup"
    backup_dir.mkdir(exist_ok=True)
    for fname in [f"{a}.pt" for a in AOVS] + ["coverage.pt"]:
        src = ds / fname
        dst = backup_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy(src, dst)
            print(f"  backup → {dst.relative_to(ds)}")

    # Fill each AOV.
    for aov in AOVS:
        fpath = ds / f"{aov}.pt"
        if not fpath.exists():
            print(f"  skip {aov} (no .pt)")
            continue
        t = torch.load(fpath, weights_only=False).numpy()
        if t.shape[0] != cov.shape[0]:
            print(f"  skip {aov} (shape {t.shape} mismatches coverage)")
            continue
        if args.k == 1:
            t[fill_idx] = t[knn_global[:, 0]]
        else:
            t[fill_idx] = t[knn_global].mean(axis=1)
        torch.save(torch.from_numpy(t), fpath)
        print(f"  filled {aov}.pt   ({fill_idx.shape[0]:,} rows)")

    # Coverage → 1 so downstream --hide-uncovered keeps these visible.
    cov[fill_idx] = 1
    torch.save(torch.from_numpy(cov), ds / "coverage.pt")

    # Provenance mask (True wherever the AOV came from k-NN, not rgbx).
    mask_path = ds / "filled_mask.pt"
    if mask_path.exists():
        prev = torch.load(mask_path, weights_only=False).numpy()
        mask = prev | needs_fill
    else:
        mask = needs_fill.copy()
    torch.save(torch.from_numpy(mask), mask_path)

    print(f"\nFilled {fill_idx.shape[0]:,} Gaussians with k={args.k}-NN.")
    print(f"  coverage set to 1 for filled ones (so they no longer hide).")
    print(f"  provenance → filled_mask.pt  ({int(mask.sum()):,} True)")
    print(f"  backups   → {backup_dir.relative_to(ds)}/")


if __name__ == "__main__":
    main()
