"""How many Gaussians can a first-hit material fit ever reach?

fit_albedo_pergaussian charges each pixel's residual to the Gaussian its camera
ray resolved to, so a Gaussian that is never a first hit is never updated. With
25 views at 256 that was 4.8% of the scene, and the obvious question is whether
more views fix it or whether most of the scene is simply unreachable this way --
Gaussians buried inside furniture, behind walls, under the floor, or too
transparent to ever win the stochastic hit.

This renders primary rays only (max_depth 1) over a growing set of views and
counts the distinct Gaussians that come back, so the curve shows where coverage
saturates and what it saturates at.

One caveat the numbers carry: the tracer records the first hit of sample 0 only,
so a pixel contributes exactly one index however high the spp. Recording every
sample would multiply coverage by up to spp for free, and the same is true of
the later path vertices, which the fit currently throws away.

Usage:
    python -m graftray.materials.measure_coverage --ply <ply> --dataset <dir> \\
        --materials-dir <mats> --light <gt_light.json> --res 512 \\
        --n-views 1 2 4 8 16 32 64 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.legacy.fit_albedo_pergaussian import Scene                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", required=True)
    ap.add_argument("--light", required=True)
    ap.add_argument("--emitter-pt", default=None)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--n-views", type=int, nargs="+",
                    default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--min-hits", type=int, default=4)
    ap.add_argument("--shadow-eps", type=float, default=0.001)
    ap.add_argument("--clear-emitter-slab", type=float, default=0.15)
    ap.add_argument("--metallic-max", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.max_depth = 1
    args.rr_start = 0

    wp.init()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sc = Scene(args)
    cj = json.load(open(Path(args.dataset) / "cameras.json"))
    n_frames = len(cj["frames"])
    W0 = int(cj["intrinsics"]["w"])
    R = args.res
    s = R / W0
    fx, fy = cj["intrinsics"]["fx"] * s, cj["intrinsics"]["fy"] * s
    cx, cy = cj["intrinsics"]["cx"] * s, cj["intrinsics"]["cy"] * s

    n_max = max(args.n_views)
    order = np.linspace(0, n_frames - 1, n_max).astype(int)
    live = int((~sc.frozen).sum())
    print(f"{sc.n:,} gaussians, {live:,} not frozen "
          f"({100*live/sc.n:.1f}%); sampling {n_max} of {n_frames} views "
          f"at {R}x{R}")

    hits = np.zeros(sc.n, np.int32)
    rows = []
    t0 = time.time()
    nxt = set(args.n_views)
    for k, v in enumerate(order, 1):
        c2w = np.array(cj["frames"][int(v)]["c2w"], np.float32)
        _, idx = sc.render(c2w, R, fx, fy, cx, cy, 1, args, 7000 + int(v), True)
        i = idx.reshape(-1)
        np.add.at(hits, i[i >= 0], 1)
        if k in nxt:
            seen1 = int((hits > 0).sum())
            seenm = int((hits >= args.min_hits).sum())
            rows.append((k, k * R * R, seen1, seenm))
            print(f"  {k:4d} views  {k*R*R/1e6:7.2f} M pixels   "
                  f">=1 hit {seen1:>9,} ({100*seen1/live:5.1f}% of live)   "
                  f">={args.min_hits} hits {seenm:>9,} ({100*seenm/live:5.1f}%)")
    print(f"\n{len(order)} views in {time.time()-t0:.0f}s")

    d = hits[~sc.frozen]
    print(f"\nhit counts over the not-frozen gaussians:")
    print("   never hit  {:>9,}  ({:.1f}%)".format(int((d == 0).sum()),
                                                   100 * (d == 0).mean()))
    for q in (50, 75, 90, 99):
        print(f"   p{q:<3d}      {np.percentile(d, q):>9.0f}")
    np.save(out / "hits.npy", hits)
    np.save(out / "coverage.npy", np.array(rows, np.int64))
    print("wrote", out / "coverage.npy")


if __name__ == "__main__":
    main()
