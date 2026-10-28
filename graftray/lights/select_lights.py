"""Pick the K emitters that best explain the photos, from fit_light_gspt bases.

fit_light_gspt.py fits one radiance per detected emitter; with a noisy detector
that means dozens of emitters, many of them mirrors / white walls / lights of
another room, and small boxes pinned at the radiance bound. The images are
linear in the radiances, so the rendered bases already answer "which subset
explains the photos best": greedy forward selection -- at each step add the
emitter whose inclusion lowers the censored display-space residual most (same
solver as the fit, on a pixel subsample), stop at --k. The chosen subset is
then re-solved on all pixels and scored on the holdout views, next to the
all-emitter fit.

Writes --out: an area_uniform light json with only the chosen windows, each
with its own radiance_rgb (the per-emitter "fit6" solve).

Usage (GraftRay env, the fit dir must hold basis_<j>/hdr_view*.npy):
    python -m graftray.lights.select_lights --fit <r>/gspt_box --dataset <ds> --light <r>/light_box.json \\
        --k 4 --out <r>/light_view.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from graftray.lights.light_solve import solve_channel, solve_all


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--light", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--subsample", type=int, default=6, help="pixel stride for the greedy search")
    ap.add_argument("--clip-at", type=float, default=0.98)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()

    fit = Path(A.fit)
    res = json.load(open(fit / "result.json"))
    wins = json.load(open(A.light))["windows"]
    J = len(wins)
    frames = json.load(open(Path(A.dataset) / "cameras.json"))["frames"]

    def load(v, stride):
        bs = np.stack([np.load(fit / f"basis_{j}" / f"hdr_view{v:04d}.npy")
                       for j in range(J)], -1).astype(np.float32)[::stride, ::stride]
        g = np.asarray(Image.open(Path(A.dataset) / frames[v]["file_path"]).convert("RGB"),
                       np.float32)[::stride, ::stride] / 255.0
        return bs, g

    def rows(views, stride):
        B, Y, Bc = [], [], []
        for v in views:
            bs, g = load(v, stride)
            keep = g.max(-1) < A.clip_at
            B.append(bs[keep]); Y.append(g[keep]); Bc.append(bs[~keep])
        return np.concatenate(B), np.concatenate(Y), np.concatenate(Bc)

    fit_v = res["fit_views"]
    B, Y, Bc = rows(fit_v, A.subsample)
    print(f"{J} candidate emitters, {len(B):,} pixel rows (stride {A.subsample})", flush=True)

    def sse(cols):
        tot = 0.0
        for c in range(3):
            L = solve_channel(B[:, c][:, cols], Y[:, c], Bc[:, c][:, cols], A.clip_at, iters=40)
            pu = linear_to_srgb(B[:, c][:, cols] @ L)
            r = pu - Y[:, c]
            rc = np.maximum(0, A.clip_at - linear_to_srgb(Bc[:, c][:, cols] @ L)) if len(Bc) else 0
            tot += float((r ** 2).sum() + (np.asarray(rc) ** 2).sum())
        return tot / (3 * len(B))

    chosen = []
    for step in range(min(A.k, J)):
        best = None
        for j in range(J):
            if j in chosen:
                continue
            e = sse(chosen + [j])
            if best is None or e < best[0]:
                best = (e, j)
        chosen.append(best[1])
        w = wins[best[1]]
        print(f"  step {step + 1}: + {w['name']:18s} "
              f"{2 * w['half_size'][0]:.2f}x{2 * w['half_size'][1]:.2f} m  "
              f"fit {-10 * np.log10(best[0]):5.2f} dB", flush=True)

    # final solve on all pixels of the fit views, holdout score
    B, Y, Bc = rows(fit_v, 1)
    _, _, L6 = solve_all(B[:, :, chosen], Y, Bc[:, :, chosen], A.clip_at)
    Lall = np.array(res["L_free"])
    ps_sel, ps_all = [], []
    for v in res["holdout_views"]:
        bs, g = load(v, 1)
        if bs.sum(-1).mean() < 1e-3:
            continue
        for L, cols, acc in ((L6, chosen, ps_sel), (Lall, list(range(J)), ps_all)):
            img = linear_to_srgb((bs[..., cols] * np.asarray(L, np.float64).T[None]).sum(-1))
            acc.append(-10 * np.log10(((img - g) ** 2).mean()))
    print(f"holdout PSNR: {len(chosen)} chosen {np.mean(ps_sel):.2f} dB  vs  all {J} emitters "
          f"{np.mean(ps_all):.2f} dB")
    out = {"type": "area_uniform",
           "method": f"greedy forward selection of {len(chosen)} of {J} (select_lights.py)",
           "holdout_psnr": {"chosen": float(np.mean(ps_sel)), "all": float(np.mean(ps_all))},
           "windows": [dict(wins[j], radiance_rgb=[float(x) for x in L6[i]])
                       for i, j in enumerate(chosen)]}
    out["radiance_rgb_linear"] = np.mean([w["radiance_rgb"] for w in out["windows"]], 0).tolist()
    json.dump(out, open(A.out, "w"), indent=1)
    for w in out["windows"]:
        print(f"  {w['name']:18s} L = {np.round(w['radiance_rgb'], 2).tolist()}")
    print(f"wrote {A.out}")


if __name__ == "__main__":
    main()
