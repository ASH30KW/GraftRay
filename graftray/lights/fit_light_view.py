"""Fit emitter radiances on ONE camera (the insertion view) from per-emitter PT bases.

fit_light_gspt.py fits the radiances on the dataset's views; at an insertion
camera that is not one of them the fit can be off by a large factor. Here the
bases are rendered at the insertion camera itself (gs_pt_video.py, one run per
emitter: that emitter at unit radiance, every other rect at zero -- still an
occluder), the target is the 3DGS render of the same camera, and the censored
display-space solve of light_solve runs on them (--group-by as solve_grouped.py:
one radiance per kind / shape group keeps a single view from over-fitting 20
free emitters).

The firefly clamp is absolute, so the basis is rendered with --clamp / --l-ref:
scaled to a radiance near --l-ref it reproduces the final render's clamp.

Usage (GraftRay env, from the repo root):
    python -m graftray.lights.fit_light_view --light <r>/light_fit_area.json \\
        --target <insert>/f0000/3dgs_original.png --out-dir <insert>/view_bases \\
        --render-args "--ply .. --dataset .. --materials-dir .. <tour flags> ..."
"""
import argparse
import json
import shlex
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graftray.lights.light_solve import solve_channel  # noqa: E402


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--light", required=True, help="area_uniform json: the rects (radiances ignored)")
    ap.add_argument("--target", required=True, help="3DGS render of the camera (sRGB png)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--render-args", required=True, help="gs_pt_video.py flags except --light/--out/--clamp")
    ap.add_argument("--clamp", type=float, default=10.0)
    ap.add_argument("--l-ref", type=float, default=100.0)
    ap.add_argument("--group-by", default="kind_shape", choices=["kind", "kind_shape", "none"])
    ap.add_argument("--strip-aspect", type=float, default=3.0)
    ap.add_argument("--l-max", type=float, default=2000.0)
    ap.add_argument("--clip-at", type=float, default=0.98)
    ap.add_argument("--direct-thresh", type=float, default=0.6,
                    help="leave out pixels where some unit-radiance basis exceeds this (the emitter "
                         "itself is seen there: curtain / glass in the photo, a flat rect in the PT); 0 = keep all")
    ap.add_argument("--drop", nargs="*", default=[], help="emitter names to leave out of the solve")
    ap.add_argument("--out", required=True, help="fitted light json")
    A = ap.parse_args()

    O = Path(A.out_dir); O.mkdir(parents=True, exist_ok=True)
    d = json.load(open(A.light))
    wins = d["windows"]
    J = len(wins)
    here = Path(__file__).resolve().parent
    for j in range(J):
        hdr = O / f"basis_{j}" / "hdr_f0000.npy"
        if hdr.exists():
            continue
        lj = O / f"light_{j}.json"
        json.dump(dict(d, windows=[dict(w, radiance_rgb=[1.0] * 3 if i == j else [0.0] * 3)
                                   for i, w in enumerate(wins)]), open(lj, "w"), indent=1)
        cmd = [sys.executable, "-u", str(__import__("graftray.paths", fromlist=["paths"]).script("gs_pt_video.py")), *shlex.split(A.render_args),
               "--light", str(lj), "--clamp", str(A.clamp / A.l_ref), "--out", str(O / f"basis_{j}")]
        print(f"basis {j}/{J} {wins[j]['name']} ...", flush=True)
        with open(O / f"basis_{j}.log", "w") as log:
            subprocess.check_call(cmd, stdout=log, stderr=subprocess.STDOUT)

    bs = np.stack([np.load(O / f"basis_{j}" / "hdr_f0000.npy")[..., :3] for j in range(J)], -1).astype(np.float32)
    H, W = bs.shape[:2]
    g = np.asarray(Image.open(A.target).convert("RGB").resize((W, H), Image.LANCZOS), np.float32) / 255.0

    def group_of(w):
        if A.group_by == "none":
            return w["name"]
        k = w.get("kind", "window")
        if A.group_by == "kind_shape" and k == "ceiling_light":
            a, b = sorted(w.get("half_size_fit", w["half_size"])[:2])
            return "ceiling_strip" if b / max(a, 1e-6) >= A.strip_aspect else "ceiling_spot"
        return k

    groups = OrderedDict()
    for j, w in enumerate(wins):
        if w["name"] in A.drop:
            continue
        groups.setdefault(group_of(w), []).append(j)
    gb = np.stack([bs[..., js].sum(-1) for js in groups.values()], -1)
    keep = g.max(-1) < A.clip_at
    if A.direct_thresh > 0:
        direct = bs.max(-1).max(-1) > A.direct_thresh
        print(f"  {100 * direct.mean():.1f}% pixels see an emitter directly -- left out")
        keep &= ~direct
        gb = gb.copy(); gb[direct] = 0          # not in the censored set either
    Lg = np.stack([solve_channel(gb[keep][:, c, :], g[keep][:, c], gb[~keep][:, c, :], A.clip_at, hi=A.l_max)
                   for c in range(3)], 1)
    img = linear_to_srgb((gb * Lg.T[None, None]).sum(-1))
    psnr = -10 * np.log10(((img - g) ** 2).mean())
    Image.fromarray((np.concatenate([g, img], 1) * 255).astype(np.uint8)).save(O / "fit_vs_target.png")
    L_of = {}
    for (gn, js), L in zip(groups.items(), Lg):
        print(f"  {gn:16s} {len(js):2d} emitters  L = {np.round(L, 2).tolist()}")
        for j in js:
            L_of[j] = L
    out = [dict(w, radiance_rgb=[float(x) for x in L_of[j]]) for j, w in enumerate(wins) if j in L_of]
    json.dump(dict(d, windows=out, method=d.get("method", "") + f" + fit_light_view ({A.group_by})",
                   view_fit={"target": A.target, "psnr": float(psnr), "group_by": A.group_by,
                             "groups": {gn: [wins[j]["name"] for j in js] for gn, js in groups.items()}},
                   radiance_rgb_linear=np.mean([w["radiance_rgb"] for w in out], 0).tolist()),
              open(A.out, "w"), indent=1)
    print(f"fit PSNR on the view {psnr:.2f} dB; wrote {A.out}")


if __name__ == "__main__":
    main()
