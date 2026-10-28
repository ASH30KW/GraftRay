"""Re-solve a fit_light_gspt fit with ONE radiance per group of emitters.

fit_light_gspt's per-emitter solve ("fit6") gives every rectangle its own RGB
radiance. With many small hand-picked fixtures that is under-constrained: the
solver pushes a few 20 cm downlights to the bound to explain local brightness,
and an object next to one of them is lit as if by a camera flash. Lights of the
same kind are the same product, so here all emitters of a group share one RGB
radiance: the group's basis is the sum of its members' bases (the image is
linear in L), and the same censored display-space solve (light_solve) runs on
the groups. Scored on the fit's holdout views next to the per-emitter fit.

Groups (--group-by):
  kind        the light's kind (window / ceiling_light / lamp / other)
  kind_shape  kind, with ceiling lights split into "strip" (aspect >= --strip-aspect)
              and "spot" -- LED strips and downlights are different fixtures
  none        every emitter its own radiance (fit_light_gspt's per-emitter solve)

--extra-fit / --extra-light / --extra-idx add emitters from ANOTHER fit on the same
views (e.g. the windows of an automatic detection next to hand-picked ceiling
lights). Approximate: each basis was rendered with its own fit's rect set and
emitter mask, so the other set's emitters are not occluders / not cleared in it.

Writes --out: area_uniform json, every window with its group's radiance_rgb.

Usage (GraftRay env; the fit dir must hold basis_<j>/hdr_view*.npy):
    python -m graftray.lights.solve_grouped --fit <r>/gspt_manual --dataset <ds> \\
        --light <r>/manual_pick/light_box.json --out <r>/light_fit_grouped.json
"""
import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

from graftray.lights.light_solve import solve_channel


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--light", required=True, help="the light_box.json the fit was run with")
    ap.add_argument("--group-by", default="kind_shape", choices=["kind", "kind_shape", "none"])
    ap.add_argument("--extra-fit", default=None, help="another fit dir on the same views")
    ap.add_argument("--extra-light", default=None, help="the light json of --extra-fit")
    ap.add_argument("--extra-idx", type=int, nargs="*", default=[], help="its emitters to add")
    ap.add_argument("--strip-aspect", type=float, default=3.0)
    ap.add_argument("--l-max", type=float, default=2000.0)
    ap.add_argument("--clip-at", type=float, default=0.98)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()

    fit = Path(A.fit)
    res = json.load(open(fit / "result.json"))
    wins = json.load(open(A.light))["windows"]
    J0 = len(wins)
    src = [(fit, j) for j in range(J0)]                  # where each emitter's basis lives
    if A.extra_fit:
        ex = json.load(open(A.extra_light))["windows"]
        rx = json.load(open(Path(A.extra_fit) / "result.json"))
        need = set(res["fit_views"]) | set(res["holdout_views"])
        assert need <= set(rx["fit_views"]) | set(rx["holdout_views"]), "the extra fit lacks some views"
        for j in A.extra_idx:
            wins.append(dict(ex[j], name=f"x{ex[j]['name']}", source=str(A.extra_fit)))
            src.append((Path(A.extra_fit), j))
    J = len(wins)
    frames = json.load(open(Path(A.dataset) / "cameras.json"))["frames"]

    def group_of(w):
        if A.group_by == "none":
            return w["name"]
        k = w.get("kind", "window")
        if A.group_by == "kind_shape" and k == "ceiling_light":
            a, b = sorted(w["half_size"][:2])
            return "ceiling_strip" if b / max(a, 1e-6) >= A.strip_aspect else "ceiling_spot"
        return k

    groups = OrderedDict()
    for j, w in enumerate(wins):
        groups.setdefault(group_of(w), []).append(j)
    G = len(groups)
    for g, js in groups.items():
        print(f"  group {g:14s} {len(js):2d} emitters: {', '.join(wins[j]['name'] for j in js)}")

    def load(v):
        bs = np.stack([np.load(d / f"basis_{j}" / f"hdr_view{v:04d}.npy") for d, j in src], -1).astype(np.float32)
        gb = np.stack([bs[..., js].sum(-1) for js in groups.values()], -1)            # (H,W,3,G)
        g = np.asarray(Image.open(Path(A.dataset) / frames[v]["file_path"]).convert("RGB"), np.float32) / 255.0
        return bs, gb, g

    B, Y, Bc = [], [], []
    for v in res["fit_views"]:
        _, gb, g = load(v)
        keep = g.max(-1) < A.clip_at
        B.append(gb[keep]); Y.append(g[keep]); Bc.append(gb[~keep])
    B = np.concatenate(B); Y = np.concatenate(Y); Bc = np.concatenate(Bc)
    print(f"{len(B):,} pixel rows + {len(Bc):,} censored, {G} group radiances x 3")
    Lg = np.stack([solve_channel(B[:, c, :], Y[:, c], Bc[:, c, :], A.clip_at, hi=A.l_max) for c in range(3)], 1)

    ps_g, ps_free = [], []
    Lfree = np.array(res["L_free"])
    for v in res["holdout_views"]:
        bs, gb, g = load(v)
        if bs.sum(-1).mean() < 1e-3:
            continue
        ps_g.append(-10 * np.log10(((linear_to_srgb((gb * Lg.T[None]).sum(-1)) - g) ** 2).mean()))
        ps_free.append(-10 * np.log10(((linear_to_srgb((bs[..., :J0] * Lfree.T[None]).sum(-1)) - g) ** 2).mean()))
    print(f"holdout PSNR: grouped {np.mean(ps_g):.2f} dB  vs  the fit's own per-emitter {np.mean(ps_free):.2f} dB")

    L_of = {}
    for (g, js), L in zip(groups.items(), Lg):
        print(f"  {g:18s} L = {np.round(L, 2).tolist()}")
        for j in js:
            L_of[j] = L
    out = [dict(w, radiance_rgb=[float(x) for x in L_of[j]]) for j, w in enumerate(wins) if L_of[j].max() > 1e-3]
    json.dump({"type": "area_uniform",
               "method": f"fit_light_gspt bases, one radiance per group ({A.group_by}), solve_grouped.py",
               "groups": {g: [wins[j]["name"] for j in js] for g, js in groups.items()},
               "holdout_psnr": {"grouped": float(np.mean(ps_g)), "per_emitter": float(np.mean(ps_free))},
               "radiance_rgb_linear": np.mean([w["radiance_rgb"] for w in out], 0).tolist(),
               "windows": out}, open(A.out, "w"), indent=1)
    print(f"wrote {A.out} ({len(out)} emitters)")


if __name__ == "__main__":
    main()
