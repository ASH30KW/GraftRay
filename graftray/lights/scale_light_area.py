"""Trade radiance for area: enlarge fitted emitters whose radiance is above --l-target.

A small rect at a huge radiance and a larger rect at a proportionally lower
radiance send the same power, and from a few metres away they light the room
the same way -- so the fit's bases (rendered for the original rects) stay
valid. They do not render the same: the tracer's firefly clamp (--clamp, an
absolute cap on each indirect sample) cuts most of the bounce light of a 10 cm
rect at L = 2000, and the directly-seen emitter is a tiny overexposed dot. Each
emitter with max(L) > --l-target gets area x s, s = max(L) / l_target (each
half-size x sqrt(s), capped at --max-half), and radiance / s_eff.

Usage:
    python -m graftray.lights.scale_light_area --light <r>/light_fit_manual.json --out <r>/light_fit_area.json \\
        [--l-target 100] [--kinds ceiling_light] [--drop-kinds window]
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--light", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--l-target", type=float, default=100.0)
    ap.add_argument("--max-half", type=float, default=0.6, help="cap on a half-size (m)")
    ap.add_argument("--kinds", nargs="*", default=["ceiling_light"])
    ap.add_argument("--drop-kinds", nargs="*", default=["window"])
    A = ap.parse_args()

    d = json.load(open(A.light))
    out = []
    for w in d["windows"]:
        k = w.get("kind", "window")
        if k in A.drop_kinds:
            print(f"  {w['name']:18s} dropped ({k})")
            continue
        L = np.asarray(w["radiance_rgb"], np.float64)
        hs = np.asarray(w["half_size"], np.float64)
        s = L.max() / A.l_target if k in A.kinds else 1.0
        if s > 1:
            hs2 = np.minimum(hs * np.sqrt(s), np.maximum(A.max_half, hs))
            s = np.prod(hs2) / np.prod(hs)
            w = dict(w, half_size=hs2.tolist(), radiance_rgb=(L / s).tolist(),
                     area_scale=float(s), half_size_fit=hs.tolist())
        print(f"  {w['name']:18s} {2*hs[0]:.2f}x{2*hs[1]:.2f} -> "
              f"{2*w['half_size'][0]:.2f}x{2*w['half_size'][1]:.2f} m  "
              f"L {L.max():7.1f} -> {max(w['radiance_rgb']):6.1f}")
        out.append(w)
    d = dict(d, windows=out, method=d.get("method", "") + f" + scale_light_area (L <= {A.l_target})",
             radiance_rgb_linear=np.mean([w["radiance_rgb"] for w in out], 0).tolist())
    json.dump(d, open(A.out, "w"), indent=1)
    P0 = sum(4 * np.prod(w.get("half_size_fit", w["half_size"])) * np.mean(w["radiance_rgb"]) * w.get("area_scale", 1)
             for w in out)
    P1 = sum(4 * np.prod(w["half_size"]) * np.mean(w["radiance_rgb"]) for w in out)
    print(f"wrote {A.out}: {len(out)} emitters, power (L x area) {P0:.1f} -> {P1:.1f}")


if __name__ == "__main__":
    main()
