"""Light-representation ablation: replace each fitted area rect by one point light
at its centre (5 cm into the room) carrying the same power into the room's
half-space -- a one-sided rect emits pi*L*A, an isotropic point light sends half
of its 4*pi*I into the room, so I = L*A/2. Only the source SIZE changes (hard vs
soft shadows), not the light estimate.

  python -m graftray.io.rects_to_points <light_boxfit_slab.json> <out.json> [--per-window-radiance]
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("light"); ap.add_argument("out")
ap.add_argument("--offset", type=float, default=0.05)
A = ap.parse_args()
j = json.load(open(A.light))
L0 = j.get("radiance_rgb_linear")
lights = []
for w in j["windows"]:
    L = np.asarray(w.get("radiance_rgb") or w.get("radiance_rgb_linear") or L0, float)
    hs = w["half_size"]; area = 4.0 * hs[0] * hs[1]
    n = np.asarray(w["normal"], float); n /= np.linalg.norm(n)
    lights.append({"position": (np.asarray(w["center"], float) + A.offset * n).tolist(),
                   "intensity_rgb_linear": (L * area / 2.0).tolist(), "from": w.get("name", "")})
json.dump({"type": "multi_point", "note": "rects_to_points.py: one point per rect, same power", "lights": lights},
          open(A.out, "w"), indent=1)
print(f"{len(lights)} point lights -> {A.out}")
