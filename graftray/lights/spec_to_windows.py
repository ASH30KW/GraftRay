"""Turn the emitter candidates of box_light_select / emitters_to_area_lights ("lights_3d") into the rect-light file
the path tracer, fit_light_gspt and the viewer read ("windows").

    python -m graftray.lights.spec_to_windows lights/light_spec_box.json --out lights/rects.json [--radiance 10]

Each candidate keeps its centre, in-plane axes u / v, half extents and normal (oriented into the room); the radiance
is a placeholder (--radiance) until fit_light_gspt + apply_fit estimate it.
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", help="json with lights_3d (box_light_select --out / emitters_to_area_lights --out)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--radiance", type=float, default=10.0, help="initial linear radiance, all channels")
    ap.add_argument("--kinds", nargs="*", default=None, help="keep only these kinds (e.g. window lamp)")
    A = ap.parse_args()

    spec = json.load(open(A.spec))
    lights = spec.get("lights_3d")
    if not lights:
        raise SystemExit(f"{A.spec} has no lights_3d")
    wins = []
    for i, l in enumerate(lights):
        if A.kinds and l.get("kind") not in A.kinds:
            continue
        wins.append({"name": l.get("label") or f"{l.get('kind', 'light')} {i}", "kind": l.get("kind", "window"),
                     "center": l["center"], "u": l["u"], "v": l["v"], "normal": l["normal"],
                     "half_size": l["half_size"], "radiance_rgb": [A.radiance] * 3})
    out = {"type": "area_uniform", "radiance_rgb_linear": [A.radiance] * 3, "windows": wins}
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(A.out, "w"), indent=1)
    print(f"wrote {A.out}: {len(wins)} rect emitters")


if __name__ == "__main__":
    main()
