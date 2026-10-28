"""Write a renderable light file from a fit_light_gspt result.

fit_light_gspt.py solves the emitters' radiance and stores it in <out>/result.json (one shared white value, one
shared RGB value, and one RGB value per emitter). This copies the emitter geometry of the light file the fit used and
sets every window's "radiance_rgb" from the chosen solution, which gs_pt_render / gs_pt_video / the viewer read.

    python -m graftray.lights.apply_fit --light lights/rects.json --result lights/fit/result.json \\
        --mode rgb --out lights/light_fit.json

Modes: white (1 parameter), rgb (3 parameters shared by all emitters), free (3 per emitter). With --fixed-shape fits
the per-window solution is always the kept shape times the fitted scale.
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--light", required=True, help="the light file passed to fit_light_gspt --light (geometry)")
    ap.add_argument("--result", required=True, help="fit_light_gspt <out>/result.json")
    ap.add_argument("--mode", choices=["white", "rgb", "free"], default="rgb")
    ap.add_argument("--out", required=True)
    A = ap.parse_args()

    light = json.load(open(A.light))
    res = json.load(open(A.result))
    wins = light["windows"]
    if "fixed_shape" in res:
        per = res["windows_white"] if A.mode == "white" else res["windows_rgb"]
    elif A.mode == "white":
        per = [[res["L_white"]] * 3] * len(wins)
    elif A.mode == "rgb":
        per = [res["L_rgb"]] * len(wins)
    else:
        per = res["L_free"]
    if len(per) != len(wins):
        raise SystemExit(f"{A.result} has {len(per)} emitters, {A.light} has {len(wins)}")
    out = dict(light, type=light.get("type", "area_uniform"),
               windows=[dict(w, radiance_rgb=[float(x) for x in L]) for w, L in zip(wins, per)])
    out["_fit"] = {"result": Path(A.result).name, "mode": A.mode,
                   "holdout_psnr_mean": res.get("holdout_psnr_mean")}
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(A.out, "w"), indent=1)
    print(f"wrote {A.out}: {len(wins)} emitters, mode {A.mode}")


if __name__ == "__main__":
    main()
