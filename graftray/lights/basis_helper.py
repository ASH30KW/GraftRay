"""Extra GPU worker for fit_light_gspt.py's per-emitter basis renders.

fit_light_gspt.py writes <out>/manifest.json (one gs_pt_render command per
emitter) and renders the bases it can claim (atomic mkdir of basis_<j>.claim).
Run this on any other GPU that sees the same filesystem: it scans the given
fit dirs, claims bases nobody holds and renders them with the manifest's own
command, so the fit finishes as soon as all bases exist. The fit and its
numbers are unchanged -- this only adds workers.

Exits when every listed dir has a result.json (the fit finished), or after
--max-hours.

Usage:
    python -m graftray.lights.basis_helper --fits <scene>/03_relighting/gspt_box ... [--max-hours 6]
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fits", nargs="+", required=True, help="fit_light_gspt --out dirs")
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--tag", default=os.uname().nodename)
    A = ap.parse_args()
    t_end = time.time() + 3600 * A.max_hours
    fits = [Path(f) for f in A.fits]

    def done(out, man, j):
        return all((out / f"basis_{j}" / f"hdr_view{v:04d}.npy").exists() for v in man["views"])

    while time.time() < t_end:
        if all((f / "result.json").exists() for f in fits):
            print(f"[{A.tag}] all fits finished, exiting", flush=True)
            return
        worked = False
        for out in fits:
            mp = out / "manifest.json"
            if (out / "result.json").exists() or not mp.exists():
                continue
            try:
                man = json.load(open(mp))
            except (json.JSONDecodeError, OSError):
                continue
            for js, cmd in man["cmds"].items():
                j = int(js)
                if done(out, man, j):
                    continue
                try:
                    os.mkdir(out / f"basis_{j}.claim")
                except (FileExistsError, FileNotFoundError):
                    continue
                open(out / f"basis_{j}.claim" / "owner", "w").write(f"{A.tag} {os.getpid()}\n")
                t0 = time.time()
                print(f"[{A.tag}] {out.parent.parent.name} basis {j} ...", flush=True)
                with open(out / f"basis_{j}.log", "w") as log:
                    rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
                print(f"[{A.tag}]   rc={rc} ({time.time() - t0:.0f}s)", flush=True)
                worked = True
                break                    # rescan: the most urgent fit may have changed
            if worked:
                break
        if not worked:
            time.sleep(30)
    print(f"[{A.tag}] time limit reached", flush=True)


if __name__ == "__main__":
    main()
