"""Animation of a scene's objects being put in one by one, from a running PT viewer (pt_serve).

Drives a viewer (gs_pt_video --serve) over its WebSocket: the saved camera, then per frame
the object list with the objects so far (the newest dropping in from above, eased), and for
lamps lit in the scene (lights.json attached lights) a fade-in once everything stands.
Every frame is rendered to --spp (composite, denoised on the last pass) and saved; ffmpeg
makes the mp4.

Usage (GraftRay env), with a viewer on --port started for the scene:
    python -m graftray.composite.pt_insert_anim --port 8796 --objects <state>/objects.json --camera <state>/out/camera_edited.json \
        --up 0 1 0 --size 128 --spp 64 --out <dir> [--lights-on]
"""
import argparse
import asyncio
import json
import subprocess
from pathlib import Path

import numpy as np
import websockets


def dropped(sp, up, h):
    """The spec lifted by h metres along the world up."""
    q = dict(sp)
    if "place_xyz" in q:
        q["place_xyz"] = (np.asarray(q["place_xyz"], float) + up * h).tolist()
    else:
        q["place_xz"] = [q["place_xz"][0] + up[0] * h, q["place_xz"][1] + up[2] * h]
        q["floor_y"] = float(q.get("floor_y", 0.0)) + up[1] * h
    return q


def schedule(specs, up, drop_h, n_fall, n_hold, n_lead, n_tail):
    """[(object list, light fraction)] per frame."""
    fr = [([], 0.0)] * n_lead
    for i, sp in enumerate(specs):
        for f in range(n_fall):
            t = (f + 1) / n_fall
            fr.append((specs[:i] + [dropped(sp, up, drop_h * (1 - t * t))], 0.0))
        fr += [(specs[:i + 1], 0.0)] * n_hold
    return fr + [(list(specs), 0.0)] * n_tail


async def run(A):
    specs = json.load(open(A.objects))
    cam = json.load(open(A.camera))
    up = np.asarray(A.up, float); up /= np.linalg.norm(up)
    frames = schedule(specs, up, A.drop, A.fall, A.hold, A.lead, A.tail)
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    async with websockets.connect(f"ws://localhost:{A.port}", max_size=2 ** 26, open_timeout=60) as ws:
        h = json.loads(await ws.recv())
        lights = (h.get("lights") or {}).get("items", [])
        power = {}
        if A.lights_on and lights:
            L = json.load(open(A.lights)) if A.lights else []
            power = {i: float(l.get("power", 3.0)) for i, l in enumerate(L)}
            for i in power:                                   # off while the objects come in
                await ws.send(json.dumps({"t": "lsel", "i": i})); await ws.send(json.dumps({"t": "lset", "power": 0.0}))
            fin = frames[-1][0]
            frames += [(fin, (k + 1) / A.fade) for k in range(A.fade)] + [(fin, 1.0)] * A.tail
        await ws.send(json.dumps({"t": "pose", "pos": cam["pos"], "fwd": cam["fwd"]}))
        await ws.send(json.dumps({"t": "settings", "W": A.size, "H": A.size, "fov": cam.get("fov", 80.0),
                                  "spp_target": A.spp, "spp_step": A.step, "max_depth": A.depth, "denoise": True,
                                  "mode": "composite", "exposure": 1.0, "k": 1.0, "roi": False, "roi_margin": 0.35}))
        last_objs, last_lf, img = None, None, None
        for n, (objs, lf) in enumerate(frames):
            if img is not None and objs == last_objs and (not power or lf == last_lf):
                (out / f"f{n:04d}.jpg").write_bytes(img); continue        # a held frame: same image
            if objs != last_objs:
                await ws.send(json.dumps({"t": "setobjs", "specs": objs})); last_objs = objs
            if power and lf != last_lf:
                for i, p in power.items():
                    await ws.send(json.dumps({"t": "lsel", "i": i})); await ws.send(json.dumps({"t": "lset", "power": p * lf}))
                last_lf = lf
            # wait for a fresh accumulation to reach --spp, keep its image
            fresh, info = False, None
            while True:
                m = await asyncio.wait_for(ws.recv(), 600)
                if isinstance(m, bytes):
                    img = m
                    if fresh and info is not None and info["spp"] >= info["target"]:
                        break
                    continue
                d = json.loads(m)
                if d.get("t") != "frame" or d.get("W") != A.size:
                    continue
                info = d
                if d["spp"] <= A.step:
                    fresh = True
            (out / f"f{n:04d}.jpg").write_bytes(img)
            if n % 10 == 0:
                print(f"  frame {n + 1}/{len(frames)}", flush=True)
    try:
        import imageio_ffmpeg; ff = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ff = "ffmpeg"
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(A.fps), "-i", str(out / "f%04d.jpg"),
                    "-vf", "scale=iw*2:ih*2:flags=neighbor", "-pix_fmt", "yuv420p", str(out / "insert.mp4")], check=True)
    print(f"wrote {out / 'insert.mp4'} ({len(frames)} frames)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8796, help="the viewer's WebSocket port")
    ap.add_argument("--objects", required=True); ap.add_argument("--camera", required=True)
    ap.add_argument("--lights", default=None, help="lights.json (for --lights-on: their full power)")
    ap.add_argument("--lights-on", action="store_true", help="lamps off while objects come in, then fade in")
    ap.add_argument("--up", type=float, nargs=3, default=(0, 1, 0))
    ap.add_argument("--size", type=int, default=128); ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--step", type=int, default=16); ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--drop", type=float, default=0.6, help="metres an object falls from")
    ap.add_argument("--fall", type=int, default=6); ap.add_argument("--hold", type=int, default=2)
    ap.add_argument("--lead", type=int, default=4); ap.add_argument("--tail", type=int, default=8)
    ap.add_argument("--fade", type=int, default=12); ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--out", required=True)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
