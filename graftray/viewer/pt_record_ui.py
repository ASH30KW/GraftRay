"""Screen recording of the PT viewer page putting a scene's objects in, one by one.

A headless browser opens the viewer page (with its panel, a drawn mouse cursor) and, per
object of <objects.json>: picks it in the library panel (its thumbnail, if the glb is in the
library), moves to where it stands in the image and "clicks"; the object is then set to its
saved placement, and the progressive path tracing is recorded from the first noisy pass to
the converged (denoised) image. With --lamps, lit lamps are then chosen in the Selected
list and switched on with "Light up". Frames are grabbed at --fps and made into an mp4.

Needs a viewer for the scene on --port (http) / --port+1 (WebSocket), started empty of
lights (its --serve-state without lights.json).

Usage (GraftRay env):
    python -m graftray.viewer.pt_record_ui --port 8795 --objects <state>/objects.json --camera <state>/out/camera_edited.json \
        --size 128 --spp 64 --step 2 --out <dir> [--lamps name1 name2]
"""
import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import websockets
from playwright.async_api import async_playwright

LIB = Path(__import__("os").environ.get("GRAFTRAY_OBJECTS", __import__("graftray.paths", fromlist=["paths"]).REPO_ROOT / "data/objects"))

CURSOR = """
(() => {
  const c = document.createElement('div'); c.id = 'fakecursor';
  c.innerHTML = '<svg width="22" height="30" viewBox="0 0 22 30"><path d="M1 1 L1 24 L7 18 L11 28 L15 26 L11 17 L19 17 Z" fill="white" stroke="black" stroke-width="1.6"/></svg>';
  Object.assign(c.style, {position: 'fixed', left: '-40px', top: '-40px', zIndex: 99999, pointerEvents: 'none'});
  const r = document.createElement('div'); r.id = 'fakeripple';
  Object.assign(r.style, {position: 'fixed', width: '34px', height: '34px', margin: '-17px 0 0 -17px', borderRadius: '50%',
    border: '3px solid #ffd27a', opacity: 0, zIndex: 99998, pointerEvents: 'none', transition: 'opacity .45s, transform .45s'});
  window.addEventListener('DOMContentLoaded', () => { document.body.appendChild(r); document.body.appendChild(c); });
  document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  window.__ripple = (x, y) => { r.style.transition = 'none'; r.style.left = x + 'px'; r.style.top = y + 'px';
    r.style.opacity = 1; r.style.transform = 'scale(0.4)'; requestAnimationFrame(() => {
      r.style.transition = 'opacity .45s, transform .45s'; r.style.opacity = 0; r.style.transform = 'scale(1.6)'; }); };
  document.addEventListener('mousedown', e => window.__ripple(e.clientX, e.clientY), true);
})();
"""


def library_rel(glb, cache={}):
    """The glb's path inside the library: itself if it lives there, else a library file with the same
    bytes (a copy), else None -- the tile to click."""
    import hashlib
    glb = Path(glb); glb = glb if glb.is_absolute() else Path.cwd() / glb
    if not glb.exists():                                         # renamed: armchair_x2.glb -> armchair.glb
        for q in glb.parent.glob("*.glb"):
            if q.stem.lower() == glb.stem.lower().replace("_x2", ""):
                glb = q; break
    try:
        return str(glb.resolve().relative_to(LIB.resolve()))
    except ValueError:
        pass
    if not glb.exists():
        return None
    if not cache:
        by_size = {}
        for q in LIB.rglob("*.glb"):
            if ".thumbs" not in q.parts and q.exists():               # (a broken symlink is skipped)
                by_size.setdefault(q.stat().st_size, []).append(q)
        cache["by_size"] = by_size
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
    for q in cache["by_size"].get(glb.stat().st_size, []):
        if md5(q) == md5(glb):
            return str(q.relative_to(LIB))
    return None


def spec_pos(sp):
    if "place_xyz" in sp:
        return np.asarray(sp["place_xyz"], float)
    return np.array([sp["place_xz"][0], sp.get("floor_y", 0.0), sp["place_xz"][1]], float)


def project(p, cam, up, W, H=None):
    """World point -> pixel of the W x H view (the viewer's camera model: horizontal fov)."""
    H = W if H is None else H
    f = np.asarray(cam["fwd"], float); f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r); d = np.cross(f, r)
    q = p - np.asarray(cam["pos"], float); z = q @ f
    fx = W / 2 / np.tan(np.radians(cam.get("fov", 80.0)) / 2)
    return (W / 2 + fx * (q @ r) / max(z, 1e-3), H / 2 + fx * (q @ d) / max(z, 1e-3), z > 0.05)


def train_views(path, up):
    """(pos, fwd) of the dataset's cameras: the 3DGS looks its best (no floaters, no mottled walls) near them."""
    out = []
    for f in json.load(open(path))["frames"]:
        c2w = np.asarray(f["c2w"], float)
        out.append((c2w[:3, 3], c2w[:3, 2] / np.linalg.norm(c2w[:3, 2])))
    return out


def best_view(views, targets, up, fov, lo=1.2, hi=4.5, aspect=1.0):
    """The training view that frames the targets (world points) best: all well inside the image,
    near the centre, at a comfortable distance. None when no view sees them."""
    best, bs = None, -1e9
    for p, f in views:
        cam = {"pos": p.tolist(), "fwd": f.tolist(), "fov": fov}; sc = 0.0; ok = True
        for c in targets:
            u, v, vis = project(c, cam, up, 1.0, aspect); v = v / aspect; dist = np.linalg.norm(c - p)
            if not vis or not (0.2 < u < 0.8 and 0.2 < v < 0.8) or not (lo < dist < hi):
                ok = False; break
            sc -= abs(u - 0.5) + abs(v - 0.5) + 0.1 * abs(dist - 2.5)
        if ok and sc > bs:
            best, bs = (p, f), sc
    return best


async def run(A):
    specs = json.load(open(A.objects)); cam = json.load(open(A.camera))
    SW, SH = A.size[0], (A.size[1] if len(A.size) > 1 else A.size[0])
    out = Path(A.out); (out / "frames").mkdir(parents=True, exist_ok=True)
    for f in (out / "frames").glob("*.jpg"):
        f.unlink()
    views = None
    if A.views_from:
        hello_up = None
    ws = await websockets.connect(f"ws://localhost:{A.port + 1}", max_size=2 ** 26, open_timeout=60)
    hello = json.loads(await ws.recv()); up = np.asarray(hello["up"], float)
    if A.views_from:
        views = train_views(A.views_from, up); fov = cam.get("fov", 80.0)
        pts = [spec_pos(sp) + up * A.aim_h for sp in specs]
        start = None
        for k in range(len(pts), 0, -1):                     # as many objects in frame as some view allows
            for comb in [pts[j:j + k] for j in range(len(pts) - k + 1)]:
                start = best_view(views, comb, up, fov, hi=6.0, aspect=SH / SW)
                if start: break
            if start: break
        if start:
            cam["pos"], cam["fwd"] = start[0].tolist(), start[1].tolist()
            print(f"  start view: training camera at {np.round(start[0], 2).tolist()}", flush=True)
    state = {"info": None}

    async def pump():                                   # keep the side channel drained, note the latest frame info
        while True:
            m = await ws.recv()
            if isinstance(m, str):
                d = json.loads(m)
                if d.get("t") == "frame":
                    state["info"] = d
    pump_t = asyncio.create_task(pump())
    send = lambda o: ws.send(json.dumps(o))
    await send({"t": "setobjs", "specs": []})
    await send({"t": "pose", "pos": cam["pos"], "fwd": cam["fwd"]})
    await send({"t": "settings", "W": SW, "H": SH, "fov": cam.get("fov", 80.0), "spp_target": A.spp, "spp_step": A.step,
                "max_depth": A.depth, "denoise": True, "mode": "composite", "exposure": 1.0, "k": 1.0, "roi": False, "roi_margin": 0.35})
    await asyncio.sleep(1.0)

    async def converged(extra=0.8, timeout=None, n_objs=None, n_lights=None):
        """Wait until the frames show the change (n_objs objects / n_lights lights on screen, when given)
        and an accumulation started after it (a low-spp frame) has reached the target."""
        timeout = timeout or A.wait_timeout
        t0 = time.time(); fresh = False              # (state["info"] is cleared by the caller BEFORE its command:
                                                      # a small scene can converge before this even starts)
        while time.time() - t0 < timeout:
            d = state["info"]
            if d is not None:
                shows = (n_objs is None or len(d.get("objs", [])) == n_objs) and \
                        (n_lights is None or len(d.get("lights", [])) >= n_lights)
                if shows and d["spp"] >= d["target"]:       # every frame here came after the command
                    break
            await asyncio.sleep(0.05)
        await asyncio.sleep(extra)

    async with async_playwright() as pw:
        br = await pw.chromium.launch()
        pg = await br.new_page(viewport={"width": A.width, "height": A.height})
        await pg.add_init_script(CURSOR)
        await pg.goto(f"http://localhost:{A.port}/")
        await pg.wait_for_selector("#libgrid .tile", timeout=120000)
        await pg.keyboard.press("i")                                                # the key help box off the image
        await pg.click("#maphide")                                                  # and the map
        if await pg.is_checked("#roibox_on") != A.show_frame:                      # "Show frame" as asked
            await pg.click("#roibox_on")
        await pg.mouse.move(A.width * 0.45, A.height * 0.5)
        await asyncio.sleep(1.5)
        rec = {"on": True, "n": 0}

        async def recorder():
            while rec["on"]:
                t0 = time.time()
                await pg.screenshot(path=str(out / "frames" / f"f{rec['n']:05d}.jpg"), type="jpeg", quality=88)
                rec["n"] += 1
                await asyncio.sleep(max(0.0, 1.0 / A.fps - (time.time() - t0)))
        rec_t = asyncio.create_task(recorder())
        await converged(extra=1.0)

        async def glide(x, y, steps=18):
            await pg.mouse.move(x, y, steps=steps); await asyncio.sleep(0.25)

        async def follow(sp):
            """Turn to the new object's spot (and close in to --follow-dist), through the page like a user."""
            P = await pg.evaluate("window.__getPose()")
            p0, f0 = np.asarray(P["pos"], float), np.asarray(P["fwd"], float)
            c = spec_pos(sp) + up * A.aim_h
            bv = best_view(views, [c], up, cam.get("fov", 80.0), aspect=SH / SW) if views else None
            if bv is not None:                                                   # a training view of it
                p1, f1 = bv
            else:
                d = c - p0; dist = np.linalg.norm(d)
                p1 = p0 + d / dist * max(dist - A.follow_dist, 0.0)
                f1 = (c - p1) / max(np.linalg.norm(c - p1), 1e-6)
            for k in range(1, A.follow_frames + 1):
                t = k / A.follow_frames; t = t * t * (3 - 2 * t)                      # ease in-out
                pk = p0 + (p1 - p0) * t; fk = f0 + (f1 - f0) * t; fk /= np.linalg.norm(fk)
                await pg.evaluate(f"window.__setPose({pk.tolist()}, {fk.tolist()})")
                await asyncio.sleep(1.0 / A.fps)
            cam["pos"], cam["fwd"] = p1.tolist(), f1.tolist()

        for i, sp in enumerate(specs):
            await follow(sp)
            await asyncio.sleep(0.3)
            glb = Path(sp["glb"]); rel = library_rel(glb)
            tile = pg.locator(f'#libgrid .tile[data-f="{rel}"]') if rel else None
            if tile is not None and await tile.count():
                await tile.first.scroll_into_view_if_needed()
                b = await tile.first.bounding_box()
                await glide(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
                await pg.mouse.click(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)     # arms "click where it stands"
                await asyncio.sleep(0.5)
            u, v, vis = project(spec_pos(sp) + up * 0.05, cam, up, SW, SH)
            R = await pg.evaluate("(() => { const r = document.getElementById('view').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
            if vis:
                x = R[0] + min(max(u, 2), SW - 2) / SW * R[2]; y = R[1] + min(max(v, 2), SH - 2) / SH * R[3]
            else:                                                                   # behind the camera: the image centre
                x, y = R[0] + R[2] / 2, R[1] + R[3] / 2
            await glide(x, y)
            await pg.keyboard.press("Escape")                                       # the saved placement, not a fresh one
            await pg.evaluate(f"window.__ripple({x}, {y})")
            state["info"] = None
            await send({"t": "setobjs", "specs": specs[:i + 1]})
            await converged(n_objs=i + 1)
            print(f"  {i + 1}/{len(specs)} {sp.get('name', glb.stem)[:40]}", flush=True)

        n_lit = 0
        for name in A.lamps:                                                         # switch the lamps on from the panel
            names = [o.get("name") for o in specs]
            if name not in names:
                continue
            await pg.select_option("#objs", str(names.index(name)))
            await asyncio.sleep(0.6)
            await pg.locator("#lampon").scroll_into_view_if_needed(); await asyncio.sleep(0.3)
            b = await pg.locator("#lampon").bounding_box()
            await glide(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
            state["info"] = None
            await pg.mouse.click(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
            n_lit += 1
            await converged(extra=1.2, n_lights=n_lit)
            print(f"  lit {name[:40]}", flush=True)
        await asyncio.sleep(1.5)
        rec["on"] = False; await rec_t
        await br.close()
    pump_t.cancel(); await ws.close()
    try:
        import imageio_ffmpeg; ff = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ff = "ffmpeg"
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(A.fps), "-i", str(out / "frames" / "f%05d.jpg"),
                    "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(out / "record.mp4")], check=True)
    print(f"wrote {out / 'record.mp4'} ({rec['n']} frames at {A.fps} fps)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8795, help="the viewer's http port (WebSocket = +1)")
    ap.add_argument("--objects", required=True); ap.add_argument("--camera", required=True)
    ap.add_argument("--lamps", nargs="*", default=[], help="object names to light up at the end")
    ap.add_argument("--size", type=int, nargs="+", default=[128], help="render W [H]"); ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--step", type=int, default=2, help="spp per pass: small = the noise is seen going away")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--width", type=int, default=1440); ap.add_argument("--height", type=int, default=810)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--show-frame", action="store_true", help="keep the page's region frame on")
    ap.add_argument("--wait-timeout", type=float, default=900, help="seconds to wait for one object to converge")
    ap.add_argument("--follow-dist", type=float, default=2.5, help="close in to this distance from each new object")
    ap.add_argument("--follow-frames", type=int, default=12, help="camera move length (frames)")
    ap.add_argument("--views-from", default=None, help="cameras.json: fly to the training views that frame each object "
                    "(the 3DGS is cleanest there) instead of closing in from the current view")
    ap.add_argument("--aim-h", type=float, default=0.35, help="look at this height above the object's base")
    ap.add_argument("--out", required=True)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
