"""Start the interactive path-traced viewer (gs_pt_video.py --serve) on a scene config.

    python -m graftray.viewer.pt_viewer_launch configs/example_scene.json [--port 8765] [extra gs_pt_video args]
    python -m graftray.viewer.pt_viewer_launch example_scene               # name of a config in the scenes dir
    python -m graftray.viewer.pt_viewer_launch --list

A scene config is a JSON file (see configs/example_scene.json and docs/SCENE_CONFIG.md). Relative paths in it are
resolved against its "root" entry, else against $GRAFTRAY_DATA (default <repo>/data); the viewer runs with that
directory as its working directory, so relative glb paths in objects.json resolve against it too.

The page's scene menu lists the configs of the scenes dir ($GRAFTRAY_SCENES, default <repo>/configs) and re-execs
this script with the chosen name. Each scene keeps its object placement, edited lights and saved views in its state
dir ("state" entry, default <repo>/viewer_state/<name>), written back on every switch.

Then open http://localhost:<port>/ in a browser (the WebSocket uses <port>+1).
"""
import json
import os
import sys
from pathlib import Path

from graftray.paths import DATA_ROOT, REPO_ROOT

SCENES_DIR = Path(os.environ.get("GRAFTRAY_SCENES", REPO_ROOT / "configs"))


def _configs():
    return {p.stem: p for p in sorted(SCENES_DIR.glob("*.json"))}


def menu_scenes():
    """Scene names for the viewer's scene menu."""
    return list(_configs())


def load_config(name_or_path):
    p = Path(name_or_path)
    if not p.suffix:
        C = _configs()
        if name_or_path not in C:
            sys.exit(f"unknown scene {name_or_path}; known: {', '.join(C) or '(none in ' + str(SCENES_DIR) + ')'}")
        p = C[name_or_path]
    c = json.load(open(p))
    root = Path(c.get("root", DATA_ROOT))
    if not root.is_absolute():
        root = (p.parent / root).resolve() if "root" in c else root

    def res(x):
        if x is None:
            return None
        x = Path(x)
        return x if x.is_absolute() else root / x
    c["name"] = c.get("name", p.stem)
    c["_root"] = root
    for k in ("ply", "dataset", "materials", "normals", "light", "emitter", "objects", "objects_dir", "state"):
        c[k] = res(c.get(k))
    c["normals"] = c["normals"] or c["materials"] / "normal_world.pt"
    c["state"] = c["state"] or REPO_ROOT / "viewer_state" / c["name"]
    missing = [k for k in ("ply", "dataset", "materials", "light") if not c[k] or not c[k].exists()]
    if missing:
        sys.exit("scene %s: missing %s" % (c["name"], ", ".join(f"{k}={c[k]}" for k in missing)))
    return c


def main():
    argv = sys.argv[1:]
    if "--list" in argv:
        print("\n".join(menu_scenes())); return
    if argv[:1] in (["-h"], ["--help"]):
        print(__doc__); return
    if not argv or argv[0].startswith("-"):
        sys.exit(__doc__)
    c = load_config(argv.pop(0))
    port = "8765"
    if "--port" in argv:
        i = argv.index("--port"); port = argv[i + 1]; del argv[i:i + 2]
    state = Path(c["state"]); state.mkdir(parents=True, exist_ok=True)
    objs = state / "objects.json"
    if not objs.exists():                   # first open: the scene's own objects, if it has some
        seed = c.get("objects")
        json.dump(json.load(open(seed)) if seed and Path(seed).exists() else [], open(objs, "w"), indent=1)
    light, emitter = c["light"], c.get("emitter")
    if (state / "scene_lights.json").exists() and "--original-lights" not in argv:   # edited in the viewer's Scene lights tab
        light = state / "scene_lights.json"
        if (state / "scene_emitter.pt").exists():
            emitter = state / "scene_emitter.pt"
        print(f"scene lights edited in the viewer: {light} (--original-lights for the fitted ones)", flush=True)
    if "--original-lights" in argv:
        argv.remove("--original-lights")
    cam = c.get("camera", {})
    cmd = [sys.executable, "-u", "-m", "graftray.tracer.gs_pt_video",
           "--ply", str(c["ply"]), "--dataset", str(c["dataset"]), "--materials-dir", str(c["materials"]),
           "--normals-pt", str(c["normals"]), "--light", str(light),
           "--albedo-scale", str(c.get("albedo_scale", 1.0)), "--clear-emitter-slab", str(c.get("clear_emitter_slab", 0.15)),
           "--object-perpixel", "--backend", "optix",
           "--render-size", *map(str, c.get("render_size", [960, 540])), "--fov-deg", str(c.get("fov_deg", 80)),
           "--spp", "64", "--max-depth", "6",
           "--serve", port, "--serve-spp-step", "4", "--serve-scene", c["name"],
           "--serve-state", str(state), "--out", str(state / "out")]
    if emitter:
        cmd += ["--emitter-pt", str(emitter)]
    if cam.get("eye") and cam.get("look"):
        cmd += ["--camera-waypoints", *map(str, cam["eye"]), "--camera-lookat", *map(str, cam["look"]), "--camera-stills"]
    if not c.get("flip_y", True):
        cmd += ["--no-flip-y"]
    if c.get("world_up"):
        cmd += ["--world-up", *map(str, c["world_up"])]
    if c.get("objects_dir"):
        cmd += ["--serve-objects", str(c["objects_dir"])]
    cmd += [str(a) for a in c.get("render_args", [])]
    if (state / "frame.json").exists():   # measured floor normal saved by the viewer: overrides the world up
        cmd += ["--world-up", *[str(x) for x in json.load(open(state / "frame.json"))["world_up"]]]
    if json.load(open(objs)):
        cmd += ["--glb-json", str(objs)]
    cmd += argv
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    vx = state / "views"                  # "Save view" in the page -> <state>/views/views.json
    vx.mkdir(parents=True, exist_ok=True)
    env["GRAFTRAY_VIEWS_EXPORT"] = str(vx)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not env.get("CUDA_HOME") and (Path(sys.prefix) / "bin" / "nvcc").exists():
        env["CUDA_HOME"] = sys.prefix         # conda-installed CUDA toolkit (JIT builds of gsplat / OptiX / r3dg_bvh)
    os.chdir(c["_root"])                  # relative glb paths in objects.json resolve against the data root
    print(f"[pt_viewer_launch] {c['name']} on http://localhost:{port}/", flush=True)
    os.execve(sys.executable, cmd, env)


if __name__ == "__main__":
    main()
