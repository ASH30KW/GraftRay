"""GT for the tour-camera insertion benchmark: path-trace the FIPT GT scene
(test.xml) WITH the multi-glb arrangement of an objects json inserted, at
selected frames of the same camera tour gs_pt_video.py renders.

Objects go through load_glb_pbr_multi (the loader the tracer uses), so the
Mitsuba copy has exactly the placement, textures, normal maps and
metal/roughness the composite was rendered with. Each sub-mesh is written as
an OBJ + linear EXR textures under <out>/mesh and injected into a copy of the
XML as a twosided principled BSDF (normalmap-wrapped when the glb has one).

Cameras: our c2w is OpenCV (+X right, +Y down, +Z fwd); Mitsuba's perspective
looks down +Z with +Y up, so to_world = c2w @ diag(-1, -1, 1, 1).

Outputs per frame f: ref/ (scene only), gt/ (scene + objects), each as
sRGB png + linear exr, plus mask/ (objects visible, from depth difference).

  python -m graftray.bench.bench_tour_gt --objects <objects.json> --frames 0 360 720 1080
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np
import mitsuba as mi
from PIL import Image

_vp = argparse.ArgumentParser(add_help=False)
_vp.add_argument("--variant", default="cuda_ad_rgb", choices=["cuda_ad_rgb", "llvm_ad_rgb"])
mi.set_variant(_vp.parse_known_args()[0].variant)

REPO = __import__("graftray.paths", fromlist=["paths"]).REPO_ROOT
ap = argparse.ArgumentParser(parents=[_vp])
ap.add_argument("--scene", required=True, help="FIPT indoor_synthetic scene dir (the Mitsuba test.xml)")
ap.add_argument("--objects", required=True, help="objects json of the viewer / gs_pt_video --glb-json")
ap.add_argument("--out", required=True)
# default camera tour: the FIPT bedroom tour of the paper (same numbers gs_pt_video.py was given)
ap.add_argument("--camera-waypoints", type=float, nargs="+",
                default=[1.20, 1.55, 0.90, 1.10, 1.52, 2.00, -0.20, 1.52, 3.05, 1.00, 1.50, 3.05,
                         1.55, 1.50, 2.45, 1.70, 1.50, 1.35, 1.70, 1.50, 0.55, 1.15, 1.55, 1.60])
ap.add_argument("--camera-lookat", type=float, nargs="+",
                default=[0.00, 0.95, 3.50, -1.40, 1.00, 1.60, -0.60, 0.95, 0.20, 1.10, 0.90, 0.10,
                         3.15, 0.95, 0.75, 3.15, 0.85, -0.35, 1.60, 0.95, -0.90, 0.30, 0.95, -0.45])
ap.add_argument("--camera-turn-weight", type=float, default=1.5)
ap.add_argument("--camera-stills", action="store_true", help="one frame per waypoint (as gs_pt_video --camera-stills)")
ap.add_argument("--tour-frames", type=int, default=1440)
ap.add_argument("--frames", type=int, nargs="+", default=[0, 360, 720, 1080])
ap.add_argument("--render-size", type=int, nargs=2, default=[2048, 1152])
ap.add_argument("--fov-deg", type=float, default=70.0, help="horizontal, like gs_pt_video --fov-deg")
ap.add_argument("--spp", type=int, default=1024, help="per pass; 2048x1152x1024 stays under Mitsuba's 2^32 cap")
ap.add_argument("--passes", type=int, default=4, help="seeded passes averaged -> effective spp = spp*passes")
ap.add_argument("--max-depth", type=int, default=12)
ap.add_argument("--only", choices=["ref", "gt", "both"], default="both")
args = ap.parse_args()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graftray.composite.insert_object import load_glb_pbr_multi          # noqa: E402
from graftray.composite.insert_object_sweep import camera_tour           # noqa: E402

S, out = Path(args.scene), Path(args.out)
for d in ("ref", "gt", "mask", "mesh"):
    (out / d).mkdir(parents=True, exist_ok=True)
W, H = args.render_size

# ---- cameras -------------------------------------------------------------
eyes = np.array(args.camera_waypoints, np.float32).reshape(-1, 3)
key = []
for e in eyes:
    m = np.eye(4, dtype=np.float32); m[:3, 3] = e; key.append(m)
la = np.array(args.camera_lookat, np.float32).reshape(-1, 3)
if args.camera_stills:      # frame i = waypoint i looking at lookat i (gs_pt_video --camera-stills)
    from graftray.composite.insert_object_sweep import _still_pose
    TOUR = [np.linalg.inv(_still_pose(e, t)).astype(np.float32) for e, t in zip(eyes, la)]
    if args.frames == [0, 360, 720, 1080]:
        args.frames = list(range(len(TOUR)))
else:
    TOUR = camera_tour(key, args.tour_frames, lookat=la, turn_weight=args.camera_turn_weight)
FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])
cams = {}
for f in args.frames:
    c2w = np.linalg.inv(TOUR[f]).astype(np.float64)
    cams[f] = {"c2w_opencv": c2w.tolist(), "to_world_mitsuba": (c2w @ FLIP).tolist()}
fx = (W / 2.0) / np.tan(np.radians(args.fov_deg) / 2.0)
json.dump({"frames": cams, "width": W, "height": H, "fov_deg_x": args.fov_deg,
           "fx": fx, "fy": fx, "cx": W / 2.0, "cy": H / 2.0,
           "tour": {"waypoints": args.camera_waypoints, "lookat": args.camera_lookat,
                    "turn_weight": args.camera_turn_weight, "n_frames": args.tour_frames}},
          open(out / "cameras.json", "w"), indent=1)

def sensor(f, spp):
    return mi.load_dict({
        "type": "perspective", "fov": args.fov_deg, "fov_axis": "x",
        "to_world": mi.ScalarTransform4f(cams[f]["to_world_mitsuba"]),
        "film": {"type": "hdrfilm", "width": W, "height": H,
                 "pixel_format": "rgb", "rfilter": {"type": "tent"}},
        "sampler": {"type": "independent", "sample_count": spp}})

# ---- objects -> OBJ parts + EXR textures + XML ---------------------------
specs = json.load(open(args.objects))
g = load_glb_pbr_multi(specs, flip_y_default=False, base_dir=REPO)
V, F, UV, VM = g["verts"], g["faces"], g["vuv"], g["vmat"]
fmat = VM[F[:, 0]]
mesh_dir = out / "mesh"

def exr(name, arr):
    arr = np.ascontiguousarray(arr.astype(np.float32))
    mi.Bitmap(arr).write(str(mesh_dir / name))
    return str(mesh_dir / name)

def tex_xml(pname, path):
    return (f'<texture type="bitmap" name="{pname}"><string name="filename" value="{path}"/>'
            f'<boolean name="raw" value="true"/></texture>')

blocks = []
for mi_idx, mat in enumerate(g["materials"]):
    sel = np.nonzero(fmat == mi_idx)[0]
    if len(sel) == 0:
        continue
    fs = F[sel]
    used = np.unique(fs)
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    fl = remap[fs] + 1
    obj_path = mesh_dir / f"part{mi_idx:02d}.obj"
    with open(obj_path, "w") as fh:
        fh.write(f"# {mat['name']}\n")
        for p in V[used]: fh.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for t in UV[used]: fh.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
        for a, b, c in fl: fh.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    # principled parameters, mirroring what the tracer's per-pixel atlas sees
    if mat["basecolor"] is not None:
        bc = tex_xml("base_color", exr(f"part{mi_idx:02d}_bc.exr", mat["basecolor"]))
    else:
        r, gg, b = np.asarray(mat["fallback_rgb"], np.float32)[:3]
        bc = f'<rgb name="base_color" value="{r:.5f}, {gg:.5f}, {b:.5f}"/>'
    if mat["metalrough"] is not None:
        mr = mat["metalrough"]
        rough = tex_xml("roughness", exr(f"part{mi_idx:02d}_rough.exr", mr[..., 0]))
        metal = tex_xml("metallic", exr(f"part{mi_idx:02d}_metal.exr", mr[..., 1]))
    else:
        rough = f'<float name="roughness" value="{float(mat["roughness"]):.4f}"/>'
        metal = f'<float name="metallic" value="{float(mat["metallic"]):.4f}"/>'
    principled = f'<bsdf type="principled">{bc}{rough}{metal}</bsdf>'
    if mat["normal"] is not None:
        nm = exr(f"part{mi_idx:02d}_nm.exr", (mat["normal"] + 1.0) * 0.5)
        principled = f'<bsdf type="normalmap">{tex_xml("normalmap", nm)}{principled}</bsdf>'
    blocks.append(f'\t<shape type="obj"><string name="filename" value="{obj_path}"/>'
                  f'<bsdf type="twosided">{principled}</bsdf></shape>\n')
    print(f"  part{mi_idx:02d} {mat['name'][:28]:28s} {len(sel):7d} tris "
          f"{'tex' if mat['basecolor'] is not None else 'rgb'} "
          f"{'nm' if mat['normal'] is not None else '--'} "
          + ("mr-tex" if mat["metalrough"] is not None else "r%.2f/m%.2f" % (mat["roughness"], mat["metallic"])))

txt = (S / "test.xml").read_text()
# the xml's texture paths are relative to its own directory, so the injected
# copy has to live next to test.xml (a copy is kept in <out> for the record)
xml_obj = S / "_bench_tour_objects.xml"
xml_obj.write_text(txt.rsplit("</scene>", 1)[0] + "".join(blocks) + "</scene>\n")
(out / "_bench_tour_objects.xml").write_text(xml_obj.read_text())
print(f"objects: {len(specs)} glbs, {len(F):,} tris -> {len(blocks)} parts, xml {xml_obj}")

# ---- render ----------------------------------------------------------------
def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)

def render_accum(scene, f):
    acc = None
    for k in range(args.passes):
        img = np.array(mi.render(scene, sensor=sensor(f, args.spp), spp=args.spp, seed=k))[..., :3]
        acc = img if acc is None else acc + img
    return acc / args.passes

def depth(scene, f):
    d = mi.render(scene, sensor=sensor(f, 16), spp=16,
                  integrator=mi.load_dict({"type": "aov", "aovs": "dd.y:depth"}))
    return np.array(d)[..., -1]

jobs = []
if args.only in ("ref", "both"): jobs.append(("ref", str(S / "test.xml")))
if args.only in ("gt", "both"): jobs.append(("gt", str(xml_obj)))
scenes = {}
for tag, xml in jobs:
    # only the parameters the xml declares (Mitsuba rejects unused ones; e.g. the kitchen has no $spp)
    txt = open(xml).read()
    kw = {k: v for k, v in (("integrator", "path"), ("max_depth", args.max_depth), ("spp", args.spp),
                            ("resx", W), ("resy", H)) if re.search(r"\$" + k + r"\b", txt)}
    scenes[tag] = mi.load_file(xml, **kw)
if args.only == "both":
    for f in args.frames:
        d0, d1 = depth(scenes["ref"], f), depth(scenes["gt"], f)
        m = (d1 < d0 - 1e-3) | ((d0 <= 0) & (d1 > 0))
        Image.fromarray((m * 255).astype(np.uint8)).save(out / "mask" / f"f{f:04d}.png")
        print(f"  mask f{f:04d}: {100 * m.mean():.2f}% object pixels", flush=True)
for tag, _ in jobs:
    for f in args.frames:
        t0 = time.time()
        img = render_accum(scenes[tag], f)
        mi.Bitmap(np.ascontiguousarray(img.astype(np.float32))).write(str(out / tag / f"f{f:04d}.exr"))
        Image.fromarray((to_srgb(img) * 255 + 0.5).astype(np.uint8)).save(out / tag / f"f{f:04d}.png")
        print(f"  {tag}/f{f:04d}  {time.time() - t0:.0f}s  mean {img.mean():.4f}", flush=True)

json.dump({"frames": args.frames, "objects": args.objects, "render_size": [W, H],
           "fov_deg": args.fov_deg, "spp": args.spp, "passes": args.passes,
           "max_depth": args.max_depth, "scene": str(S)},
          open(out / "config.json", "w"), indent=2)
xml_obj.unlink()
print("TOUR_GT_DONE", flush=True)
