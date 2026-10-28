"""Benchmark helper (GraftRay env): render a per-Gaussian (N,3) attribute (albedo.pt
etc.) from GT camera poses, so it pixel-aligns with the GT AOV maps for evaluation.

Reads cameras (cameras_source.json: per-frame w2c + orig_file_path + fov_deg_x),
renders at the GT resolution/FOV, and names each output by its GT id.

  python -m graftray.bench.bench_render_albedo --ply P --attr albedo.pt --cameras cams.json \
      --out <dir> --gt-root <iif/.../train>
"""
import argparse, glob, json, math, os, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
from pathlib import Path
import numpy as np, torch, cv2
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat
from gsplat.rendering import rasterization

ap = argparse.ArgumentParser()
ap.add_argument("--ply", required=True)
ap.add_argument("--attr", required=True)
ap.add_argument("--cameras", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--gt-root", default=None, help="auto resolution from <gt-root>/BaseCol")
ap.add_argument("--fov-deg", type=float, default=None, help="override; else from cameras")
ap.add_argument("--width", type=int, default=None)
ap.add_argument("--height", type=int, default=None)
ap.add_argument("--attr-linear", action="store_true",
                help="attr is linear radiance → apply sRGB (default: attr already sRGB)")
args = ap.parse_args()
DEV = "cuda"

cams = json.load(open(args.cameras))
fr0 = cams["frames"][0]
fov = args.fov_deg or fr0.get("fov_deg_x") or cams.get("intrinsics", {}).get("fov_deg_x") or 65.0
W, H = args.width, args.height
if (W is None or H is None) and args.gt_root:
    ex = sorted(glob.glob(os.path.join(args.gt_root, "BaseCol", "*.exr")))
    if ex:
        im = cv2.imread(ex[0], cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
        H, W = im.shape[:2]
W = W or 512; H = H or 512
fx = (W / 2) / math.tan(math.radians(fov) / 2)
K = torch.tensor([[fx, 0, W/2], [0, fx, H/2], [0, 0, 1.0]], dtype=torch.float32, device=DEV)[None]

xyz, quats, scales, opa, _, _ = load_ply_gsplat(Path(args.ply))
means = torch.from_numpy(xyz).to(DEV); q = torch.from_numpy(quats).to(DEV)
s = torch.from_numpy(scales).to(DEV); o = torch.from_numpy(opa).to(DEV)
attr = torch.load(args.attr, weights_only=False).float().clamp(0, 1).to(DEV)

def lin2srgb(x):
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(0).pow(1/2.4) - 0.055)

os.makedirs(args.out, exist_ok=True)
print(f"render {means.shape[0]:,} gaussians | fov={fov:.2f}° {W}x{H} | attr {tuple(attr.shape)}", flush=True)
n = 0
for fr in cams["frames"]:
    gid = Path(fr.get("orig_file_path") or fr.get("source_image") or fr.get("file_path")).stem
    w2c = torch.tensor(np.array(fr["w2c"], dtype=np.float32), device=DEV)[None]
    rgb, _, _ = rasterization(means=means, quats=q, scales=s, opacities=o, colors=attr,
                              viewmats=w2c, Ks=K, width=W, height=H, sh_degree=None,
                              near_plane=0.01, render_mode="RGB")
    col = lin2srgb(rgb[0].clamp(0, 1)) if args.attr_linear else rgb[0].clamp(0, 1)
    Image.fromarray((col.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(
        os.path.join(args.out, f"{gid}.png"))
    n += 1
    if n % 50 == 0:
        print(f"  rendered {n}/{len(cams['frames'])}", flush=True)
print(f"DONE rendered {n} -> {args.out}", flush=True)
