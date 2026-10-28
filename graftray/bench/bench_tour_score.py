"""Score insertion composites against the Mitsuba GT of bench_tour_gt.py.

Three groups of numbers per method (mean over frames):
  full      PSNR/SSIM/LPIPS of the whole sRGB image vs gt/            (the number
            LightHarmony3D / MV-CoLight report; dominated by 3DGS reconstruction)
  object    same three on the bbox crop of the object mask, plus masked-pixel
            PSNR and the mean luminance ratio ours/GT inside the mask
            (brightness calibration of the inserted object)
  delta     PSNR of (I - I_bg) vs (gt - ref) in linear radiance: the insertion
            effect alone, with the shared 3DGS background cancelled out
  shadow    on background pixels: RMSE of the luminance ratio I/I_bg vs gt/ref,
            and IoU of the shadow masks (ratio < --shadow-thr); plus F1 and a
            3 px boundary F-score of the masks (shape), the shadow depth ratio
            inside the GT shadow (strength, 1 = right), the penumbra width ratio
            (softness, 1 = right) and the shadow colour error (G/R, B/R of the
            ratio inside the GT shadow)
  colour    on the object pixels: CIEDE2000 (mean/median), the angular error
            of the mean linear RGB (hue/saturation, exposure-free) and the
            per-channel G/R and B/R ratios relative to GT (colour cast)

Methods hand in one sRGB png per frame; the shared background render
(--bg-dir, e.g. ours/f*/3dgs_original.png) is what every method composites
onto, so delta/shadow measure only the lighting each method put on the scene.

  OPENCV_IO_ENABLE_OPENEXR=1 <iif python> bench_tour_score.py --method ours \
      --renders "<dir>/f{f:04d}/composite.png"
"""
import argparse, glob, json, os
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
from pathlib import Path

import numpy as np
import cv2
import torch
from PIL import Image
from torchmetrics.image import (StructuralSimilarityIndexMeasure,
                                LearnedPerceptualImagePatchSimilarity,
                                PeakSignalNoiseRatio)

ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True, help="output dir of bench_tour_gt.py (gt/, ref/, mask/, config.json)")
ap.add_argument("--method", required=True)
ap.add_argument("--renders", required=True,
                help="python format string with {f} = frame index, e.g. "
                     "'/x/comp/f{f:04d}/composite.png'")
ap.add_argument("--bg-dir", required=True,
                help="same format string; the 3DGS render every method composites onto")
ap.add_argument("--frames", type=int, nargs="+", default=None)
ap.add_argument("--shadow-thr", type=float, default=0.85)
ap.add_argument("--eval-size", type=int, nargs=2, default=None,
                help="score at this W H instead of GT resolution (area-downsample "
                     "everything), e.g. 512 288 to level the field with 256px methods")
ap.add_argument("--db", default="scores.json", help="JSON file the scores are merged into")
args = ap.parse_args()

G = Path(args.gt)
cfg = json.load(open(G / "config.json"))
frames = args.frames or cfg["frames"]
D = "cuda"
psnr_m = PeakSignalNoiseRatio(data_range=1.0).to(D)
ssim_m = StructuralSimilarityIndexMeasure(data_range=1.0).to(D)
lpips_m = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(D)

def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

def load_png(p, size):
    im = Image.open(p).convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0

def load_exr(p):
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)

def T(a):  # HWC numpy -> 1CHW cuda
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].to(D)

def three(a, b):
    return [psnr_m(T(a), T(b)).item(), ssim_m(T(a), T(b)).item(), lpips_m(T(a), T(b)).item()]

def lum(x):
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]

rows = {k: [] for k in ("full", "object", "delta", "shadow", "colour")}
for f in frames:
    rp = Path(args.renders.format(f=f))
    if not rp.exists():
        print(f"  f{f:04d}: MISSING {rp}"); continue
    gt_lin, ref_lin = load_exr(G / "gt" / f"f{f:04d}.exr"), load_exr(G / "ref" / f"f{f:04d}.exr")
    mask = np.asarray(Image.open(G / "mask" / f"f{f:04d}.png").convert("L")) > 127
    if args.eval_size:
        W, H = args.eval_size
        gt_lin, ref_lin = (cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA) for x in (gt_lin, ref_lin))
        mask = cv2.resize(mask.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
    H, W = gt_lin.shape[:2]
    gt = load_png(G / "gt" / f"f{f:04d}.png", (W, H))
    pr = load_png(rp, (W, H))
    bg = load_png(args.bg_dir.format(f=f), (W, H))
    pr_lin, bg_lin = srgb_to_lin(pr), srgb_to_lin(bg)

    full = three(pr, gt)
    # object: bbox crop (>=64 px for lpips) + masked-pixel psnr + brightness ratio
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    y1, x1 = max(y1, min(H, y0 + 64)), max(x1, min(W, x0 + 64))
    obj = three(pr[y0:y1, x0:x1], gt[y0:y1, x0:x1])
    mse_m = float(((pr - gt)[mask] ** 2).mean())
    obj += [-10 * np.log10(max(mse_m, 1e-10)),
            float(lum(pr_lin)[mask].mean() / max(lum(gt_lin)[mask].mean(), 1e-6))]
    # delta: insertion effect only, linear, clipped to display range
    d_pr = np.clip(pr_lin - bg_lin, -1, 1); d_gt = np.clip(gt_lin - ref_lin, -1, 1)
    delta = [-10 * np.log10(max(float(((d_pr - d_gt) ** 2).mean()), 1e-10))]
    # shadow: background-only luminance ratio
    bgm = ~cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    r_gt = lum(gt_lin) / np.maximum(lum(ref_lin), 1e-3)
    r_pr = lum(pr_lin) / np.maximum(lum(bg_lin), 1e-3)
    valid = bgm & (lum(ref_lin) > 1e-3) & (lum(bg_lin) > 1e-3)
    s_gt, s_pr = (r_gt < args.shadow_thr) & valid, (r_pr < args.shadow_thr) & valid
    iou = float((s_gt & s_pr).sum() / max((s_gt | s_pr).sum(), 1))
    rmse = float(np.sqrt(((np.clip(r_pr, 0, 2) - np.clip(r_gt, 0, 2))[valid] ** 2).mean()))
    # the same ratio RMSE restricted to the shadow region: GT shadow OR predicted shadow (union),
    # and inside the GT shadow alone -- the background far from the object no longer dilutes it
    d_r = np.clip(r_pr, 0, 2) - np.clip(r_gt, 0, 2)
    su = s_gt | s_pr
    rmse_union = float(np.sqrt((d_r[su] ** 2).mean())) if su.any() else 0.0
    rmse_gtsh = float(np.sqrt((d_r[s_gt] ** 2).mean())) if s_gt.any() else 0.0
    # shadow shape: F1 of the masks + boundary F-score (3 px), strength: how deep
    # the predicted ratio is inside the GT shadow, softness: penumbra width from
    # the ratio gradient along the GT shadow edge, chroma: colour of the shadow
    tp = float((s_gt & s_pr).sum())
    f1 = 2 * tp / max(float(s_gt.sum() + s_pr.sum()), 1)
    def boundary(m):
        m8 = m.astype(np.uint8)
        return (m8 - cv2.erode(m8, np.ones((3, 3), np.uint8))).astype(bool)
    def bf(a, b, tol=3):
        ba, bb = boundary(a), boundary(b)
        if ba.sum() == 0 or bb.sum() == 0:
            return 0.0
        k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
        pa = (ba & cv2.dilate(bb.astype(np.uint8), k).astype(bool)).sum() / ba.sum()
        ra = (bb & cv2.dilate(ba.astype(np.uint8), k).astype(bool)).sum() / bb.sum()
        return float(2 * pa * ra / max(pa + ra, 1e-9))
    bfs = bf(s_pr, s_gt)
    strength = float((1 - r_pr[s_gt]).mean() / max((1 - r_gt[s_gt]).mean(), 1e-6)) if s_gt.any() else 0.0
    def penumbra(r, m):  # mean 1/|grad r| on the GT shadow edge, in px (softer = wider)
        e = boundary(m)
        if e.sum() == 0:
            return 0.0
        gy, gx = np.gradient(np.clip(r, 0, 2))
        g = np.hypot(gx, gy)[e]
        return float(np.median(1.0 / np.maximum(g, 1e-3)))
    pen_gt, pen_pr = penumbra(r_gt, s_gt), penumbra(r_pr, s_gt)
    def chroma(img_lin, ref_img, m):  # (G/R, B/R) of the shadow ratio inside the GT shadow
        rr = img_lin[m] / np.maximum(ref_img[m], 1e-3)
        c = rr.mean(0)
        return c[1] / max(c[0], 1e-6), c[2] / max(c[0], 1e-6)
    if s_gt.any():
        cg, cp = chroma(gt_lin, ref_lin, s_gt), chroma(pr_lin, bg_lin, s_gt)
        sh_chroma = float(np.hypot(cp[0] - cg[0], cp[1] - cg[1]))
    else:
        sh_chroma = 0.0
    shadow = [rmse, iou, 100 * float(s_gt.mean()), 100 * float(s_pr.mean()),
              f1, bfs, strength, pen_pr / max(pen_gt, 1e-6), sh_chroma, rmse_union, rmse_gtsh]
    # colour of the object: CIEDE2000 (Lab from sRGB), chromaticity angular error
    # of the mean object colour (intensity-free), and per-channel ratio G/R, B/R
    lab_p = cv2.cvtColor(pr.astype(np.float32), cv2.COLOR_RGB2Lab)
    lab_g = cv2.cvtColor(gt.astype(np.float32), cv2.COLOR_RGB2Lab)
    from skimage.color import deltaE_ciede2000
    dE = deltaE_ciede2000(lab_g[mask], lab_p[mask])
    mp, mg = pr_lin[mask].mean(0), gt_lin[mask].mean(0)
    ang = float(np.degrees(np.arccos(np.clip(np.dot(mp, mg) / max(np.linalg.norm(mp) * np.linalg.norm(mg), 1e-9), -1, 1))))
    colour = [float(dE.mean()), float(np.median(dE)), ang,
              float((mp[1] / mp[0]) / (mg[1] / mg[0])), float((mp[2] / mp[0]) / (mg[2] / mg[0]))]
    for k, v in (("full", full), ("object", obj), ("delta", delta), ("shadow", shadow), ("colour", colour)):
        rows[k].append(v)
    print(f"  f{f:04d}  full {full[0]:5.2f}/{full[1]:.3f}/{full[2]:.3f}  "
          f"obj {obj[0]:5.2f}/{obj[1]:.3f}/{obj[2]:.3f} mpsnr {obj[3]:5.2f} bright {obj[4]:.3f}  "
          f"delta {delta[0]:5.2f}  shadow rmse {shadow[0]:.3f} rmse_sh {shadow[9]:.3f} iou {shadow[1]:.3f} "
          f"(gt {shadow[2]:.1f}% / ours {shadow[3]:.1f}%) f1 {shadow[4]:.3f} bf {shadow[5]:.3f} "
          f"str {shadow[6]:.2f} pen {shadow[7]:.2f} chr {shadow[8]:.3f}  "
          f"colour dE {colour[0]:5.2f}/{colour[1]:5.2f} ang {colour[2]:4.2f}deg G/R {colour[3]:.3f} B/R {colour[4]:.3f}")

names = {"full": ["psnr", "ssim", "lpips"],
         "object": ["psnr", "ssim", "lpips", "mask_psnr", "brightness_ratio"],
         "delta": ["psnr"],
         "shadow": ["ratio_rmse", "iou", "gt_shadow_pct", "pred_shadow_pct", "f1", "boundary_f",
                    "strength_ratio", "penumbra_ratio", "chroma_err", "rmse_shadow_union", "rmse_shadow_gt"],
         "colour": ["dE00_mean", "dE00_median", "angular_err_deg", "GR_ratio", "BR_ratio"]}
row = {"n": len(rows["full"]), "frames": frames, "eval_size": args.eval_size}
for k, nm in names.items():
    a = np.array(rows[k]); row[k] = {n: float(a[:, i].mean()) for i, n in enumerate(nm)}
print(f"{args.method:14s} n={row['n']}  full {row['full']['psnr']:5.2f}/{row['full']['ssim']:.3f}/"
      f"{row['full']['lpips']:.3f}  obj {row['object']['psnr']:5.2f}/{row['object']['ssim']:.3f}/"
      f"{row['object']['lpips']:.3f} mpsnr {row['object']['mask_psnr']:5.2f} bright "
      f"{row['object']['brightness_ratio']:.3f}  delta {row['delta']['psnr']:5.2f}  "
      f"shadow rmse {row['shadow']['ratio_rmse']:.3f} rmse_sh {row['shadow']['rmse_shadow_union']:.3f}/{row['shadow']['rmse_shadow_gt']:.3f} iou {row['shadow']['iou']:.3f} f1 {row['shadow']['f1']:.3f} "
      f"bf {row['shadow']['boundary_f']:.3f} str {row['shadow']['strength_ratio']:.2f} pen {row['shadow']['penumbra_ratio']:.2f} "
      f"chr {row['shadow']['chroma_err']:.3f}  colour dE {row['colour']['dE00_mean']:.2f} ang {row['colour']['angular_err_deg']:.2f} "
      f"G/R {row['colour']['GR_ratio']:.3f} B/R {row['colour']['BR_ratio']:.3f}")
db = json.loads(Path(args.db).read_text()) if Path(args.db).exists() else {}
db[args.method] = row
Path(args.db).write_text(json.dumps(db, indent=2))
print("saved ->", args.db)
