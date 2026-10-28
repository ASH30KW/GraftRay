"""Benchmark helper (iif env): compare rendered per-view AOV predictions against
IIF synthetic GT, IIF-style. For each view (matched by GT id) computes PSNR/SSIM/
LPIPS/MSE under three alignments handling the intrinsic scale ambiguity:
  raw | scale_invariant (per-channel mean match) | perfect_scaled (per-material
  affine LSQ via IndexMA). Saves an aggregated + per-view metrics JSON.

  python -m graftray.bench.bench_albedo_metrics --pred <dir of {id}.png> --gt-root <iif/.../train> \
      --gt-aov BaseCol --out <metrics.json>
"""
import argparse, glob, json, os, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
from torchmetrics import MeanSquaredError
from torchmetrics.image import (StructuralSimilarityIndexMeasure,
                                LearnedPerceptualImagePatchSimilarity, PeakSignalNoiseRatio)

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True, help="dir of predicted {id}.png (sRGB)")
ap.add_argument("--gt-root", required=True, help="IIF scene train dir")
ap.add_argument("--gt-aov", default="BaseCol", help="GT AOV folder (BaseCol/Roughness/Metallic)")
ap.add_argument("--seg", default="IndexMA", help="GT material-segmentation folder for perfect-scale")
ap.add_argument("--out", required=True, help="output metrics JSON path")
args = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"

def lin2srgb(x):
    x = np.clip(x, 0, 1); return np.where(x <= 0.0031308, x*12.92, 1.055*np.power(x, 1/2.4)-0.055)
def load_exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
    return (cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im).astype(np.float32)
def load_png(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

psnr = PeakSignalNoiseRatio(data_range=1.0).to(DEV); ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(DEV)
lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(DEV); mse = MeanSquaredError().to(DEV)
def mrow(pred, gt):
    p = torch.from_numpy(np.ascontiguousarray(np.clip(pred,0,1))).permute(2,0,1).unsqueeze(0).contiguous().float().to(DEV)
    g = torch.from_numpy(np.ascontiguousarray(np.clip(gt,0,1))).permute(2,0,1).unsqueeze(0).contiguous().float().to(DEV)
    return dict(psnr=psnr(p,g).item(), ssim=ssim(p,g).item(), lpips=lpips(p,g).item(), mse=mse(p,g).item())
def scale_inv(pred, gt):
    pm = pred.reshape(-1,3).mean(0)+1e-8; gm = gt.reshape(-1,3).mean(0); return np.clip(pred/pm*gm, 0, 1)
def perfect(pred, gt, seg):
    out = pred.copy()
    for sid in np.unique(seg):
        m = seg == sid
        if m.sum() < 16: continue
        for c in range(3):
            x = pred[...,c][m]; y = gt[...,c][m]; A = np.stack([x, np.ones_like(x)], 1)
            sol, *_ = np.linalg.lstsq(A, y, rcond=None); out[...,c][m] = A @ sol
    return np.clip(out, 0, 1)

is_albedo = args.gt_aov.lower() in ("basecol", "diffcol", "albedo")
ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.pred, "*.png")))
print(f"{len(ids)} views | pred={args.pred} | GT={args.gt_aov}", flush=True)
agg = {"raw": [], "scale_invariant": [], "perfect_scaled": []}
per_view, cov = {}, []
for k, i in enumerate(ids):
    pred = load_png(os.path.join(args.pred, f"{i}.png"))
    gp = glob.glob(os.path.join(args.gt_root, args.gt_aov, f"{i}.*"))
    if not gp: continue
    gt = load_exr(gp[0])[..., :3]
    gt = lin2srgb(gt) if is_albedo else np.clip(gt, 0, 1)   # albedo GT linear→sRGB; rough/metal already [0,1]
    if pred.shape[:2] != gt.shape[:2]:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
    cov.append(float((pred.sum(-1) > 1e-3).mean()))
    seg = None
    sp = glob.glob(os.path.join(args.gt_root, args.seg, f"{i}.*"))
    if sp:
        s = load_exr(sp[0]) if sp[0].endswith(".exr") else load_png(sp[0])
        seg = (s[...,0]*255).round().astype(np.int32) if s.ndim == 3 else s.astype(np.int32)
        if seg.shape != gt.shape[:2]:
            seg = cv2.resize(seg.astype(np.float32), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    r = mrow(pred, gt); agg["raw"].append(r)
    si = mrow(scale_inv(pred, gt), gt); agg["scale_invariant"].append(si)
    pf = mrow(perfect(pred, gt, seg), gt) if seg is not None else None
    if pf: agg["perfect_scaled"].append(pf)
    per_view[i] = {"raw": r, "scale_invariant": si, **({"perfect_scaled": pf} if pf else {})}
    if (k+1) % 50 == 0: print(f"  {k+1}/{len(ids)}", flush=True)

result = {"aggregated": {v: {m: float(np.mean([x[m] for x in rows])) for m in rows[0]}
                         for v, rows in agg.items() if rows},
          "mean_pixel_coverage": float(np.mean(cov)) if cov else 0.0,
          "n_views": len(per_view), "gt_aov": args.gt_aov, "pred_dir": args.pred,
          "individual": per_view}
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump(result, open(args.out, "w"), indent=2)
print(json.dumps(result["aggregated"], indent=2), flush=True)
print(f"coverage={result['mean_pixel_coverage']:.3f} | saved -> {args.out}", flush=True)
