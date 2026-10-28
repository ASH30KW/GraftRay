"""Estimate per-Gaussian emission via the IIF emitter heuristic, adapted to 3DGS.

Pipeline:
  1. For each view: render gsplat depth, project every Gaussian, depth-check
     visibility, sample the GT image pixel (same projection routine as
     project_aovs_to_gs.py — kept here for self-containment).
  2. Average observed pixel radiance per Gaussian (linearised from sRGB) → c_obs.
  3. Expected Lambertian colour: c_exp = albedo * irradiance, both loaded from
     the per-Gaussian .pt files written by project_aovs_to_gs.py and likewise
     linearised. Use rgb2x's irradiance as the diffuse lighting prediction —
     it's what IIF effectively uses too (its SLF baked from the same inputs).
  4. Emission residual: e = clamp(c_obs - c_exp, 0).
  5. Threshold the max-channel emission. Default: percentile-based auto-threshold
     (top --pct of observed Gaussians). Optionally pass --threshold to fix it.

Output:
    <dataset>/c_obs.pt        (N, 3) float32 linear  — per-Gaussian observed radiance
    <dataset>/emission.pt     (N, 3) float32 linear  — per-Gaussian RGB emission
    <dataset>/emitter_mask.pt (N,)   bool            — Gaussians flagged as emitters
    <dataset>/emitter_stats.json                     — threshold + counts

Usage:
    python -m graftray.lights.extract_emitter <ply> <dataset_dir>
    python -m graftray.lights.extract_emitter <ply> <dataset_dir> --pct 97
    python -m graftray.lights.extract_emitter <ply> <dataset_dir> --threshold 0.30
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402

DEVICE = "cuda"


def srgb_to_linear_np(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb_to_linear_t(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def render_depth(means_t, quats_t, scales_t, opa_t, w2c_np, K_np, W, H):
    viewmat_t = torch.from_numpy(w2c_np).to(DEVICE).unsqueeze(0)
    K_t = torch.from_numpy(K_np).to(DEVICE).unsqueeze(0)
    dummy_colors = torch.zeros((means_t.shape[0], 3), device=DEVICE)
    out, _, _ = rasterization(
        means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
        colors=dummy_colors,
        viewmats=viewmat_t, Ks=K_t, width=W, height=H,
        sh_degree=None, near_plane=0.01, render_mode="ED",
    )
    return out[0, ..., 0]  # (H, W)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    ap.add_argument("dataset", help="Dataset dir with cameras.json + images/")
    ap.add_argument("--materials-dir", default=None,
                    help="Where to read albedo.pt/irradiance.pt and write the emitter outputs "
                         "(default: --dataset)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Emission max-channel threshold. Auto from --pct if omitted.")
    ap.add_argument("--pct", type=float, default=95.0,
                    help="Auto-threshold percentile over observed Gaussians (default 95)")
    ap.add_argument("--depth-tol", type=float, default=0.05)
    ap.add_argument("--mode", choices=["residual", "saturation"],
                    default="residual",
                    help="residual: emission = c_obs - albedo*irradiance, "
                         "thresholded by --pct (needs a real irradiance pass "
                         "and unclipped highlights). saturation: score each "
                         "Gaussian by the FRACTION of views in which it is "
                         "blown out — the LDR-safe finder, since clipping "
                         "destroys the ranking mean radiance relies on.")
    ap.add_argument("--sat-level", type=float, default=0.99,
                    help="(saturation) linear max-channel counted as blown out")
    ap.add_argument("--min-sat-frac", type=float, default=0.5,
                    help="(saturation) keep Gaussians blown out in at least "
                         "this fraction of the views that see them")
    ap.add_argument("--min-emitters", type=int, default=200,
                    help="(saturation) if fewer Gaussians pass --min-sat-frac, "
                         "step the threshold down and finally fall back to the "
                         "brightest observed ones, rather than handing an empty "
                         "set to the clustering stage")
    ap.add_argument("--min-views", type=int, default=3,
                    help="(saturation) ignore Gaussians seen fewer times")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    mat_dir = Path(args.materials_dir) if args.materials_dir else dataset
    mat_dir.mkdir(parents=True, exist_ok=True)
    cams = json.load(open(dataset / "cameras.json"))
    K = np.array([
        [cams["intrinsics"]["fx"], 0, cams["intrinsics"]["cx"]],
        [0, cams["intrinsics"]["fy"], cams["intrinsics"]["cy"]],
        [0, 0, 1.0],
    ], dtype=np.float32)
    W = int(cams["intrinsics"]["w"])
    H = int(cams["intrinsics"]["h"])

    xyz, quats, scales, opacity, _, _ = load_ply_gsplat(Path(args.ply))
    N = xyz.shape[0]
    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)

    obs_sum = torch.zeros((N, 3), dtype=torch.float32, device=DEVICE)
    counts = torch.zeros(N, dtype=torch.float32, device=DEVICE)
    sat_counts = torch.zeros(N, dtype=torch.float32, device=DEVICE)

    print(f"Projecting GT radiance onto {N:,} Gaussians from {len(cams['frames'])} views")
    t0 = time.time()
    for fi, fr in enumerate(cams["frames"]):
        w2c_np = np.array(fr["w2c"], dtype=np.float32)
        gt_path = dataset / fr["file_path"]
        gt_srgb = np.asarray(Image.open(gt_path).convert("RGB"), dtype=np.float32) / 255.0
        gt_lin = srgb_to_linear_np(gt_srgb).astype(np.float32)
        gt_t = torch.from_numpy(gt_lin).to(DEVICE)

        depth_t = render_depth(means_t, quats_t, scales_t, opa_t, w2c_np, K, W, H)
        w2c_t = torch.from_numpy(w2c_np).to(DEVICE)
        cam_pts = means_t @ w2c_t[:3, :3].T + w2c_t[:3, 3]
        z = cam_pts[:, 2]
        z_clamp = z.clamp(min=0.01)
        u = K[0, 0] * cam_pts[:, 0] / z_clamp + K[0, 2]
        v = K[1, 1] * cam_pts[:, 1] / z_clamp + K[1, 2]
        u_int, v_int = u.long(), v.long()
        in_front = z > 0.01
        in_img = (u_int >= 0) & (u_int < W) & (v_int >= 0) & (v_int < H)
        valid = in_front & in_img
        u_safe, v_safe = u_int.clamp(0, W - 1), v_int.clamp(0, H - 1)
        rendered_z = depth_t[v_safe, u_safe]
        depth_match = (rendered_z - z).abs() / z_clamp < args.depth_tol
        visible = valid & depth_match
        vidx = visible.nonzero(as_tuple=True)[0]
        if vidx.numel() == 0:
            continue
        sampled = gt_t[v_safe[vidx], u_safe[vidx]]
        obs_sum.index_add_(0, vidx, sampled)
        counts.index_add_(0, vidx, torch.ones(vidx.numel(), device=DEVICE))
        # how often this Gaussian is BLOWN OUT. On LDR captures a real emitter
        # saturates in nearly every view that sees it, while a bright wall
        # saturates only in the few views that catch it head-on — after
        # clipping this separates them and mean radiance no longer can.
        sat_counts.index_add_(0, vidx,
                              (sampled.max(dim=1).values >= args.sat_level)
                              .float())
        if (fi + 1) % 20 == 0 or fi + 1 == len(cams["frames"]):
            print(f"  {fi + 1}/{len(cams['frames'])}  elapsed={time.time() - t0:.0f}s")

    counts_cpu = counts.cpu()
    c_obs = (obs_sum / counts.clamp(min=1).unsqueeze(1)).cpu()  # (N, 3) linear radiance
    torch.save(c_obs.contiguous(), mat_dir / "c_obs.pt")

    # Lambertian expected: linearise rgb2x's albedo + irradiance, multiply.
    albedo_srgb = torch.load(mat_dir / "albedo.pt").float()
    irrad_srgb = torch.load(mat_dir / "irradiance.pt").float()
    albedo_lin = srgb_to_linear_t(albedo_srgb.clamp(0, 1))
    irrad_lin = srgb_to_linear_t(irrad_srgb.clamp(0, 1))
    c_exp = albedo_lin * irrad_lin

    has_obs = counts_cpu > 0
    sat_frac = (sat_counts.cpu() / counts_cpu.clamp(min=1))
    # saved so --min-sat-frac can be swept without re-running the view loop
    torch.save(sat_frac.contiguous(), mat_dir / "sat_frac.pt")

    if args.mode == "saturation":
        # Score = how reliably blown out, not how bright: after LDR clipping
        # every emitter reads exactly 1.0, so a brightness percentile picks
        # the threshold AT the clip value and selects nothing.
        thr = float(args.min_sat_frac)
        base = has_obs & (counts_cpu >= args.min_views)
        mask = (sat_frac > thr) & base
        # Too FEW is as fatal as none: DBSCAN needs min_samples per cluster, so
        # a handful of survivors yields zero clusters just like an empty mask.
        if int(mask.sum()) < args.min_emitters:
            # Not every capture clips. Replica/office1 peaks at sat_frac 0.875 —
            # nothing is blown out in 99% of its views — so a fixed threshold
            # returns an empty set and DBSCAN downstream dies on 0 samples.
            # Step down, then fall back to the brightest observed Gaussians,
            # which is the best available proxy when nothing saturates at all.
            for t in (0.9, 0.7, 0.5, 0.3):
                if t >= thr:
                    continue
                mask = (sat_frac > t) & base
                if int(mask.sum()) >= args.min_emitters:
                    thr = t
                    print(f"  no Gaussian saturates above {args.min_sat_frac}; "
                          f"stepped down to {t} -> {int(mask.sum()):,}")
                    break
            if int(mask.sum()) < args.min_emitters:
                mag = c_obs.max(dim=1).values.clone()
                mag[~base] = -1.0
                k = min(args.min_emitters * 10, int(base.sum()))
                cut = float(mag.topk(k).values[-1]) if k > 0 else 1e9
                mask = (mag >= cut) & base
                thr = cut
                print(f"  nothing saturates at all; falling back to the "
                      f"brightest {int(mask.sum()):,} observed Gaussians "
                      f"(radiance >= {cut:.3f})")
        # keep the observed chromaticity, weight it by how often it saturates
        emission = c_obs * sat_frac.unsqueeze(1)
        emission_mag = emission.max(dim=1).values
    else:
        emission = (c_obs - c_exp).clamp(min=0)  # linear-domain residual
        emission_mag = emission.max(dim=1).values
        if args.threshold is None:
            thr = float(np.percentile(emission_mag[has_obs].numpy(), args.pct))
        else:
            thr = float(args.threshold)
        mask = (emission_mag > thr) & has_obs
    emission = emission * mask.unsqueeze(1)

    torch.save(emission.contiguous(), mat_dir / "emission.pt")
    torch.save(mask.contiguous(), mat_dir / "emitter_mask.pt")

    stats = {
        "mode": args.mode,
        "threshold": thr,
        "sat_level": args.sat_level,
        "n_saturated_any": int(((sat_frac > 0) & has_obs).sum().item()),
        "auto_percentile": None if args.threshold is not None else args.pct,
        "n_total": int(N),
        "n_observed": int(has_obs.sum().item()),
        "n_emitter": int(mask.sum().item()),
        "emission_mean_per_channel_at_emitters":
            emission[mask].mean(dim=0).tolist() if mask.any() else [0.0, 0.0, 0.0],
        "emission_max_per_channel_at_emitters":
            emission[mask].max(dim=0).values.tolist() if mask.any() else [0.0, 0.0, 0.0],
        "c_obs_max": c_obs.max(dim=0).values.tolist(),
        "c_exp_max": c_exp.max(dim=0).values.tolist(),
    }
    with open(mat_dir / "emitter_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nThreshold (auto P{args.pct}): {thr:.3f}" if args.threshold is None
          else f"\nThreshold (manual): {thr:.3f}")
    print(f"  Emitter Gaussians: {stats['n_emitter']:,} / {stats['n_observed']:,} observed")
    print(f"  Wrote c_obs.pt, emission.pt, emitter_mask.pt, emitter_stats.json")


if __name__ == "__main__":
    main()
