"""Render from the GT AOV G-buffer: materials and geometry both ground truth.

The primary hit comes from aov_gbuffer (BaseCol / Roughness / Metallic /
Normal / Depth straight out of the dataset's own renders), so albedo, normals
and surface positions carry no reconstruction error at all. Transport is our
own code: NEE with analytic rectangle emitters, Cook-Torrance, shadow rays and
bounces traced against a scene proxy.

Two proxies are available for the rays that leave the first hit:

    --proxy gaussians   the reconstructed 3DGS scene (default). Shadows and
                        bounces then still carry reconstruction error, but
                        every direction is covered.
    --gt-cloud <npz>    with --proxy gaussians, take the bounce SOURCE materials
                        from the fused GT point cloud (aov_pointcloud) instead
                        of the reconstruction: geometry stays Gaussian (only it
                        answers arbitrary rays) while every material along the
                        transport path is ground truth.
    --proxy none        direct light only, no shadows -- an upper bound that
                        isolates the shading model itself.

Whatever gap remains against the dataset image is transport, not materials.

Usage:
    python -m graftray.tracer.aov_pt_render --gbuf <aov_gbuf> --light <gt_light.json> \\
        --dataset <dir> --ply <scene.ply> --views 50 100 --spp 64 --out <dir>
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.composite.insert_object_sweep import shade_point_light_pbr            # noqa: E402
from graftray.tracer.relight_moving_light import linear_to_srgb                  # noqa: E402

DEVICE = "cuda"


def rect_records(light_json):
    """Emitting rectangles with per-rect radiance."""
    d = json.load(open(light_json))
    gt_rad = d.get("radiance_rgb_linear")
    out = []
    for w in d["windows"]:
        hs = w["half_size"]
        L = (np.asarray(w["radiance_rgb"], np.float32) if w.get("radiance_rgb")
             else np.asarray(gt_rad, np.float32))
        out.append({"c": np.asarray(w["center"], np.float32),
                    "u": np.asarray(w["u"], np.float32),
                    "v": np.asarray(w["v"], np.float32),
                    "n": np.asarray(w["normal"], np.float32),
                    "hs": np.asarray(hs, np.float32),
                    "A": 4.0 * hs[0] * hs[1], "L": L})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gbuf", required=True, help="aov_gbuffer output dir")
    ap.add_argument("--light", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ply", default=None, help="3DGS proxy for shadows/bounces")
    ap.add_argument("--emitter-pt", default=None)
    ap.add_argument("--proxy", choices=["gaussians", "none"], default="gaussians")
    ap.add_argument("--gt-cloud", default=None,
                    help="fused GT point cloud (.npz) for the bounce materials")
    ap.add_argument("--views", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--spp", type=int, default=64,
                    help="NEE samples per light per pixel")
    ap.add_argument("--bounce", type=int, default=16,
                    help="live-bounce rays per Gaussian (0 = direct only)")
    ap.add_argument("--bounce-depth", type=int, default=4)
    ap.add_argument("--indirect-scale", type=float, nargs=3, default=None)
    ap.add_argument("--slab-margin", type=float, default=1.2)
    ap.add_argument("--slab-keep-dark", type=float, default=0.45)
    ap.add_argument("--denoise", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    gb = Path(args.gbuf)
    torch.manual_seed(args.seed)
    recs = rect_records(args.light)
    for r in recs:
        print(f"emitter c={r['c'].round(3).tolist()} hs={r['hs'].round(3).tolist()} "
              f"L_e={r['L'].round(2).tolist()}")

    soft_vis = lb = None
    albedo_g = metal_g = None
    if args.proxy == "gaussians":
        from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat
        from graftray.tracer.gs_path_tracer_bvh import GaussianOcclusion
        from graftray.tracer.soft_visibility import SoftVisibility
        from graftray.tracer.gs_live_bounce import LiveBounce
        from graftray.tracer.relight_moving_light import srgb_to_linear
        xyz, quats, scales, opacity, colors_sh, _ = load_ply_gsplat(args.ply)
        mat_dir = Path(args.ply).parent.parent / "02_image_2rgbx" / "median_mdepth_ceilfix"
        opa = opacity.copy()
        if args.emitter_pt:
            em = torch.load(args.emitter_pt, weights_only=False).float()
            opa[(em.max(dim=1).values > 0).numpy()] = 0.0
        # clear the bright window slab so the emitters are not occluded
        dc = np.clip(0.5 + 0.28209479 * np.asarray(colors_sh)[:, 0, :], 0, 1).mean(1)
        slab = np.zeros(xyz.shape[0], bool)
        for r in recs:
            u = r["u"] / np.linalg.norm(r["u"])
            v = r["v"] / np.linalg.norm(r["v"])
            n = r["n"] / np.linalg.norm(r["n"])
            d = xyz - r["c"]
            slab |= (np.abs(d @ u) <= r["hs"][0] * args.slab_margin) \
                & (np.abs(d @ v) <= r["hs"][1] * args.slab_margin) \
                & (np.abs(d @ n) <= 0.15)
        opa[slab & (dc >= args.slab_keep_dark)] = 0.0
        occ = GaussianOcclusion(xyz, quats, scales, opa)
        means = torch.from_numpy(xyz).to(DEVICE)
        soft_vis = SoftVisibility(occ, means,
                                  torch.from_numpy(scales).to(DEVICE),
                                  torch.from_numpy(opa).to(DEVICE))
        if args.bounce > 0:
            nrm_g = torch.load(mat_dir / "normal_world.pt", weights_only=False).float()
            nrm_g = (nrm_g / nrm_g.norm(dim=1, keepdim=True).clamp_min(1e-8))
            albedo_g = srgb_to_linear(torch.load(mat_dir / "albedo.pt",
                                                 weights_only=False).float()
                                      .clamp(0, 1)).to(DEVICE)
            metal_g = torch.load(mat_dir / "metallic.pt", weights_only=False) \
                .float().mean(1).clamp(0, 0.05).to(DEVICE)
            rough_g = torch.load(mat_dir / "roughness.pt", weights_only=False) \
                .float().mean(1).clamp(0.02, 1.0).to(DEVICE)
            if args.gt_cloud:
                # swap the proxy's estimated materials for the ground truth ones,
                # matched by nearest GT point. The Gaussians keep doing the ray
                # queries; only what they are made of changes.
                from scipy.spatial import cKDTree
                gc = np.load(args.gt_cloud)
                kd_gt = cKDTree(gc["pos"])
                dist, idx = kd_gt.query(xyz, k=1, workers=-1)
                valid = dist < 0.05
                albedo_g[torch.from_numpy(valid).to(DEVICE)] = torch.from_numpy(
                    gc["albedo"][idx[valid]]).to(DEVICE)
                rough_g[torch.from_numpy(valid).to(DEVICE)] = torch.from_numpy(
                    gc["roughness"][idx[valid]]).to(DEVICE).clamp(0.02, 1.0)
                metal_g[torch.from_numpy(valid).to(DEVICE)] = torch.from_numpy(
                    gc["metallic"][idx[valid]]).to(DEVICE).clamp(0, 1)
                # NOTE: normals are deliberately NOT replaced. LiveBounce traces
                # its rays around the normals it was built with and freezes the
                # hits; swapping the normals afterwards points every gaussian's
                # hemisphere somewhere else than the rays it actually owns, and
                # the indirect term collapses (the window wall went to 0.013).
                print(f"GT cloud: {gc['pos'].shape[0]:,} points, "
                      f"{100*valid.mean():.1f}% of gaussians matched within 5 cm "
                      f"(albedo {albedo_g[torch.from_numpy(valid).to(DEVICE)].mean():.3f})")
            lb = LiveBounce(xyz, quats, scales, opacity, nrm_g.numpy(),
                            samples=args.bounce)
            nrm_g = nrm_g.to(DEVICE)
        print(f"proxy: {xyz.shape[0]:,} gaussians "
              f"({int(slab.sum()):,} slab cleared)")

    cj = json.load(open(Path(args.dataset) / "cameras.json"))
    gain = torch.tensor(args.indirect_scale or [1.0, 1.0, 1.0],
                        dtype=torch.float32, device=DEVICE)

    for v in args.views:
        L = lambda n: torch.from_numpy(np.load(gb / f"{n}_view{v:04d}.npy")).to(DEVICE)
        pos, nrm, alb = L("pos"), L("normal"), L("albedo")
        rgh, met, emit = L("roughness"), L("metallic"), L("emit")
        hit = torch.from_numpy(np.load(gb / f"hit_view{v:04d}.npy")).to(DEVICE)
        R = pos.shape[0]
        P = R * R
        cam = torch.tensor(np.array(cj["frames"][v]["c2w"], np.float32)[:3, 3],
                           device=DEVICE)
        pf, nf = pos.reshape(-1, 3), nrm.reshape(-1, 3)
        af, rf, mf = alb.reshape(-1, 3), rgh.reshape(-1), met.reshape(-1)

        t0 = time.time()
        with torch.no_grad():
            direct = torch.zeros(P, 3, device=DEVICE)
            for r in recs:
                c = torch.tensor(r["c"], device=DEVICE)
                u = torch.tensor(r["u"], device=DEVICE)
                vv = torch.tensor(r["v"], device=DEVICE)
                n = torch.tensor(r["n"], device=DEVICE)
                I = torch.tensor(r["L"] * r["A"] / args.spp, device=DEVICE)
                for j in range(args.spp):
                    ab = torch.rand(P, 2, device=DEVICE) * 2 - 1
                    q = c + ab[:, 0:1] * r["hs"][0] * u + ab[:, 1:2] * r["hs"][1] * vv
                    contrib = shade_point_light_pbr(pf, nf, af, rf, mf, cam,
                                                    q, I, 1.0, light_normal=n)
                    if soft_vis is not None:
                        contrib = contrib * soft_vis(pf, q[None])[0].unsqueeze(-1)
                    direct = direct + contrib
            img = direct.reshape(R, R, 3)

            if lb is not None:
                # bounce source: the Gaussian scene lit by the same lights
                src = torch.zeros_like(albedo_g)
                for r in recs:
                    c = torch.tensor(r["c"], device=DEVICE)
                    u = torch.tensor(r["u"], device=DEVICE)
                    vv = torch.tensor(r["v"], device=DEVICE)
                    n = torch.tensor(r["n"], device=DEVICE)
                    I = torch.tensor(r["L"] * r["A"] / 8, device=DEVICE)
                    ab = torch.rand(8, 2, device=DEVICE) * 2 - 1
                    pts = c + ab[:, 0:1] * r["hs"][0] * u + ab[:, 1:2] * r["hs"][1] * vv
                    vis = soft_vis(means, pts)
                    for j in range(8):
                        src = src + shade_point_light_pbr(
                            means, nrm_g, albedo_g, rough_g, metal_g, cam,
                            pts[j], I, 1.0, light_normal=n) * vis[j].unsqueeze(-1)
                if args.bounce_depth > 1:
                    refl = albedo_g * (1 - metal_g).unsqueeze(-1)
                    src = lb.gather_multi(src, refl, depth=args.bounce_depth)
                # gather the bounce AT THE PIXELS: nearest gaussian per pixel
                gi_g = gain * lb.gather(src)
                # the bounce lives on the Gaussians; carry it to the pixels by
                # looking up the Gaussian nearest each GT surface point. A
                # KD-tree keeps this exact -- a cdist over 260 k x 2 M would
                # need terabytes.
                if not hasattr(main, "_kd"):
                    from scipy.spatial import cKDTree
                    main._kd = cKDTree(means.cpu().numpy())
                _, nn = main._kd.query(pf.cpu().numpy(), k=1, workers=-1)
                gi_px = gi_g[torch.from_numpy(nn).to(DEVICE)] \
                    * af * (1 - mf).unsqueeze(-1)
                img = img + gi_px.reshape(R, R, 3)

            img = torch.where((emit > 1e-3).any(-1, keepdim=True), emit, img)
            img = torch.where(hit.unsqueeze(-1), img, torch.zeros_like(img))

        out = img.clamp_min(0).cpu().numpy()
        if args.denoise:
            import ctypes, oidn
            _d = oidn.NewDevice(); oidn.CommitDevice(_d)
            _lib = oidn.__lib_oidn
            _lib.oidnSetFilter1b.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                             ctypes.c_bool]
            o = np.zeros_like(out)
            f = oidn.NewFilter(_d, "RT")
            oidn.SetSharedFilterImage(f, "color", np.ascontiguousarray(out),
                                      oidn.FORMAT_FLOAT3, R, R)
            oidn.SetSharedFilterImage(f, "albedo",
                                      np.ascontiguousarray(alb.cpu().numpy()),
                                      oidn.FORMAT_FLOAT3, R, R)
            oidn.SetSharedFilterImage(f, "normal",
                                      np.ascontiguousarray(nrm.cpu().numpy()),
                                      oidn.FORMAT_FLOAT3, R, R)
            oidn.SetSharedFilterImage(f, "output", o, oidn.FORMAT_FLOAT3, R, R)
            _lib.oidnSetFilter1b(ctypes.c_void_p(f), b"hdr", True)
            oidn.CommitFilter(f); oidn.ExecuteFilter(f); oidn.ReleaseFilter(f)
            oidn.ReleaseDevice(_d)
            out = o

        arr = (linear_to_srgb(torch.from_numpy(out).clamp_min(0)).clamp(0, 1)
               .numpy() * 255).astype(np.uint8)
        gt = np.asarray(Image.open(Path(args.dataset)
                                   / cj["frames"][v]["file_path"])
                        .convert("RGB").resize((R, R)))
        Image.fromarray(arr).save(out_dir / f"render_view{v:04d}.png")
        Image.fromarray(np.concatenate([gt, arr], 1)).save(
            out_dir / f"compare_view{v:04d}.png")
        mse = float(np.mean(((arr / 255.) - (gt / 255.)) ** 2))
        print(f"view {v}: AOV-PT {args.spp} spp in {time.time()-t0:.0f}s   "
              f"PSNR {10*np.log10(1/max(mse,1e-12)):.2f} dB")


if __name__ == "__main__":
    main()
