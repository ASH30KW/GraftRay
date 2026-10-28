"""Fit per-Gaussian albedo through the path tracer, with the GT light.

The global-scale sweep established that the back-projected albedo is uniformly
too dark: the loss prefers gamma = 1.199 against the ground truth's own ratio
of 1.21, which is the estimator having folded indirect light into irradiance.
A single scalar cannot fix the rest, because the albedo also rasterises to only
60% of the ground truth's spatial structure -- that part is per-Gaussian.

The update exploits the fact that radiance is MULTILINEAR in albedo: a path's
contribution is a product of the albedos it visited, so scaling one Gaussian's
albedo scales every path through it proportionally. That makes a multiplicative
update the natural one --

    rho_i  <-  rho_i * mean(GT / render) over the pixels that resolved to i

-- damped by an exponent, and it needs no autodiff: the tracer already knows
which Gaussian each camera ray resolved to, and now reports it.

The approximation is that a pixel's whole residual is charged to its FIRST hit,
when part of it belongs to the albedos further along the path. Indirect is 28%
of the signal here, and iterating absorbs most of the rest -- it is a Jacobi
sweep, not an exact gradient step. Held-out views are scored so the difference
between fitting and overfitting stays visible (--holdout-every to score them
less often once the trend is clear).

One iteration costs two launches per training view -- the render that the ratio
is measured from, and the replay that votes -- plus the held-out views. The
train PSNR is read off the SAME render the ratio comes from, so reporting it is
free; --fresh-sweep-render restores the older behaviour of drawing an
independent render for the ratio, at one extra launch per view.

Shadow rays default to a 1 mm offset rather than the renderer's 30 mm, because
at 30 mm they leak 18.6% into the direct light and the fit would silently
absorb that into the materials -- the sweep saw it, preferring gamma 1.156
instead of 1.199.

Usage:
    python -m graftray.legacy.fit_albedo_pergaussian --ply <ply> --dataset <dir> \\
        --materials-dir <mats> --light <gt_light.json> \\
        --views 50 100 150 200 --holdout 25 125 --iters 20 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.tracer.gs_path_tracer_bvh import gaussian_aabbs                    # noqa: E402
from graftray.tracer.gs_pt_render import pt_kernel, rect_records                 # noqa: E402
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat                 # noqa: E402
from graftray.tracer.relight_moving_light import srgb_to_linear                  # noqa: E402

DEV = "cuda:0"


def to_srgb(x):
    return np.where(x <= 0.0031308, x * 12.92,
                    1.055 * np.clip(x, 0, None) ** (1 / 2.4) - 0.055)


class Scene:
    """Everything the tracer needs, built once; only albedo changes."""

    def __init__(self, args):
        xyz, quats, scales, opacity, colors_sh, _ = load_ply_gsplat(args.ply)
        md = Path(args.materials_dir)
        nrm = torch.load(md / "normal_world.pt", weights_only=False).float().numpy()
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-8)
        self.alb0 = srgb_to_linear(torch.load(md / "albedo.pt", weights_only=False)
                                   .float().clamp(0, 1)).numpy()
        rough = torch.load(md / "roughness.pt", weights_only=False).float() \
            .mean(1).clamp(0.02, 1.0).numpy()
        metal = torch.load(md / "metallic.pt", weights_only=False).float() \
            .mean(1).clamp(0, args.metallic_max).numpy()
        self.recs = rect_records(args.light)
        self.n = len(xyz)

        opa = opacity.reshape(-1).copy()
        if args.emitter_pt:
            em = torch.load(args.emitter_pt, weights_only=False).float()
            opa[(em.max(dim=1).values > 0).numpy()] = 0.0
        dc = (torch.from_numpy(colors_sh[:, 0, :].astype(np.float32))
              * 0.2820948 + 0.5).clamp(0, 1).mean(1).numpy()
        cleared = np.zeros(self.n, bool)
        for r in self.recs:
            w = r["w"]
            c = np.asarray(w["center"], np.float32)
            u = np.asarray(w["u"], np.float32)
            vv = np.asarray(w["v"], np.float32)
            nn = np.asarray(w["normal"], np.float32); nn /= np.linalg.norm(nn) + 1e-9
            d = xyz - c
            cleared |= ((np.abs(d @ u) <= w["half_size"][0])
                        & (np.abs(d @ vv) <= w["half_size"][1])
                        & (np.abs(d @ nn) <= args.clear_emitter_slab))
        cleared &= (dc >= 0.45)
        opa[cleared] = 0.0
        self.frozen = cleared | (opa < 1e-6)      # never update what cannot be seen

        self.A_np = dict(xyz=xyz, q=quats, sc=scales, op=opa, n=np.ascontiguousarray(nrm),
                         met=metal, rgh=rough)
        self.OX = None
        if args.backend == "optix":
            from graftray.tracer.optix_gs import setup as optix_setup
            self.OX = optix_setup(xyz, quats, scales, opa, nrm, self.alb0, metal, rough)
            self.ox_rects = [torch.from_numpy(np.stack([np.asarray(r["w"][k], np.float32)
                                                        for r in self.recs])).cuda()
                             for k in ("center", "u", "v", "normal", "half_size")]
            self.ox_rects.append(torch.from_numpy(
                np.stack([r["L"] for r in self.recs]).astype(np.float32)).cuda())
            self.ox_A = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).cuda()
                         for k, v in self.A_np.items()}
            return
        lo, up = gaussian_aabbs(xyz, quats, scales, sigma=3.0)
        self.bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device=DEV),
                          wp.array(up, dtype=wp.vec3, device=DEV))
        self.A = dict(
            xyz=wp.array(xyz, dtype=wp.vec3, device=DEV),
            q=wp.array(quats, dtype=wp.vec4, device=DEV),
            sc=wp.array(scales, dtype=wp.vec3, device=DEV),
            op=wp.array(opa, dtype=wp.float32, device=DEV),
            n=wp.array(np.ascontiguousarray(nrm), dtype=wp.vec3, device=DEV),
            met=wp.array(metal, dtype=wp.float32, device=DEV),
            rgh=wp.array(rough, dtype=wp.float32, device=DEV),
            alb=wp.array(np.ascontiguousarray(self.alb0), dtype=wp.vec3, device=DEV))
        self.O = (wp.zeros(3, dtype=wp.int32, device=DEV),
                  wp.zeros(1, dtype=wp.vec3, device=DEV),
                  wp.zeros(1, dtype=wp.vec3, device=DEV),
                  wp.zeros(1, dtype=wp.float32, device=DEV),
                  wp.zeros(1, dtype=wp.float32, device=DEV))
        self.omesh = wp.Mesh(wp.zeros(3, dtype=wp.vec3, device=DEV),
                             wp.array(np.arange(3, dtype=np.int32),
                                      dtype=wp.int32, device=DEV))
        g = lambda k, d: wp.array(np.stack([np.asarray(r["w"][k], np.float32)
                                            for r in self.recs]), dtype=d, device=DEV)
        self.R = (g("center", wp.vec3), g("u", wp.vec3), g("v", wp.vec3),
                  g("normal", wp.vec3), g("half_size", wp.vec2),
                  wp.array(np.stack([r["L"] for r in self.recs]),
                           dtype=wp.vec3, device=DEV))

    def set_albedo(self, a):
        a = np.ascontiguousarray(a.clip(0.0, 1.0).astype(np.float32))
        if self.OX is not None:
            # set_gaussians takes every array; the others are already on the GPU
            f = lambda k: self.ox_A[k]
            self.OX.set_gaussians(f("xyz"), f("q"), f("sc"), f("op"), f("n"),
                                  torch.from_numpy(a).cuda(), f("met"), f("rgh"))
            return
        self.A["alb"].assign(a)

    def zeros_acc(self):
        """(acc_num, acc_den) for one Jacobi sweep, on whichever backend."""
        if self.OX is not None:
            return (torch.zeros(self.n, 3, device=DEV), torch.zeros(self.n, device=DEV))
        return (wp.zeros(self.n, dtype=wp.vec3, device=DEV),
                wp.zeros(self.n, dtype=wp.float32, device=DEV))

    @staticmethod
    def to_numpy(a):
        return a.cpu().numpy() if torch.is_tensor(a) else a.numpy()

    def render(self, c2w, R, fx, fy, cx, cy, spp, args, seed, want_idx,
               replay=None):
        """replay = (ratio_img (R*R,3) float32, acc_num, acc_den) to re-trace
        the same paths and vote; None for a plain render."""
        if self.OX is not None:
            buf = torch.zeros(R * R, 3, device=DEV)
            idx = (torch.full((R * R,), -1, dtype=torch.int32, device=DEV) if want_idx
                   else torch.zeros(0, dtype=torch.int32, device=DEV))
            if replay is None:
                r_img = torch.zeros(0, 3, device=DEV)
                a_num = torch.zeros(0, 3, device=DEV)
                a_den = torch.zeros(0, device=DEV)
            else:
                r_img = torch.from_numpy(np.ascontiguousarray(replay[0])).cuda()
                a_num, a_den = replay[1], replay[2]
            c = lambda i: torch.from_numpy(c2w[:3, i].copy())
            self.OX.render(c(3), c(0), c(1), c(2), float(fx), float(fy), float(cx), float(cy),
                           R, R, *self.ox_rects, spp, args.max_depth, args.rr_start,
                           float(args.shadow_eps), 0, 0, seed, 0.0,
                           buf, idx, r_img, a_num, a_den, args.spp_chunk)
            torch.cuda.synchronize()
            return (buf.cpu().numpy().reshape(R, R, 3),
                    idx.cpu().numpy().reshape(R, R) if want_idx else None)
        buf = wp.zeros(R * R, dtype=wp.vec3, device=DEV)
        idx = wp.full(R * R, -1, dtype=wp.int32, device=DEV) if want_idx \
            else wp.zeros(0, dtype=wp.int32, device=DEV)
        if replay is None:
            r_img = wp.zeros(0, dtype=wp.vec3, device=DEV)
            a_num = wp.zeros(0, dtype=wp.vec3, device=DEV)
            a_den = wp.zeros(0, dtype=wp.float32, device=DEV)
        else:
            r_img = wp.array(np.ascontiguousarray(replay[0]), dtype=wp.vec3, device=DEV)
            a_num, a_den = replay[1], replay[2]
        wp.launch(pt_kernel, dim=R * R * spp, inputs=[
            self.bvh.id, self.A["xyz"], self.A["q"], self.A["sc"], self.A["op"],
            self.A["n"], self.A["alb"], 0, self.omesh.id, *self.O,
            self.A["met"], self.A["rgh"],
            wp.vec3(*c2w[:3, 3].tolist()), wp.vec3(*c2w[:3, 0].tolist()),
            wp.vec3(*c2w[:3, 1].tolist()), wp.vec3(*c2w[:3, 2].tolist()),
            wp.float32(fx), wp.float32(fy), wp.float32(cx), wp.float32(cy), R,
            len(self.recs), *self.R, spp, args.max_depth, args.rr_start,
            wp.float32(args.shadow_eps), seed, wp.float32(0.05), wp.float32(0.0),
            buf, idx, r_img, a_num, a_den], device=DEV)
        wp.synchronize()
        return (buf.numpy().reshape(R, R, 3),
                idx.numpy().reshape(R, R) if want_idx else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", required=True)
    ap.add_argument("--light", required=True)
    ap.add_argument("--emitter-pt", default=None)
    ap.add_argument("--views", type=int, nargs="+", default=[50, 100, 150, 200])
    ap.add_argument("--holdout", type=int, nargs="+", default=[25, 125])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--res", type=int, default=320)
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--damping", type=float, default=0.5,
                    help="rho <- rho * ratio**damping; below 1 keeps the Jacobi "
                         "sweep from overshooting when neighbouring gaussians "
                         "claim the same residual")
    ap.add_argument("--ratio-clip", type=float, default=2.0)
    ap.add_argument("--min-hits", type=int, default=4,
                    help="leave a gaussian alone until this many pixels resolved "
                         "to it; a single noisy pixel is not evidence")
    ap.add_argument("--init-scale", type=float, default=1.0)
    ap.add_argument("--shadow-eps", type=float, default=0.001)
    ap.add_argument("--max-depth", type=int, default=64)
    ap.add_argument("--rr-start", type=int, default=4)
    ap.add_argument("--clear-emitter-slab", type=float, default=0.15)
    ap.add_argument("--metallic-max", type=float, default=0.05)
    ap.add_argument("--gt-cloud", default=None,
                    help="only for reporting: distance to the true albedo")
    ap.add_argument("--backend", choices=["warp", "optix"], default="warp",
                    help="optix: hardware traversal (optix_gs/), same estimator")
    ap.add_argument("--spp-chunk", type=int, default=64)
    ap.add_argument("--holdout-every", type=int, default=1,
                    help="score the held-out views every N iterations (the first "
                         "and the last are always scored)")
    ap.add_argument("--holdout-spp", type=int, default=0,
                    help="samples for the held-out views, 0 = --spp. They only "
                         "produce a PSNR number, which is stable at fewer spp")
    ap.add_argument("--fresh-sweep-render", action="store_true",
                    help="draw an independent render for the ratio instead of "
                         "reusing the train pass (one extra launch per view)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    wp.init()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sc = Scene(args)
    cj = json.load(open(Path(args.dataset) / "cameras.json"))
    W0 = int(cj["intrinsics"]["w"])
    R = args.res
    s = R / W0
    fx, fy = cj["intrinsics"]["fx"] * s, cj["intrinsics"]["fy"] * s
    cx, cy = cj["intrinsics"]["cx"] * s, cj["intrinsics"]["cy"] * s

    def load_gt(v):
        g = np.asarray(Image.open(Path(args.dataset) / cj["frames"][v]["file_path"])
                       .convert("RGB").resize((R, R)), np.float32) / 255.0
        return g, ~(g.min(-1) > 0.98)          # windows clip to white, drop them

    GT = {v: load_gt(v) for v in list(args.views) + list(args.holdout)}
    C2W = {v: np.array(cj["frames"][v]["c2w"], np.float32)
           for v in GT}

    alb = sc.alb0.copy() * args.init_scale
    gt_alb = None
    if args.gt_cloud:
        from scipy.spatial import cKDTree
        gc = np.load(args.gt_cloud)
        d, i = cKDTree(gc["pos"]).query(sc.A_np["xyz"], k=1, workers=-1)
        gt_alb = np.where((d < 0.05)[:, None], gc["albedo"][i], np.nan)

    def score(views, seed, spp=None, keep_linear=False):
        """PSNR over `views`. keep_linear also returns each view's LINEAR
        image and the seed it was drawn with, so the sweep can charge its
        residual to the very paths this render walked."""
        spp = spp or args.spp
        se, out_imgs, lin = [], {}, {}
        for v in views:
            img, _ = sc.render(C2W[v], R, fx, fy, cx, cy, spp, args,
                               seed + v, False)
            srgb = np.clip(to_srgb(img), 0, 1)
            g, m = GT[v]
            se.append(float(((srgb - g) ** 2)[m].mean()))
            out_imgs[v] = srgb
            if keep_linear:
                lin[v] = (img, seed + v)
        mse = float(np.mean(se))
        return mse, 10 * np.log10(1 / max(mse, 1e-12)), out_imgs, lin

    hist = []
    t0 = time.time()
    for it in range(args.iters + 1):
        sc.set_albedo(alb)
        tr_mse, tr_psnr, imgs, tr_lin = score(
            args.views, 1000 + it, keep_linear=not args.fresh_sweep_render)
        do_ho = (it % max(args.holdout_every, 1) == 0) or it == args.iters
        ho_psnr = np.nan
        if do_ho:
            _, ho_psnr, _, _ = score(args.holdout, 5000 + it,
                                     spp=args.holdout_spp or args.spp)
        err = np.nan
        if gt_alb is not None:
            ok = ~np.isnan(gt_alb[:, 0]) & ~sc.frozen
            err = float(np.abs(alb[ok] - gt_alb[ok]).mean())
        hist.append((it, tr_psnr, ho_psnr, float(alb[~sc.frozen].mean()), err))
        print(f"  iter {it:3d}  train {tr_psnr:6.3f} dB   "
              + (f"holdout {ho_psnr:6.3f} dB" if do_ho else "holdout      --   ")
              + f"   albedo mean {alb[~sc.frozen].mean():.4f}"
              + (f"   |rho-GT| {err:.4f}" if gt_alb is not None else ""))
        if it == args.iters:
            break

        # ---- one Jacobi sweep: charge each pixel's residual to its first hit ----
        a_num, a_den = sc.zeros_acc()
        for v in args.views:
            if args.fresh_sweep_render:
                seed = 2000 + it * 97 + v
                img, _ = sc.render(C2W[v], R, fx, fy, cx, cy, args.spp, args, seed, False)
            else:
                img, seed = tr_lin[v]      # the render the train PSNR was read from
            g, m = GT[v]
            # compare in LINEAR: albedo is a linear factor there, and the ratio
            # is what the multiplicative update wants
            gl = srgb_to_linear(torch.from_numpy(g)).numpy()
            ok = m & (img.min(-1) > 1e-4)
            ratio = np.ones_like(img)
            ratio[ok] = np.clip(gl[ok] / img[ok], 1.0 / args.ratio_clip, args.ratio_clip)
            ratio[~ok] = 0.0            # a zero vote is dropped by the count below
            # second launch, same seed: identical paths, every vertex votes
            sc.render(C2W[v], R, fx, fy, cx, cy, args.spp, args, seed, False,
                      replay=(ratio.reshape(-1, 3).astype(np.float32), a_num, a_den))
        num = sc.to_numpy(a_num).astype(np.float64)
        den = sc.to_numpy(a_den).astype(np.float64)
        seen = den >= args.min_hits
        upd = np.ones((sc.n, 3), np.float64)
        upd[seen] = (num[seen] / den[seen, None]) ** args.damping
        upd[sc.frozen] = 1.0
        alb = np.clip(alb * upd, 1e-4, 1.0).astype(np.float32)
        print(f"          updated {int((seen & ~sc.frozen).sum()):,} gaussians "
              f"({100*(seen & ~sc.frozen).mean():.1f}%), "
              f"median factor {np.median(upd[seen & ~sc.frozen]):.4f}")

    np.save(out / "albedo_fitted.npy", alb)
    np.save(out / "history.npy", np.array(hist, np.float64))
    print(f"\n{args.iters} iterations in {time.time()-t0:.0f}s")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = np.array(hist)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(h[:, 0], h[:, 1], "o-", label="train")
    ho = np.isfinite(h[:, 2])
    ax[0].plot(h[ho, 0], h[ho, 2], "s--", label="holdout")
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("PSNR (dB)")
    ax[0].set_title("per-Gaussian albedo fit, GT light")
    ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(h[:, 0], h[:, 3], "o-", color="tab:green")
    if gt_alb is not None:
        ok = ~np.isnan(gt_alb[:, 0]) & ~sc.frozen
        ax[1].axhline(gt_alb[ok].mean(), ls=":", color="k", label="ground truth")
        ax[1].legend()
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel("mean linear albedo")
    ax[1].set_title("albedo mean"); ax[1].grid(alpha=.3)
    if gt_alb is not None:
        ax[2].plot(h[:, 0], h[:, 4], "o-", color="tab:red")
        ax[2].set_xlabel("iteration"); ax[2].set_ylabel("mean |rho - rho_GT|")
        ax[2].set_title("distance to the true albedo"); ax[2].grid(alpha=.3)
    else:
        ax[2].axis("off")
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png", dpi=130)
    print("wrote", out / "loss_curve.png")


if __name__ == "__main__":
    main()
