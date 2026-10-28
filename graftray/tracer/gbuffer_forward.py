"""Deferred (G-buffer) forward for the area-light fit -- the same estimator the
per-Gaussian forward runs, but with the shading moved behind the rasteriser.

Why the fit needs this and not just the pictures:

  the fit's forward     shade all 2M Gaussians against m light samples, splat
                        the resulting colour. A pixel covered by twenty
                        overlapping splats blends twenty independently-noisy
                        Cook-Torrance results, and the sRGB curve has already
                        been applied per-Gaussian before a linear operator
                        (the alpha blend) runs on it.
  the delivery renderer gs_deferred_pt: composite the G-buffer first, shade the
                        resolved surface once per pixel, tonemap last.

Fitting through the first and rendering through the second means the optimiser
spends its parameters compensating a forward-model gap: on view 50 of the
bedroom the two renders of the SAME fitted light agree only to 18.5 dB, which
is worse than either one's agreement with the ground truth. This module makes
the fit's forward the second one.

The cost argument is the same trade in reverse. Materials, normals and Gaussian
geometry are all FROZEN during a light fit, so albedo / normal / roughness /
metallic / alpha / depth are CONSTANT per view: the G-buffer is built once,
cached (fp16, host RAM), and every optimiser step only re-shades ~640k resolved
pixels instead of ~2M Gaussians x m samples. The light parameters still enter
differentiably -- through the NEE sample positions, their radiance, and the
soft shadow transmittance traced from the resolved surface points.

Standalone use (render a fitted light through this forward):

    python -m graftray.tracer.gbuffer_forward --ply <scene.ply> --dataset <dir> \\
        --materials-dir <mats> --light <fit>/light.json \\
        --emitter-pt <emission.pt> --views 50 100 --samples 64 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from graftray.composite.insert_object_sweep import shade_point_light_pbr            # noqa: E402

R2_MIN = 0.35 ** 2          # instant-radiosity clamp, as in the fit


def build_gbuffer(means, quats, scales, opacities, packed, w2c, K, W, H,
                  metallic_max=1.0, near_plane=0.01):
    """One rasterisation pass -> resolved per-pixel surface.

    `packed` is (N, 8): albedo(3) | normal(3) | roughness(1) | metallic(1).
    Material channels are alpha-composited and then divided by alpha, which is
    what "resolve the surface first" means; the expected depth is reprojected
    to a world position so the shading and the shadow rays start from a real
    point in the scene rather than from a Gaussian centre.

    Returns flat (P,) / (P, C) tensors with P = H * W.
    """
    out, alphas, _ = rasterization(
        means=means, quats=quats, scales=scales, opacities=opacities,
        colors=packed, viewmats=w2c[None], Ks=K, width=W, height=H,
        sh_degree=None, near_plane=near_plane, render_mode="RGB+ED")
    out = out[0]
    a = alphas[0] if alphas.dim() == 4 else alphas[0].unsqueeze(-1)
    inv_a = 1.0 / a.clamp_min(1e-6)

    alb = (out[..., 0:3] * inv_a).clamp(0, 1)
    nrm = out[..., 3:6] * inv_a
    nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    rgh = (out[..., 6:7] * inv_a).clamp(0.02, 1.0)
    met = (out[..., 7:8] * inv_a).clamp(0.0, metallic_max)
    depth = out[..., -1]

    fx, fy = K[0, 0, 0], K[0, 1, 1]
    cx, cy = K[0, 0, 2], K[0, 1, 2]
    c2w = torch.linalg.inv(w2c)
    ys, xs = torch.meshgrid(torch.arange(H, device=means.device, dtype=torch.float32),
                            torch.arange(W, device=means.device, dtype=torch.float32),
                            indexing="ij")
    dir_cam = torch.stack([(xs + 0.5 - cx) / fx, (ys + 0.5 - cy) / fy,
                           torch.ones_like(depth)], dim=-1)
    pos = (dir_cam * depth.unsqueeze(-1)) @ c2w[:3, :3].T + c2w[:3, 3]

    return {"pos": pos.reshape(-1, 3), "nrm": nrm.reshape(-1, 3),
            "alb": alb.reshape(-1, 3), "rgh": rgh.reshape(-1),
            "met": met.reshape(-1), "alpha": a.reshape(-1),
            "cam": c2w[:3, 3], "HW": (H, W)}


class GBufferCache:
    """Per-view G-buffers, built once and kept in host RAM as fp16.

    Legitimate only because the light fit freezes materials and geometry --
    if either were learnable the buffer would have to be rebuilt (and kept in
    the graph) every step.
    """

    CH = ("pos", "nrm", "alb", "rgh", "met", "alpha")

    def __init__(self, means, quats, scales, opacities, albedo, normals,
                 rough, metal, w2cs, K, W, H, metallic_max=1.0,
                 store="cpu", verbose=True):
        self.means, self.quats, self.scales, self.opa = means, quats, scales, opacities
        self.packed = torch.cat([albedo, normals, rough[:, None], metal[:, None]],
                                dim=1).contiguous()
        self.w2cs, self.K, self.W, self.H = w2cs, K, W, H
        self.metallic_max = metallic_max
        self.store = store
        self.verbose = verbose
        self._cache = {}
        self._t_build = 0.0

    def _build(self, v):
        w2c = self.w2cs[v]
        if not torch.is_tensor(w2c):
            w2c = torch.from_numpy(np.asarray(w2c, np.float32)).to(self.means.device)
        with torch.no_grad():
            buf = build_gbuffer(self.means, self.quats, self.scales, self.opa,
                                self.packed, w2c, self.K, self.W, self.H,
                                self.metallic_max)
        return {k: (buf[k].half().to(self.store) if k in self.CH else buf[k])
                for k in buf}

    def get(self, v):
        """(dict) G-buffer for view v, float32 on the compute device."""
        v = int(v)
        if v not in self._cache:
            t0 = time.time()
            self._cache[v] = self._build(v)
            self._t_build += time.time() - t0
        b = self._cache[v]
        dev = self.means.device
        out = {k: b[k].to(dev, torch.float32, non_blocking=True) for k in self.CH}
        out["cam"] = b["cam"].to(dev)
        out["HW"] = b["HW"]
        return out

    def prebuild(self, views):
        for i, v in enumerate(views):
            self.get(v)
            if self.verbose and (i + 1) % 50 == 0:
                print(f"  G-buffer {i+1}/{len(views)} views  "
                      f"({self._t_build:.0f}s, {self.nbytes()/2**30:.2f} GiB)")
        if self.verbose:
            print(f"G-buffer cache: {len(self._cache)} views, "
                  f"{self.nbytes()/2**30:.2f} GiB fp16 on {self.store}, "
                  f"built in {self._t_build:.0f}s")

    def nbytes(self):
        return sum(b[k].numel() * b[k].element_size()
                   for b in self._cache.values() for k in self.CH)


def shade_gbuffer(buf, sample_sets, gi_irr=None, gain=None, idx=None):
    """Direct NEE + optional diffuse GI on the resolved surface.

    `sample_sets` is a list of dicts with
        pts (m, 3) or (m, P, 3)   light sample positions  [differentiable]
        I   (m, 3) or (3,)        radiance * area / m     [differentiable]
        n   (3,)                  light normal            [differentiable]
        vis (m, P)                soft transmittance      [differentiable]
    `idx` optionally restricts the shading to a subset of pixels (the light
    gradient is an expectation over pixels, so a random subset is an unbiased
    -- and much cheaper -- estimator of the image loss).

    Returns linear radiance, (P, 3), NOT yet multiplied by alpha.
    """
    pos, nrm, alb = buf["pos"], buf["nrm"], buf["alb"]
    rgh, met, cam = buf["rgh"], buf["met"], buf["cam"]
    if idx is not None:
        pos, nrm, alb, rgh, met = pos[idx], nrm[idx], alb[idx], rgh[idx], met[idx]

    L = torch.zeros_like(alb)
    for ss in sample_sets:
        pts, I, vis = ss["pts"], ss["I"], ss["vis"]
        m = pts.shape[0]
        for j in range(m):
            p_j = pts[j] if pts.dim() == 2 else (pts[j][idx] if idx is not None else pts[j])
            I_j = I if I.dim() == 1 else I[j]
            v_j = vis[j] if idx is None else vis[j][idx]
            L = L + shade_point_light_pbr(
                pos, nrm, alb, rgh, met, cam, p_j, I_j, 1.0,
                r2_min=R2_MIN, light_normal=ss["n"]) * v_j.unsqueeze(-1)

    if gi_irr is not None:
        g = gi_irr if idx is None else gi_irr[idx]
        if gain is not None:
            g = g * gain
        L = L + g * alb * (1.0 - met).unsqueeze(-1)
    return L


def splat_channel(cache: GBufferCache, v, colors):
    """Alpha-composite a per-Gaussian quantity into the cached view's pixels.

    Used for the live-bounce irradiance, which is the one term that still lives
    per-Gaussian: it is a *surface quantity*, so it is divided by alpha to
    resolve it, exactly like the material channels.
    """
    w2c = cache.w2cs[v]
    if not torch.is_tensor(w2c):
        w2c = torch.from_numpy(np.asarray(w2c, np.float32)).to(cache.means.device)
    out, alphas, _ = rasterization(
        means=cache.means, quats=cache.quats, scales=cache.scales,
        opacities=cache.opa, colors=colors.contiguous(), viewmats=w2c[None],
        Ks=cache.K, width=cache.W, height=cache.H, sh_degree=None,
        near_plane=0.01, render_mode="RGB")
    a = alphas[0] if alphas.dim() == 4 else alphas[0].unsqueeze(-1)
    return (out[0] / a.clamp_min(1e-6)).reshape(-1, colors.shape[1])


# ---------------------------------------------------------------- standalone

def _load_scene(args):
    from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat
    from graftray.tracer.relight_moving_light import srgb_to_linear
    dev = "cuda"
    mat_dir = Path(args.materials_dir)
    xyz, quats, scales, opacity, colors_sh, _ = load_ply_gsplat(args.ply)
    npath = Path(args.normals_pt) if args.normals_pt else mat_dir / "normal_world.pt"
    normals = torch.load(npath, weights_only=False).float().to(dev)
    albedo = srgb_to_linear(torch.load(mat_dir / "albedo.pt", weights_only=False)
                            .float().clamp(0, 1)).to(dev)
    rough = torch.load(mat_dir / "roughness.pt", weights_only=False) \
        .float().mean(dim=1).clamp(0.02, 1.0).to(dev)
    metal = torch.load(mat_dir / "metallic.pt", weights_only=False) \
        .float().mean(dim=1).clamp(0.0, args.metallic_max).to(dev)
    return xyz, quats, scales, opacity, colors_sh, normals, albedo, rough, metal


def _shadow_opacity(xyz, opacity, colors_sh, lights, args):
    """Emitter mask + bright window slab made transparent, as the fit builds it."""
    opa = opacity.copy()
    if args.emitter_pt:
        em = torch.load(args.emitter_pt, weights_only=False).float()
        opa[(em.max(dim=1).values > 0).numpy()] = 0.0
    dc_lum = np.clip(0.5 + 0.28209479 * np.asarray(colors_sh)[:, 0, :], 0, 1).mean(axis=1)
    slab = np.zeros(xyz.shape[0], bool)
    for L in lights:
        u = np.asarray(L["u"], np.float32); u /= np.linalg.norm(u) + 1e-9
        v = np.asarray(L["v"], np.float32); v /= np.linalg.norm(v) + 1e-9
        n = np.asarray(L["normal"], np.float32); n /= np.linalg.norm(n) + 1e-9
        d = xyz - np.asarray(L["center"], np.float32)
        slab |= (np.abs(d @ u) <= L["half_size"][0] * args.slab_margin) \
            & (np.abs(d @ v) <= L["half_size"][1] * args.slab_margin) \
            & (np.abs(d @ n) <= 0.15)
    slab &= (dc_lum >= args.slab_keep_dark)
    opa[slab] = 0.0
    print(f"occlusion: emitters + {int(slab.sum()):,} slab gaussians transparent")
    return opa


def main():
    from PIL import Image
    from graftray.tracer.relight_moving_light import linear_to_srgb
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", required=True)
    ap.add_argument("--normals-pt", default=None)
    ap.add_argument("--light", required=True)
    ap.add_argument("--emitter-pt", default=None)
    ap.add_argument("--views", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--samples", type=int, default=64,
                    help="NEE samples per light for the PRIMARY (per-pixel) term")
    ap.add_argument("--gi-samples", type=int, default=16,
                    help="NEE samples per light for the per-Gaussian live-bounce "
                         "source (indirect is low-frequency; it does not need "
                         "the primary's sample count)")
    ap.add_argument("--live-bounce", type=int, default=16)
    ap.add_argument("--live-bounce-depth", type=int, default=2)
    ap.add_argument("--metallic-max", type=float, default=0.05)
    ap.add_argument("--slab-margin", type=float, default=1.2)
    ap.add_argument("--slab-keep-dark", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = "cuda"
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    xyz, quats, scales, opacity, colors_sh, normals, albedo, rough, metal = _load_scene(args)
    means_t = torch.from_numpy(xyz).to(dev)
    quats_t = torch.from_numpy(quats).to(dev)
    scales_t = torch.from_numpy(scales).to(dev)
    opa_t = torch.from_numpy(opacity).to(dev)

    spec = json.load(open(args.light))
    lights = spec["free_param"]["per_light"]
    gain = torch.tensor(spec.get("indirect_scale") or [1.0, 1.0, 1.0],
                        dtype=torch.float32, device=dev)
    print(f"{len(lights)} fitted light(s); indirect_scale={spec.get('indirect_scale')}")

    opa_np = _shadow_opacity(xyz, opacity, colors_sh, lights, args)
    from graftray.tracer.gs_path_tracer_bvh import GaussianOcclusion
    from graftray.tracer.soft_visibility import SoftVisibility
    occ = GaussianOcclusion(xyz, quats, scales, opa_np)
    soft_vis = SoftVisibility(occ, means_t, scales_t,
                              torch.from_numpy(opa_np).to(dev))

    lb = None
    if args.live_bounce > 0:
        from graftray.tracer.gs_live_bounce import LiveBounce
        lb = LiveBounce(xyz, quats, scales, opacity,
                        normals.detach().cpu().numpy(), samples=args.live_bounce)

    cj = json.load(open(Path(args.dataset) / "cameras.json"))
    it = cj["intrinsics"]
    W, H = int(it["w"]), int(it["h"])
    K = torch.tensor([[it["fx"], 0, it["cx"]], [0, it["fy"], it["cy"]], [0, 0, 1.0]],
                     dtype=torch.float32, device=dev)[None]
    w2cs = [np.asarray(f["w2c"], np.float32) for f in cj["frames"]]

    cache = GBufferCache(means_t, quats_t, scales_t, opa_t, albedo, normals,
                         rough, metal, w2cs, K, W, H, args.metallic_max)

    def light_frames():
        out = []
        for L in lights:
            out.append({
                "c": torch.tensor(L["center"], dtype=torch.float32, device=dev),
                "u": torch.tensor(L["u"], dtype=torch.float32, device=dev),
                "v": torch.tensor(L["v"], dtype=torch.float32, device=dev),
                "n": torch.tensor(L["normal"], dtype=torch.float32, device=dev),
                "hs": L["half_size"],
                "Le": torch.tensor(L["radiance_rgb"], dtype=torch.float32, device=dev)})
        return out

    with torch.no_grad():
        LF = light_frames()

        def gi_irradiance(cam_pos):
            """Per-Gaussian live-bounce irradiance, from a per-Gaussian direct
            pass. This is the one term that cannot be deferred: the bounce
            gathers radiance from the Gaussians themselves, not from pixels.
            It is low-frequency, so it runs at a fraction of the primary's
            sample count."""
            src = torch.zeros_like(albedo)
            Mg = args.gi_samples
            for Lf in LF:
                ab = torch.rand(Mg, 2, device=dev) * 2 - 1
                pts = Lf["c"][None] + ab[:, 0:1] * Lf["hs"][0] * Lf["u"][None] \
                    + ab[:, 1:2] * Lf["hs"][1] * Lf["v"][None]
                I = Lf["Le"] * (4.0 * Lf["hs"][0] * Lf["hs"][1]) / Mg
                vis = soft_vis(means_t, pts)
                for j in range(Mg):
                    src = src + shade_point_light_pbr(
                        means_t, normals, albedo, rough, metal, cam_pos,
                        pts[j], I, 1.0, r2_min=R2_MIN,
                        light_normal=Lf["n"]) * vis[j].unsqueeze(-1)
            if args.live_bounce_depth > 1:
                refl = albedo * (1 - metal).unsqueeze(-1)
                src = lb.gather_multi(src, refl, depth=args.live_bounce_depth)
            return lb.gather(src)                       # (N,3)

        for vidx in args.views:
            t0 = time.time()
            buf = cache.get(vidx)
            M = args.samples
            sets = []
            for Lf in LF:
                ab = torch.rand(M, 2, device=dev) * 2 - 1
                pts = Lf["c"][None] + ab[:, 0:1] * Lf["hs"][0] * Lf["u"][None] \
                    + ab[:, 1:2] * Lf["hs"][1] * Lf["v"][None]
                vis = soft_vis(buf["pos"], pts)         # (M, P) from the SURFACE
                sets.append({"pts": pts, "vis": vis, "n": Lf["n"],
                             "I": Lf["Le"] * (4.0 * Lf["hs"][0] * Lf["hs"][1]) / M})
            gi_px = splat_channel(cache, vidx, gi_irradiance(buf["cam"])) \
                if lb is not None else None
            L = shade_gbuffer(buf, sets, gi_irr=gi_px, gain=gain)
            L = L * buf["alpha"].unsqueeze(-1)          # partial coverage
            img = linear_to_srgb(L.reshape(H, W, 3).clamp(0, None)).clamp(0, 1)
            arr = (img.cpu().numpy() * 255).astype(np.uint8)
            gt = np.asarray(Image.open(Path(args.dataset)
                                       / cj["frames"][vidx]["file_path"])
                            .convert("RGB").resize((W, H)))
            Image.fromarray(arr).save(out_dir / f"render_view{vidx:04d}.png")
            Image.fromarray(np.concatenate([gt, arr], 1)).save(
                out_dir / f"compare_view{vidx:04d}.png")
            mse = float(np.mean(((arr / 255.) - (gt / 255.)) ** 2))
            print(f"view {vidx}: deferred forward {M} samples/light in "
                  f"{time.time()-t0:.0f}s  PSNR {10*np.log10(1/max(mse,1e-12)):.2f} dB")


if __name__ == "__main__":
    main()
