"""Deferred (per-pixel) shading for the Gaussian room, plus supersampling.

The forward path shaded every Gaussian and splatted the resulting colour, so a
pixel covered by twenty overlapping splats got twenty independently-noisy
shading results blended together, and every nonlinearity in the BRDF had
already locked that noise in before the blend could average anything out. The
sRGB curve was applied per-Gaussian too, which makes the alpha blend -- a
linear operator -- run on gamma-compressed values, so overlaps and silhouettes
came out darker and off-hue.

Here the rasteriser carries a G-buffer instead of a colour: materials and
normals are alpha-composited first, the BRDF is evaluated once per pixel on the
resolved values, and the tonemap happens last. Compositing before shading is
itself the denoiser -- averaging twenty albedos and shading once is not the
same as shading twenty times and averaging, and the difference is exactly the
speckle on the walls.

Two channel classes, treated differently on purpose:

  radiance  already-outgoing light (direct, emission, mirror). Alpha
            compositing of radiance is exact, so these pass through untouched.
  material  albedo / normal / roughness / metallic / irradiance / specular
            cache. These are *quantities of a surface*, meaningless when
            summed over partial coverage, so they are divided by alpha to
            recover the resolved surface, shaded, then re-weighted by alpha.
"""
from __future__ import annotations

import numpy as np
import torch
from gsplat import rasterization

# name -> width. Order fixed here so pack/unpack cannot drift apart.
MATERIAL_CH = (("albedo", 3), ("normal", 3), ("rough", 1), ("metal", 1),
               ("gi", 3), ("spec0", 3), ("spec1", 3))
RADIANCE_CH = (("direct", 3),)


def scale_intrinsics(K: np.ndarray, s: int) -> np.ndarray:
    """Intrinsics for an s-times supersampled framebuffer."""
    if s == 1:
        return K
    Ks = K.astype(np.float64).copy()
    Ks[0, 0] *= s; Ks[1, 1] *= s; Ks[0, 2] *= s; Ks[1, 2] *= s
    return Ks


def downsample(img: torch.Tensor, s: int) -> torch.Tensor:
    """Gaussian-prefiltered downsample of an (H*s, W*s, C) buffer to (H, W, C).

    Was a plain box average. A box filter's frequency response has large side
    lobes, so sub-pixel detail -- the rattan chair's weave, the wood-grain
    stipple the 3DGS carries -- aliases through it and then CRAWLS when the
    camera pans (measured 9.4 px/frame in the tour, and the chair lit up as the
    brightest region of the inter-frame difference). A small Gaussian prefilter
    at sigma ~ 0.5*s kills the frequencies the s-fold decimation cannot
    represent before they fold back.
    """
    if s == 1:
        return img
    import torch.nn.functional as _F
    H, W, C = img.shape
    sigma = 0.5 * s
    r = max(1, int(2.0 * sigma + 0.5))
    k = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-(k ** 2) / (2 * sigma * sigma)); k /= k.sum()
    x = img.permute(2, 0, 1).unsqueeze(0)
    x = _F.conv2d(_F.pad(x, (r, r, 0, 0), mode="replicate"),
                  k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    x = _F.conv2d(_F.pad(x, (0, 0, r, r), mode="replicate"),
                  k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)
    img = x[0].permute(1, 2, 0)
    return img.view(H // s, s, W // s, s, C).mean(dim=(1, 3))


def splat_gbuffer(means, quats, scales, opacities, viewmat, K, W, H,
                  material: dict, radiance: dict, near_plane=0.01):
    """One rasterisation pass carrying every channel; returns resolved buffers.

    `material` and `radiance` map the names in MATERIAL_CH / RADIANCE_CH to
    (N, C) per-Gaussian tensors. Returns a dict of (H, W, C) buffers with the
    material entries already divided by alpha, plus `alpha` (H, W, 1) and
    `depth` (H, W).
    """
    cols, layout = [], []
    for name, c in MATERIAL_CH + RADIANCE_CH:
        src = material.get(name) if name in dict(MATERIAL_CH) else radiance.get(name)
        if src is None:
            src = torch.zeros(means.shape[0], c, device=means.device)
        src = src.reshape(means.shape[0], -1)
        assert src.shape[1] == c, f"{name}: expected {c} channels, got {src.shape[1]}"
        layout.append((name, c))
        cols.append(src.float())
    packed = torch.cat(cols, dim=1).contiguous()

    out, alphas, _ = rasterization(
        means=means, quats=quats, scales=scales, opacities=opacities,
        colors=packed, viewmats=viewmat, Ks=K, width=W, height=H,
        sh_degree=None, near_plane=near_plane, render_mode="RGB+ED")
    out = out[0]
    a = alphas[0] if alphas.dim() == 4 else alphas[0].unsqueeze(-1)
    inv_a = 1.0 / a.clamp_min(1e-6)

    mat_names = dict(MATERIAL_CH)
    buf, o = {}, 0
    for name, c in layout:
        v = out[..., o:o + c]
        buf[name] = v * inv_a if name in mat_names else v
        o += c
    buf["alpha"] = a
    buf["depth"] = out[..., -1]
    return buf


def filter_irradiance(buf: dict, iters: int = 4, sigma_n: float = 64.0,
                      sigma_z: float = 0.02,
                      channels: tuple = ("gi", "spec0", "spec1")):
    """Edge-aware a-trous blur of the GI channel only. Modifies `buf` in place.

    Live bounce tracing is a Monte-Carlo estimate, and paying for its variance
    in samples is the expensive way: noise falls as 1/sqrt(S), so the last
    factor of two costs four times the rays. Irradiance, though, is genuinely
    low-frequency -- that is the physical fact the whole split into
    albedo x irradiance rests on -- so it can be filtered spatially at almost
    no cost without blurring anything a viewer can see.

    This only works because shading is deferred: the blur touches irradiance
    while albedo, normals and the specular lobe are still separate channels, so
    texture detail is reintroduced *after* filtering. Blurring the shaded image
    instead would smear the albedo with it.

    Edge stops on normal and depth keep light from bleeding across a corner or
    between two surfaces at different distances (SVGF's guides, same reasoning).
    """
    n, z, a = buf["normal"], buf["depth"], buf["alpha"]
    H, W = z.shape
    valid = (a.squeeze(-1) > 1e-3) & (z > 1e-6)
    # 3x3 a-trous kernel (separable B3-spline), applied at growing stride
    kern = [(dy, dx, w) for dy, ky in zip((-1, 0, 1), (0.25, 0.5, 0.25))
            for dx, w in zip((-1, 0, 1), (0.25 * ky, 0.5 * ky, 0.25 * ky))]
    outs = {c: buf[c] for c in channels if c in buf}
    for it in range(iters):
        step = 1 << it
        accs = {c: torch.zeros_like(v) for c, v in outs.items()}
        wsum = torch.zeros(H, W, 1, device=z.device)
        for dy, dx, wk in kern:
            sy, sx = dy * step, dx * step
            n_s = torch.roll(n, shifts=(sy, sx), dims=(0, 1))
            z_s = torch.roll(z, shifts=(sy, sx), dims=(0, 1))
            v_s = torch.roll(valid, shifts=(sy, sx), dims=(0, 1))
            wn = (n * n_s).sum(-1).clamp_min(0.0).pow(sigma_n)
            wz = torch.exp(-(z - z_s).abs() / (sigma_z * z.clamp_min(1e-3)))
            w = (wk * wn * wz * (v_s & valid).float()).unsqueeze(-1)
            for c, v in outs.items():
                accs[c] = accs[c] + torch.roll(v, shifts=(sy, sx), dims=(0, 1)) * w
            wsum = wsum + w
        for c in outs:
            outs[c] = torch.where(wsum > 1e-6, accs[c] / wsum.clamp_min(1e-6), outs[c])
    for c, v in outs.items():
        buf[c] = v
    return buf


def shade_pixels(buf: dict, tonemap):
    """Evaluate the BRDF on the resolved G-buffer. Returns linear (H, W, 3).

    `tonemap` is applied by the caller, not here -- this stays linear so the
    result can be composited with a mesh render before the curve is applied.
    """
    a = buf["alpha"]
    albedo = buf["albedo"].clamp(0.0, 1.0)
    metal = buf["metal"].clamp(0.0, 1.0)

    # Diffuse GI: composited irradiance x composited albedo. Doing the product
    # here rather than per-Gaussian is what removes the albedo speckle from the
    # term that dominates an indoor scene.
    L = buf["gi"] * albedo * (1.0 - metal)

    # Split-sum specular. The two cache levels were lerped by per-Gaussian
    # roughness before splatting (roughness is spatially smooth, so that costs
    # little); the Fresnel weight uses the resolved albedo/metallic.
    ks = 0.04 * (1.0 - metal) + albedo * metal
    L = L + ks * buf["spec0"] + buf["spec1"]

    # Partial coverage: a surface only owns its share of the pixel.
    L = L * a
    return L + buf["direct"]


def normalize_normals(buf: dict):
    """Renormalise the composited normal in place; blending shortens it."""
    n = buf["normal"]
    buf["normal"] = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return buf
