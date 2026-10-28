"""Thumbnails of an object library (the PT viewer's object picker).

render_thumb(glb) -> (S, S, 4) uint8 RGBA: the glb (+Y up, front +Z, as the
insertion code loads it) seen from the front-right, a little above, fitted to its
bounding box; per-pixel base-colour textures (nvdiffrast UV interpolation), a
key light + ambient. thumb_path() caches them as <lib>/.thumbs/<rel>.png, redone
when the glb is newer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

_CTX = {}


def _ctx():
    import nvdiffrast.torch as dr
    if "glctx" not in _CTX:
        _CTX["glctx"] = dr.RasterizeCudaContext()
    return dr, _CTX["glctx"]


def render_thumb(glb: Path, size: int = 192) -> np.ndarray:
    import graftray.composite.insert_object as _io
    load_glb_pbr = getattr(_io, "load_glb_pbr_uncached", _io.load_glb_pbr)   # not the viewer's glb cache
    dr, glctx = _ctx()
    dev = "cuda"
    g = load_glb_pbr(Path(glb), flip_y=False)
    V = g["verts"].astype(np.float32); F = g["faces"].astype(np.int32)
    lo, hi = V.min(0), V.max(0); c = (lo + hi) / 2; r = float(np.linalg.norm(hi - lo) / 2) + 1e-6
    d = np.array([0.75, 0.45, 1.0]); d /= np.linalg.norm(d)            # front-right, above
    fov = np.radians(30.0); dist = r / np.sin(fov / 2) * 1.02
    eye = c + d * dist
    f = (c - eye); f /= np.linalg.norm(f)
    rgt = np.cross(f, [0, 1, 0]); rgt /= np.linalg.norm(rgt); upv = np.cross(rgt, f)
    view = np.eye(4); view[:3, :3] = np.stack([rgt, upv, -f]); view[:3, 3] = -view[:3, :3] @ eye
    n_, f_ = dist - 2 * r, dist + 2 * r
    n_ = max(n_, 1e-3)
    t = np.tan(fov / 2) * n_
    proj = np.array([[n_ / t, 0, 0, 0], [0, n_ / t, 0, 0],
                     [0, 0, -(f_ + n_) / (f_ - n_), -2 * f_ * n_ / (f_ - n_)], [0, 0, -1, 0]])
    mvp = torch.from_numpy((proj @ view).astype(np.float32)).to(dev)
    v = torch.from_numpy(V).to(dev)
    vc = (torch.cat([v, torch.ones_like(v[:, :1])], 1) @ mvp.T)[None].contiguous()
    tri = torch.from_numpy(F).to(dev)
    S = size * 2                                                     # 2x supersampled
    rast, _ = dr.rasterize(glctx, vc, tri, (S, S))
    uv = torch.from_numpy(g["vuv"].astype(np.float32)).to(dev)
    nrm = torch.from_numpy(g["vnrms"].astype(np.float32)).to(dev)
    col = torch.from_numpy(g["vcols"].astype(np.float32)[:, :3]).to(dev)
    mat = torch.from_numpy(g["vmat"].astype(np.float32).reshape(-1, 1)).to(dev)
    uv_i, _ = dr.interpolate(uv[None], rast, tri)
    n_i, _ = dr.interpolate(nrm[None], rast, tri)
    c_i, _ = dr.interpolate(col[None], rast, tri)                     # per-vertex fallback colour
    m_i, _ = dr.interpolate(mat[None], rast, tri)
    alb = c_i[0]
    mid = torch.round(m_i[0, ..., 0]).long()
    for k, m in enumerate(g["materials"]):
        bc = m.get("basecolor")
        if bc is None:
            continue
        sel = (mid == k) & (rast[0, ..., 3] > 0)
        if not sel.any():
            continue
        tex = torch.from_numpy(np.ascontiguousarray(np.asarray(bc, np.float32)[..., :3])).to(dev)[None]
        uvk = uv_i.clone(); uvk[..., 1] = 1.0 - uvk[..., 1]         # glTF: v down
        s_ = dr.texture(tex, uvk.contiguous(), filter_mode="linear", boundary_mode="wrap")[0]
        alb = torch.where(sel[..., None], s_, alb)
    n = torch.nn.functional.normalize(n_i[0], dim=-1)
    L = torch.tensor(np.array([0.5, 0.8, 0.6]) / np.linalg.norm([0.5, 0.8, 0.6]), dtype=torch.float32, device=dev)
    sh = 0.35 + 0.75 * (n @ L).abs().clamp(0, 1)
    lin = (alb * sh[..., None]).clamp(0, 1)
    srgb = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp_min(1e-8) ** (1 / 2.4) - 0.055)
    a = (rast[0, ..., 3] > 0).float()
    img = torch.cat([srgb * a[..., None], a[..., None]], -1)
    img = torch.flip(img, [0])                                       # GL rows bottom-up
    img = torch.nn.functional.avg_pool2d(img.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
    rgb = img[..., :3] / img[..., 3:].clamp_min(1e-6)
    return (torch.cat([rgb, img[..., 3:]], -1).clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def thumb_path(lib: Path, rel: str) -> Path:
    return Path(lib) / ".thumbs" / (rel + ".png")


def ensure_thumb(lib: Path, rel: str, size: int = 192) -> Path | None:
    """The cached thumbnail of <lib>/<rel>, rendered if missing or older than the glb."""
    from PIL import Image
    src = Path(lib) / rel; dst = thumb_path(lib, rel)
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    try:
        img = render_thumb(src, size)
    except Exception as e:                                           # a broken glb: no thumbnail
        print(f"[thumbs] {rel}: {type(e).__name__}: {e}", flush=True)
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, "RGBA").save(dst)
    return dst
