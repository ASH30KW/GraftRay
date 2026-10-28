#!/usr/bin/env python
"""Vectorized median-depth map — batched replacement for the per-tile Python loop
in median_mdepth_allseeds.median_depth_map (identical numerics).

The original iterates ~12k tiles per 2048-res view in Python, launching tiny CUDA
kernels per tile (CPU launch-bound, ~6% GPU util). Here tiles are sorted by their
intersection count and processed in padded batches sized to an element budget, so
each view needs ~100 large kernel launches instead of ~12k small ones.

Per-pixel math is unchanged: alpha from the conic, transmittance cumprod along the
depth-sorted gaussian list, depth of the first T<0.5 crossing.
"""
import torch
from gsplat.cuda._wrapper import isect_tiles, isect_offset_encode

AMIN, AMAX = 1/255, 0.999
TILE = 16


def median_depth_map_vec(o, a_, b_, c_, means2d, depths, radii, W, H,
                         budget=32_000_000):
    """Drop-in replacement for median_mdepth_allseeds.median_depth_map."""
    dev = means2d.device
    tw, th = (W+TILE-1)//TILE, (H+TILE-1)//TILE
    _, iid, fid = isect_tiles(means2d, radii, depths, TILE, tw, th, sort=True, n_images=1)
    off = isect_offset_encode(iid, 1, tw, th).flatten().long()
    fid = fid.long()
    m2d = means2d[0]; dep = depths[0]; Ntot = fid.shape[0]
    md = torch.zeros((H, W), device=dev)

    K = th*tw
    off_full = torch.cat([off, torch.tensor([Ntot], device=dev)])
    cnt = off_full[1:] - off_full[:-1]                        # (K,) gaussians per tile
    order = torch.argsort(cnt, descending=True)               # batch similar sizes together

    yy, xx = torch.meshgrid(torch.arange(TILE, device=dev), torch.arange(TILE, device=dev), indexing="ij")
    pxf = xx.reshape(-1).float(); pyf = yy.reshape(-1).float()  # (256,) in-tile pixel offsets
    pxi = xx.reshape(-1).long();  pyi = yy.reshape(-1).long()

    i = 0
    while i < K:
        Mmax = int(cnt[order[i]])
        if Mmax == 0:
            break                                             # sorted desc -> rest empty
        B = max(1, budget // (TILE*TILE*Mmax)); B = min(B, K-i)
        sel = order[i:i+B]; i += B
        Ms = cnt[sel]; Mmax = int(Ms.max())
        ar = torch.arange(Mmax, device=dev)
        gmask = ar[None, :] < Ms[:, None]                     # (B,M) valid gaussian slots
        idx = (off_full[sel][:, None] + ar[None, :]).clamp(max=max(Ntot-1, 0))
        g = fid[idx]                                          # (B,M) gaussian ids (padded)

        tx = (sel % tw).long(); ty = (sel // tw).long()
        px0 = tx*TILE; py0 = ty*TILE
        cx = px0[:, None].float() + pxf[None, :] + 0.5        # (B,256) pixel centers
        cy = py0[:, None].float() + pyf[None, :] + 0.5
        xs = px0[:, None] + pxi[None, :]                      # (B,256) integer coords
        ys = py0[:, None] + pyi[None, :]
        pvalid = (xs < W) & (ys < H)                          # edge tiles

        dx = cx[:, :, None] - m2d[g, 0][:, None, :]           # (B,256,M)
        dy = cy[:, :, None] - m2d[g, 1][:, None, :]
        sig = 0.5*(a_[g][:, None, :]*dx*dx + c_[g][:, None, :]*dy*dy) + b_[g][:, None, :]*dx*dy
        al = torch.clamp(o[g][:, None, :]*torch.exp(-sig), max=AMAX)
        al = torch.where((sig >= 0) & (al >= AMIN) & gmask[:, None, :], al, torch.zeros_like(al))
        cp = torch.cumprod(1.0 - al, dim=2); crossed = cp < 0.5
        has = crossed.any(dim=2)                              # (B,256)
        first = torch.argmax(crossed.int(), dim=2)            # (B,256) index into M
        dsel = dep[torch.gather(g, 1, first)]                 # (B,256) depth at crossing
        w = has & pvalid
        md[ys[w], xs[w]] = dsel[w]
    return md
