"""Turn the fused GT point cloud into intersectable geometry.

The 3D G-buffer built by aov_pointcloud.py holds everything a mesh holds --
position, normal, albedo, roughness, metallic, everywhere the 208 cameras
looked -- but a point is a zero-measure set, so a ray never hits one. Until it
has area it can only serve as a lookup table, which is all aov_pt_render.py
ever used it for: the bounce and shadow rays there still queried the Gaussians.

Giving each point a small square facing along its normal fixes that. Two
triangles per point is enough -- 3DGRT needs a 20-face icosahedron because a
Gaussian is a volumetric ellipsoid, but a surfel is flat, and we want a binary
hit rather than an alpha composite: the whole point of this oracle is to stop
smearing surfaces. The result is an ordinary wp.Mesh, so every ray query in the
existing tracer works on it unchanged, in any direction, at any bounce.

Sizing: the cloud is voxel-merged at --voxel metres, so a square of half-width
0.75 * voxel (1.5 cm across a 1 cm grid) overlaps its neighbours and leaves no
seams between adjacent samples of the same surface.

Emitters: the cloud also contains points ON the windows, which would occlude
the analytic emitter rectangles behind them. clear_emitters() drops the points
inside each rectangle's slab, leaving the hole the real geometry has.
"""
from __future__ import annotations

import time

import numpy as np


def tangent_frame(n):
    """Per-normal orthonormal basis, branch-matched to the kernel's helper."""
    helper = np.where(np.abs(n[:, 1:2]) > 0.9,
                      np.array([[1.0, 0.0, 0.0]], np.float32),
                      np.array([[0.0, 1.0, 0.0]], np.float32))
    t = np.cross(n, helper)
    t /= np.linalg.norm(t, axis=1, keepdims=True).clip(1e-8)
    b = np.cross(n, t)
    return t.astype(np.float32), b.astype(np.float32)


def clear_emitters(pos, rects, slab=0.15, margin=0.02):
    """Mask of points to KEEP: everything outside every emitter rectangle."""
    keep = np.ones(len(pos), bool)
    for r in rects:
        d = pos - r["c"]
        inside = ((np.abs(d @ r["n"]) < slab)
                  & (np.abs(d @ r["u"]) < r["hs"][0] + margin)
                  & (np.abs(d @ r["v"]) < r["hs"][1] + margin))
        keep &= ~inside
    return keep


def build_surfels(npz_path, scale=0.75, rects=None, slab=0.15, verbose=True):
    """GT point cloud -> (V, F, N, ALB, RGH, MET, UV, TEXID) for wp.Mesh.

    UV is zero and TEXID is -1 throughout: each quad's four vertices carry the
    same material, so the tracer's barycentric interpolation returns it exactly
    and the texture path is never entered.
    """
    t0 = time.time()
    z = np.load(npz_path)
    pos = z["pos"].astype(np.float32)
    nrm = z["normal"].astype(np.float32)
    alb = z["albedo"].astype(np.float32)
    rgh = z["roughness"].astype(np.float32).reshape(-1)
    met = z["metallic"].astype(np.float32).reshape(-1)
    voxel = float(z["voxel"]) if "voxel" in z else 0.01
    n_all = len(pos)

    if rects:
        keep = clear_emitters(pos, rects, slab=slab)
        pos, nrm, alb = pos[keep], nrm[keep], alb[keep]
        rgh, met = rgh[keep], met[keep]
        if verbose:
            print(f"emitter slab {slab*100:.0f} cm: dropped "
                  f"{n_all - len(pos):,} points on the windows")

    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-8)
    h = np.float32(scale * voxel)
    t, b = tangent_frame(nrm)
    du, dv = t * h, b * h

    n = len(pos)
    V = np.empty((n, 4, 3), np.float32)
    V[:, 0] = pos - du - dv
    V[:, 1] = pos + du - dv
    V[:, 2] = pos + du + dv
    V[:, 3] = pos - du + dv
    V = V.reshape(-1, 3)

    base = (np.arange(n, dtype=np.int32) * 4)[:, None]
    F = np.empty((n, 2, 3), np.int32)
    F[:, 0] = base + np.array([0, 1, 2], np.int32)
    F[:, 1] = base + np.array([0, 2, 3], np.int32)
    F = F.reshape(-1, 3)

    rep = lambda a: np.repeat(a, 4, axis=0)
    sc = {"V": V, "F": F, "N": rep(nrm), "ALB": rep(alb),
          "RGH": rep(rgh), "MET": rep(met),
          "UV": np.zeros((n * 4, 2), np.float32),
          "TEXID": np.full(n * 4, -1, np.int32)}
    if verbose:
        mb = sum(a.nbytes for a in sc.values()) / 2**20
        print(f"surfels: {n:,} points -> {len(F):,} tris "
              f"(half-width {h*1000:.1f} mm, {mb:.0f} MB) in {time.time()-t0:.1f}s")
        print(f"  albedo {alb.mean(0).round(3).tolist()}  "
              f"rough {rgh.mean():.3f}  metal>0.5 {100*(met>0.5).mean():.1f}%")
    return sc
