"""Area lights from 2D boxes: back-project the box to Gaussians, fit the rect in 3D.

The two existing light finders fail in complementary ways (bedroom, vs GT):
  * VLM bbox -> wall plane (vlm_ground_lights.py --window-on-wall): the SIZE is
    right because the box encloses the whole window incl. its frame, but the
    plane is fitted from depth around the box (curtain, reveal) and lands
    13-20 cm inside the room, 4-5 deg tilted.
  * photometric highlights -> DBSCAN -> RANSAC (emitters_to_area_lights.py):
    plane exact (0 deg, 2-6 cm) but only the bright GLASS is selected, so the
    rect misses the frame (-18% horizontally), and every lit wall / ceiling
    patch is a candidate too.
This script takes the box (VLM, SAM, or hand-drawn -- one per light per view)
purely as the answer to "WHICH Gaussians", and gets plane + extent from those
Gaussians in 3D, the way the highlight path does:

  1. rasterise the scene depth for the view (gsplat "ED")
  2. project every Gaussian; keep the ones inside the box whose camera depth
     matches the rendered depth (the visible surface, not the room behind)
  3. weighted RANSAC plane on the selection (dominant face; drops curtain
     folds / the reveal), normal flipped into the room
  4. extent = span of the inliers in the plane (quantile q, default 0 = full
     span, the box already bounds it), centre = mid-span
  5. detections of the same light seen from several views are merged by
     rect proximity and refitted on the union of their Gaussians

Reads  <spec>.detections_imagespace  {view: [{kind, bbox_frac xyxy}, ...]}
Writes --out (lights_3d, same schema as emitters_to_area_lights.py) and
       --emission-out (N,3) emission on the selected Gaussians only.

Usage (GraftRay env):
    python -m graftray.lights.box_light_select --ply <scene.ply> --dataset <dir> \\
        --spec <r>/light_spec.json --emission <md>/emission.pt \\
        --out <r>/light_spec_box.json --emission-out <r>/emission_box.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402

DEVICE = "cuda"


def render_depth(m, q, s, o, w2c, K, W, H):
    out, _, _ = rasterization(
        means=m, quats=q, scales=s, opacities=o,
        colors=torch.zeros((m.shape[0], 3), device=DEVICE),
        viewmats=torch.from_numpy(w2c).to(DEVICE)[None],
        Ks=torch.from_numpy(K).to(DEVICE)[None],
        width=W, height=H, sh_degree=None, near_plane=0.01, render_mode="ED")
    return out[0, ..., 0].cpu().numpy()


def gaussians_in_box(xyz, opacity, w2c, K, W, H, box_px, depth, args):
    """Indices of Gaussians that ARE the surface seen inside the box."""
    cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    ok = z > 0.05
    u = K[0, 0] * cam[:, 0] / np.where(ok, z, 1) + K[0, 2]
    v = K[1, 1] * cam[:, 1] / np.where(ok, z, 1) + K[1, 2]
    x0, y0, x1, y1 = box_px
    d = args.dilate
    ok &= (u >= x0 - d) & (u < x1 + d) & (v >= y0 - d) & (v < y1 + d)
    ok &= opacity > args.opacity_thresh
    idx = np.nonzero(ok)[0]
    ui = np.clip(u[idx].astype(int), 0, W - 1)
    vi = np.clip(v[idx].astype(int), 0, H - 1)
    dpix = depth[vi, ui]
    # depth band around the rendered surface: in front = occluder (bed post,
    # curtain edge), behind = whatever the glass looks onto
    band = (dpix > 0.1) & (z[idx] > dpix - args.depth_front) & (z[idx] < dpix + args.depth_back)
    return idx[band]


def ransac_plane(P, w, tol, iters, rng, min_pts):
    """Weighted RANSAC + PCA refit. Returns (mu, evec ascending, inlier mask)."""
    p = w / w.sum()
    best, best_s = None, -1.0
    for _ in range(iters):
        i = rng.choice(len(P), 3, replace=False, p=p)
        n = np.cross(P[i[1]] - P[i[0]], P[i[2]] - P[i[0]])
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n /= ln
        s = w[np.abs((P - P[i[0]]) @ n) < tol].sum()
        if s > best_s:
            best, best_s = (n, P[i[0]]), s
    n, p0 = best
    inl = np.abs((P - p0) @ n) < tol
    for _ in range(3):
        ww = w[inl] / w[inl].sum()
        mu = (P[inl] * ww[:, None]).sum(0)
        d = P[inl] - mu
        _, evec = np.linalg.eigh((d * ww[:, None]).T @ d)
        new = np.abs((P - mu) @ evec[:, 0]) < tol
        if new.sum() < min_pts or (new == inl).all():
            break
        inl = new
    ww = w[inl] / w[inl].sum()
    mu = (P[inl] * ww[:, None]).sum(0)
    d = P[inl] - mu
    _, evec = np.linalg.eigh((d * ww[:, None]).T @ d)
    return mu, evec, inl


def wquantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(c, q).clip(0, len(x) - 1)])


def fit_rect(P, w, room_c, up, args, rng):
    mu, evec, inl = ransac_plane(P, w, args.plane_tol, args.ransac_iters, rng,
                                 args.min_gaussians)
    n = evec[:, 0]
    if np.dot(n, room_c - mu) < 0:
        n = -n
    # in-plane axes: keep them axis-aligned with the room when the face is a
    # wall (u horizontal, v vertical) -- PCA axes of a near-square window are
    # arbitrary and would rotate the rect by tens of degrees
    if abs(float(n @ up)) < 0.8:
        v = up - float(up @ n) * n
        v /= np.linalg.norm(v)
        u = np.cross(v, n)
    else:
        u, v = evec[:, 2], evec[:, 1]
    # extent from the Gaussians ON the plane, not merely within the RANSAC
    # tolerance: a recessed window's reveal is perpendicular to the glass and
    # its Gaussians within +-tol of the plane widen the span by up to tol on
    # each side (bedroom: 4 cm/side, +13% area at tol 0.05)
    on = inl & (np.abs((P - mu) @ n) < args.extent_tol)
    d = P[on] - mu
    du, dv = d @ u, d @ v
    wi = w[on]
    q = args.size_quantile
    lo = np.array([wquantile(du, wi, q), wquantile(dv, wi, q)])
    hi = np.array([wquantile(du, wi, 1 - q), wquantile(dv, wi, 1 - q)])
    hs = args.margin * 0.5 * (hi - lo)
    off = 0.5 * (hi + lo)
    c = mu + off[0] * u + off[1] * v
    rms = float(np.sqrt(np.average(((P[inl] - mu) @ n) ** 2, weights=w[inl])))
    return dict(center=c, normal=n, u=u, v=v, half_size=hs, inl=inl, rms=rms)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--spec", required=True,
                    help="light_spec.json with detections_imagespace (VLM/SAM/manual boxes)")
    ap.add_argument("--emission", default=None,
                    help="(N,3) emission .pt (extract_emitter) to copy onto the "
                         "selected Gaussians; default: SH-DC colour, clipped >= 0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--emission-out", required=True)
    ap.add_argument("--dilate", type=float, default=0.0,
                    help="grow the box (px). The box bounds the rect, so a tight VLM box "
                         "clips it (bedroom view 50: 10 cm short on one side). Dilating is "
                         "safe for a recessed window (the wall is off-plane) but on a flush "
                         "window it lets wall Gaussians into the span.")
    ap.add_argument("--depth-front", type=float, default=0.10,
                    help="keep Gaussians up to this far IN FRONT of the rendered depth (m)")
    ap.add_argument("--depth-back", type=float, default=0.20,
                    help="... and this far BEHIND it (m)")
    ap.add_argument("--opacity-thresh", type=float, default=0.05)
    ap.add_argument("--plane-tol", type=float, default=0.05,
                    help="RANSAC inlier distance (m). Keep it tight: at 0.10 a plane "
                         "cutting diagonally through window+reveal outscores the true face.")
    ap.add_argument("--ransac-iters", type=int, default=300)
    ap.add_argument("--extent-tol", type=float, default=0.02,
                    help="only inliers this close to the plane (m) define the extent "
                         "(keeps a recessed window's reveal out of the span)")
    ap.add_argument("--min-gaussians", type=int, default=100)
    ap.add_argument("--size-quantile", type=float, default=0.0,
                    help="trim this weight fraction at each end of the in-plane span; "
                         "0 = full span (the box already bounds the selection)")
    ap.add_argument("--margin", type=float, default=1.0, help="scale on half_size")
    ap.add_argument("--weight", choices=["opacity", "emission"], default="emission",
                    help="RANSAC weight. 'emission' puts the plane on the bright glass (3DGS stacks "
                         "dark floater sheets 5-15 cm in front of a saturated window; measured 22k of "
                         "41k in one box); 'opacity' treats them alike. Extent at q=0 is the span "
                         "of the in-plane inliers either way, frame included.")
    ap.add_argument("--merge-dist", type=float, default=0.6,
                    help="detections whose rect centres are closer than this (m) and "
                         "share a normal are the same light seen from another view")
    args = ap.parse_args()

    spec = json.load(open(args.spec))
    dets = spec.get("detections_imagespace", {})
    if not dets:
        sys.exit("spec has no detections_imagespace")
    cams = json.load(open(Path(args.dataset) / "cameras.json"))
    W, H = int(cams["intrinsics"]["w"]), int(cams["intrinsics"]["h"])
    K = np.array([[cams["intrinsics"]["fx"], 0, cams["intrinsics"]["cx"]],
                  [0, cams["intrinsics"]["fy"], cams["intrinsics"]["cy"]],
                  [0, 0, 1.0]], np.float32)
    frames = cams["frames"]

    xyz, quats, scales, opacity, f_dc, _ = load_ply_gsplat(Path(args.ply))
    N = len(xyz)
    if args.emission:
        em = torch.load(args.emission, weights_only=False).float().numpy()
    else:
        dc = f_dc[:, 0] if f_dc.ndim == 3 else f_dc   # (N,K,3) plys carry all SH coeffs
        em = np.clip(dc * 0.28209479177 + 0.5, 0, None).astype(np.float32)
    m_t = torch.from_numpy(xyz).to(DEVICE)
    q_t = torch.from_numpy(quats).to(DEVICE)
    s_t = torch.from_numpy(scales).to(DEVICE)
    o_t = torch.from_numpy(opacity).to(DEVICE)

    keep_o = opacity > 0.3
    blo, bhi = np.percentile(xyz[keep_o], 3, axis=0), np.percentile(xyz[keep_o], 97, axis=0)
    room_c = 0.5 * (blo + bhi)
    cpos = np.array([np.array(f["c2w"], np.float64)[:3, 3] for f in frames])
    up_i = int(np.argmin(cpos.std(axis=0)))
    up = np.zeros(3); up[up_i] = 1.0
    rng = np.random.default_rng(0)

    def weight_of(idx):
        if args.weight == "emission":
            return em[idx].max(1) * opacity[idx] + 1e-6
        return opacity[idx].astype(np.float64) + 1e-6

    # ---- per-detection selection + fit ---------------------------------------
    cands = []
    for vs, lst in dets.items():
        v = int(vs)
        w2c = np.array(frames[v]["w2c"], np.float32)
        depth = render_depth(m_t, q_t, s_t, o_t, w2c, K, W, H)
        for det in lst:
            bf = det["bbox_frac"]
            box = (bf[0] * W, bf[1] * H, bf[2] * W, bf[3] * H)
            idx = gaussians_in_box(xyz, opacity, w2c, K, W, H, box, depth, args)
            if len(idx) < args.min_gaussians:
                print(f"view {v} {det.get('kind')}: only {len(idx)} Gaussians in box, skip")
                continue
            r = fit_rect(xyz[idx], weight_of(idx), room_c, up, args, rng)
            print(f"view {v} {det.get('kind', '?'):8s} box {len(idx):,} gs -> "
                  f"plane inliers {int(r['inl'].sum()):,} (rms {100*r['rms']:.1f} cm)  "
                  f"center {np.round(r['center'], 3).tolist()}  n {np.round(r['normal'], 3).tolist()}  "
                  f"half {np.round(r['half_size'], 3).tolist()}")
            cands.append(dict(view=v, kind=det.get("kind", "window"),
                              label=det.get("label", ""), idx=idx[r["inl"]], rect=r))

    # ---- merge multi-view detections of the same light ------------------------
    merged = []
    for c in cands:
        for m in merged:
            if (np.linalg.norm(c["rect"]["center"] - m["rect"]["center"]) < args.merge_dist
                    and float(c["rect"]["normal"] @ m["rect"]["normal"]) > 0.9):
                m["views"].append(c["view"])
                m["idx"] = np.union1d(m["idx"], c["idx"])
                m["rect"] = fit_rect(xyz[m["idx"]], weight_of(m["idx"]), room_c, up, args, rng)
                m["idx"] = m["idx"][m["rect"]["inl"]]
                break
        else:
            merged.append(dict(views=[c["view"]], kind=c["kind"], label=c["label"],
                               idx=c["idx"], rect=c["rect"]))

    flux = np.array([float((em[m["idx"]].max(1) * opacity[m["idx"]]).sum()) for m in merged])
    flux_tot = flux.sum() + 1e-12
    lights_3d = []
    for m, fl in zip(merged, flux):
        r = m["rect"]
        hs = r["half_size"]
        lights_3d.append({
            "kind": m["kind"], "view": m["views"][0], "views": m["views"],
            "label": m["label"], "method": "box_backproject_ransac",
            "center": np.round(r["center"], 4).tolist(),
            "normal": np.round(r["normal"], 4).tolist(),
            "u": np.round(r["u"], 4).tolist(),
            "v": np.round(r["v"], 4).tolist(),
            "half_size": [round(float(hs[0]), 3), round(float(hs[1]), 3)],
            "n_gaussians": int(len(m["idx"])),
            "flux_share": round(float(fl / flux_tot), 4),
            "plane_rms_m": round(r["rms"], 4),
        })
        print(f"light {m['kind']:8s} views {m['views']}  {2*hs[0]:.2f}x{2*hs[1]:.2f} m  "
              f"center {np.round(r['center'], 3).tolist()}  n {np.round(r['normal'], 3).tolist()}  "
              f"{len(m['idx']):,} gs  flux {fl/flux_tot:.0%}")

    out = dict(spec)
    out["lights_3d"] = lights_3d
    out["lights_3d_note"] = ("2D boxes back-projected through GS depth -> Gaussians; "
                             "plane by weighted RANSAC on those Gaussians, extent = "
                             f"in-plane span (q={args.size_quantile}, weight={args.weight})")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    full = np.zeros((N, 3), np.float32)
    kept = np.concatenate([m["idx"] for m in merged]) if merged else np.zeros(0, int)
    full[kept] = em[kept]
    torch.save(torch.from_numpy(full).contiguous(), args.emission_out)
    print(f"wrote {args.out} + {args.emission_out} ({len(kept):,} emitter Gaussians)")


if __name__ == "__main__":
    main()
