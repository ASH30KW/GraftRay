"""Photometric highlight Gaussians -> AREA lights (no VLM anywhere).

The finder the user asked for: take the Gaussians whose OBSERVED radiance is
high (extract_emitter.py's c_obs/emission with the brightness percentile),
cluster them in 3D, and fit each cluster with a planar rectangle — the same
(center/normal/u/v/half_size) record the VLM pipeline produces, so the portal
optimizer consumes it unchanged. AEGIR sec 3.2 shape, but on per-Gaussian
radiance instead of HDR pixels, so it runs on LDR-only scenes too.

Per cluster (DBSCAN over the emitter Gaussians' positions):
    weight  = max-channel emission x opacity
    faces   = weighted RANSAC peels off one planar face at a time, so a cluster
              that bridges a window and the side wall it blasts yields TWO
              candidates with their own normals instead of one rectangle cut
              diagonally through the corner
    center  = weighted mean, recentred on the in-plane extent
    normal  = smallest eigvec of the weighted covariance (into the room)
    u, v    = largest / middle eigvec
    half_size = the weighted extent the Gaussians cover (--size-mode quantile)
    kind    = window (vertical plane) | luminaire (ceiling plane) | lamp (blob)

Which of the faces actually EMITS is not decided here -- a window-lit wall is
as bright as the window under LDR clipping. emitter_controller.py answers that
by solving every candidate's radiance and pruning the ones that come out dark.

Writes:
    <out>            light_spec.json-compatible {"lights_3d": [...]}
    <emission-out>   (N,3) emission on the kept clusters only (--init-emitters)

Usage:
    python -m graftray.lights.emitters_to_area_lights --ply <scene.ply> \\
        --emission <md>/emission.pt --mask <md>/emitter_mask.pt \\
        --out <r>/light_spec.json --emission-out <r>/emission_all.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ply", required=True)
    ap.add_argument("--emission", required=True, help="emission.pt (extract_emitter)")
    ap.add_argument("--mask", required=True, help="emitter_mask.pt (extract_emitter)")
    ap.add_argument("--out", required=True, help="light_spec.json to write")
    ap.add_argument("--emission-out", required=True,
                    help="masked per-Gaussian emission for --init-emitters")
    ap.add_argument("--eps", type=float, default=0.20, help="DBSCAN eps (m)")
    ap.add_argument("--min-cluster", type=int, default=60,
                    help="discard clusters with fewer Gaussians")
    ap.add_argument("--max-lights", type=int, default=6)
    ap.add_argument("--min-flux-share", type=float, default=0.02,
                    help="drop clusters below this share of total emitter flux")
    ap.add_argument("--margin", type=float, default=1.0,
                    help="scale on the fitted half_size")
    ap.add_argument("--size-mode", choices=["quantile", "std"], default="quantile",
                    help="quantile: half_size from the weighted extent the "
                         "Gaussians cover. std: the old margin*2*sqrt(eigval), "
                         "which overshoots a filled rectangle by 15%% per axis.")
    ap.add_argument("--size-quantile", type=float, default=0.01,
                    help="--size-mode quantile: trim this weight fraction off "
                         "each end before measuring the extent")
    ap.add_argument("--plane-split", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="split a cluster into ALL its planar faces (one "
                         "candidate light each) instead of fitting a single "
                         "plane through it; --no-plane-split keeps only the "
                         "dominant face")
    ap.add_argument("--ransac-iters", type=int, default=300,
                    help="weighted RANSAC trials per planar face")
    ap.add_argument("--plane-tol", type=float, default=0.05,
                    help="a planar face keeps Gaussians within this distance "
                         "(m) of its plane. Must be TIGHT: at 0.10 m a plane "
                         "cut diagonally through a window/side-wall corner "
                         "scores more inliers than either true face (measured "
                         "on bedroom: 19 deg off, 46%% contamination), while at "
                         "0.05 m both faces come out exact. On LDR data a "
                         "cluster also swallows the SUNLIT "
                         "floor/bed in front of the window (measured: only "
                         "~25%% of a window cluster sits on the glass plane), "
                         "and an area light is planar by definition.")
    ap.add_argument("--min-inlier", type=float, default=0.25,
                    help="drop a cluster whose plane keeps less than this "
                         "share — it was a lit volume, not an emitter")
    ap.add_argument("--max-flatness", type=float, default=0.12,
                    help="sqrt(l0/l1) above which a cluster is not a clean "
                         "plane; such clusters are dropped unless they are "
                         "compact enough (>0.5) to be a bulb")
    ap.add_argument("--min-half-size", type=float, default=0.15,
                    help="floor on a light's half-extent (m). A few-centimetre "
                         "emitter forces an unbounded radiance in the fit and "
                         "the optimisation returns NaN.")
    ap.add_argument("--min-height", type=float, default=0.6,
                    help="drop clusters whose centre is below this height (m) "
                         "above the floor: a bright patch on the floor is lit, "
                         "not a luminaire")
    ap.add_argument("--up", type=int, default=-1,
                    help="up axis index; -1 = infer it from --cameras. FIPT is "
                         "+Y but ScanNet++ and Replica are +Z, and assuming +Y "
                         "there aims the height filter along a horizontal axis, "
                         "which silently discards every real light.")
    ap.add_argument("--cameras", default=None,
                    help="cameras.json used to infer the up axis: indoor capture "
                         "keeps the camera near eye height, so the axis with the "
                         "least positional spread is vertical.")
    args = ap.parse_args()

    from sklearn.cluster import DBSCAN

    xyz, _, _, opacity, _, _ = load_ply_gsplat(Path(args.ply))
    em = torch.load(args.emission, weights_only=False).float().numpy()      # (N,3)
    mask = torch.load(args.mask, weights_only=False).numpy().astype(bool)   # (N,)
    idx = np.nonzero(mask)[0]
    P = xyz[idx]
    w = em[idx].max(axis=1) * opacity[idx]
    print(f"{len(idx):,} emitter Gaussians -> DBSCAN(eps={args.eps}, "
          f"min_samples={args.min_cluster})")

    labels = DBSCAN(eps=args.eps, min_samples=args.min_cluster).fit(P).labels_
    keep_o = opacity > 0.3
    blo = np.percentile(xyz[keep_o], 3, axis=0)
    bhi = np.percentile(xyz[keep_o], 97, axis=0)
    room_c = 0.5 * (blo + bhi)
    up_i = args.up
    if up_i < 0:
        if not args.cameras:
            raise SystemExit("--up -1 needs --cameras to infer the up axis")
        cams = json.load(open(args.cameras))
        cpos = np.array([np.linalg.inv(np.array(f["w2c"], np.float64))[:3, 3]
                         for f in cams["frames"]])
        up_i = int(np.argmin(cpos.std(axis=0)))
        print(f"up axis inferred from {len(cpos)} cameras: "
              f"{'xyz'[up_i]} (std {np.round(cpos.std(axis=0), 2).tolist()})")
    up = np.zeros(3); up[up_i] = 1.0

    clusters = []
    for k in range(labels.max() + 1):
        m_k = labels == k
        flux = float(w[m_k].sum())
        clusters.append((flux, m_k))
    clusters.sort(key=lambda t: -t[0])
    flux_tot = sum(f for f, _ in clusters) + 1e-12

    def plane_inliers(Pk, wk, tol, rounds=4):
        """IRLS plane fit -> boolean inlier mask within tol of the plane."""
        sel = np.ones(len(Pk), bool)
        for _ in range(rounds):
            wsel = wk[sel] / wk[sel].sum()
            mu = (Pk[sel] * wsel[:, None]).sum(0)
            d = Pk[sel] - mu
            _, evec = np.linalg.eigh((d * wsel[:, None]).T @ d)
            n = evec[:, 0]
            dist = np.abs((Pk - mu) @ n)
            new = dist < tol
            if new.sum() < 30 or (new == sel).all():
                sel = new if new.sum() >= 30 else sel
                break
            sel = new
        return sel

    def plane_pieces(Pk, wk, tol, rng=np.random.default_rng(0)):
        """Split a cluster into its planar faces, brightest-first.

        A DBSCAN cluster is a connected bright REGION, not a plane: on LDR data
        the window's glass and the side wall it blasts touch at the reveal and
        come back as one cluster (measured on bedroom: 18,606 Gaussians, 41% on
        the glass, the rest on a wall running 1 m into the room). Fitting ONE
        plane to that puts a rectangle diagonally through the corner -- 32 deg
        off, 83% too large. So peel the dominant plane off by weighted RANSAC,
        emit it, remove it and repeat: the glass and the wall become separate
        candidates with their own correct normals, and deciding which of them
        actually emits is the radiance fit's job, not the geometry's.
        """
        left = np.ones(len(Pk), bool)
        out = []
        while left.sum() >= args.min_cluster:
            Q, wq = Pk[left], wk[left]
            best_n, best_mu, best_score = None, None, -1.0
            p = wq / wq.sum()
            for _ in range(args.ransac_iters):
                i = rng.choice(len(Q), 3, replace=False, p=p)
                n = np.cross(Q[i[1]] - Q[i[0]], Q[i[2]] - Q[i[0]])
                ln = np.linalg.norm(n)
                if ln < 1e-9:
                    continue
                n /= ln
                score = wq[np.abs((Q - Q[i[0]]) @ n) < tol].sum()
                if score > best_score:
                    best_n, best_mu, best_score = n, Q[i[0]], score
            if best_n is None:
                break
            inl = np.abs((Q - best_mu) @ best_n) < tol
            for _ in range(3):                       # refit the plane on inliers
                ww = wq[inl] / wq[inl].sum()
                mu = (Q[inl] * ww[:, None]).sum(0)
                d = Q[inl] - mu
                _, evec = np.linalg.eigh((d * ww[:, None]).T @ d)
                new = np.abs((Q - mu) @ evec[:, 0]) < tol
                if new.sum() < args.min_cluster or (new == inl).all():
                    break
                inl = new
            if inl.sum() < args.min_cluster:
                break
            piece = np.zeros(len(Pk), bool)
            piece[np.nonzero(left)[0][inl]] = True
            out.append(piece)
            left &= ~piece
            if not args.plane_split:
                break
        return out

    def half_extent(d_uv, wk):
        """In-plane half-size and centre offset from the weighted extent.

        half = margin * 2 * sqrt(eigval) assumes a point mass at +-half; a
        rectangle FILLED uniformly to half-width h has sqrt(var) = h/sqrt(3),
        so that estimator returns 1.155 h -- +15% per axis, +33% in area, on a
        perfectly clean cluster. Take the quantile span instead, which measures
        the extent the Gaussians actually cover.
        """
        q = args.size_quantile
        lo = np.array([_wquantile(d_uv[:, k], wk, q) for k in range(2)])
        hi = np.array([_wquantile(d_uv[:, k], wk, 1 - q) for k in range(2)])
        return 0.5 * (hi - lo), 0.5 * (hi + lo)

    def _wquantile(x, wk, q):
        o = np.argsort(x)
        c = np.cumsum(wk[o]) / wk.sum()
        return float(x[o][np.searchsorted(c, q).clip(0, len(x) - 1)])

    floor_y = float(blo[up_i])

    def select(plane_tol, min_inlier, max_flat, min_height, relaxed):
      lights_3d, kept_masks = [], []
      cl_pieces = []
      for flux, m_k in clusters[:args.max_lights]:
        if flux / flux_tot < args.min_flux_share:
            continue
        Pk_all, wk_all = P[m_k], w[m_k]
        pieces = plane_pieces(Pk_all, wk_all, plane_tol)
        share = float(sum(wk_all[p].sum() for p in pieces) / wk_all.sum())
        if not pieces or share < min_inlier:
            print(f"  drop: cluster of {m_k.sum():,} gs keeps only "
                  f"{share:.0%} of its flux on a plane (lit volume, "
                  f"not an emitter)")
            continue
        if len(pieces) > 1:
            print(f"  cluster of {m_k.sum():,} gs -> {len(pieces)} planar faces "
                  + " + ".join(f"{int(p.sum()):,}" for p in pieces))
        for p in pieces:
            mp = np.zeros_like(m_k); mp[np.nonzero(m_k)[0][p]] = True
            cl_pieces.append((float(w[mp].sum()), mp))
      cl_pieces.sort(key=lambda t: -t[0])
      for flux, m_k in cl_pieces[:args.max_lights]:
        if flux / flux_tot < args.min_flux_share:
            continue
        Pk, wk = P[m_k], w[m_k] / w[m_k].sum()
        mu = (Pk * wk[:, None]).sum(0)
        if mu[up_i] - floor_y < min_height:
            print(f"  drop: cluster at height "
                  f"{mu[up_i]-floor_y:.2f} m is a lit floor patch")
            continue
        d = Pk - mu
        ev, evec = np.linalg.eigh((d * wk[:, None]).T @ d)       # ascending
        n = evec[:, 0]
        if np.dot(n, room_c - mu) < 0:
            n = -n                                               # into the room
        if args.size_mode == "quantile":
            hs_a, off = half_extent(d @ evec[:, 2:0:-1], wk)
            hs = (args.margin * hs_a).tolist()                   # [major, minor]
            mu = mu + off[0] * evec[:, 2] + off[1] * evec[:, 1]  # recentre
        else:
            hs = (args.margin * 2.0 * np.sqrt(ev[2:0:-1])).tolist()
        # A cluster a few centimetres across cannot light a room: the fit drives
        # its radiance toward infinity and the whole optimisation goes NaN
        # (measured on Hypersim/ai_001_004, a 0.40x0.26 m "window" seen by 10%
        # of the scene). Give such a light a floor on its extent instead.
        hs = [max(h, args.min_half_size) for h in hs]
        flat = float(np.sqrt(ev[0]) / (np.sqrt(ev[1]) + 1e-9))
        if max_flat < flat <= 0.5:
            # neither a clean plane nor a compact bulb — a sunlit wall corner
            print(f"  drop: cluster flatness {flat:.2f} is neither a plane "
                  f"(<{max_flat}) nor a bulb (>0.5)")
            continue
        if flat > 0.5:                                           # blobby: a bulb
            kind = "lamp"
        elif abs(float(n @ up)) > 0.8:
            kind = "luminaire"                                   # ceiling panel
        else:
            kind = "window"                                      # vertical plane
        lights_3d.append({
            "kind": kind, "view": None, "method": "highlight_dbscan",
            "center": np.round(mu, 4).tolist(),
            "normal": np.round(n, 4).tolist(),
            "u": np.round(evec[:, 2], 4).tolist(),
            "v": np.round(evec[:, 1], 4).tolist(),
            "half_size": [round(hs[0], 3), round(hs[1], 3)],
            "n_gaussians": int(m_k.sum()),
            "flux_share": round(flux / flux_tot, 4),
            "flatness": round(flat, 3),
            "relaxed": relaxed,
            "extent": (np.abs(d).max(0) * 2).round(3).tolist(),  # lamp bbox
        })
        kept_masks.append(m_k)
        print(f"  {kind:9s} {2*hs[0]:.2f}x{2*hs[1]:.2f} m  "
              f"center {np.round(mu, 2).tolist()}  n {np.round(n, 2).tolist()}  "
              f"{int(m_k.sum()):,} gs  flux {flux/flux_tot:.0%}  flat {flat:.2f}"
              + ("  [relaxed]" if relaxed else ""))
      return lights_3d, kept_masks

    # Strict pass first. Its thresholds were tuned on a synthetic room, where a
    # window plane comes out at flatness 0.02; a real ScanNet++ scan reconstructs
    # the same kind of luminaire at 0.13-0.48, so on those scenes the strict pass
    # rejects everything. Returning no light at all is the worst outcome — the
    # scene is visibly lit — so fall back to relaxed thresholds and MARK the
    # lights, instead of exiting and losing the case.
    lights_3d, kept_masks = select(args.plane_tol, args.min_inlier,
                                   args.max_flatness, args.min_height, False)
    if not lights_3d:
        print("  strict pass kept nothing -> retrying with relaxed thresholds")
        lights_3d, kept_masks = select(
            plane_tol=max(args.plane_tol, 0.10),
            min_inlier=min(args.min_inlier, 0.10),
            max_flat=0.5,                      # accept any planar-ish cluster
            min_height=min(args.min_height, 0.0),
            relaxed=True)

    n_noise = int((labels == -1).sum())
    print(f"clusters kept {len(lights_3d)} / {labels.max()+1} "
          f"(+{n_noise:,} noise Gaussians dropped)")
    if not lights_3d:
        sys.exit("no light cluster survived — lower --pct upstream or --min-cluster")

    spec = {"scene": None,
            "detections_note": "photometric highlight clusters (no VLM): "
                               "extract_emitter c_obs percentile -> DBSCAN -> "
                               "weighted-PCA rect per cluster",
            "lights_3d": lights_3d}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(spec, open(args.out, "w"), indent=2)

    full = np.zeros_like(em)
    kept = idx[np.logical_or.reduce(kept_masks)]
    full[kept] = em[kept]
    torch.save(torch.from_numpy(full).contiguous(), args.emission_out)
    print(f"wrote {args.out} + {args.emission_out} "
          f"({len(kept):,} emitter Gaussians kept)")


if __name__ == "__main__":
    main()
