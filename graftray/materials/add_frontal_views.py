"""Append FRONTAL views of surfaces the rgbx dataset only saw at grazing angles.

rgb2x normals are good seen face-on (~18 deg) and 70-90 deg off seen obliquely, and a
per-Gaussian median over mostly-oblique views stays wrong. For every visible Gaussian
this finds the smallest angle between its geometric normal and the direction to any
dataset camera that actually sees it (depth test against the 3DGS depth); Gaussians
never seen within --max-angle are binned into --cell voxels per normal direction, and
the fullest bins get a camera on their normal, looking straight at them:

  * eye = bin centre + normal * d, d tried from --dist (near) outwards; the first d whose
    centre depth reaches the bin is kept (clear line of sight, near plane 0.01);
  * nothing clear (a small room: the opposite wall is in the way, or the eye would sit
    outside the room): the camera is placed at --see-through-dist and given a near plane
    just in front of the target (target distance - --clip-margin), so whatever stands
    between is clipped away -- the view looks THROUGH the wall. The frame stores "near",
    which median_mdepth_allseeds_mt.py / normal_mdepth_allseeds_mt.py honour.

Images are rendered like render_for_rgbx.py (3DGS RGB at the dataset intrinsics) with
that near plane; cameras.json gets the frames (backup *.before_frontal).

  python -m graftray.materials.add_frontal_views <ply> <dataset> --normals <normals.npy> [--max-views 30]
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from gsplat.rendering import rasterization

import graftray.materials.render_for_rgbx as R
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat, look_at_view


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply"); ap.add_argument("dataset")
    ap.add_argument("--normals", required=True, help="geometric per-Gaussian normals (gs_normals.py normals.npy)")
    ap.add_argument("--max-angle", type=float, default=35.0, help="a view within this of the normal counts as frontal")
    ap.add_argument("--cell", type=float, default=0.5)
    ap.add_argument("--min-points", type=int, default=300)
    ap.add_argument("--max-views", type=int, default=30)
    ap.add_argument("--views-per-bin", type=int, default=2, help="frontal views per bin (slightly different offsets)")
    ap.add_argument("--dist", type=float, nargs=2, default=(0.9, 2.2))
    ap.add_argument("--see-through-dist", type=float, default=1.6)
    ap.add_argument("--clip-margin", type=float, default=0.35)
    ap.add_argument("--world-up", type=float, nargs=3, default=(0.0, 1.0, 0.0))
    ap.add_argument("--prefix", default="front")
    ap.add_argument("--min-planar", type=float, default=0.6, help="share of the central 60%% at the target's distance")
    ap.add_argument("--max-empty", type=float, default=0.25, help="largest share of empty (no-depth) pixels")
    ap.add_argument("--dry-run", action="store_true")
    A = ap.parse_args()
    dev = "cuda"
    up = np.asarray(A.world_up, np.float32); up /= np.linalg.norm(up); R.WORLD_UP = up
    ds = Path(A.dataset); cams = json.load(open(ds / "cameras.json")); it = cams["intrinsics"]
    W, H, fx, fy, cx, cy = it["w"], it["h"], it["fx"], it["fy"], it["cx"], it["cy"]
    xyz, quats, scales, opacity, colors_sh, sh_degree = load_ply_gsplat(Path(A.ply))
    op = opacity.reshape(-1); vis_g = op > 0.5
    nrm = np.load(A.normals).astype(np.float32); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    g = tuple(torch.from_numpy(a).to(dev) for a in (xyz, quats, scales, opacity, colors_sh))
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    X = torch.from_numpy(xyz).to(dev); N = torch.from_numpy(nrm).to(dev)
    best = torch.full((len(xyz),), 180.0, device=dev); seen = torch.zeros(len(xyz), dtype=torch.bool, device=dev)
    toward = torch.zeros_like(X)                      # sum of directions to the cameras that saw each Gaussian
    room = np.mean([np.linalg.inv(np.array(f["w2c"]))[:3, 3] for f in cams["frames"]], 0)

    def render(w2c, near, mode="RGB+ED"):
        im, _, _ = rasterization(*g[:4], g[4], torch.from_numpy(w2c).float().to(dev)[None], K, W, H,
                                 sh_degree=sh_degree, near_plane=near, render_mode=mode)
        return im[0]

    # ---- smallest viewing angle per Gaussian over the existing views ----
    for f in cams["frames"]:
        w2c = np.array(f["w2c"], np.float32); near = float(f.get("near", 0.01))
        d = render(w2c, near)[..., 3]
        Rt = torch.from_numpy(w2c).to(dev)
        cam = X @ Rt[:3, :3].T + Rt[:3, 3]; z = cam[:, 2]; zc = z.clamp(min=1e-3)
        u = (fx * cam[:, 0] / zc + cx).long(); v = (fy * cam[:, 1] / zc + cy).long()
        ok = (z > near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        rz = d[v.clamp(0, H - 1), u.clamp(0, W - 1)]
        ok &= (rz > 1e-4) & ((rz - z).abs() / zc < 0.03)
        eye = torch.from_numpy(np.linalg.inv(w2c)[:3, 3]).to(dev)
        to_cam = eye - X; to_cam = to_cam / to_cam.norm(dim=1, keepdim=True)
        ang = torch.rad2deg(torch.arccos((N * to_cam).sum(1).abs().clamp(max=1)))
        best = torch.where(ok, torch.minimum(best, ang), best); seen |= ok
        toward[ok] += to_cam[ok]
    best = best.cpu().numpy(); seen = seen.cpu().numpy(); toward = toward.cpu().numpy()
    bad = vis_g & seen & (best > A.max_angle)
    print(f"{int((vis_g & seen).sum()):,} visible Gaussians seen; {int(bad.sum()):,} never within {A.max_angle} deg "
          f"({100 * bad.sum() / max((vis_g & seen).sum(), 1):.1f}%), median best angle of those {np.median(best[bad]):.0f} deg")
    # ---- bins: voxel x normal direction (6 axis buckets) ----
    hx, hn = xyz[bad], nrm[bad]
    hn = hn * np.sign((toward[bad] * hn).sum(1, keepdims=True) + 1e-9)    # face the side its observers stood on
    axis = np.argmax(np.abs(hn), 1) * 2 + (hn[np.arange(len(hn)), np.argmax(np.abs(hn), 1)] > 0)
    key = np.concatenate([np.floor(hx / A.cell).astype(np.int64), axis[:, None]], 1)
    left = np.ones(len(hx), bool)                     # greedy: a placed view crosses off what it sees face-on
    uk, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    print(f"{int((cnt >= A.min_points).sum())} bins with >= {A.min_points} such Gaussians")
    Hx = torch.from_numpy(hx).to(dev); Hn = torch.from_numpy(hn).to(dev)

    def covered(w2c, near):
        d = render(w2c, near)[..., 3]; Rt = torch.from_numpy(w2c).float().to(dev)
        cam = Hx @ Rt[:3, :3].T + Rt[:3, 3]; z = cam[:, 2]; zc = z.clamp(min=1e-3)
        u = (fx * cam[:, 0] / zc + cx).long(); v = (fy * cam[:, 1] / zc + cy).long()
        ok = (z > near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        rz = d[v.clamp(0, H - 1), u.clamp(0, W - 1)]; ok &= (rz > 1e-4) & ((rz - z).abs() / zc < 0.03)
        eye = torch.from_numpy(np.linalg.inv(w2c)[:3, 3]).float().to(dev)
        tc = eye - Hx; tc = tc / tc.norm(dim=1, keepdim=True)
        ang = torch.rad2deg(torch.arccos((Hn * tc).sum(1).abs().clamp(max=1)))
        return (ok & (ang < A.max_angle)).cpu().numpy()
    if not A.dry_run:
        for name in ("cameras.json", "meta/transforms.json"):
            p = ds / name
            if p.exists() and not (ds / (name + ".before_frontal")).exists():
                shutil.copy(p, ds / (name + ".before_frontal"))
    tf = json.load(open(ds / "meta/transforms.json")) if (ds / "meta/transforms.json").exists() else None
    start = len(cams["frames"]); got = 0; rng = np.random.default_rng(0); log = []
    tried = set()
    while got < A.max_views:
        cnt_l = np.bincount(inv[left], minlength=len(uk)); cnt_l[list(tried)] = 0
        bi = int(np.argmax(cnt_l))
        if cnt_l[bi] < A.min_points:
            break
        tried.add(bi)
        m = (inv == bi) & left; c = hx[m].mean(0); n = hn[m].mean(0); n /= np.linalg.norm(n) + 1e-9
        for k in range(A.views_per_bin):
            jit = rng.normal(0, 0.12, 3) if k else np.zeros(3)
            v = n + jit; v /= np.linalg.norm(v)
            placed = None
            for dist in np.linspace(A.dist[0], A.dist[1], 6):
                eye = (c + v * dist).astype(np.float32)
                if abs(float(v @ up)) > 0.97:
                    break
                w2c = look_at_view(eye=eye, target=c.astype(np.float32), up=up)
                dd = render(w2c, 0.01)[..., 3].cpu().numpy()
                ctr = np.median(dd[H // 2 - 6:H // 2 + 6, W // 2 - 6:W // 2 + 6])
                if abs(ctr - dist) < 0.1 * dist and np.percentile(dd, 5) > 0.3:
                    placed = (eye, w2c, 0.01, "clear"); break
            if placed is None and abs(float(v @ up)) <= 0.97:          # look through what is in the way
                dist = A.see_through_dist; eye = (c + v * dist).astype(np.float32)
                w2c = look_at_view(eye=eye, target=c.astype(np.float32), up=up)
                near = max(dist - A.clip_margin, 0.05)
                dd = render(w2c, near)[..., 3].cpu().numpy()
                ctr = np.median(dd[H // 2 - 6:H // 2 + 6, W // 2 - 6:W // 2 + 6])
                if abs(ctr - dist) < 0.15 * dist:
                    placed = (eye, w2c, near, "see-through")
            if placed is None:
                continue
            eye, w2c, near, how = placed
            dd = render(w2c, near)[..., 3].cpu().numpy(); dist_c = float(np.linalg.norm(eye - c))
            ctr = dd[H // 5:4 * H // 5, W // 5:4 * W // 5]
            planar = float((np.abs(ctr - dist_c) < 0.2 * dist_c).mean()); empty = float((dd < 1e-3).mean())
            if planar < A.min_planar or empty > A.max_empty:
                log.append(("rejected", c.round(2).tolist(), f"planar {planar:.2f} empty {empty:.2f}", int(cnt_l[bi]), 0))
                continue
            cv = covered(w2c, near); left &= ~cv
            log.append((how, c.round(2).tolist(), n.round(2).tolist(), int(cnt_l[bi]), int(cv.sum())))
            if A.dry_run:
                got += 1; continue
            kk = start + got; nm = f"{A.prefix}_{kk:04d}"
            img = render(w2c, near, "RGB")[..., :3].clamp(0, 1).cpu().numpy()
            Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(ds / "images" / f"{nm}.png")
            c2w = np.linalg.inv(w2c).astype(np.float32)
            fr = {"file_path": f"images/{nm}.png", "eye_world": eye.tolist(), "target_world": c.tolist(),
                  "c2w": c2w.tolist(), "w2c": w2c.astype(np.float32).tolist()}
            if near > 0.01:
                fr["near"] = float(near)
            cams["frames"].append(fr)
            if tf is not None:
                tf["frames"].append({"file_path": f"./images/{nm}", "rotation": 0.0,
                                     "transform_matrix": R.c2w_opengl_from_w2c_opencv(w2c).tolist()})
            got += 1
    for l in log:
        print("  ", *l)
    print(f"still never seen within {A.max_angle} deg after these views: {int(left.sum()):,} of {len(left):,}")
    if not A.dry_run:
        json.dump(cams, open(ds / "cameras.json", "w"), indent=1)
        if tf is not None:
            json.dump(tf, open(ds / "meta/transforms.json", "w"), indent=1)
    print(f"added {got} frontal views ({sum(1 for l in log if l[0] == 'see-through')} see-through)"
          + (" [dry run]" if A.dry_run else f": {A.prefix}_{start:04d}..{A.prefix}_{start + got - 1:04d}"))


if __name__ == "__main__":
    main()
