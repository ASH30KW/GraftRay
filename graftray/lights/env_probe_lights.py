"""Environment-map lighting for the light-representation ablation: a cube probe at one
point, reduced by median cut to <= 64 distant point lights for gs_pt_video
--point-lights-json (shadow rays shortened by --pl-shadow-len so the walls the
probe already saw through do not occlude, the inserted object does).

Probe sources:
  pt   our own path tracer, no objects, HDR: the recovered lighting itself seen
       from the probe point -- an ideal probe of the same light estimate, so the
       comparison isolates the REPRESENTATION (distant env vs explicit near-field
       rects). Render the six faces first:
           python -m graftray.lights.env_probe_lights faces --center X Y Z    (prints the args)
           gs_pt_video.py ... --camera-stills <those args> --render-size 128 128
               --fov-deg 90 --save-hdr --out <dir>
  gs   the 3DGS radiance itself (sRGB -> linear, clipped at 1 like any LDR
       capture): what a probe built from the reconstruction sees.

  python -m graftray.lights.env_probe_lights lights --center X Y Z --source pt --faces-dir <dir> --out pl.json
  python -m graftray.lights.env_probe_lights lights --center X Y Z --source gs --ply <ply> --out pl.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# face forward directions; _still_pose builds the camera frame from (eye, target)
FACES = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def face_args(c):
    eyes, las = [], []
    for k, d in enumerate(FACES):
        e = np.asarray(c, float) + 1e-4 * k * np.array([1, 0, 0])   # stills need distinct eyes only cosmetically
        eyes += list(e); las += list(e + np.asarray(d, float))
    return eyes, las


def face_dirs(c, R, world_up):
    """per face: (R*R, 3) unit directions and per-pixel solid angles, via the same _still_pose."""
    from graftray.composite.insert_object_sweep import _still_pose
    f = (R / 2.0) / np.tan(np.radians(45.0))
    ys, xs = np.mgrid[0:R, 0:R]
    x = (xs + 0.5 - R / 2.0) / f; y = (ys + 0.5 - R / 2.0) / f
    cam = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3)
    ln = np.linalg.norm(cam, axis=1)
    dom = 1.0 / (f * f) / ln ** 3                     # cos^3 / f^2
    eyes, las = face_args(c)
    out = []
    for k in range(6):
        c2w = _still_pose(np.array(eyes[3 * k:3 * k + 3]), np.array(las[3 * k:3 * k + 3]),
                          up_world=np.asarray(world_up, np.float32))
        d = cam @ c2w[:3, :3].T
        out.append((d / np.linalg.norm(d, axis=1, keepdims=True), dom))
    return out


def median_cut(D, E, n):
    """D (N,3) dirs, E (N,3) radiance*dOmega. Split the sample set at the energy
    median along its widest angular extent until n regions; one light each."""
    th = np.arccos(np.clip(D[:, 1], -1, 1)); ph = np.arctan2(D[:, 2], D[:, 0])
    lum = E @ np.array([0.2126, 0.7152, 0.0722])
    regions = [np.arange(len(D))]
    while len(regions) < n:
        regions.sort(key=lambda r: lum[r].sum())
        r = regions.pop()
        if len(r) < 2:
            regions.append(r); break
        ext_t = th[r].max() - th[r].min()
        ext_p = (ph[r].max() - ph[r].min()) * np.sin(np.clip(th[r].mean(), 0.05, np.pi - 0.05))
        key = th[r] if ext_t >= ext_p else ph[r]
        o = r[np.argsort(key)]
        cs = np.cumsum(lum[o]); m = int(np.searchsorted(cs, cs[-1] / 2)) + 1
        m = min(max(m, 1), len(o) - 1)
        regions += [o[:m], o[m:]]
    lights = []
    for r in regions:
        e = E[r].sum(0)
        w = lum[r] + 1e-12
        d = (D[r] * w[:, None]).sum(0); d /= np.linalg.norm(d) + 1e-12
        lights.append((d, e))
    return lights


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["faces", "lights"])
    ap.add_argument("--center", type=float, nargs=3, required=True)
    ap.add_argument("--source", choices=["pt", "gs"], default="pt")
    ap.add_argument("--faces-dir", default=None, help="gs_pt_video --camera-stills --save-hdr output (hdr_f0000..5)")
    ap.add_argument("--ply", default=None)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--n-lights", type=int, default=64)
    ap.add_argument("--radius", type=float, default=50.0, help="distance of the proxy lights")
    ap.add_argument("--world-up", type=float, nargs=3, default=[0.0, 1.0, 0.0])
    ap.add_argument("--out", default=None)
    A = ap.parse_args()
    if A.mode == "faces":
        e, l = face_args(A.center)
        print("--camera-waypoints " + " ".join(f"{v:.5f}" for v in e) + " --camera-lookat " + " ".join(f"{v:.5f}" for v in l))
        return
    dirs = face_dirs(A.center, A.res, A.world_up)
    if A.source == "pt":
        imgs = [np.load(Path(A.faces_dir) / f"hdr_f{k:04d}.npy").astype(np.float64).reshape(-1, 3) for k in range(6)]
    else:
        import torch
        from gsplat.rendering import rasterization
        from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat
        from graftray.composite.insert_object_sweep import _still_pose
        xyz, q, s, op, sh, deg = load_ply_gsplat(Path(A.ply))
        g = [torch.from_numpy(a).cuda() for a in (xyz, q, s, op, sh)]
        f = (A.res / 2.0) / np.tan(np.radians(45.0))
        K = torch.tensor([[f, 0, A.res / 2], [0, f, A.res / 2], [0, 0, 1]], dtype=torch.float32, device="cuda")[None]
        eyes, las = face_args(A.center); imgs = []
        for k in range(6):
            c2w = _still_pose(np.array(eyes[3 * k:3 * k + 3]), np.array(las[3 * k:3 * k + 3]),
                              up_world=np.asarray(A.world_up, np.float32))
            im, _, _ = rasterization(*g[:4], g[4], torch.from_numpy(np.linalg.inv(c2w)).float().cuda()[None], K,
                                     A.res, A.res, sh_degree=deg, near_plane=0.01)
            x = im[0].clamp(0, 1).cpu().numpy().astype(np.float64).reshape(-1, 3)
            imgs.append(np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4))
    D = np.concatenate([d for d, _ in dirs]); dom = np.concatenate([w for _, w in dirs])
    E = np.concatenate(imgs) * dom[:, None]
    L = median_cut(D, E, A.n_lights)
    c = np.asarray(A.center, float)
    js = {"type": "multi_point", "note": f"median-cut env probe ({A.source}) at {c.tolist()}, {len(L)} lights at "
                                         f"{A.radius} m; use --pl-shadow-len",
          "center": c.tolist(), "source": A.source,
          "lights": [{"position": (c + A.radius * d).tolist(), "intensity_rgb_linear": (A.radius ** 2 * e).tolist()}
                     for d, e in L]}
    json.dump(js, open(A.out, "w"), indent=1)
    tot = E.sum(0)
    print(f"{A.source} probe at {c.round(2).tolist()}: {len(L)} lights, total irradiance-weighted "
          f"energy {tot.round(3).tolist()}, brightest light {max(np.linalg.norm(e) for _, e in L) / np.linalg.norm(tot):.1%} of it")


if __name__ == "__main__":
    main()
