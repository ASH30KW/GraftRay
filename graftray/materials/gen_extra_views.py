"""Extra training cameras for a FIPT-Synthetic room, chosen where the dataset's own cameras see too little.

Surface points are sampled by ray casting the Mitsuba scene from the dataset camera positions; a point counts as
covered by a camera when it is inside its frustum, unoccluded and seen within --max-angle of its normal. Candidate
cameras (dataset positions jittered + random positions in the camera hull, each looking at a poorly covered point,
up = world +Y) must keep --clearance metres to every surface along a coarse ray grid and see the room (no escaping
rays). A greedy pass then picks --n views that add the most coverage to points seen by fewer than --min-cover
cameras, plus --n-interp views halfway between neighbouring dataset cameras.

Writes <out>/transforms_extra.json in the dataset's convention (NeRF/Blender GL c2w, camera_angle_x) with
file_path "extra/Image/xNNN".

  python -m graftray.materials.gen_extra_views --src <dataset with transforms_train.json> --scene <indoor_synthetic/room> --out <dir>
"""
import argparse
import json
from pathlib import Path

import mitsuba as mi
import numpy as np

mi.set_variant("cuda_ad_rgb")
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=120); ap.add_argument("--n-interp", type=int, default=30)
ap.add_argument("--n-points", type=int, default=40000); ap.add_argument("--n-cand", type=int, default=3000)
ap.add_argument("--min-cover", type=int, default=3); ap.add_argument("--max-angle", type=float, default=65.0)
ap.add_argument("--clearance", type=float, default=0.35); ap.add_argument("--aspect", type=float, default=None,
                help="H/W of the dataset images (default: read from the first train image)")
ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()
rng = np.random.default_rng(A.seed)
src, out = Path(A.src), Path(A.out); out.mkdir(parents=True, exist_ok=True)
t = json.load(open(src / "transforms_train.json")); fovx = t["camera_angle_x"]
if A.aspect is None:
    from PIL import Image
    w, h = Image.open(src / "train" / "Image" / (Path(t["frames"][0]["file_path"]).name + ".png")).size
    A.aspect = h / w
fovy = 2 * np.arctan(np.tan(fovx / 2) * A.aspect)
C2W = np.array([f["transform_matrix"] for f in t["frames"]], float)
P0 = C2W[:, :3, 3]
scene = mi.load_file(str(Path(A.scene) / "test.xml"))
UP = np.array([0.0, 1.0, 0.0])


def cast(o, d):
    """first hit distance / position / shading normal for rays o + s d (numpy, unit d); inf where nothing is hit"""
    r = mi.Ray3f(mi.Point3f(*[mi.Float(np.ascontiguousarray(o[:, k], np.float32)) for k in range(3)]),
                 mi.Vector3f(*[mi.Float(np.ascontiguousarray(d[:, k], np.float32)) for k in range(3)]))
    si = scene.ray_intersect(r)
    tt = np.array(si.t); valid = np.array(si.is_valid())
    tt[~valid] = np.inf
    p = np.stack([np.array(si.p[k]) for k in range(3)], 1); n = np.stack([np.array(si.n[k]) for k in range(3)], 1)
    return tt, p, n


def rand_dirs(n):
    v = rng.normal(size=(n, 3)); return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---- surface samples seen from the dataset cameras' positions ----
o = P0[rng.integers(0, len(P0), A.n_points * 2)]
tt, pts, nrm = cast(o, d := rand_dirs(len(o)))
ok = np.isfinite(tt) & (tt > 0.05)
pts, nrm, d = pts[ok][:A.n_points], nrm[ok][:A.n_points], d[ok][:A.n_points]
nrm = np.where(((nrm * d).sum(1) > 0)[:, None], -nrm, nrm)          # face the side the sample was seen from
print(f"{len(pts)} surface samples")


def look_c2w(eye, target):
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, UP); r /= max(np.linalg.norm(r), 1e-6); u = np.cross(r, f)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, u, -f, eye     # GL: camera looks along -z
    return M


def coverage(c2w):
    """bool over pts: inside the frustum, unoccluded, within max-angle of the normal"""
    eye = c2w[:3, 3]; R = c2w[:3, :3]
    v = pts - eye; dist = np.linalg.norm(v, axis=1); vc = v @ R                 # camera coords (GL)
    z = -vc[:, 2]
    inf = (z > 0.05) & (np.abs(vc[:, 0] / np.maximum(z, 1e-6)) < np.tan(fovx / 2)) & (np.abs(vc[:, 1] / np.maximum(z, 1e-6)) < np.tan(fovy / 2))
    ang = (-(v / dist[:, None]) * nrm).sum(1) > np.cos(np.radians(A.max_angle))
    m = inf & ang
    idx = np.nonzero(m)[0]
    if len(idx):
        th, _, _ = cast(np.repeat(eye[None], len(idx), 0), v[idx] / dist[idx, None])
        m[idx] = th > dist[idx] - 0.02
    return m


def clear(c2w):
    """camera is inside the room with room to see: a coarse ray grid in the frustum hits within (clearance, 20 m)"""
    eye = c2w[:3, 3]
    xs, ys = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 7))
    dc = np.stack([xs.ravel() * np.tan(fovx / 2), ys.ravel() * np.tan(fovy / 2), -np.ones(xs.size)], 1)
    dw = dc @ c2w[:3, :3].T; dw /= np.linalg.norm(dw, axis=1, keepdims=True)
    th, _, _ = cast(np.repeat(eye[None], len(dw), 0), dw)
    allaround, _, _ = cast(np.repeat(eye[None], 64, 0), rand_dirs(64))           # not outside the room / inside furniture
    return bool(np.all(np.isfinite(th)) and th.min() > A.clearance and np.isfinite(allaround).all() and allaround.min() > 0.15)


cov0 = np.zeros(len(pts), int)
for M in C2W:
    cov0 += coverage(M)
need = cov0 < A.min_cover
print(f"dataset cameras: {len(C2W)}; samples seen by < {A.min_cover} cameras: {need.mean():.1%}")

lo, hi = P0.min(0) - 0.3, P0.max(0) + 0.3
cands = []
tries = 0
while len(cands) < A.n_cand and tries < A.n_cand * 20:
    tries += 1
    eye = P0[rng.integers(len(P0))] + rng.normal(scale=0.35, size=3) if rng.random() < 0.6 else rng.uniform(lo, hi)
    tgt = pts[rng.choice(np.nonzero(need)[0])] if need.any() and rng.random() < 0.8 else pts[rng.integers(len(pts))]
    if np.linalg.norm(tgt - eye) < 0.6:
        continue
    M = look_c2w(eye, tgt)
    if clear(M):
        cands.append(M)
print(f"{len(cands)} valid candidates from {tries} tries")
covs = [coverage(M) for M in cands]

chosen, cov = [], cov0.copy()
for _ in range(min(A.n, len(cands))):
    gain = [((cov < A.min_cover) & c).sum() for c in covs]
    k = int(np.argmax(gain))
    if gain[k] == 0:
        break
    chosen.append(cands[k]); cov += covs[k]; covs[k] = np.zeros_like(covs[k])
print(f"greedy: {len(chosen)} views; samples seen by < {A.min_cover} cameras: {(cov0 < A.min_cover).mean():.1%} -> {(cov < A.min_cover).mean():.1%}")

# ---- halfway views between neighbouring dataset cameras ----
from scipy.spatial.transform import Rotation, Slerp
interp = []
order = rng.permutation(len(C2W))
for i in order:
    if len(interp) >= A.n_interp:
        break
    dd = np.linalg.norm(P0 - P0[i], axis=1); dd[i] = np.inf; j = int(np.argmin(dd))
    if dd[j] > 1.5:
        continue
    rot = Slerp([0, 1], Rotation.from_matrix([C2W[i][:3, :3], C2W[j][:3, :3]]))([0.5]).as_matrix()[0]
    M = np.eye(4); M[:3, :3] = rot; M[:3, 3] = (P0[i] + P0[j]) / 2
    if clear(M):
        interp.append(M)
frames = [{"file_path": f"extra/Image/x{k:03d}", "transform_matrix": M.tolist()} for k, M in enumerate(chosen + interp)]
json.dump({"camera_angle_x": fovx, "frames": frames}, open(out / "transforms_extra.json", "w"), indent=1)
print(f"wrote {len(frames)} extra views ({len(chosen)} coverage + {len(interp)} interpolated) -> {out / 'transforms_extra.json'}")
