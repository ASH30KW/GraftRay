#!/usr/bin/env python
"""Bake a Y-up copy of a 3DGS/2DGS PLY so viewers that assume +Y up (SuperSplat,
PlayCanvas, …) show the scene the right way round.

The datasets under projects/ disagree about which way is up — our own
inputs/rooms scenes are -Y up, FIPT-Real is ±Y, Replica and Hypersim are +Z up,
ScanNet++ is -Z up — so a stock viewer lays half of them on their side. The up
vector is derived from the scene's own cameras.json (see cameras_io.scene_up),
and the rotation taking it onto +Y is applied to every orientation-carrying
field: positions, normals, the per-Gaussian rotation quaternions, and the
view-dependent SH bands.

A sidecar `upright.json` records the rotation so camera poses authored in the
rotated (viewer) frame can be mapped back to the scene frame — see
render_camera_path.py --pre-rotate.

  python -m graftray.io.ply_upright \
      projects/ScanNet++/0a7cc12c0e_2dgs            # scene dir: finds ply + cameras
  ... ply_upright.py --ply <in.ply> --up 0 0 -1 --out <out.ply>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.cameras_io import (VIEWER_PLY_ROTATION, load_cameras, scene_up,  # noqa: E402
                        up_axis_name, upright_rotation)

# Real-SH basis constants, matching the 3DGS/gsplat convention.
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
         -1.0925484305920792, 0.5462742152960396]
SH_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
         0.3731763325901154, -0.4570457994644658, 1.445305721320277,
         -0.5900435899266435]


def sh_basis(l, d):
    """Real SH band `l` evaluated at unit directions d (3, N) -> (2l+1, N)."""
    x, y, z = d
    if l == 1:
        return SH_C1 * np.stack([-y, z, -x])
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    if l == 2:
        return np.stack([SH_C2[0] * xy, SH_C2[1] * yz, SH_C2[2] * (2 * zz - xx - yy),
                         SH_C2[3] * xz, SH_C2[4] * (xx - yy)])
    if l == 3:
        return np.stack([SH_C3[0] * y * (3 * xx - yy), SH_C3[1] * xy * z,
                         SH_C3[2] * y * (4 * zz - xx - yy),
                         SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
                         SH_C3[4] * x * (4 * zz - xx - yy), SH_C3[5] * z * (xx - yy),
                         SH_C3[6] * x * (xx - 3 * yy)])
    raise ValueError(l)


def sh_rotation(l, R, n=4096, seed=0):
    """Matrix taking band-l SH *coefficients* through the rotation R.

    Rotating the object by R means the colour seen along d' must equal the old
    colour along R^T d'. Writing Y_l(R^T d) = M Y_l(d), the coefficients map as
    c' = M^T c. M is recovered by least squares on sampled directions — exact
    (SH rotation is linear within a band) and far less error-prone than hand-
    coding Wigner-D matrices."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(3, n))
    d /= np.linalg.norm(d, axis=0, keepdims=True)
    A = sh_basis(l, d)                      # (2l+1, n)
    B = sh_basis(l, R.T @ d)                # (2l+1, n)
    # lstsq solves A^T X = B^T, i.e. X^T A = B, so X^T is the M above and the
    # coefficient map c' = M^T c is exactly X.
    X, *_ = np.linalg.lstsq(A.T, B.T, rcond=None)
    return X


def quat_mul(a, b):
    """Hamilton product of wxyz quaternions; a,b broadcastable (..., 4)."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def mat_to_quat(R):
    """3x3 rotation -> wxyz quaternion."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                         (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[i + 1], q[j + 1], q[k + 1] = 0.25 * s, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    return q


PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1",
             "uint8": "u1", "int": "i4", "int32": "i4", "short": "i2", "ushort": "u2"}


def read_ply(path: Path):
    """Binary-little-endian PLY -> (header_text, structured ndarray). Reads the
    body straight into a structured array, which is ~10x faster than plyfile on
    the 2M-Gaussian dumps here."""
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            chunk = f.readline()
            if not chunk:
                raise ValueError(f"{path}: no end_header")
            header += chunk
        txt = header.decode("ascii")
        if "binary_little_endian" not in txt:
            raise ValueError(f"{path}: only binary_little_endian PLYs are supported")
        n = int(re.search(r"element vertex (\d+)", txt).group(1))
        props = re.findall(r"property (\S+) (\S+)", txt)
        dt = np.dtype([(name, PLY_TYPES[typ]) for typ, name in props])
        data = np.fromfile(f, dtype=dt, count=n)
    if len(data) != n:
        raise ValueError(f"{path}: expected {n} vertices, read {len(data)}")
    return txt, data


def write_ply(path: Path, header: str, data: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        data.tofile(f)


def rotate_ply(data: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Apply a world rotation to every orientation-carrying field, in place."""
    names = set(data.dtype.names)
    out = data.copy()

    xyz = np.stack([out["x"], out["y"], out["z"]], axis=-1)
    xyz = xyz @ R.T
    out["x"], out["y"], out["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    if {"nx", "ny", "nz"} <= names:
        nrm = np.stack([out["nx"], out["ny"], out["nz"]], axis=-1) @ R.T
        out["nx"], out["ny"], out["nz"] = nrm[:, 0], nrm[:, 1], nrm[:, 2]

    if {"rot_0", "rot_1", "rot_2", "rot_3"} <= names:
        q = np.stack([out[f"rot_{i}"] for i in range(4)], axis=-1).astype(np.float64)
        q = quat_mul(mat_to_quat(R)[None, :], q)        # world rotation pre-multiplies
        q /= np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-12)
        for i in range(4):
            out[f"rot_{i}"] = q[..., i].astype(np.float32)

    n_rest = sum(1 for nm in names if nm.startswith("f_rest_"))
    if n_rest:
        per_ch = n_rest // 3                            # 3, 8 or 15
        deg = {3: 1, 8: 2, 15: 3}.get(per_ch)
        if deg is None:
            raise ValueError(f"unexpected f_rest count {n_rest}")
        # layout: [ch0 bands..., ch1 bands..., ch2 bands...], bands in order 1..deg
        rest = np.stack([out[f"f_rest_{i}"] for i in range(n_rest)], axis=-1)
        rest = rest.reshape(-1, 3, per_ch)
        off = 0
        for l in range(1, deg + 1):
            k = 2 * l + 1
            M = sh_rotation(l, R)
            rest[:, :, off:off + k] = rest[:, :, off:off + k] @ M.T   # row vectors
            off += k
        rest = rest.reshape(-1, n_rest)
        for i in range(n_rest):
            out[f"f_rest_{i}"] = rest[:, i].astype(np.float32)
    return out


def write_sidecar_for(src_ply: Path, rotated_ply: Path, up):
    """Recover the rotation that took src_ply to rotated_ply and record it, so a
    hand-made Y-up copy (NFINITE already ships `point_cloud_yup*.ply`) plugs into
    the same --pre-rotate path as a freshly baked one. No new PLY is written."""
    _, a = read_ply(src_ply)
    _, b = read_ply(rotated_ply)
    if len(a) != len(b):
        sys.exit(f"vertex counts differ ({len(a):,} vs {len(b):,}) — can't fit a rotation; "
                 f"point --sidecar-for at a copy with the same splats")
    n = min(len(a), 200_000)
    A = np.stack([a["x"][:n], a["y"][:n], a["z"][:n]], axis=-1).astype(np.float64)
    B = np.stack([b["x"][:n], b["y"][:n], b["z"][:n]], axis=-1).astype(np.float64)
    R = np.linalg.lstsq(A, B, rcond=None)[0].T          # A R^T = B
    resid = np.abs(A @ R.T - B).max()
    scale = np.abs(A).max()
    if resid > 1e-4 * max(scale, 1.0) or abs(np.linalg.det(R) - 1) > 1e-4:
        sys.exit(f"{rotated_ply.name} is not a pure rotation of {src_ply.name} "
                 f"(residual {resid:.3g}, det {np.linalg.det(R):.4f})")
    R = np.round(R, 12)
    side = rotated_ply.with_name("upright.json")
    side.write_text(json.dumps({
        "_comment": "recovered by ply_upright.py --sidecar-for; rotation = scene frame -> "
                    "this file's frame. p_scene = rotation^T @ viewer_rotation^T @ p_viewer.",
        "rotation": R.tolist(), "world_up": list(map(float, up)), "viewer": "supersplat",
        "viewer_rotation": VIEWER_PLY_ROTATION.tolist(),
        "upright_rotation": (VIEWER_PLY_ROTATION @ R).tolist(),
        "source_ply": str(src_ply), "upright_ply": str(rotated_ply)}, indent=2))
    print(f"  recovered rotation (residual {resid:.2e}):\n{np.round(R, 4)}")
    print(f"  in-viewer up = {np.round((VIEWER_PLY_ROTATION @ R) @ np.asarray(up), 3).tolist()}"
          f"  (want [0, 1, 0])")
    print(f"  wrote {side}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", nargs="?", help="scene dir holding cameras.json + point_cloud/")
    ap.add_argument("--ply", help="input PLY (default: <scene>/point_cloud/iteration_<max>/point_cloud.ply)")
    ap.add_argument("--cameras", help="cameras.json to derive the up axis from (default: <scene>)")
    ap.add_argument("--up", type=float, nargs=3, help="world up, overriding the camera-derived one")
    ap.add_argument("--out", help="output PLY (default: <input>_upright.ply)")
    ap.add_argument("--viewer", choices=["supersplat", "none"], default="supersplat",
                    help="supersplat (default): pre-divide the 180°-about-Z the editor "
                         "applies to every PLY, so the file lands Y-up *in the editor*. "
                         "none: plain Y-up file for tools that do no such rotation.")
    ap.add_argument("--sidecar-for", metavar="ROTATED.PLY",
                    help="don't bake: recover the rotation of an already-rotated copy "
                         "(e.g. NFINITE's point_cloud_yup.ply) by fitting it against the "
                         "source PLY, and write just the upright.json next to it")
    ap.add_argument("--force", action="store_true", help="rewrite even if the output exists")
    args = ap.parse_args()

    ply = Path(args.ply) if args.ply else None
    if ply is None:
        if not args.scene:
            sys.exit("give a scene dir or --ply")
        pcs = sorted((Path(args.scene) / "point_cloud").glob("iteration_*/point_cloud.ply"),
                     key=lambda p: int(p.parent.name.split("_")[-1]))
        if not pcs:
            sys.exit(f"no point_cloud/iteration_*/point_cloud.ply under {args.scene}")
        ply = pcs[-1]

    if args.up:
        up = np.array(args.up, dtype=np.float64)
        src = "--up"
    else:
        cams = load_cameras(args.cameras or args.scene or ply.parents[2])
        up = scene_up(cams)
        src = f"cameras ({up_axis_name(cams)})"

    if args.sidecar_for:
        write_sidecar_for(ply, Path(args.sidecar_for), up)
        return

    R_up = upright_rotation(up)
    V = VIEWER_PLY_ROTATION if args.viewer == "supersplat" else np.eye(3)
    R = V.T @ R_up                      # bake R, viewer adds V -> net R_up (Y-up)
    out = Path(args.out) if args.out else ply.with_name(f"{ply.stem}_upright.ply")
    side = out.with_name("upright.json")
    print(f"  up = {np.round(up, 3).tolist()}  from {src}")
    print(f"  scene -> Y-up      =\n{np.round(R_up, 4)}")
    print(f"  baked into the PLY =\n{np.round(R, 4)}   (viewer={args.viewer})")

    if np.allclose(R, np.eye(3), atol=1e-6):
        print(f"  already upright in the {args.viewer} viewer — nothing to bake")
        side.write_text(json.dumps({"rotation": np.eye(3).tolist(), "world_up": up.tolist(),
                                    "viewer": args.viewer,
                                    "viewer_rotation": V.tolist(),
                                    "source_ply": str(ply), "upright_ply": str(ply)}, indent=2))
        return
    if out.exists() and not args.force:
        print(f"  {out} exists — pass --force to rewrite")
        return

    print(f"  reading {ply} …")
    header, data = read_ply(ply)
    print(f"  {len(data):,} Gaussians, {len(data.dtype.names)} properties")
    data = rotate_ply(data, R)
    write_ply(out, header, data)
    side.write_text(json.dumps({
        "_comment": "rotation = applied to the PLY (scene frame -> baked file frame). "
                    "The viewer then adds viewer_rotation on top, landing Y-up. To map a "
                    "pose authored in the viewer back to scene coords: p_scene = "
                    "rotation^T @ viewer_rotation^T @ p_viewer.",
        "rotation": R.tolist(), "world_up": up.tolist(), "viewer": args.viewer,
        "viewer_rotation": V.tolist(), "upright_rotation": R_up.tolist(),
        "source_ply": str(ply), "upright_ply": str(out)}, indent=2))
    print(f"  wrote {out}  ({out.stat().st_size / 1e6:.0f} MB)")
    print(f"  wrote {side}")


if __name__ == "__main__":
    main()
