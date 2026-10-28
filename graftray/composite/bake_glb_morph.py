"""Bake a glTF morph-target (weights) animation into per-frame vertex arrays.

gs_pt_video.py / composite_differential.py move an inserted object rigidly; a
glb whose animation drives morph-target WEIGHTS (Alembic exports: one target
per frame) needs its vertices per frame. This reads the animation's weight
tracks, evaluates every mesh at each keyframe time (linear interpolation of the
weights), applies the node transforms the way insert_object.load_glb_pbr does
(trimesh scene graph, same geometry order, same vertex order since
process=False), and writes

    <out>.npz   V (F, N, 3) float32, N (F, N, 3) float32 (area-weighted vertex
                normals of the deformed mesh), times (F,), fps

Frame f of the bake is the object's pose at times[f]; motion.json frames pick
one with "anim_frame".

Usage:
    python -m graftray.composite.bake_glb_morph inputs/objects/love_birds_parrot.glb --out <dir>/parrot_anim.npz
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import trimesh

_CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    g = json.loads(b[20:20 + n])
    off = 20 + n
    blen = struct.unpack("<I", b[off:off + 4])[0]
    return g, b[off + 8: off + 8 + blen]


def accessor(g, bin_, i):
    a = g["accessors"][i]
    bv = g["bufferViews"][a["bufferView"]]
    dt = np.dtype(_CT[a["componentType"]]); nc = _NC[a["type"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", 0) or dt.itemsize * nc
    raw = np.frombuffer(bin_, np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * nc, offset=start)
    out = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * nc), (stride, 1)).copy()
    return out.view(dt).reshape(a["count"], nc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("glb")
    ap.add_argument("--out", required=True)
    ap.add_argument("--animation", type=int, default=0)
    A = ap.parse_args()

    g, bin_ = read_glb(A.glb)
    anim = g["animations"][A.animation]
    tracks = {}                                  # mesh index -> (times, weights (T, K))
    for ch in anim["channels"]:
        if ch["target"]["path"] != "weights":
            continue
        s = anim["samplers"][ch["sampler"]]
        t = accessor(g, bin_, s["input"]).reshape(-1)
        mesh_i = g["nodes"][ch["target"]["node"]]["mesh"]
        K = len(g["meshes"][mesh_i]["primitives"][0]["targets"])
        tracks[mesh_i] = (t, accessor(g, bin_, s["output"]).reshape(len(t), K))
    times = next(iter(tracks.values()))[0]

    scene = trimesh.load(A.glb, process=False)
    name_to_mesh = {m["name"]: i for i, m in enumerate(g["meshes"])}
    Vs, Fs, off = [], [], 0
    for name, geom in scene.geometry.items():
        mi = name_to_mesh[name]
        prim = g["meshes"][mi]["primitives"][0]
        base = accessor(g, bin_, prim["attributes"]["POSITION"]).astype(np.float32)
        assert len(base) == len(geom.vertices), f"{name}: vertex order differs from trimesh"
        dP = np.stack([accessor(g, bin_, tg["POSITION"]) for tg in prim["targets"]]).astype(np.float32)
        T_node = scene.graph.get(name)[0]
        if mi in tracks:
            W = tracks[mi][1].astype(np.float32)             # (T, K)
            V = base[None] + np.einsum("tk,knc->tnc", W, dP)
        else:
            V = np.repeat(base[None], len(times), 0)
        V = V @ T_node[:3, :3].T.astype(np.float32) + T_node[:3, 3].astype(np.float32)
        Vs.append(V); Fs.append(np.asarray(geom.faces) + off); off += len(base)
    V = np.concatenate(Vs, 1).astype(np.float32); F = np.concatenate(Fs)
    N = np.zeros_like(V)
    for t in range(len(V)):
        fn = np.cross(V[t, F[:, 1]] - V[t, F[:, 0]], V[t, F[:, 2]] - V[t, F[:, 0]])
        for k in range(3):
            np.add.at(N[t], F[:, k], fn)
    N /= np.linalg.norm(N, axis=2, keepdims=True).clip(1e-12)
    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 24.0
    np.savez_compressed(A.out, V=V, N=N.astype(np.float32), times=times.astype(np.float32), fps=np.float32(fps))
    amp = np.linalg.norm(V - V.mean(0, keepdims=True), axis=2).max()
    print(f"{A.glb}: {len(times)} frames over {times[-1]:.2f} s ({fps:.1f} fps), {V.shape[1]:,} verts, "
          f"max vertex travel {amp:.3f}; bbox {V.min((0, 1)).round(3)} .. {V.max((0, 1)).round(3)} -> {A.out}")


if __name__ == "__main__":
    main()
