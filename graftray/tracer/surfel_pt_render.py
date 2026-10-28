"""Full path tracing on the GT point cloud turned into surfels: the real oracle.

aov_pt_render.py had ground-truth materials but not ground-truth geometry: its
shadow and bounce rays were still answered by the Gaussians, and the indirect
term was computed per-Gaussian and carried to pixels by nearest neighbour. That
lookup jumps between Gaussians on 79% of adjacent pixel pairs, which is why its
noise is a fixed pattern that 8x more samples barely touches (0.0362 -> 0.0333
at 8 -> 64 spp, where Monte Carlo noise would have fallen to 35%).

Here the cloud itself is the scene. surfel_mesh turns it into a wp.Mesh and the
tracer is mesh_pt -- the same integrator (NEE + BSDF sampling under the power
heuristic, Cook-Torrance with GGX-VNDF, Russian roulette) that scored 24.10 dB
on the dataset's own triangle mesh against official Mitsuba's 23.18. Nothing in
the transport changes; only what the rays hit. Every bounce now lands on a real
surface with the true material, and the estimate is per-pixel, so the residual
noise is Monte Carlo again and falls with spp.

Surfaces none of the 208 cameras saw have no points and therefore no surfels;
rays through those gaps escape and carry no light.

Usage:
    python -m graftray.tracer.surfel_pt_render --cloud <gt_cloud.npz> \\
        --light <gt_light.json> --dataset <dir> --gbuf <aov_gbuf> \\
        --views 50 100 --spp 64 --denoise --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.tracer.mesh_pt_render import mesh_pt                               # noqa: E402
from graftray.tracer.surfel_mesh import build_surfels                            # noqa: E402


def load_rects(path):
    """gt_light.json -> the analytic emitter rectangles the kernel wants."""
    j = json.load(open(path))
    L = np.array(j["radiance_rgb_linear"], np.float32)
    out = []
    for w in j["windows"]:
        out.append({"c": np.array(w["center"], np.float32),
                    "u": np.array(w["u"], np.float32),
                    "v": np.array(w["v"], np.float32),
                    "n": np.array(w["normal"], np.float32),
                    "hs": np.array(w["half_size"], np.float32),
                    "L": L})
    return out


def make_denoiser():
    import ctypes
    import oidn
    d = oidn.NewDevice(); oidn.CommitDevice(d)
    lib = oidn.__lib_oidn
    lib.oidnSetFilter1b.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]

    def run(img, alb, nrm):
        noisy = np.ascontiguousarray(img, np.float32)
        o = np.zeros_like(noisy)
        h, w = noisy.shape[:2]
        f = oidn.NewFilter(d, "RT")
        oidn.SetSharedFilterImage(f, "color", noisy, oidn.FORMAT_FLOAT3, w, h)
        oidn.SetSharedFilterImage(f, "albedo", np.ascontiguousarray(alb, np.float32),
                                  oidn.FORMAT_FLOAT3, w, h)
        oidn.SetSharedFilterImage(f, "normal", np.ascontiguousarray(nrm, np.float32),
                                  oidn.FORMAT_FLOAT3, w, h)
        oidn.SetSharedFilterImage(f, "output", o, oidn.FORMAT_FLOAT3, w, h)
        lib.oidnSetFilter1b(ctypes.c_void_p(f), b"hdr", True)
        oidn.CommitFilter(f); oidn.ExecuteFilter(f); oidn.ReleaseFilter(f)
        return o
    return run


def to_srgb(x):
    return np.where(x <= 0.0031308, x * 12.92,
                    1.055 * np.clip(x, 0, None) ** (1 / 2.4) - 0.055)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", required=True, help="gt_cloud.npz")
    ap.add_argument("--light", required=True, help="gt_light.json")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--gbuf", default=None,
                    help="aov_gbuf dir, for the denoiser's albedo/normal guides")
    ap.add_argument("--views", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--max-depth", type=int, default=64)
    ap.add_argument("--rr-start", type=int, default=4)
    ap.add_argument("--surfel-scale", type=float, default=0.75,
                    help="surfel half-width in units of the cloud's voxel size")
    ap.add_argument("--clear-emitter-slab", type=float, default=0.15)
    ap.add_argument("--clamp", type=float, default=0.0)
    ap.add_argument("--lambert", action="store_true",
                    help="drop the specular lobe and the (1 - F) factor, "
                         "leaving albedo/pi -- for BSDF-free comparison "
                         "against another renderer's diffuse")
    ap.add_argument("--uniform", type=float, nargs=4, default=None,
                    metavar=("R", "G", "B", "ROUGH"),
                    help="override every surfel with one albedo and roughness "
                         "(metallic 0). Strips the material variation out of a "
                         "cross-renderer comparison so only transport is left.")
    ap.add_argument("--ray-eps", type=float, default=0.0,
                    help="ray origin offset along the normal; 0 = the surfel half-width")
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--glb", default=None,
                    help="insert this object into the surfel scene (same "
                         "mesh_pt integrator, so its shadows and bounces are "
                         "traced against the cloud)")
    ap.add_argument("--no-flip-y", dest="flip_y", action="store_false",
                    default=True, help="glb is already y-up (orange_armchair)")
    ap.add_argument("--object-pos", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    metavar=("X", "Y", "Z"),
                    help="world translation: v = R_y(yaw) * scale * v_local + "
                         "(X, Y, Z) -- the bench/insert_object_sweep convention")
    ap.add_argument("--object-yaw", type=float, default=0.0)
    ap.add_argument("--object-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    wp.init()
    dev = "cuda:0"
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    ems = load_rects(args.light)
    for e in ems:
        print(f"emitter c={e['c'].round(3).tolist()} hs={e['hs'].round(3).tolist()} "
              f"L_e={e['L'].tolist()}")

    sc = build_surfels(args.cloud, scale=args.surfel_scale, rects=ems,
                       slab=args.clear_emitter_slab)
    if args.uniform:
        sc["ALB"][:] = np.array(args.uniform[:3], np.float32)
        sc["RGH"][:] = args.uniform[3]
        sc["MET"][:] = 0.0
        print(f"uniform material: albedo {args.uniform[:3]} rough {args.uniform[3]}")
    if args.glb:
        from graftray.composite.insert_object import load_glb_pbr
        g = load_glb_pbr(Path(args.glb), flip_y=args.flip_y)
        th = np.radians(args.object_yaw)
        Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0],
                       [-np.sin(th), 0, np.cos(th)]], np.float32)
        Vo = (g["verts"].astype(np.float32) * args.object_scale) @ Ry.T \
            + np.array(args.object_pos, np.float32)
        No = g["vnrms"].astype(np.float32) @ Ry.T
        No /= np.linalg.norm(No, axis=1, keepdims=True).clip(1e-8)
        n0 = len(sc["V"])
        sc["V"] = np.concatenate([sc["V"], Vo]).astype(np.float32)
        sc["F"] = np.concatenate([sc["F"], g["faces"].astype(np.int32) + n0])
        sc["N"] = np.concatenate([sc["N"], No]).astype(np.float32)
        sc["ALB"] = np.concatenate([sc["ALB"], g["vcols"].astype(np.float32)[:, :3]])
        sc["RGH"] = np.concatenate([sc["RGH"], g["vrough"].astype(np.float32).reshape(-1)])
        sc["MET"] = np.concatenate([sc["MET"], g["vmetal"].astype(np.float32).reshape(-1)])
        sc["UV"] = np.concatenate([sc["UV"], np.zeros((len(Vo), 2), np.float32)])
        sc["TEXID"] = np.concatenate([sc["TEXID"], np.full(len(Vo), -1, np.int32)])
        print(f"object {Path(args.glb).name}: {len(g['faces']):,} tris, "
              f"bbox {Vo.min(0).round(2).tolist()} .. {Vo.max(0).round(2).tolist()}")
    V, F = sc["V"], sc["F"]
    t0 = time.time()
    mesh = wp.Mesh(wp.array(V, dtype=wp.vec3, device=dev),
                   wp.array(F.reshape(-1), dtype=wp.int32, device=dev))
    wp.synchronize()
    print(f"BVH built in {time.time()-t0:.1f}s")

    tris = wp.array(F.reshape(-1), dtype=wp.int32, device=dev)
    W_n = wp.array(np.ascontiguousarray(sc["N"]), dtype=wp.vec3, device=dev)
    W_a = wp.array(np.ascontiguousarray(sc["ALB"]), dtype=wp.vec3, device=dev)
    W_r = wp.array(sc["RGH"], dtype=wp.float32, device=dev)
    W_m = wp.array(sc["MET"], dtype=wp.float32, device=dev)
    W_uv = wp.array(np.ascontiguousarray(sc["UV"]), dtype=wp.vec2, device=dev)
    W_ti = wp.array(sc["TEXID"], dtype=wp.int32, device=dev)
    # TEXID is -1 everywhere, so this atlas is never sampled; the kernel still
    # needs a well-formed array to bind.
    W_tex = wp.array(np.zeros((1, 1, 1, 3), np.float32), dtype=wp.vec3, device=dev)
    W_twh = wp.array(np.ones((1, 2), np.int32), dtype=wp.vec2i, device=dev)

    R_c = wp.array(np.stack([e["c"] for e in ems]), dtype=wp.vec3, device=dev)
    R_u = wp.array(np.stack([e["u"] for e in ems]), dtype=wp.vec3, device=dev)
    R_v = wp.array(np.stack([e["v"] for e in ems]), dtype=wp.vec3, device=dev)
    R_n = wp.array(np.stack([e["n"] for e in ems]), dtype=wp.vec3, device=dev)
    R_h = wp.array(np.stack([e["hs"] for e in ems]), dtype=wp.vec2, device=dev)
    R_L = wp.array(np.stack([e["L"] for e in ems]), dtype=wp.vec3, device=dev)

    # Overlapping surfels look like they should need a ray offset near their
    # own half-width to stop a neighbour swallowing the shadow ray, but that
    # trades self-shadowing for light leaking through the surface: measured
    # against Mitsuba on identical geometry and a matched Lambert BSDF, 7.5 mm
    # runs 5.2% bright and 0.1 mm agrees to 1.1%. Keep it small.
    ray_eps = args.ray_eps if args.ray_eps > 0 else 1e-4
    print(f"ray offset {ray_eps*1000:.2f} mm")

    denoiser = make_denoiser() if args.denoise else None
    gb = Path(args.gbuf) if args.gbuf else None

    cj = json.load(open(Path(args.dataset) / "cameras.json"))
    R = args.res
    s = R / float(cj["intrinsics"]["w"])
    fx, fy = cj["intrinsics"]["fx"] * s, cj["intrinsics"]["fy"] * s
    cx, cy = cj["intrinsics"]["cx"] * s, cj["intrinsics"]["cy"] * s

    for v in args.views:
        c2w = np.array(cj["frames"][v]["c2w"], np.float32)
        buf = wp.zeros(R * R, dtype=wp.vec3, device=dev)
        t0 = time.time()
        wp.launch(mesh_pt, dim=R * R * args.spp,
                  inputs=[mesh.id, W_n, W_a, W_r, W_m, W_uv, W_ti, W_tex,
                          W_twh, tris,
                          wp.vec3(*c2w[:3, 3].tolist()),
                          wp.vec3(*c2w[:3, 0].tolist()),
                          wp.vec3(*c2w[:3, 1].tolist()),
                          wp.vec3(*c2w[:3, 2].tolist()),
                          wp.float32(fx), wp.float32(fy),
                          wp.float32(cx), wp.float32(cy), R,
                          len(ems), R_c, R_u, R_v, R_n, R_h, R_L,
                          args.spp, args.max_depth, args.rr_start,
                          args.seed + v, wp.float32(args.clamp),
                          wp.float32(ray_eps),
                          wp.float32(0.0 if args.lambert else 1.0),
                          buf], device=dev)
        wp.synchronize()
        dt = time.time() - t0
        img = buf.numpy().reshape(R, R, 3)
        np.save(out_dir / f"hdr_view{v:04d}.npy", img)

        if denoiser is not None:
            zero = np.zeros_like(img)
            a_g = (np.load(gb / f"albedo_view{v:04d}.npy")
                   if gb and (gb / f"albedo_view{v:04d}.npy").exists() else zero)
            n_g = (np.load(gb / f"normal_view{v:04d}.npy")
                   if gb and (gb / f"normal_view{v:04d}.npy").exists() else zero)
            img = denoiser(np.clip(img, 0, None), a_g, n_g)

        arr = (np.clip(to_srgb(img), 0, 1) * 255).astype(np.uint8)
        gt = np.asarray(Image.open(Path(args.dataset) / cj["frames"][v]["file_path"])
                        .convert("RGB").resize((R, R)))
        Image.fromarray(arr).save(out_dir / f"render_view{v:04d}.png")
        Image.fromarray(np.concatenate([gt, arr], 1)).save(
            out_dir / f"compare_view{v:04d}.png")
        mse = float(np.mean(((arr / 255.) - (gt / 255.)) ** 2))
        print(f"view {v}: surfel-PT {args.spp} spp in {dt:.0f}s   "
              f"PSNR {10*np.log10(1/max(mse,1e-12)):.2f} dB")
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
