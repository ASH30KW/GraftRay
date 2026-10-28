"""Our transport code on the ORIGINAL mesh: the oracle render.

Same integrator as gs_pt_render -- per-pixel paths, NEE + BSDF sampling under
the power heuristic, Cook-Torrance with GGX-VNDF, Russian roulette -- but the
scene is the dataset's own triangle mesh with its own declared materials
instead of the reconstruction. Geometry, normals, albedo, roughness and
metallic are all exact, so whatever error remains against the dataset image
belongs to the transport model, not to the reconstruction.

Emitters are the scene's analytic rectangles (radiance read from the XML, not
assumed), and a camera ray that reaches one returns L_e directly, so the
windows are white without any mask or patch.

Usage:
    python -m graftray.tracer.mesh_pt_render --scene <test.xml> --dataset <dir> \\
        --views 50 100 --spp 4 --denoise --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.tracer.mesh_gbuffer import build_scene                             # noqa: E402

PI = 3.14159265358979


def parse_emitters(xml_path):
    """Analytic area lights: centre / u / v / normal / half-size / radiance."""
    root = ET.parse(xml_path).getroot()
    out = []
    for sh in root.findall("shape"):
        em = sh.find("emitter")
        if em is None:
            continue
        M = np.array(sh.find(".//matrix").get("value").split(),
                     np.float64).reshape(4, 4)
        u, v, n = M[:3, 0], M[:3, 1], M[:3, 2]
        hs = [np.linalg.norm(u), np.linalg.norm(v)]
        rad = np.array([float(x) for x in
                        em.find("rgb").get("value").replace(",", " ").split()],
                       np.float32)
        out.append({"c": M[:3, 3].astype(np.float32),
                    "u": (u / hs[0]).astype(np.float32),
                    "v": (v / hs[1]).astype(np.float32),
                    "n": (n / np.linalg.norm(n)).astype(np.float32),
                    "hs": np.array(hs, np.float32),
                    "L": rad})
    return out


@wp.kernel
def mesh_pt(mesh: wp.uint64,
            v_nrm: wp.array(dtype=wp.vec3),
            v_alb: wp.array(dtype=wp.vec3),
            v_rgh: wp.array(dtype=wp.float32),
            v_met: wp.array(dtype=wp.float32),
            v_uv: wp.array(dtype=wp.vec2),
            v_tid: wp.array(dtype=wp.int32),
            tex: wp.array3d(dtype=wp.vec3),      # (n_tex, H, W) texture atlas
            tex_wh: wp.array(dtype=wp.vec2i),    # per-texture valid (w, h)
            tris: wp.array(dtype=wp.int32),
            cam_pos: wp.vec3, cam_x: wp.vec3, cam_y: wp.vec3, cam_z: wp.vec3,
            fx: wp.float32, fy: wp.float32, cx: wp.float32, cy: wp.float32,
            width: wp.int32,
            n_rects: wp.int32,
            rect_c: wp.array(dtype=wp.vec3), rect_u: wp.array(dtype=wp.vec3),
            rect_v: wp.array(dtype=wp.vec3), rect_n: wp.array(dtype=wp.vec3),
            rect_hs: wp.array(dtype=wp.vec2), rect_L: wp.array(dtype=wp.vec3),
            spp: wp.int32, max_depth: wp.int32, rr_start: wp.int32,
            seed: wp.int32, clamp_ind: wp.float32, ray_eps: wp.float32,
            spec_on: wp.float32,
            out: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    pix = tid / spp
    px = pix % width
    py = pix / width
    rng = wp.rand_init(seed, tid)

    ray_o = cam_pos
    ray_d = wp.normalize(
        cam_x * ((wp.float32(px) + wp.randf(rng) - cx) / fx)
        + cam_y * ((wp.float32(py) + wp.randf(rng) - cy) / fy) + cam_z)

    accum = wp.vec3(0.0, 0.0, 0.0)
    weight = wp.vec3(1.0, 1.0, 1.0)
    pdf_b_prev = wp.float32(0.0)

    for depth in range(max_depth):
        # nearest emitter rectangle (one-sided)
        rect_t = wp.float32(1.0e30)
        rect_i = wp.int32(-1)
        for k in range(n_rects):
            den = wp.dot(ray_d, rect_n[k])
            if den < -1.0e-6:
                t = wp.dot(rect_c[k] - ray_o, rect_n[k]) / den
                if t > 1.0e-4 and t < rect_t:
                    p = ray_o + ray_d * t
                    if wp.abs(wp.dot(p - rect_c[k], rect_u[k])) <= rect_hs[k][0] \
                            and wp.abs(wp.dot(p - rect_c[k], rect_v[k])) <= rect_hs[k][1]:
                        rect_t = t
                        rect_i = k

        q = wp.mesh_query_ray(mesh, ray_o, ray_d, 1.0e6)
        surf_t = wp.float32(1.0e30)
        if q.result:
            surf_t = q.t

        if rect_i >= 0 and rect_t < surf_t:
            L = rect_L[rect_i]
            if depth == 0:
                accum = accum + wp.cw_mul(weight, L)
            else:
                cl = -wp.dot(ray_d, rect_n[rect_i])
                A = 4.0 * rect_hs[rect_i][0] * rect_hs[rect_i][1]
                pdf_l = (rect_t * rect_t) / wp.max(A * cl, 1.0e-6)
                w_mis = (pdf_b_prev * pdf_b_prev) \
                    / wp.max(pdf_b_prev * pdf_b_prev + pdf_l * pdf_l, 1.0e-12)
                add = wp.cw_mul(weight, L) * w_mis
                if clamp_ind > 0.0:
                    add = wp.vec3(wp.min(add[0], clamp_ind),
                                  wp.min(add[1], clamp_ind),
                                  wp.min(add[2], clamp_ind))
                accum = accum + add
            break
        if not q.result:
            break

        # ---- surface: barycentric interpolation of the vertex attributes ----
        hit_p = ray_o + ray_d * q.t
        i0 = tris[q.face * 3 + 0]
        i1 = tris[q.face * 3 + 1]
        i2 = tris[q.face * 3 + 2]
        # warp's mesh_query_ray returns p = u*v0 + v*v1 + (1-u-v)*v2, not the
        # (1-u-v, u, v) most tracers use -- verified against a known triangle in
        # tests_warp_barycentric.py: weights 0.2/0.5/0.3 come back as u=0.2, v=0.5.
        # Blending in the usual order rotates every attribute one vertex round the
        # triangle, so the normal and uv gradients break at each edge and the object
        # renders visibly faceted however smooth its vertex normals are.
        w0 = q.u
        w1 = q.v
        w2 = 1.0 - q.u - q.v
        n = wp.normalize(v_nrm[i0] * w0 + v_nrm[i1] * w1 + v_nrm[i2] * w2)
        if wp.dot(n, ray_d) > 0.0:
            n = -n
        alb = v_alb[i0] * w0 + v_alb[i1] * w1 + v_alb[i2] * w2
        ti = v_tid[i0]
        if ti >= 0:
            # textured shape: look the albedo up at the HIT point's uv, not at
            # the vertices -- a 24-vertex floor otherwise carries 24 colours
            uvh = v_uv[i0] * w0 + v_uv[i1] * w1 + v_uv[i2] * w2
            uu = uvh[0] - wp.floor(uvh[0])
            vv = 1.0 - (uvh[1] - wp.floor(uvh[1]))
            tw = tex_wh[ti][0]
            th = tex_wh[ti][1]
            xi = wp.clamp(wp.int32(uu * wp.float32(tw - 1)), 0, tw - 1)
            yi = wp.clamp(wp.int32(vv * wp.float32(th - 1)), 0, th - 1)
            alb = tex[ti, yi, xi]
        rgh = wp.max(v_rgh[i0] * w0 + v_rgh[i1] * w1 + v_rgh[i2] * w2, 0.03)
        met = v_met[i0] * w0 + v_met[i1] * w1 + v_met[i2] * w2

        v = -ray_d
        NoV = wp.max(wp.dot(n, v), 1.0e-4)
        a_g = rgh * rgh
        a2 = a_g * a_g
        refl_d = alb * (1.0 - met)
        # spec_on = 0 collapses the lobe to pure Lambert: F vanishes, so the
        # diffuse loses its (1 - F) factor too and the sampler never picks
        # the specular branch. Used to compare transport against a renderer
        # whose BSDF is exactly albedo/pi, with no BSDF difference left.
        F0 = (wp.vec3(0.04, 0.04, 0.04) * (1.0 - met) + alb * met) * spec_on
        F0a = (F0[0] + F0[1] + F0[2]) / 3.0
        G1v = 2.0 * NoV / (NoV + wp.sqrt(a2 + (1.0 - a2) * NoV * NoV))
        p_spec = wp.clamp(F0a + 0.5 * (1.0 - rgh), 0.05, 0.9) * spec_on

        # ---- NEE ----
        for k in range(n_rects):
            qp = rect_c[k] \
                + rect_u[k] * ((wp.randf(rng) * 2.0 - 1.0) * rect_hs[k][0]) \
                + rect_v[k] * ((wp.randf(rng) * 2.0 - 1.0) * rect_hs[k][1])
            to_l = qp - hit_p
            r2 = wp.dot(to_l, to_l)
            r = wp.sqrt(r2)
            ld = to_l / wp.max(r, 1.0e-6)
            cx_ = wp.dot(n, ld)
            cl_ = wp.dot(rect_n[k], -ld)
            if cx_ > 0.0 and cl_ > 0.0:
                sq = wp.mesh_query_ray(mesh, hit_p + n * ray_eps, ld,
                                       r - 2.0 * ray_eps)
                if not sq.result:
                    h = wp.normalize(ld + v)
                    NoH = wp.max(wp.dot(n, h), 1.0e-4)
                    VoH = wp.max(wp.dot(v, h), 1.0e-4)
                    dn = NoH * NoH * (a2 - 1.0) + 1.0
                    D = a2 / (PI * dn * dn)
                    ks = a_g * 0.5
                    G = (cx_ / (cx_ * (1.0 - ks) + ks)) * (NoV / (NoV * (1.0 - ks) + ks))
                    F = (F0 + (wp.vec3(1.0, 1.0, 1.0) - F0)
                         * wp.pow(1.0 - VoH, 5.0)) * spec_on
                    spec = F * (D * G / (4.0 * cx_ * NoV))
                    diff = wp.cw_mul(wp.vec3(1.0, 1.0, 1.0) - F, refl_d) / PI
                    A = 4.0 * rect_hs[k][0] * rect_hs[k][1]
                    pdf_l = r2 / wp.max(A * cl_, 1.0e-6)
                    pdf_bd = p_spec * (G1v * D / (4.0 * NoV)) + (1.0 - p_spec) * (cx_ / PI)
                    w_mis = (pdf_l * pdf_l) / wp.max(pdf_l * pdf_l + pdf_bd * pdf_bd, 1.0e-12)
                    add = wp.cw_mul(weight, wp.cw_mul(diff + spec, rect_L[k])) \
                        * (A * cx_ * cl_ / wp.max(r2, 1.0e-6) * w_mis)
                    if depth > 0 and clamp_ind > 0.0:
                        add = wp.vec3(wp.min(add[0], clamp_ind),
                                      wp.min(add[1], clamp_ind),
                                      wp.min(add[2], clamp_ind))
                    accum = accum + add

        if depth + 1 >= max_depth:
            break
        # ---- BSDF sampling (diffuse-cosine / GGX-VNDF mixture) ----
        helper = wp.vec3(0.0, 1.0, 0.0)
        if wp.abs(n[1]) > 0.9:
            helper = wp.vec3(1.0, 0.0, 0.0)
        t_v = wp.normalize(wp.cross(n, helper))
        b_v = wp.cross(n, t_v)
        u0 = wp.randf(rng)
        u1 = wp.randf(rng)
        new_d = wp.vec3(0.0, 0.0, 0.0)
        if wp.randf(rng) < p_spec:
            vl = wp.vec3(wp.dot(v, t_v), wp.dot(v, b_v), wp.dot(v, n))
            Vh = wp.normalize(wp.vec3(a_g * vl[0], a_g * vl[1], vl[2]))
            ls = Vh[0] * Vh[0] + Vh[1] * Vh[1]
            T1 = wp.vec3(1.0, 0.0, 0.0)
            if ls > 1.0e-7:
                T1 = wp.vec3(-Vh[1], Vh[0], 0.0) / wp.sqrt(ls)
            T2 = wp.cross(Vh, T1)
            rr_ = wp.sqrt(u0)
            ph = 2.0 * PI * u1
            p1 = rr_ * wp.cos(ph)
            p2 = rr_ * wp.sin(ph)
            sf = 0.5 * (1.0 + Vh[2])
            p2 = (1.0 - sf) * wp.sqrt(wp.max(0.0, 1.0 - p1 * p1)) + sf * p2
            Nh = T1 * p1 + T2 * p2 + Vh * wp.sqrt(wp.max(0.0, 1.0 - p1 * p1 - p2 * p2))
            hl = wp.normalize(wp.vec3(a_g * Nh[0], a_g * Nh[1], wp.max(1.0e-6, Nh[2])))
            hh = wp.normalize(t_v * hl[0] + b_v * hl[1] + n * hl[2])
            new_d = wp.normalize(hh * (2.0 * wp.dot(v, hh)) - v)
        else:
            rr_ = wp.sqrt(u0)
            ph = 2.0 * PI * u1
            new_d = wp.normalize(t_v * (rr_ * wp.cos(ph)) + b_v * (rr_ * wp.sin(ph))
                                 + n * wp.sqrt(wp.max(0.0, 1.0 - u0)))
        NoL = wp.dot(n, new_d)
        if NoL <= 1.0e-4:
            break
        h = wp.normalize(new_d + v)
        NoH = wp.max(wp.dot(n, h), 1.0e-4)
        VoH = wp.max(wp.dot(v, h), 1.0e-4)
        dn = NoH * NoH * (a2 - 1.0) + 1.0
        D = a2 / (PI * dn * dn)
        ks = a_g * 0.5
        G = (NoL / (NoL * (1.0 - ks) + ks)) * (NoV / (NoV * (1.0 - ks) + ks))
        F = (F0 + (wp.vec3(1.0, 1.0, 1.0) - F0)
             * wp.pow(1.0 - VoH, 5.0)) * spec_on
        spec = F * (D * G / (4.0 * NoL * NoV))
        diff = wp.cw_mul(wp.vec3(1.0, 1.0, 1.0) - F, refl_d) / PI
        pdf_b = p_spec * (G1v * D / (4.0 * NoV)) + (1.0 - p_spec) * (NoL / PI)
        if pdf_b < 1.0e-6:
            break
        weight = wp.cw_mul(weight, diff + spec) * (NoL / pdf_b)
        if wp.max(weight[0], wp.max(weight[1], weight[2])) < 1.0e-3:
            break
        if rr_start > 0 and depth + 1 >= rr_start:
            q_rr = wp.clamp(wp.max(weight[0], wp.max(weight[1], weight[2])), 0.05, 0.95)
            if wp.randf(rng) > q_rr:
                break
            weight = weight / q_rr
        pdf_b_prev = pdf_b
        ray_o = hit_p + n * ray_eps
        ray_d = new_d

    wp.atomic_add(out, pix, accum / wp.float32(spp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--views", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--spp", type=int, default=4)
    ap.add_argument("--max-depth", type=int, default=64)
    ap.add_argument("--rr-start", type=int, default=4)
    ap.add_argument("--clamp", type=float, default=0.0)
    ap.add_argument("--lambert", action="store_true",
                    help="drop the specular lobe and the (1 - F) factor, "
                         "leaving albedo/pi")
    ap.add_argument("--ray-eps", type=float, default=1e-4,
                    help="ray origin offset along the normal. A triangle mesh\n                         needs only enough to clear float error; overlapping\n                         surfels need about their own half-width or the\n                         neighbour a fraction of a millimetre in front of the\n                         shading point blocks every shadow ray.")
    ap.add_argument("--denoise", action="store_true", default=False)
    ap.add_argument("--tex-res", type=int, default=1024,
                    help="textures are resampled to this square size for the "
                         "kernel atlas")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    wp.init()
    dev = "cuda:0"
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    scene_dir = Path(args.scene).parent

    sc = build_scene(args.scene)
    V, F = sc["V"], sc["F"]

    # texture atlas: one (n_tex, H, W) array the kernel can index. Mitsuba maps
    # a bitmap across the WHOLE uv unit square regardless of its pixel aspect
    # ratio -- the stretch is the scene author's, encoded in the uv, so the
    # atlas must fill the slot rather than letterbox it. Each channel is
    # resampled separately: packing RGB side by side and resizing blends
    # neighbouring CHANNELS together, which turns every texture grey.
    TH = TW = args.tex_res
    n_tex = max(len(sc["TEX"]), 1)
    atlas = np.zeros((n_tex, TH, TW, 3), np.float32)
    tex_wh = np.full((n_tex, 2), (TW, TH), np.int32)
    for i, img in sc["TEX"].items():
        for c in range(3):
            atlas[i, :, :, c] = np.asarray(
                Image.fromarray(img[:, :, c], mode="F").resize((TW, TH),
                                                               Image.BILINEAR),
                np.float32)
        print(f"  tex{i}: {img.shape[1]}x{img.shape[0]} -> {TW}x{TH} (uv-filled)")
    mesh = wp.Mesh(wp.array(V, dtype=wp.vec3, device=dev),
                   wp.array(F.reshape(-1), dtype=wp.int32, device=dev))
    tris = wp.array(F.reshape(-1), dtype=wp.int32, device=dev)
    W_n = wp.array(np.ascontiguousarray(sc["N"]), dtype=wp.vec3, device=dev)
    W_a = wp.array(np.ascontiguousarray(sc["ALB"]), dtype=wp.vec3, device=dev)
    W_r = wp.array(sc["RGH"], dtype=wp.float32, device=dev)
    W_m = wp.array(sc["MET"], dtype=wp.float32, device=dev)
    W_uv = wp.array(np.ascontiguousarray(sc["UV"]), dtype=wp.vec2, device=dev)
    W_ti = wp.array(sc["TEXID"], dtype=wp.int32, device=dev)
    W_tex = wp.array(np.ascontiguousarray(atlas), dtype=wp.vec3, device=dev)
    W_twh = wp.array(tex_wh, dtype=wp.vec2i, device=dev)
    print(f"texture atlas: {n_tex} slots of {TH}x{TW}")

    ems = parse_emitters(args.scene)
    for e in ems:
        print(f"emitter c={e['c'].round(3).tolist()} hs={e['hs'].round(3).tolist()} "
              f"L_e={e['L'].tolist()}")
    R_c = wp.array(np.stack([e["c"] for e in ems]), dtype=wp.vec3, device=dev)
    R_u = wp.array(np.stack([e["u"] for e in ems]), dtype=wp.vec3, device=dev)
    R_v = wp.array(np.stack([e["v"] for e in ems]), dtype=wp.vec3, device=dev)
    R_n = wp.array(np.stack([e["n"] for e in ems]), dtype=wp.vec3, device=dev)
    R_h = wp.array(np.stack([e["hs"] for e in ems]), dtype=wp.vec2, device=dev)
    R_L = wp.array(np.stack([e["L"] for e in ems]), dtype=wp.vec3, device=dev)

    denoiser = None
    if args.denoise:
        import ctypes, oidn
        _d = oidn.NewDevice(); oidn.CommitDevice(_d)
        _lib = oidn.__lib_oidn
        _lib.oidnSetFilter1b.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]

        def denoiser(img, alb_g, nrm_g):
            noisy = np.ascontiguousarray(img, np.float32)
            o = np.zeros_like(noisy)
            h, w = noisy.shape[:2]
            f = oidn.NewFilter(_d, "RT")
            oidn.SetSharedFilterImage(f, "color", noisy, oidn.FORMAT_FLOAT3, w, h)
            oidn.SetSharedFilterImage(f, "albedo", np.ascontiguousarray(alb_g, np.float32),
                                      oidn.FORMAT_FLOAT3, w, h)
            oidn.SetSharedFilterImage(f, "normal", np.ascontiguousarray(nrm_g, np.float32),
                                      oidn.FORMAT_FLOAT3, w, h)
            oidn.SetSharedFilterImage(f, "output", o, oidn.FORMAT_FLOAT3, w, h)
            _lib.oidnSetFilter1b(ctypes.c_void_p(f), b"hdr", True)
            oidn.CommitFilter(f); oidn.ExecuteFilter(f); oidn.ReleaseFilter(f)
            return o

    cj = json.load(open(Path(args.dataset) / "cameras.json"))
    W = int(cj["intrinsics"]["w"]); H = int(cj["intrinsics"]["h"])
    fx, fy = cj["intrinsics"]["fx"], cj["intrinsics"]["fy"]
    cx, cy = cj["intrinsics"]["cx"], cj["intrinsics"]["cy"]

    def to_srgb(x):
        return np.where(x <= 0.0031308, x * 12.92,
                        1.055 * np.clip(x, 0, None) ** (1 / 2.4) - 0.055)

    for v in args.views:
        c2w = np.array(cj["frames"][v]["c2w"], np.float32)
        buf = wp.zeros(H * W, dtype=wp.vec3, device=dev)
        t0 = time.time()
        wp.launch(mesh_pt, dim=H * W * args.spp,
                  inputs=[mesh.id, W_n, W_a, W_r, W_m, W_uv, W_ti, W_tex,
                          W_twh, tris,
                          wp.vec3(*c2w[:3, 3].tolist()), wp.vec3(*c2w[:3, 0].tolist()),
                          wp.vec3(*c2w[:3, 1].tolist()), wp.vec3(*c2w[:3, 2].tolist()),
                          wp.float32(fx), wp.float32(fy), wp.float32(cx), wp.float32(cy), W,
                          len(ems), R_c, R_u, R_v, R_n, R_h, R_L,
                          args.spp, args.max_depth, args.rr_start,
                          args.seed + v, wp.float32(args.clamp),
                          wp.float32(args.ray_eps),
                          wp.float32(0.0 if args.lambert else 1.0),
                          buf], device=dev)
        wp.synchronize()
        img = buf.numpy().reshape(H, W, 3)
        if denoiser is not None:
            gb = Path(args.out).parent / "mesh_gbuf_iif"
            a_g = (np.load(gb / f"albedo_view{v:04d}.npy")
                   if (gb / f"albedo_view{v:04d}.npy").exists() else np.zeros_like(img))
            n_g = (np.load(gb / f"normal_view{v:04d}.npy")
                   if (gb / f"normal_view{v:04d}.npy").exists() else np.zeros_like(img))
            img = denoiser(np.clip(img, 0, None), a_g, n_g)
        arr = (np.clip(to_srgb(img), 0, 1) * 255).astype(np.uint8)
        gt = np.asarray(Image.open(Path(args.dataset) / cj["frames"][v]["file_path"])
                        .convert("RGB").resize((W, H)))
        Image.fromarray(arr).save(out_dir / f"render_view{v:04d}.png")
        Image.fromarray(np.concatenate([gt, arr], 1)).save(
            out_dir / f"compare_view{v:04d}.png")
        mse = float(np.mean(((arr / 255.) - (gt / 255.)) ** 2))
        print(f"view {v}: mesh-PT {args.spp} spp in {time.time()-t0:.0f}s   "
              f"PSNR {10*np.log10(1/max(mse,1e-12)):.2f} dB")


if __name__ == "__main__":
    main()
