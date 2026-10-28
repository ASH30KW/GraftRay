"""Mitsuba-style per-PIXEL path tracer over a 3DGS scene, for tours and videos.

A sibling of gs_pt_render.py that adds what a moving shot needs: waypoint
cameras (--camera-waypoints/--camera-lookat, --camera-stills), a light
timeline, per-pixel textures on the inserted glbs (--object-perpixel) and
supersampling (--ssaa).

Original header follows.

Mitsuba-style per-PIXEL path tracer over a 3DGS scene.

The straight transplant of Mitsuba's `path` integrator, replacing triangle
meshes with the Gaussian scene:

    for every pixel, spp times:
        camera ray
        loop up to max_depth:
            hit = closest of {analytic emitter rects, Gaussian BVH}
            emitter hit -> add L_e on the CAMERA ray only (NEE covers the rest),
                           path ends
            surface hit -> NEE: one random point per rect, shadow ray, add
                           albedo/pi * L_e*A * cos*cos'/r^2 * vis
                           then cosine-sample the next direction,
                           throughput *= albedo*(1-metal)

Because the emitters are analytic rectangles handled by the integrator, all the
rasteriser-era patches disappear: no emissive-Gaussian mask (a camera ray that
reaches a rect just returns L_e — window frames occlude it naturally), no fixed
sample table (every shadow ray draws its own point on the rect), no bounce-depth
gathers (the loop recurses), per-pixel rather than per-Gaussian shading.

Not differentiable and not fast — this is the EVALUATION renderer. The fit
keeps its rasterised forward.

Usage:
    python -m graftray.tracer.gs_pt_render --ply <scene.ply> --dataset <dir> \\
        --materials-dir <mats> --light <light.json> --emitter-pt <mask.pt> \\
        --views 50 100 --spp 64 --max-depth 6 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat                 # noqa: E402
from graftray.tracer.surfel_pt_render import make_denoiser                       # noqa: E402
from graftray.tracer.gs_path_tracer_bvh import gaussian_aabbs                    # noqa: E402
from graftray.tracer.relight_moving_light import srgb_to_linear, linear_to_srgb  # noqa: E402

PI = 3.14159265358979



@wp.func
def gauss_ray(c: wp.vec3, q: wp.vec4, sc: wp.vec3, o: wp.vec3, d: wp.vec3):
    """Where a Gaussian's response along a ray peaks, and how strong it is there.

    The response is exp(-1/2 (x-c)^T Sigma^-1 (x-c)) with Sigma = R S^2 R^T.
    Mapping the ray into the Gaussian's unit frame (rotate by R^T, divide by the
    scales) turns that Mahalanobis distance into a plain squared length, whose
    minimum along the ray is closed form -- no iteration, and t is unchanged
    because the map is linear in the ray parameter.

    This replaces treating every splat as a sphere of its mean scale. The
    Gaussians in a trained 3DGS scene are discs: the median axis ratio here is
    84:1, so a 20 x 20 x 0.2 mm splat was being intersected as a 13 mm ball and
    occluding orders of magnitude more than it should.

    Returns (t at the peak, squared Mahalanobis distance there).
    """
    w_ = q[0]
    x_ = q[1]
    y_ = q[2]
    z_ = q[3]
    # columns of R: the Gaussian's local axes in world space
    c0 = wp.vec3(1.0 - 2.0 * (y_ * y_ + z_ * z_),
                 2.0 * (x_ * y_ + w_ * z_),
                 2.0 * (x_ * z_ - w_ * y_))
    c1 = wp.vec3(2.0 * (x_ * y_ - w_ * z_),
                 1.0 - 2.0 * (x_ * x_ + z_ * z_),
                 2.0 * (y_ * z_ + w_ * x_))
    c2 = wp.vec3(2.0 * (x_ * z_ + w_ * y_),
                 2.0 * (y_ * z_ - w_ * x_),
                 1.0 - 2.0 * (x_ * x_ + y_ * y_))
    sx = wp.max(sc[0], 1.0e-8)
    sy = wp.max(sc[1], 1.0e-8)
    sz = wp.max(sc[2], 1.0e-8)
    p = o - c
    pl = wp.vec3(wp.dot(c0, p) / sx, wp.dot(c1, p) / sy, wp.dot(c2, p) / sz)
    dl = wp.vec3(wp.dot(c0, d) / sx, wp.dot(c1, d) / sy, wp.dot(c2, d) / sz)
    den = wp.max(wp.dot(dl, dl), 1.0e-12)
    pd = wp.dot(pl, dl)
    return wp.vec2(-pd / den, wp.max(wp.dot(pl, pl) - pd * pd / den, 0.0))


@wp.func
def _tex3(data: wp.array(dtype=wp.vec3), off: wp.int32, tw: wp.int32,
          th: wp.int32, u: wp.float32, v: wp.float32) -> wp.vec3:
    """Bilinear, REPEAT wrap, glTF V-down, on a packed texture atlas."""
    uu = u - wp.floor(u)
    vv = v - wp.floor(v)
    x = uu * wp.float32(tw) - 0.5
    y = (1.0 - vv) * wp.float32(th) - 0.5    # glTF V=0 is the LAST row,
                                            # matching sweep's _sample_tex
    x0 = wp.int32(wp.floor(x))
    y0 = wp.int32(wp.floor(y))
    fx = x - wp.float32(x0)
    fy = y - wp.float32(y0)
    x1 = (x0 + 1) % tw
    y1 = (y0 + 1) % th
    x0 = ((x0 % tw) + tw) % tw
    y0 = ((y0 % th) + th) % th
    x1 = ((x1 % tw) + tw) % tw
    y1 = ((y1 % th) + th) % th
    c00 = data[off + y0 * tw + x0]
    c10 = data[off + y0 * tw + x1]
    c01 = data[off + y1 * tw + x0]
    c11 = data[off + y1 * tw + x1]
    a = c00 * (1.0 - fx) + c10 * fx
    b = c01 * (1.0 - fx) + c11 * fx
    return a * (1.0 - fy) + b * fy


@wp.kernel
def pt_kernel(
    bvh_id: wp.uint64,
    xyz: wp.array(dtype=wp.vec3),
    quats: wp.array(dtype=wp.vec4),
    scales: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32),
    normals: wp.array(dtype=wp.vec3),
    albedo: wp.array(dtype=wp.vec3),
    # inserted triangle object: opaque, tested alongside the gaussians
    has_mesh: wp.int32,
    mesh_id: wp.uint64,
    m_tris: wp.array(dtype=wp.int32),
    m_pos: wp.array(dtype=wp.vec3),
    m_nrm: wp.array(dtype=wp.vec3),
    m_alb: wp.array(dtype=wp.vec3),
    m_rgh: wp.array(dtype=wp.float32),
    m_met: wp.array(dtype=wp.float32),
    # per-pixel object textures: vertex uv/tangent frame + packed atlases
    use_tex: wp.int32,
    m_uv: wp.array(dtype=wp.vec2),
    m_mat: wp.array(dtype=wp.int32),
    m_tan: wp.array(dtype=wp.vec3),
    m_bit: wp.array(dtype=wp.vec3),
    bc_d: wp.array(dtype=wp.vec3),
    bc_off: wp.array(dtype=wp.int32),
    bc_w: wp.array(dtype=wp.int32),
    bc_h: wp.array(dtype=wp.int32),
    nm_d: wp.array(dtype=wp.vec3),
    nm_off: wp.array(dtype=wp.int32),
    nm_w: wp.array(dtype=wp.int32),
    nm_h: wp.array(dtype=wp.int32),
    mr_d: wp.array(dtype=wp.vec3),
    mr_off: wp.array(dtype=wp.int32),
    mr_w: wp.array(dtype=wp.int32),
    mr_h: wp.array(dtype=wp.int32),
    metallic: wp.array(dtype=wp.float32),
    roughness: wp.array(dtype=wp.float32),
    # camera
    cam_pos: wp.vec3,
    cam_x: wp.vec3,
    cam_y: wp.vec3,
    cam_z: wp.vec3,
    fx: wp.float32, fy: wp.float32, cx: wp.float32, cy: wp.float32,
    width: wp.int32,
    # emitter rects
    n_rects: wp.int32,
    rect_c: wp.array(dtype=wp.vec3),
    rect_u: wp.array(dtype=wp.vec3),
    rect_v: wp.array(dtype=wp.vec3),
    rect_n: wp.array(dtype=wp.vec3),
    rect_hs: wp.array(dtype=wp.vec2),
    rect_L: wp.array(dtype=wp.vec3),
    n_pl: wp.int32,
    pl_pos: wp.array(dtype=wp.vec3),
    pl_I: wp.array(dtype=wp.vec3),
    # integrator
    spp: wp.int32,
    max_depth: wp.int32,
    rr_start: wp.int32,                  # Russian roulette from this depth (0 = off)
    shadow_eps: wp.float32,              # shadow ray origin offset
    term_fix: wp.int32,                  # PN-triangle terminator fix
    seed: wp.int32,
    hit_alpha_thresh: wp.float32,
    clamp_ind: wp.float32,               # cap on any single INDIRECT sample
    out: wp.array(dtype=wp.vec3),
    # which gaussian the camera ray resolved to, written by sample 0 only.
    # A material fit needs somewhere to send each pixel's residual; the first
    # hit is where most of it belongs (indirect is ~28% of the signal here).
    out_first: wp.array(dtype=wp.int32),
    # path replay for a material fit: when acc_den is non-empty, every gaussian
    # vertex of every sample adds this pixel's GT/render ratio to its running
    # vote. Same seed reproduces the same paths, so a second launch after the
    # ratio image exists attributes the residual along the whole path -- first
    # hits alone reach 38% of the scene, path vertices reach whatever a ray can.
    ratio_img: wp.array(dtype=wp.vec3),
    acc_num: wp.array(dtype=wp.vec3),
    acc_den: wp.array(dtype=wp.float32),
):
    """Mitsuba-style path integrator: NEE + BSDF sampling combined with the
    power heuristic. The BSDF is Cook-Torrance (GGX D, Smith-Schlick G,
    Schlick F) over a Lambert base; bounce directions are drawn from a
    diffuse-cosine / GGX-NDF mixture and an emitter hit at ANY depth now
    contributes, weighted so the two strategies sum without double counting.
    This is what puts the window's reflection back into the mirror and the
    glossy floor -- NEE alone cannot carry near-specular transport."""
    tid = wp.tid()
    pix = tid / spp
    px = pix % width
    py = pix / width
    rng = wp.rand_init(seed, tid)

    jx = wp.randf(rng)
    jy = wp.randf(rng)
    dx = (wp.float32(px) + jx - cx) / fx
    dy = (wp.float32(py) + jy - cy) / fy
    ray_o = cam_pos
    ray_d = wp.normalize(cam_x * dx + cam_y * dy + cam_z)

    accum = wp.vec3(0.0, 0.0, 0.0)
    weight = wp.vec3(1.0, 1.0, 1.0)
    prev_idx = wp.int32(-1)
    pdf_b_prev = wp.float32(0.0)          # bsdf pdf of the CURRENT ray (0 = camera)

    for depth in range(max_depth):
        # ---- nearest emitter-rect hit (analytic, one-sided) ----
        rect_t = wp.float32(1.0e30)
        rect_i = wp.int32(-1)
        for k in range(n_rects):
            denom = wp.dot(ray_d, rect_n[k])
            if denom < -1.0e-6:                       # front face only
                t = wp.dot(rect_c[k] - ray_o, rect_n[k]) / denom
                if t > 1.0e-4 and t < rect_t:
                    p = ray_o + ray_d * t
                    a = wp.dot(p - rect_c[k], rect_u[k])
                    b = wp.dot(p - rect_c[k], rect_v[k])
                    if wp.abs(a) <= rect_hs[k][0] and wp.abs(b) <= rect_hs[k][1]:
                        rect_t = t
                        rect_i = k

        # ---- nearest Gaussian hit (stochastic transparency) ----
        # alpha is a hit PROBABILITY, not a threshold: gaussian i wins with
        # probability alpha_i * prod_{j nearer}(1 - alpha_j), which is exactly
        # the alpha compositing weight, so semi-transparent splats pass a
        # matching fraction of rays instead of acting as a hard crust.
        #
        # A k-buffer -- collect the nearest KB, sort, composite deterministically,
        # 3DGRT's approach -- was built and measured against this and removed.
        # Converged (KB = 32) it reproduces this estimator to the digit: 16.55 dB
        # against 16.52, and 0.0153 local sigma against 0.0153, because the only
        # variance it removes is WHICH gaussian was picked and that was never
        # the noise floor (the rest is the NEE point, the BSDF direction, Russian
        # roulette; 16x the samples buys +0.32 dB). It cost 52 s against 19 s,
        # needed KB >= 16 to avoid darkening -- these splats are faint enough
        # that coverage saturates slowly, KB = 8 lost 0.9 dB and KB = 4 lost 3.5 --
        # and merely sitting in the same kernel behind a runtime flag pushed this
        # path to 31 s on register pressure. Worth revisiting only where the
        # scene is genuinely semi-transparent.
        best_t = wp.float32(1.0e30)
        best_idx = wp.int32(-1)
        query = wp.bvh_query_ray(bvh_id, ray_o, ray_d)
        cand = wp.int32(-1)
        while wp.bvh_query_next(query, cand):
            if cand == prev_idx:
                continue
            tg = gauss_ray(xyz[cand], quats[cand], scales[cand], ray_o, ray_d)
            t = tg[0]
            if t <= 1.0e-4:
                continue
            if t >= best_t:
                continue
            if tg[1] >= 9.0:                 # past 3 sigma, matching the AABBs
                continue
            alpha = wp.exp(-0.5 * tg[1]) * opacities[cand]
            if alpha < 0.01:
                continue
            if wp.randf(rng) >= alpha:
                continue
            best_t = t
            best_idx = cand

        # ---- the inserted object, opaque, whichever is nearer wins ----
        from_mesh = wp.int32(0)
        m_face = wp.int32(-1)
        m_bu = wp.float32(0.0)
        m_bv = wp.float32(0.0)
        if has_mesh > 0:
            mq = wp.mesh_query_ray(mesh_id, ray_o, ray_d, 1.0e6)
            if mq.result:
                if mq.t > 1.0e-4 and mq.t < best_t:
                    best_t = mq.t
                    from_mesh = 1
                    m_face = mq.face
                    m_bu = mq.u
                    m_bv = mq.v

        # ---- emitter closer than any surface ----
        if rect_i >= 0 and rect_t < best_t:
            L = rect_L[rect_i]
            if depth == 0:
                accum = accum + wp.cw_mul(weight, L)       # camera sees it
            else:
                # MIS: this direction could also have been drawn by NEE on
                # rect_i -- weight by the power heuristic
                cos_l = -wp.dot(ray_d, rect_n[rect_i])
                A = 4.0 * rect_hs[rect_i][0] * rect_hs[rect_i][1]
                pdf_l = (rect_t * rect_t) / wp.max(A * cos_l, 1.0e-6)
                w_mis = (pdf_b_prev * pdf_b_prev) \
                    / wp.max(pdf_b_prev * pdf_b_prev + pdf_l * pdf_l, 1.0e-12)
                add = wp.cw_mul(weight, L) * w_mis
                if clamp_ind > 0.0:
                    add = wp.vec3(wp.min(add[0], clamp_ind),
                                  wp.min(add[1], clamp_ind),
                                  wp.min(add[2], clamp_ind))
                accum = accum + add
            break
        if best_idx < 0 and from_mesh == 0:
            break

        if depth == 0 and out_first.shape[0] > 0 and (tid % spp) == 0:
            out_first[pix] = best_idx        # -1 when the object or nothing was hit
        if acc_den.shape[0] > 0 and from_mesh == 0 and best_idx >= 0:
            wp.atomic_add(acc_num, best_idx, ratio_img[pix])
            wp.atomic_add(acc_den, best_idx, 1.0)
        # ---- surface interaction ----
        hit_p = ray_o + ray_d * best_t
        hit_s = hit_p                      # where shadow rays start
        n = wp.vec3(0.0, 0.0, 0.0)
        alb = wp.vec3(0.0, 0.0, 0.0)
        met = wp.float32(0.0)
        rgh = wp.float32(0.0)
        if from_mesh > 0:
            i0 = m_tris[m_face * 3 + 0]
            i1 = m_tris[m_face * 3 + 1]
            i2 = m_tris[m_face * 3 + 2]
            # warp's mesh_query_ray returns p = u*v0 + v*v1 + (1-u-v)*v2,
            # NOT the (1-u-v, u, v) most tracers use. Verified against a
            # known triangle: weights 0.2/0.5/0.3 come back as u=0.2 v=0.5.
            w0 = m_bu
            w1 = m_bv
            w2 = 1.0 - m_bu - m_bv
            n = wp.normalize(m_nrm[i0] * w0 + m_nrm[i1] * w1 + m_nrm[i2] * w2)
            alb = m_alb[i0] * w0 + m_alb[i1] * w1 + m_alb[i2] * w2
            rgh = m_rgh[i0] * w0 + m_rgh[i1] * w1 + m_rgh[i2] * w2
            met = m_met[i0] * w0 + m_met[i1] * w1 + m_met[i2] * w2
            if use_tex > 0:
                mid = m_mat[i0]
                uv = m_uv[i0] * w0 + m_uv[i1] * w1 + m_uv[i2] * w2
                if bc_off[mid] >= 0:
                    alb = _tex3(bc_d, bc_off[mid], bc_w[mid], bc_h[mid],
                                uv[0], uv[1])
                if mr_off[mid] >= 0:
                    rm = _tex3(mr_d, mr_off[mid], mr_w[mid], mr_h[mid],
                               uv[0], uv[1])
                    rgh = wp.clamp(rm[0], 0.02, 1.0)
                    met = wp.clamp(rm[1], 0.0, m_met[i0] + 1.0)
                if nm_off[mid] >= 0 and use_tex > 1:
                    ts = _tex3(nm_d, nm_off[mid], nm_w[mid], nm_h[mid],
                               uv[0], uv[1])
                    ta = m_tan[i0] * w0 + m_tan[i1] * w1 + m_tan[i2] * w2
                    bi = m_bit[i0] * w0 + m_bit[i1] * w1 + m_bit[i2] * w2
                    nn = ta * ts[0] + bi * ts[1] + n * ts[2]
                    if wp.length(nn) > 1.0e-6:
                        n = wp.normalize(nn)
        else:
            n = normals[best_idx]
            alb = albedo[best_idx]
            met = metallic[best_idx]
            rgh = roughness[best_idx]
        if from_mesh > 0 and term_fix > 0:
            # A low-poly mesh shaded with interpolated normals lights as if it
            # were smooth but SHADOWS as if it were faceted: a shadow ray leaving
            # the flat triangle grazes its neighbours, so every facet prints its
            # own dark edge. Lift the shadow-ray origin onto the interpolated
            # surface the shading normals imply (Hanika, "Hacking the Shadow
            # Terminator", RTG II). Only the shadow origin moves: the shading
            # point, the bounce origin and every distance stay on the real
            # geometry.
            tu = hit_p - m_pos[i0]
            tv = hit_p - m_pos[i1]
            tw = hit_p - m_pos[i2]
            tu = tu - m_nrm[i0] * wp.min(0.0, wp.dot(tu, m_nrm[i0]))
            tv = tv - m_nrm[i1] * wp.min(0.0, wp.dot(tv, m_nrm[i1]))
            tw = tw - m_nrm[i2] * wp.min(0.0, wp.dot(tw, m_nrm[i2]))
            lift = tu * w0 + tv * w1 + tw * w2
            # A metre-wide triangle carrying smoothed vertex normals -- the
            # dining table is 576 faces -- implies a balloon of a surface, and
            # the raw lift then throws the origin clean off the object. Cap it
            # at the scale the artefact actually lives on.
            ll = wp.length(lift)
            if ll > 0.02:
                lift = lift * (0.02 / ll)
            hit_s = hit_p + lift
        if wp.dot(n, ray_d) > 0.0:
            n = -n
        v = -ray_d
        NoV = wp.max(wp.dot(n, v), 1.0e-4)
        rgh = wp.max(rgh, 0.03)
        a_g = rgh * rgh                                  # GGX alpha
        a2 = a_g * a_g
        refl_d = alb * (1.0 - met)
        F0 = wp.vec3(0.04, 0.04, 0.04) * (1.0 - met) + alb * met
        F0_avg = (F0[0] + F0[1] + F0[2]) / 3.0
        G1v = 2.0 * NoV / (NoV + wp.sqrt(a2 + (1.0 - a2) * NoV * NoV))
        # probability of drawing the specular lobe; MIS keeps any choice unbiased
        p_spec = wp.clamp(F0_avg + 0.5 * (1.0 - rgh), 0.05, 0.9)

        # ---- NEE: one random point on every rect, full Cook-Torrance ----
        for k in range(n_rects):
            q = rect_c[k] \
                + rect_u[k] * ((wp.randf(rng) * 2.0 - 1.0) * rect_hs[k][0]) \
                + rect_v[k] * ((wp.randf(rng) * 2.0 - 1.0) * rect_hs[k][1])
            to_l = q - hit_p
            r2 = wp.dot(to_l, to_l)
            r = wp.sqrt(r2)
            ld = to_l / wp.max(r, 1.0e-6)
            cos_x = wp.dot(n, ld)
            cos_l = wp.dot(rect_n[k], -ld)
            if cos_x > 0.0 and cos_l > 0.0:
                vis = wp.float32(1.0)
                # Sizing this offset from the Gaussian's true extent along the
                # ray -- the physically defensible choice once the hit test is
                # anisotropic -- measures WORSE (16.25 vs 16.52 dB at 32 spp).
                # A Gaussian scene is volumetric, so neighbours legitimately
                # overlap the surface, and a tight offset buys self-shadowing
                # where the loose one buys a little leaking. Same trade the
                # surfel ray-eps sweep found, landing the other way.
                # 3 cm along the light direction is right for a volumetric
                # Gaussian neighbourhood and ruinous on a triangle: at grazing
                # incidence it slides along the facet, straight into the next
                # one. A mesh hit gets a millimetre off its own normal instead.
                if from_mesh > 0:
                    s_o = hit_s + n * 0.002 + ld * 0.002
                    s_max = r - 0.004
                else:
                    s_o = hit_p + ld * shadow_eps
                    s_max = r - 2.0 * shadow_eps
                if has_mesh > 0:
                    smq = wp.mesh_query_ray(mesh_id, s_o, ld, s_max)
                    if smq.result:
                        vis = 0.0        # the object is opaque
                sq = wp.bvh_query_ray(bvh_id, s_o, ld)
                sc_i = wp.int32(-1)
                while wp.bvh_query_next(sq, sc_i):
                    if sc_i == best_idx:
                        continue
                    stg = gauss_ray(xyz[sc_i], quats[sc_i], scales[sc_i], s_o, ld)
                    st = stg[0]
                    if st <= 1.0e-4 or st >= s_max:
                        continue
                    if stg[1] >= 9.0:
                        continue
                    sfall = wp.exp(-0.5 * stg[1])
                    s_alpha = sfall * opacities[sc_i]
                    if s_alpha < 0.01:
                        continue
                    vis = vis * (1.0 - s_alpha)     # transmittance product
                    if vis < 0.005:
                        vis = 0.0
                        break
                if vis > 1.0e-4:
                    h = wp.normalize(ld + v)
                    NoL = cos_x
                    NoH = wp.max(wp.dot(n, h), 1.0e-4)
                    VoH = wp.max(wp.dot(v, h), 1.0e-4)
                    dnm = NoH * NoH * (a2 - 1.0) + 1.0
                    D = a2 / (PI * dnm * dnm)
                    k_s = a_g * 0.5
                    G = (NoL / (NoL * (1.0 - k_s) + k_s)) \
                        * (NoV / (NoV * (1.0 - k_s) + k_s))
                    fr5 = wp.pow(1.0 - VoH, 5.0)
                    F = F0 + (wp.vec3(1.0, 1.0, 1.0) - F0) * fr5
                    spec = F * (D * G / (4.0 * NoL * NoV))
                    diff = wp.cw_mul(wp.vec3(1.0, 1.0, 1.0) - F, refl_d) / PI
                    f_val = diff + spec
                    A = 4.0 * rect_hs[k][0] * rect_hs[k][1]
                    pdf_l = r2 / wp.max(A * cos_l, 1.0e-6)
                    pdf_bd = p_spec * (G1v * D / (4.0 * NoV)) \
                        + (1.0 - p_spec) * (NoL / PI)
                    w_mis = (pdf_l * pdf_l) \
                        / wp.max(pdf_l * pdf_l + pdf_bd * pdf_bd, 1.0e-12)
                    geom = A * cos_x * cos_l / wp.max(r2, 0.1225)
                    add = wp.cw_mul(weight, wp.cw_mul(f_val, rect_L[k])) \
                        * (geom * w_mis * vis)
                    if depth > 0 and clamp_ind > 0.0:
                        add = wp.vec3(wp.min(add[0], clamp_ind),
                                      wp.min(add[1], clamp_ind),
                                      wp.min(add[2], clamp_ind))
                    accum = accum + add

        # ---- NEE: delta point lights (rgb_split's ball lights) ----
        for k in range(n_pl):
            to_l = pl_pos[k] - hit_p
            r2 = wp.dot(to_l, to_l)
            r = wp.sqrt(r2)
            ld = to_l / wp.max(r, 1.0e-6)
            cos_x = wp.dot(n, ld)
            if cos_x > 0.0:
                vis = wp.float32(1.0)
                # 3 cm along the light direction is right for a volumetric
                # Gaussian neighbourhood and ruinous on a triangle: at grazing
                # incidence it slides along the facet, straight into the next
                # one. A mesh hit gets a millimetre off its own normal instead.
                if from_mesh > 0:
                    s_o = hit_s + n * 0.002 + ld * 0.002
                    s_max = r - 0.004
                else:
                    s_o = hit_p + ld * shadow_eps
                    s_max = r - 2.0 * shadow_eps
                if has_mesh > 0:
                    smq = wp.mesh_query_ray(mesh_id, s_o, ld, s_max)
                    if smq.result:
                        vis = 0.0
                sq = wp.bvh_query_ray(bvh_id, s_o, ld)
                sc_i = wp.int32(-1)
                while wp.bvh_query_next(sq, sc_i):
                    if sc_i == best_idx:
                        continue
                    stg = gauss_ray(xyz[sc_i], quats[sc_i], scales[sc_i], s_o, ld)
                    st = stg[0]
                    if st <= 1.0e-4 or st >= s_max:
                        continue
                    if stg[1] >= 9.0:
                        continue
                    sfall = wp.exp(-0.5 * stg[1])
                    s_alpha = sfall * opacities[sc_i]
                    if s_alpha < 0.01:
                        continue
                    vis = vis * (1.0 - s_alpha)
                    if vis < 0.005:
                        vis = 0.0
                        break
                if vis > 1.0e-4:
                    h = wp.normalize(ld + v)
                    NoL = cos_x
                    NoH = wp.max(wp.dot(n, h), 1.0e-4)
                    VoH = wp.max(wp.dot(v, h), 1.0e-4)
                    dnm = NoH * NoH * (a2 - 1.0) + 1.0
                    D = a2 / (PI * dnm * dnm)
                    k_s = a_g * 0.5
                    G = (NoL / (NoL * (1.0 - k_s) + k_s)) \
                        * (NoV / (NoV * (1.0 - k_s) + k_s))
                    fr5 = wp.pow(1.0 - VoH, 5.0)
                    F = F0 + (wp.vec3(1.0, 1.0, 1.0) - F0) * fr5
                    spec = F * (D * G / (4.0 * NoL * NoV))
                    diff = wp.cw_mul(wp.vec3(1.0, 1.0, 1.0) - F, refl_d) / PI
                    f_val = diff + spec
                    add = wp.cw_mul(weight, wp.cw_mul(f_val, pl_I[k])) \
                        * (cos_x / wp.max(r2, 0.1225) * vis)
                    if depth > 0 and clamp_ind > 0.0:
                        add = wp.vec3(wp.min(add[0], clamp_ind),
                                      wp.min(add[1], clamp_ind),
                                      wp.min(add[2], clamp_ind))
                    accum = accum + add

        # ---- continue: sample the diffuse/GGX mixture ----
        if depth + 1 >= max_depth:
            break
        helper = wp.vec3(0.0, 1.0, 0.0)
        if wp.abs(n[1]) > 0.9:
            helper = wp.vec3(1.0, 0.0, 0.0)
        t_vec = wp.normalize(wp.cross(n, helper))
        b_vec = wp.cross(n, t_vec)
        u0 = wp.randf(rng)
        u1 = wp.randf(rng)
        new_d = wp.vec3(0.0, 0.0, 0.0)
        if wp.randf(rng) < p_spec:
            # GGX VNDF half-vector sample (Heitz 2018): draws only halves the
            # view direction can actually see, killing most NDF fireflies
            vl = wp.vec3(wp.dot(v, t_vec), wp.dot(v, b_vec), wp.dot(v, n))
            Vh = wp.normalize(wp.vec3(a_g * vl[0], a_g * vl[1], vl[2]))
            lensq = Vh[0] * Vh[0] + Vh[1] * Vh[1]
            T1 = wp.vec3(1.0, 0.0, 0.0)
            if lensq > 1.0e-7:
                T1 = wp.vec3(-Vh[1], Vh[0], 0.0) / wp.sqrt(lensq)
            T2 = wp.cross(Vh, T1)
            rr_ = wp.sqrt(u0)
            phi = 2.0 * PI * u1
            p1 = rr_ * wp.cos(phi)
            p2 = rr_ * wp.sin(phi)
            sfac = 0.5 * (1.0 + Vh[2])
            p2 = (1.0 - sfac) * wp.sqrt(wp.max(0.0, 1.0 - p1 * p1)) + sfac * p2
            Nh = T1 * p1 + T2 * p2 \
                + Vh * wp.sqrt(wp.max(0.0, 1.0 - p1 * p1 - p2 * p2))
            hl = wp.normalize(wp.vec3(a_g * Nh[0], a_g * Nh[1],
                                      wp.max(1.0e-6, Nh[2])))
            h = wp.normalize(t_vec * hl[0] + b_vec * hl[1] + n * hl[2])
            new_d = wp.normalize(h * (2.0 * wp.dot(v, h)) - v)
        else:
            rr = wp.sqrt(u0)
            phi = 2.0 * PI * u1
            new_d = wp.normalize(t_vec * (rr * wp.cos(phi))
                                 + b_vec * (rr * wp.sin(phi))
                                 + n * wp.sqrt(wp.max(0.0, 1.0 - u0)))
        NoL = wp.dot(n, new_d)
        if NoL <= 1.0e-4:
            break                                       # sampled under the surface
        # evaluate the FULL bsdf and the mixture pdf at the sampled direction
        h = wp.normalize(new_d + v)
        NoH = wp.max(wp.dot(n, h), 1.0e-4)
        VoH = wp.max(wp.dot(v, h), 1.0e-4)
        dnm = NoH * NoH * (a2 - 1.0) + 1.0
        D = a2 / (PI * dnm * dnm)
        k_s = a_g * 0.5
        G = (NoL / (NoL * (1.0 - k_s) + k_s)) \
            * (NoV / (NoV * (1.0 - k_s) + k_s))
        fr5 = wp.pow(1.0 - VoH, 5.0)
        F = F0 + (wp.vec3(1.0, 1.0, 1.0) - F0) * fr5
        spec = F * (D * G / (4.0 * NoL * NoV))
        diff = wp.cw_mul(wp.vec3(1.0, 1.0, 1.0) - F, refl_d) / PI
        f_val = diff + spec
        pdf_b = p_spec * (G1v * D / (4.0 * NoV)) + (1.0 - p_spec) * (NoL / PI)
        if pdf_b < 1.0e-6:
            break
        weight = wp.cw_mul(weight, f_val) * (NoL / pdf_b)
        if wp.max(weight[0], wp.max(weight[1], weight[2])) < 1.0e-3:
            break
        # Russian roulette (Mitsuba's termination): continue with probability q
        # tied to the path's remaining throughput and divide by q on survival.
        # Unbiased -- dim paths stop early, bright ones keep going -- so
        # max_depth becomes a safety cap rather than an energy cutoff.
        if rr_start > 0 and depth + 1 >= rr_start:
            q_rr = wp.clamp(wp.max(weight[0], wp.max(weight[1], weight[2])), 0.05, 0.95)
            if wp.randf(rng) > q_rr:
                break
            weight = weight / q_rr
        pdf_b_prev = pdf_b
        if from_mesh > 0:
            ray_o = hit_p + n * 1.0e-4
            prev_idx = -1
        else:
            s_avg = (scales[best_idx][0] + scales[best_idx][1]
                     + scales[best_idx][2]) / 3.0
            ray_o = hit_p + n * (s_avg * 2.0)
            prev_idx = best_idx
        ray_d = new_d

    wp.atomic_add(out, pix, accum / wp.float32(spp))


PER_WINDOW_LINEAR = [False]      # --per-window-radiance: read windows' own radiance_rgb_linear


def rect_records(light_json):
    """Emitting rectangles with per-rect RADIANCE (L_e). Handles gt_light.json,
    free-param fits, and plain portal fits."""
    d = json.load(open(light_json))
    wins = d.get("windows") or [{"center": d["center"], "u": d["u"],
                                 "v": d["v"], "normal": d.get("normal"),
                                 "half_size": d["half_size"]}]
    gt_rad = d.get("radiance_rgb_linear")
    tex = d.get("texture_rgb_linear")
    recs = []
    for w in wins:
        hs = w["half_size"]
        area = 4.0 * hs[0] * hs[1]
        if w.get("radiance_rgb") is not None:                # free-param fit
            L = np.asarray(w["radiance_rgb"], np.float32)
        elif PER_WINDOW_LINEAR[0] and w.get("radiance_rgb_linear") is not None:
            L = np.asarray(w["radiance_rgb_linear"], np.float32)   # boxfit files: per window under this key
        elif w.get("intensity_rgb_linear_total") is not None:
            L = np.asarray(w["intensity_rgb_linear_total"], np.float32) / area
        elif gt_rad is not None:                             # gt_light.json
            L = np.asarray(gt_rad, np.float32)
        elif tex is not None:                                # shared texture
            tot = np.asarray(tex, np.float32).reshape(-1, 3).mean(0)
            tot_area = sum(4.0 * x["half_size"][0] * x["half_size"][1]
                           for x in wins)
            L = tot / tot_area
        else:
            L = np.asarray(d["intensity_rgb_linear_total"], np.float32) / area
        recs.append({"w": w, "L": L, "area": area})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--materials-dir", required=True)
    ap.add_argument("--normals-pt", default=None)
    ap.add_argument("--light", required=True)
    ap.add_argument("--point-lights-json", default=None,
                    help="multi_point light.json (make_baseline_lights.py / "
                         "gaslight_envmap.py): light the tour with these delta "
                         "lights INSTEAD of the --light rects -- the baseline "
                         "rows of the insertion benchmark, every other stage "
                         "identical")
    ap.add_argument("--pl-sample", type=int, default=0,
                    help="OptiX: NEE samples this many --point-lights-json lights per shading point "
                         "(luminance-proportional, weighted 1/(N p); unbiased) instead of looping over all of "
                         "them -- 0 (default) = every light")
    ap.add_argument("--pl-shadow-len", type=float, default=2.5,
                    help="metres a shadow ray towards a --point-lights-json "
                         "light is traced (0 = all the way): the inserted "
                         "object and nearby furniture occlude, the walls a "
                         "distant-envmap proxy sits behind do not")
    ap.add_argument("--emitter-pt", default=None,
                    help="emission mask: those Gaussians go transparent so the "
                         "reconstructed glass blob neither blocks the light nor "
                         "hides the analytic emitter behind it")
    ap.add_argument("--views", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--timeline", default=None,
                    help="rgb_split timeline.json: render one frame per entry, "
                         "moving the emitter rects instead of the camera.")
    ap.add_argument("--rect-half-size", type=float, default=0.15)
    ap.add_argument("--power-scale", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--glb-json", default=None,
                    help="multi-object spec (insert_object_sweep schema); "
                         "merged world-space soup replaces --glb.")
    ap.add_argument("--object-motion", default=None,
                    help="insert_object_sweep motion.json ({glb, scale, floor_y,"
                         " flip_y, frames:[{x,z,yaw,cam_eye,cam_lookat}]}): one "
                         "rendered frame per entry, the object rigidly moved and "
                         "the camera chasing. optix backend only.")
    ap.add_argument("--motion-no-object", action="store_true",
                    help="with --object-motion: use its per-frame cameras but "
                         "drop the object (the differential 'without' pass).")
    ap.add_argument("--camera-waypoints", type=float, nargs="+", default=None)
    ap.add_argument("--camera-lookat", type=float, nargs="+", default=None)
    ap.add_argument("--camera-turn-weight", type=float, default=1.5)
    ap.add_argument("--world-up", type=float, nargs=3, default=[0.0, 1.0, 0.0],
                    help="world up for the tour camera (use 0 -1 0 for Y-down scenes)")
    ap.add_argument("--object-max-edge", type=float, default=0.0)
    ap.add_argument("--ssaa", type=int, default=1)
    ap.add_argument("--object-perpixel", action="store_true")
    ap.add_argument("--no-terminator-fix", action="store_true")
    ap.add_argument("--no-object-normalmap", action="store_true")
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--camera-stills", action="store_true",
                    help="one frame per --camera-waypoints stop, no interpolation")
    ap.add_argument("--render-size", type=int, nargs=2, default=None,
                    help="W H override (e.g. 1024 576).")
    ap.add_argument("--tour-frames", type=int, default=240)
    ap.add_argument("--fov-deg", type=float, default=None,
                    help="override horizontal FOV (rgb_split_detail used 88).")
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--serve", type=int, default=0, metavar="PORT",
                    help="interactive path-traced viewer on http://localhost:PORT (WebSocket PORT+1): "
                         "progressive accumulation, drag the --glb-json objects, set resolution / spp / "
                         "depth / denoise / view mode live (pt_serve.py + pt_viewer.html)")
    ap.add_argument("--serve-spp-step", type=int, default=4, help="--serve: samples per pixel added per pass")
    ap.add_argument("--serve-objects", default="data/objects", help="--serve: folder of .glb files the page can add")
    ap.add_argument("--serve-scene", default=None, help="--serve: this scene's name in pt_viewer_launch.py (scene menu)")
    ap.add_argument("--per-window-radiance", action="store_true",
                    help="use each window's own radiance_rgb_linear (boxfit / ScanNet++ files) instead of the "
                         "file-level value; off by default, as every earlier run was")
    ap.add_argument("--serve-init", default=None, help="--serve: JSON of viewer settings to start with (W, H, fov, spp_target, spp_step, max_depth, denoise, mode, exposure, k, roi, roi_margin, pos, fwd)")
    ap.add_argument("--serve-state", default=None, help="--serve: per-scene dir; objects.json there is written on a scene switch")
    ap.add_argument("--serve-quality", type=int, default=90, help="--serve: JPEG quality of the streamed frames")
    ap.add_argument("--shard", type=int, default=0, help="render only tour frames with index %% --num-shards == --shard")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--skip-existing", action="store_true", help="tour frames: skip those whose hdr_fNNNN.npy exists (resume)")
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--max-depth", type=int, default=64,
                    help="safety cap on path length (Mitsuba uses 65); with "
                         "--rr-start > 0 termination is by Russian roulette")
    ap.add_argument("--rr-start", type=int, default=4,
                    help="depth at which Russian roulette begins (0 = hard cutoff)")
    ap.add_argument("--curtain-transmit", type=float, default=1.0,
                    help="multiply L_e (the Mitsuba scene's mask curtain, "
                         "measured effective ~0.85)")
    ap.add_argument("--metallic-max", type=float, default=0.05)
    ap.add_argument("--albedo-linear", action="store_true", default=False)
    ap.add_argument("--slab-keep-dark", type=float, default=0.45,
                    help="inside the emitter slab, KEEP gaussians whose trained "
                         "luminance is below this (the mullion and frame bars "
                         "are dark; glass and curtain are white). 0 clears "
                         "everything in the slab.")
    ap.add_argument("--clear-emitter-slab", type=float, default=0.0,
                    metavar="THICK",
                    help="make every Gaussian transparent whose centre lies "
                         "inside a rect's footprint AND within THICK metres of "
                         "its plane (e.g. 0.15). Replaces the brightness-based "
                         "--emitter-pt mask with GEOMETRY: reconstructed glass/"
                         "curtain blobs on the window plane are back-lit and "
                         "have no transmissive BSDF, so any of them that stays "
                         "opaque renders as a black patch inside the window. "
                         "Frames sit OUTSIDE the footprint and are kept.")
    ap.add_argument("--clamp", type=float, default=10.0,
                    help="cap any single indirect-path sample at this radiance "
                         "(firefly suppression; 0 = off). Direct lighting and "
                         "the directly-seen emitter are never clamped.")
    ap.add_argument("--glb", default=None,
                    help="insert this .glb and path-trace it alongside the "
                         "gaussians: opaque triangles, per-vertex PBR, so it "
                         "casts and receives bounce light through the same "
                         "integrator rather than being composited afterwards")
    ap.add_argument("--placement-json", default=None,
                    help="04_interactive/placement.json -- the saved GUI "
                         "placement. It is authored against "
                         "point_cloud_upsidedown.ply under a viewer transform "
                         "W; that ply is ours with y and z negated (checked "
                         "against the bounding boxes), so the object matrix in "
                         "our frame is (W @ diag(1,-1,-1))^-1 @ glbWorld. "
                         "Overrides --object-pos / --object-yaw.")
    ap.add_argument("--object-pos", type=float, nargs=3, default=[-1.1, 0.0, -0.2],
                    metavar=("X", "Y", "Z"),
                    help="where the object's footprint centre goes; Y is the "
                         "floor it stands on")
    ap.add_argument("--object-yaw", type=float, default=0.0, help="degrees")
    ap.add_argument("--snap-floor", type=float, default=None,
                    help="drop the placed object so its lowest vertex "
                         "lands on this height (the room floor is y = 0)")
    ap.add_argument("--object-scale", type=float, default=1.0)
    ap.add_argument("--no-flip-y", dest="flip_y", action="store_false",
                    default=True, help="glb is already y-up (e.g. "
                    "orange_armchair.glb); default flips like load_glb_pbr")
    ap.add_argument("--shadow-eps", type=float, default=0.03,
                    help="how far a shadow ray leaves the surface before it "
                         "starts testing blockers. Anything within this radius "
                         "is skipped, so it trades self-shadowing among "
                         "overlapping splats against light leaking in.")
    ap.add_argument("--conductor-cloud", default=None,
                    help="gt_cloud.npz: Gaussians within 5 cm of a GT conductor "
                         "point (metallic > 0.5) take its albedo / roughness / "
                         "metallic, exempt from --metallic-max")
    ap.add_argument("--gt-cloud", default=None,
                    help="fused GT point cloud (.npz): replace each gaussian's "
                         "estimated albedo/roughness/metallic with the ground "
                         "truth at the nearest GT point. Normals are NOT "
                         "replaced -- they are already within 0.1 deg of the "
                         "gaussian's own shortest axis, and the shading frame "
                         "has to stay tied to the geometry the rays hit. "
                         "Separates input error from renderer error.")
    ap.add_argument("--denoise", action="store_true",
                    help="OIDN in linear HDR, guided by the rasterised albedo "
                         "and normal. What reads as blur in this renderer is "
                         "per-pixel noise, not lost detail: at 512 spp the "
                         "gradient energy is 1.83x the ground truth's, and a "
                         "sigma-2 low pass brings it to 0.97x.")
    ap.add_argument("--albedo-npy", default=None,
                    help="per-Gaussian LINEAR albedo (N, 3) to render with, e.g. "
                         "a fit's albedo_fitted.npy; replaces the materials dir's")
    ap.add_argument("--albedo-scale", type=float, default=1.0,
                    help="global multiplier on the linear albedo before "
                         "rendering. The estimate averages 0.523 against the "
                         "ground truth's 0.633, so 1.21 is where it would land "
                         "if the bias were a pure scale.")
    ap.add_argument("--res", type=int, default=0,
                    help="render resolution; 0 = the dataset's own")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--abl-mode", type=int, default=0,
                    help="ablation switches of the optix tracer (0 = normal): bit 1 the object reflects "
                         "nothing onto the room (shadow only), bit 2 gaussians emit their 3DGS colour and scatter nothing")
    ap.add_argument("--backend", choices=["warp", "optix"], default="warp",
                    help="warp: software BVH (wp.Bvh). optix: the same estimator "
                         "on hardware traversal, see optix_gs/")
    ap.add_argument("--save-hdr", action="store_true",
                    help="also write the linear HDR of every frame, not just of "
                         "the --views stills (a composite needs it)")
    ap.add_argument("--spp-chunk", type=int, default=64,
                    help="optix: samples per launch (W*H*chunk threads)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    PER_WINDOW_LINEAR[0] = bool(args.per_window_radiance)

    wp.init()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    mat_dir = Path(args.materials_dir)

    xyz, quats, scales, opacity, colors_sh, _shdeg = load_ply_gsplat(args.ply)
    opacity_orig = np.asarray(opacity).copy()          # before the emitter clearing (--serve's 3DGS view)
    # trained appearance (SH band 0) -- used to tell glass from frame inside
    # the emitter slab: the reconstruction paints glass WHITE and the mullion
    # DARK, which is exactly the transmittance information the BSDF lacks
    dc_rgb = np.clip(0.5 + 0.28209479 * np.asarray(colors_sh)[:, 0, :], 0, 1)
    dc_lum = dc_rgb.mean(axis=1).astype(np.float32)
    if args.emitter_pt:
        em = torch.load(args.emitter_pt, weights_only=False).float()
        opacity = opacity.copy()
        opacity[(em.max(dim=1).values > 0).numpy()] = 0.0
        print(f"emitter mask: {int((em.max(dim=1).values > 0).sum()):,} "
              f"gaussians made transparent")
    if args.clear_emitter_slab > 0:
        # same geometric clearing as gs_pt_render.py: every gaussian inside a
        # rect's footprint and within THICK of its plane goes transparent,
        # except the dark ones (mullion / frame) when --slab-keep-dark > 0
        opacity = opacity.copy()
        cleared = np.zeros(xyz.shape[0], bool)
        for r in rect_records(args.light):
            w = r["w"]
            c = np.asarray(w["center"], np.float32)
            u = np.asarray(w["u"], np.float32); u /= np.linalg.norm(u) + 1e-9
            vv = np.asarray(w["v"], np.float32); vv /= np.linalg.norm(vv) + 1e-9
            nn = np.asarray(w["normal"], np.float32); nn /= np.linalg.norm(nn) + 1e-9
            d = xyz - c
            cleared |= (np.abs(d @ u) <= w["half_size"][0]) \
                & (np.abs(d @ vv) <= w["half_size"][1]) \
                & (np.abs(d @ nn) <= args.clear_emitter_slab)
        if args.slab_keep_dark > 0:
            kept = cleared & (dc_lum < args.slab_keep_dark)
            cleared &= (dc_lum >= args.slab_keep_dark)
            print(f"emitter slab: keeping {int(kept.sum()):,} dark gaussians "
                  f"(mullion/frame, lum < {args.slab_keep_dark})")
        opacity[cleared] = 0.0
        print(f"emitter slab: {int(cleared.sum()):,} gaussians inside the rect "
              f"footprints (+-{args.clear_emitter_slab} m) made transparent")

    npath = Path(args.normals_pt) if args.normals_pt else mat_dir / "normal_world.pt"
    normals = torch.load(npath, weights_only=False).float().numpy()
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-8)
    _alb = torch.load(mat_dir / "albedo.pt", weights_only=False).float().clamp(0, 1)
    if not args.albedo_linear:
        _alb = srgb_to_linear(_alb)
    albedo = (_alb.numpy() * args.albedo_scale).clip(0.0, 1.0)
    if args.albedo_npy:
        albedo = np.load(args.albedo_npy).astype(np.float32).clip(0.0, 1.0)
        print(f"albedo from {Path(args.albedo_npy).name}: "
              f"mean {albedo.mean(0).round(3).tolist()}")
    metal = torch.load(mat_dir / "metallic.pt", weights_only=False) \
        .float().mean(dim=1).clamp(0, args.metallic_max).numpy()
    rough = torch.load(mat_dir / "roughness.pt", weights_only=False) \
        .float().mean(dim=1).clamp(0.02, 1.0).numpy()

    if args.gt_cloud:
        from scipy.spatial import cKDTree
        gc = np.load(args.gt_cloud)
        d_gt, i_gt = cKDTree(gc["pos"]).query(xyz, k=1, workers=-1)
        ok = d_gt < 0.05
        albedo[ok] = gc["albedo"][i_gt[ok]]
        rough[ok] = np.clip(gc["roughness"].reshape(-1)[i_gt[ok]], 0.02, 1.0)
        # GT metallic is not a prediction: no --metallic-max cap
        metal[ok] = np.clip(gc["metallic"].reshape(-1)[i_gt[ok]], 0.0, 1.0)
        print(f"GT cloud: {len(gc['pos']):,} points, {100*ok.mean():.1f}% of "
              f"gaussians matched within 5 cm  "
              f"(albedo {albedo[ok].mean(0).round(3).tolist()}, "
              f"rough {rough[ok].mean():.3f})")
    if args.conductor_cloud:
        # GT albedo AOVs are 0 on conductors (the mirrors), so a backprojected
        # GT albedo renders them black; take their whole material from the GT
        # cloud instead, exempt from --metallic-max
        from scipy.spatial import cKDTree
        cc = np.load(args.conductor_cloud)
        d_c, i_c = cKDTree(cc["pos"]).query(xyz, k=1, workers=-1)
        cm = (d_c < 0.05) & (cc["metallic"].reshape(-1)[i_c] > 0.5)
        albedo[cm] = cc["albedo"][i_c[cm]]
        rough[cm] = np.clip(cc["roughness"].reshape(-1)[i_c[cm]], 0.02, 1.0)
        metal[cm] = np.clip(cc["metallic"].reshape(-1)[i_c[cm]], 0.0, 1.0)
        print(f"conductor cloud: {int(cm.sum()):,} gaussians take GT conductor "
              f"materials (metallic {metal[cm].mean():.3f}, rough {rough[cm].mean():.3f})")

    dev = "cuda:0"

    # ---- optional inserted object ----
    obj = None
    MO = None          # object-motion state: local-frame geometry + poses
    if args.object_motion:
        MO_j = json.load(open(args.object_motion))
        if args.motion_no_object:
            MO = {"frames": MO_j["frames"], "static": True}
        else:
            from graftray.composite.insert_object import load_glb_pbr, rotation_y, motion_pose
            g = load_glb_pbr(Path(MO_j["glb"]),
                             flip_y=bool(MO_j.get("flip_y", False)))
            sc_o = float(MO_j.get("scale", 1.0))
            Vl = g["verts"].astype(np.float32) * sc_o
            Nl = g["vnrms"].astype(np.float32)
            Nl = Nl / np.linalg.norm(Nl, axis=1, keepdims=True).clip(1e-8)
            Tl = g["vtangent"].astype(np.float32)
            Bl = g["vbitangent"].astype(np.float32)
            f0 = MO_j["frames"][0]
            R0, t0 = motion_pose(f0, float(MO_j.get("floor_y", 0.0)))
            obj = {"V": (Vl @ R0.T + t0).astype(np.float32),
                   "F": g["faces"].astype(np.int32),
                   "N": (Nl @ R0.T).astype(np.float32),
                   "A": g["vcols"].astype(np.float32)[:, :3],
                   "R": g["vrough"].astype(np.float32).reshape(-1),
                   "M": g["vmetal"].astype(np.float32).reshape(-1),
                   "UV": g["vuv"].astype(np.float32),
                   "MAT": g["vmat"].astype(np.int32).reshape(-1),
                   "T": (Tl @ R0.T).astype(np.float32),
                   "B": (Bl @ R0.T).astype(np.float32),
                   "materials": g["materials"]}
            anim = None
            if MO_j.get("anim"):                 # baked morph animation (bake_glb_morph.py)
                _a = np.load(MO_j["anim"])
                anim = {"V": _a["V"] * sc_o, "N": _a["N"]}
                print(f"object animation: {len(anim['V'])} baked poses from {MO_j['anim']}")
            MO = {"frames": MO_j["frames"], "static": False, "anim": anim,
                  "Vl": Vl, "Nl": Nl, "Tl": Tl, "Bl": Bl,
                  "floor_y": float(MO_j.get("floor_y", 0.0)),
                  "pose": motion_pose}
            print(f"object motion: {len(MO['frames'])} poses, "
                  f"{len(obj['F']):,} tris from {MO_j['glb']}")
    if MO is not None:
        pass
    elif args.glb_json:
        from graftray.composite.insert_object import load_glb_pbr_multi
        specs = json.load(open(args.glb_json))
        g = load_glb_pbr_multi(specs, flip_y_default=args.flip_y,
                               base_dir=Path.cwd(), max_edge=args.object_max_edge)
        V = g["verts"].astype(np.float32)
        N = g["vnrms"].astype(np.float32)
        obj = {"V": V, "F": g["faces"].astype(np.int32),
               "N": N / np.linalg.norm(N, axis=1, keepdims=True).clip(1e-8),
               "A": g["vcols"].astype(np.float32)[:, :3],
               "R": g["vrough"].astype(np.float32).reshape(-1),
               "M": g["vmetal"].astype(np.float32).reshape(-1),
               "UV": g["vuv"].astype(np.float32),
               "MAT": g["vmat"].astype(np.int32).reshape(-1),
               "T": g["vtangent"].astype(np.float32),
               "B": g["vbitangent"].astype(np.float32),
               "materials": g["materials"]}
        print(f"objects {Path(args.glb_json).name}: {len(specs)} glbs, "
              f"{len(obj['F']):,} tris, bbox {V.min(0).round(2).tolist()} .. "
              f"{V.max(0).round(2).tolist()}")
    elif args.glb:
        from graftray.composite.insert_object import load_glb_pbr
        # the GUI that wrote placement.json loads the glb unflipped, so the
        # saved matrix already carries whatever orientation it needs
        g = load_glb_pbr(Path(args.glb),
                         flip_y=args.flip_y and not args.placement_json)
        V = g["verts"].astype(np.float32) * args.object_scale
        if args.placement_json:
            pj = json.load(open(args.placement_json))
            M = np.array(pj["glbWorld"], np.float64).reshape(4, 4).T
            Wv = np.array(pj["splats"][0]["world"], np.float64).reshape(4, 4).T
            U = np.diag([1.0, -1.0, -1.0, 1.0])       # ours -> upsidedown ply
            M = np.linalg.inv(Wv @ U) @ M
            V = (V @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
            N = (g["vnrms"].astype(np.float32) @ M[:3, :3].T).astype(np.float32)
            if args.snap_floor is not None:
                V[:, 1] += args.snap_floor - V[:, 1].min()
            print(f"placement: {Path(args.placement_json).name} -> "
                  f"{M[:3, 3].round(3).tolist()}")
        else:
            th = np.radians(args.object_yaw)
            Ry = np.array([[np.cos(th), 0, np.sin(th)],
                           [0, 1, 0],
                           [-np.sin(th), 0, np.cos(th)]], np.float32)
            V = V @ Ry.T
            N = g["vnrms"].astype(np.float32) @ Ry.T
            # sit it on the floor and centre its footprint on --object-pos
            lo_v, hi_v = V.min(0), V.max(0)
            V = V + np.array([args.object_pos[0] - 0.5 * (lo_v[0] + hi_v[0]),
                              args.object_pos[1] - lo_v[1],
                              args.object_pos[2] - 0.5 * (lo_v[2] + hi_v[2])],
                             np.float32)
        obj = {"V": V, "F": g["faces"].astype(np.int32),
               "N": N / np.linalg.norm(N, axis=1, keepdims=True).clip(1e-8),
               "A": g["vcols"].astype(np.float32)[:, :3],
               "R": g["vrough"].astype(np.float32).reshape(-1),
               "M": g["vmetal"].astype(np.float32).reshape(-1)}
        print(f"object {Path(args.glb).name}: {len(obj['F']):,} tris, "
              f"bbox {V.min(0).round(2).tolist()} .. {V.max(0).round(2).tolist()}")

    lo, up = gaussian_aabbs(xyz, quats, scales, sigma=3.0)
    bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device=dev),
                 wp.array(up, dtype=wp.vec3, device=dev))
    W_xyz = wp.array(xyz, dtype=wp.vec3, device=dev)
    W_q = wp.array(quats, dtype=wp.vec4, device=dev)
    W_sc = wp.array(scales, dtype=wp.vec3, device=dev)
    W_op = wp.array(opacity.reshape(-1), dtype=wp.float32, device=dev)
    if obj is not None:
        o_mesh = wp.Mesh(wp.array(obj["V"], dtype=wp.vec3, device=dev),
                         wp.array(obj["F"].reshape(-1), dtype=wp.int32, device=dev))
        O_tris = wp.array(obj["F"].reshape(-1), dtype=wp.int32, device=dev)
        O_v = wp.array(np.ascontiguousarray(obj["V"]), dtype=wp.vec3, device=dev)
        O_n = wp.array(np.ascontiguousarray(obj["N"]), dtype=wp.vec3, device=dev)
        O_a = wp.array(np.ascontiguousarray(obj["A"]), dtype=wp.vec3, device=dev)
        O_r = wp.array(obj["R"], dtype=wp.float32, device=dev)
        O_m = wp.array(obj["M"], dtype=wp.float32, device=dev)
        o_id = o_mesh.id
        has_mesh = 1
        if args.object_perpixel and "materials" in obj:
            def _atlas(key, nch):
                data, off, ws, hs = [], [], [], []
                cur = 0
                for m in obj["materials"]:
                    im = m.get(key)
                    if im is None:
                        off.append(-1); ws.append(1); hs.append(1); continue
                    im = np.asarray(im, np.float32)
                    if im.ndim == 2:
                        im = im[..., None]
                    if im.shape[2] < 3:                     # metalRough: [r, m]
                        im = np.concatenate(
                            [im, np.zeros((im.shape[0], im.shape[1],
                                           3 - im.shape[2]), np.float32)], 2)
                    off.append(cur); hs.append(im.shape[0]); ws.append(im.shape[1])
                    data.append(im[..., :3].reshape(-1, 3))
                    cur += im.shape[0] * im.shape[1]
                flat = (np.concatenate(data, 0) if data
                        else np.zeros((1, 3), np.float32)).astype(np.float32)
                return (wp.array(np.ascontiguousarray(flat), dtype=wp.vec3, device=dev),
                        wp.array(np.array(off, np.int32), dtype=wp.int32, device=dev),
                        wp.array(np.array(ws, np.int32), dtype=wp.int32, device=dev),
                        wp.array(np.array(hs, np.int32), dtype=wp.int32, device=dev),
                        sum(o >= 0 for o in off))
            BC_d, BC_o, BC_w, BC_h, n_bc = _atlas("basecolor", 3)
            NM_d, NM_o, NM_w, NM_h, n_nm = _atlas("normal", 3)
            MR_d, MR_o, MR_w, MR_h, n_mr = _atlas("metalrough", 2)
            O_uv = wp.array(np.ascontiguousarray(obj["UV"]), dtype=wp.vec2, device=dev)
            O_mat = wp.array(obj["MAT"], dtype=wp.int32, device=dev)
            O_ta = wp.array(np.ascontiguousarray(obj["T"]), dtype=wp.vec3, device=dev)
            O_bi = wp.array(np.ascontiguousarray(obj["B"]), dtype=wp.vec3, device=dev)
            use_tex = 1 if args.no_object_normalmap else 2
            print(f"  per-pixel object textures ON: {len(obj['materials'])} "
                  f"submesh(es), {n_bc} baseColor / {n_nm} normal / "
                  f"{n_mr} metalRough map(s)")
    if 'use_tex' not in dir():
        use_tex = 0
    if use_tex == 0:
        O_uv = wp.zeros(1, dtype=wp.vec2, device=dev)
        O_mat = wp.zeros(1, dtype=wp.int32, device=dev)
        O_ta = wp.zeros(1, dtype=wp.vec3, device=dev)
        O_bi = wp.zeros(1, dtype=wp.vec3, device=dev)
        BC_d = NM_d = MR_d = wp.zeros(1, dtype=wp.vec3, device=dev)
        _m1 = wp.array(np.array([-1], np.int32), dtype=wp.int32, device=dev)
        _p1 = wp.array(np.array([1], np.int32), dtype=wp.int32, device=dev)
        BC_o = NM_o = MR_o = _m1
        BC_w = NM_w = MR_w = _p1
        BC_h = NM_h = MR_h = _p1
    if obj is None:
        O_tris = wp.zeros(3, dtype=wp.int32, device=dev)
        O_v = wp.zeros(1, dtype=wp.vec3, device=dev)
        O_n = wp.zeros(1, dtype=wp.vec3, device=dev)
        O_a = wp.zeros(1, dtype=wp.vec3, device=dev)
        O_r = wp.zeros(1, dtype=wp.float32, device=dev)
        O_m = wp.zeros(1, dtype=wp.float32, device=dev)
        o_mesh = wp.Mesh(wp.zeros(3, dtype=wp.vec3, device=dev),
                         wp.array(np.arange(3, dtype=np.int32), dtype=wp.int32,
                                  device=dev))
        o_id = o_mesh.id
        has_mesh = 0

    W_n = wp.array(np.ascontiguousarray(normals), dtype=wp.vec3, device=dev)
    W_alb = wp.array(np.ascontiguousarray(albedo), dtype=wp.vec3, device=dev)
    W_met = wp.array(metal.reshape(-1), dtype=wp.float32, device=dev)
    W_rgh = wp.array(rough.reshape(-1), dtype=wp.float32, device=dev)

    # The scene is static across the frames (only the camera and the lights
    # move), so the acceleration structures are built once here.
    OX = None
    if args.backend == "optix":
        from graftray.tracer.optix_gs import load as optix_load, setup as optix_setup, set_textures
        optix_load()
        t_b = time.time()
        OX = optix_setup(xyz, quats, scales, opacity, normals, albedo, metal, rough, obj=obj)
        if use_tex > 0:
            set_textures(OX, obj, use_tex)
        if args.abl_mode:                                  # ablation switches, optix_gs/params.h
            _rad = torch.zeros(0, 3)
            if args.abl_mode & 2:                          # emissive gaussians: their 3DGS DC colour, linear
                _d = np.clip(0.5 + 0.28209479 * np.asarray(colors_sh)[:, 0, :], 0, 1)
                _rad = torch.from_numpy(np.where(_d <= 0.04045, _d / 12.92, ((_d + 0.055) / 1.055) ** 2.4).astype(np.float32))
            OX.set_ablation(int(args.abl_mode), _rad)
            print(f"ablation mode {args.abl_mode}: " + ", ".join(
                t for b, t in ((1, "object reflects nothing onto the room"), (2, "emissive gaussians")) if args.abl_mode & b))
        print(f"optix: acceleration structures over {len(xyz):,} gaussians"
              f"{' + object' if obj is not None else ''} in {time.time()-t_b:.1f}s")

    recs = rect_records(args.light)
    TL = None
    if args.timeline:
        TL = json.load(open(args.timeline))
        _phase_span = {}
        for i, fr in enumerate(TL):
            a, b = _phase_span.get(fr["phase"], (i, i))
            _phase_span[fr["phase"]] = (min(a, i), max(b, i))
        RGBC = np.eye(3, dtype=np.float32)
        _ctr = np.array([0.0, 0.0, 0.0], np.float32)
        for fr in TL:
            _ctr += np.asarray(fr["pos"], np.float32).mean(0)
        _ctr /= len(TL)

        def frame_recs(fr):
            """(pl_pos, pl_I) for one timeline entry -- POINT lights, matching
            relight_rgb_split's C*I/r^2 exactly."""
            pos = np.asarray(fr["pos"], np.float32)
            pw  = np.asarray(fr["power"], np.float32) * args.power_scale
            n_l = len(pos)
            if n_l == 1:
                col = np.ones((1, 3), np.float32)
            else:
                lo, hi = _phase_span[fr["phase"]]
                u = 0.0 if hi == lo else (fr["frame"] - lo) / (hi - lo)
                col = (np.ones((3, 3), np.float32) * (1 - u) + RGBC * u
                       if fr["phase"] == "split" else RGBC.copy())
            return pos, (col * pw[:, None]).astype(np.float32)

    cj = json.load(open(Path(args.dataset) / "cameras.json"))
    W0 = int(cj["intrinsics"]["w"])
    W = H = args.res or W0
    if args.render_size is not None:
        W, H = int(args.render_size[0]), int(args.render_size[1])
    SS = max(1, int(args.ssaa))
    OUT_W, OUT_H = W, H
    W, H = W * SS, H * SS
    sc_r = W / W0
    fx, fy = cj["intrinsics"]["fx"] * sc_r, cj["intrinsics"]["fy"] * sc_r
    cx, cy = cj["intrinsics"]["cx"] * sc_r, cj["intrinsics"]["cy"] * sc_r
    if args.fov_deg is not None:
        import math as _m
        fx = fy = (W / 2.0) / _m.tan(_m.radians(args.fov_deg) / 2.0)
        cx, cy = W / 2.0, H / 2.0
        print(f"FOV override: {args.fov_deg} deg (f={fx:.1f}px)")

    denoiser = None
    if args.denoise:
        import torch as _t
        from graftray.tracer.gbuffer_forward import build_gbuffer
        denoiser = make_denoiser()
        W_means = _t.from_numpy(xyz).float().to("cuda:0")
        W_quats_t = _t.from_numpy(quats).float().to("cuda:0")
        W_scales_t = _t.from_numpy(scales).float().to("cuda:0")
        W_opa_t = _t.from_numpy(opacity.reshape(-1)).float().to("cuda:0")
        guide_packed = _t.cat([
            _t.from_numpy(np.ascontiguousarray(albedo)).float(),
            _t.from_numpy(np.ascontiguousarray(normals)).float(),
            _t.from_numpy(rough.reshape(-1, 1)).float(),
            _t.from_numpy(metal.reshape(-1, 1)).float()], dim=1).to("cuda:0")
        K_t = _t.tensor([[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]],
                        dtype=_t.float32, device="cuda:0")

    R_c = wp.array(np.array([r["w"]["center"] for r in recs], np.float32),
                   dtype=wp.vec3, device=dev)
    R_u = wp.array(np.array([r["w"]["u"] for r in recs], np.float32),
                   dtype=wp.vec3, device=dev)
    R_v = wp.array(np.array([r["w"]["v"] for r in recs], np.float32),
                   dtype=wp.vec3, device=dev)
    R_n = wp.array(np.array([r["w"]["normal"] for r in recs], np.float32),
                   dtype=wp.vec3, device=dev)
    R_hs = wp.array(np.array([r["w"]["half_size"] for r in recs], np.float32),
                    dtype=wp.vec2, device=dev)
    R_L = wp.array(np.array([r["L"] for r in recs], np.float32),
                   dtype=wp.vec3, device=dev)
    if OX is not None:
        ox_rects = [torch.from_numpy(np.array([r["w"][k] for r in recs], np.float32)).cuda()
                    for k in ("center", "u", "v", "normal", "half_size")]
        ox_rects.append(torch.from_numpy(np.array([r["L"] for r in recs], np.float32)).cuda())
        ox_empty = [torch.zeros(0, 3, device="cuda:0"), torch.zeros(0, device="cuda:0")]

    TOUR = None
    if MO is not None:
        from graftray.composite.insert_object_sweep import _still_pose
        TOUR = [np.linalg.inv(_still_pose(np.array(f["cam_eye"], np.float32),
                                          np.array(f["cam_lookat"], np.float32),
                                          up_world=np.array(args.world_up, np.float32))).astype(np.float32)
                for f in MO["frames"]]
        print(f"object-motion chase: {len(TOUR)} per-frame cameras")
    elif args.camera_waypoints:
        from graftray.composite.insert_object_sweep import camera_tour
        eyes = np.array(args.camera_waypoints, np.float32).reshape(-1, 3)
        key = []
        for e in eyes:
            m = np.eye(4, dtype=np.float32); m[:3, 3] = e; key.append(m)
        la = np.array(args.camera_lookat, np.float32).reshape(-1, 3)
        if args.camera_stills:
            from graftray.composite.insert_object_sweep import _still_pose
            TOUR = [np.linalg.inv(_still_pose(e, t, up_world=np.array(args.world_up, np.float32))).astype(np.float32)
                    for e, t in zip(eyes, la)]
            print(f"camera stills: {len(TOUR)} fixed views")
        else:
            TOUR = camera_tour(key, args.tour_frames, lookat=la,
                               turn_weight=args.camera_turn_weight,
                               up_world=np.array(args.world_up, np.float32))  # per-frame w2c
            print(f"camera tour: {len(eyes)} stops -> {len(TOUR)} frames")

    if args.serve:
        from graftray.viewer.pt_serve import serve
        serve(locals())
        return

    PLJ = None
    if args.point_lights_json:
        _pj = json.load(open(args.point_lights_json))
        PLJ = (np.array([l["position"] for l in _pj["lights"]], np.float32),
               np.array([l["intensity_rgb_linear"] for l in _pj["lights"]], np.float32))
        print(f"point lights: {len(PLJ[0])} from {args.point_lights_json} "
              f"(total I {PLJ[1].sum(0).round(2).tolist()}, shadow len "
              f"{args.pl_shadow_len} m); window rects OFF")
    if TOUR is not None:
        _jobs = [(args.views[0], {"frame": i, "tour": i, "phase": "tour",
                                  "n_lights": 0})
                 for i in range(0, len(TOUR), args.frame_step)
                 if i % args.num_shards == args.shard
                 and not (args.skip_existing and (Path(args.out) / f"hdr_f{i:04d}.npy").exists())]
    else:
        _jobs = ([(v, None) for v in args.views] if TL is None
                 else [(args.views[0], fr) for fr in TL[::args.frame_step]])
    for _ji, (v, _fr) in enumerate(_jobs):
        n_pl = 0
        PL_p = wp.zeros(1, dtype=wp.vec3, device=dev)
        PL_I = wp.zeros(1, dtype=wp.vec3, device=dev)
        if _fr is not None and "tour" in _fr and PLJ is not None:
            n_pl = len(PLJ[0])
            PL_p = wp.array(PLJ[0], dtype=wp.vec3, device=dev)
            PL_I = wp.array(PLJ[1], dtype=wp.vec3, device=dev)
            n_rects_eff = 0                       # baseline lighting: no window rects
        elif _fr is not None and "tour" in _fr:
            n_rects_eff = len(recs)
        elif _fr is not None:
            _P, _I = frame_recs(_fr)
            n_pl = len(_P)
            PL_p = wp.array(_P, dtype=wp.vec3, device=dev)
            PL_I = wp.array(_I, dtype=wp.vec3, device=dev)
            n_rects_eff = 0                       # timeline mode: no window rects
        else:
            n_rects_eff = len(recs)
        c2w = (np.linalg.inv(TOUR[_fr["tour"]]).astype(np.float32)
               if (_fr is not None and "tour" in _fr)
               else np.array(cj["frames"][v]["c2w"], np.float32))
        if MO is not None and not MO["static"] and _fr is not None and "tour" in _fr:
            if OX is None:
                sys.exit("--object-motion needs --backend optix")
            mfd = MO["frames"][_fr["tour"]]
            Rm, tv = MO["pose"](mfd, MO["floor_y"])
            Vl_f, Nl_f = MO["Vl"], MO["Nl"]
            if MO["anim"] is not None:
                ka = int(mfd.get("anim_frame", 0)) % len(MO["anim"]["V"])
                Vl_f, Nl_f = MO["anim"]["V"][ka], MO["anim"]["N"][ka]
            obj["V"] = (Vl_f @ Rm.T + tv).astype(np.float32)
            obj["N"] = (Nl_f @ Rm.T).astype(np.float32)
            from graftray.tracer.optix_gs import refit_object
            refit_object(OX, obj, obj["V"], obj["N"])
            if use_tex > 0:
                obj["T"] = (MO["Tl"] @ Rm.T).astype(np.float32)
                obj["B"] = (MO["Bl"] @ Rm.T).astype(np.float32)
                set_textures(OX, obj, use_tex)
        cam_pos = wp.vec3(*c2w[:3, 3].tolist())
        if denoiser is not None:
            import torch as _t
            c2w_t = _t.from_numpy(c2w).float().to("cuda:0")
        cam_x = wp.vec3(*c2w[:3, 0].tolist())
        cam_y = wp.vec3(*c2w[:3, 1].tolist())
        cam_z = wp.vec3(*c2w[:3, 2].tolist())
        out_buf = wp.zeros(H * W, dtype=wp.vec3, device=dev)
        first_buf = wp.zeros(0, dtype=wp.int32, device=dev)
        empty_v3 = wp.zeros(0, dtype=wp.vec3, device=dev)
        empty_f = wp.zeros(0, dtype=wp.float32, device=dev)
        t0 = time.time()
        if OX is not None:
            # timeline mode drops the rects (n_rects_eff = 0) and lights the
            # frame with point lights instead
            OX.set_point_lights(torch.from_numpy(PL_p.numpy()[:n_pl].reshape(-1, 3)),
                                torch.from_numpy(PL_I.numpy()[:n_pl].reshape(-1, 3)),
                                float(args.pl_shadow_len) if PLJ is not None else 0.0)
            if args.pl_sample > 0:
                OX.set_pl_sample(int(args.pl_sample))
                print(f"point lights: NEE samples {args.pl_sample} of {n_pl} per shading point", flush=True)
            rects = ox_rects if n_rects_eff > 0 else [t[:0] for t in ox_rects]
            ox_out = torch.zeros(H * W, 3, device="cuda:0")
            c = lambda i: torch.from_numpy(c2w[:3, i].copy())
            t_gpu = OX.render(c(3), c(0), c(1), c(2), float(fx), float(fy), float(cx), float(cy),
                              W, H, *rects, args.spp, args.max_depth, args.rr_start,
                              float(args.shadow_eps), 1, 0 if args.no_terminator_fix else 1,
                              args.seed + v, float(args.clamp), ox_out,
                              torch.zeros(0, dtype=torch.int32, device="cuda:0"),
                              ox_empty[0], ox_empty[0], ox_empty[1], args.spp_chunk)
            torch.cuda.synchronize()
            out_buf = wp.from_torch(ox_out.reshape(-1, 3), dtype=wp.vec3)
        else:
            wp.launch(pt_kernel, dim=H * W * args.spp,
                    inputs=[bvh.id, W_xyz, W_q, W_sc, W_op, W_n, W_alb,
                            has_mesh, o_id, O_tris, O_v, O_n, O_a, O_r, O_m,
                            use_tex, O_uv, O_mat, O_ta, O_bi,
                            BC_d, BC_o, BC_w, BC_h,
                            NM_d, NM_o, NM_w, NM_h,
                            MR_d, MR_o, MR_w, MR_h,
                            W_met, W_rgh,
                            cam_pos, cam_x, cam_y, cam_z,
                            wp.float32(fx), wp.float32(fy),
                            wp.float32(cx), wp.float32(cy), W,
                            n_rects_eff, R_c, R_u, R_v, R_n, R_hs, R_L,
                            n_pl, PL_p, PL_I,
                            args.spp, args.max_depth, args.rr_start,
                            wp.float32(args.shadow_eps),
                            wp.int32(0 if args.no_terminator_fix else 1),
                            args.seed + v,
                            wp.float32(0.05), wp.float32(args.clamp), out_buf,
                            first_buf, empty_v3, empty_v3, empty_f],
                    device=dev)
            wp.synchronize()
        img = torch.from_numpy(out_buf.numpy().reshape(H, W, 3))
        _tag = f"view{v:04d}" if _fr is None else f"f{_fr['frame']:04d}"
        if _fr is None or args.save_hdr:
            # linear radiance before any tonemapping -- what a differential
            # composite needs, and a tour frame has none of it otherwise
            np.save(out_dir / f"hdr_{_tag}.npy", img.numpy())
        if denoiser is not None:
            # guides come from one rasterisation pass: the albedo and normal
            # the tracer itself shades with, resolved per pixel
            with torch.no_grad():
                gb = build_gbuffer(W_means, W_quats_t, W_scales_t, W_opa_t,
                                   guide_packed, torch.linalg.inv(c2w_t), K_t,
                                   W, H)
            img = torch.from_numpy(denoiser(
                np.clip(img.numpy(), 0, None),
                gb["alb"].reshape(H, W, 3).cpu().numpy(),
                gb["nrm"].reshape(H, W, 3).cpu().numpy()))
        arr = (linear_to_srgb(img.clamp(0, None) * args.exposure)
               .clamp(0, 1).numpy() * 255).astype(np.uint8)
        if SS > 1:
            arr = np.asarray(Image.fromarray(arr).resize((OUT_W, OUT_H), Image.LANCZOS))
        Image.fromarray(arr).save(out_dir / f"render_{_tag}.png")
        if _fr is None:
            gt = np.asarray(Image.open(Path(args.dataset) / cj["frames"][v]["file_path"])
                            .convert("RGB").resize((W, H)))
            Image.fromarray(np.concatenate([gt, arr], 1)).save(
                out_dir / f"compare_{_tag}.png")
        else:
            _tot = len(TOUR) if TOUR is not None else len(TL)
            print(f"  frame {_fr['frame']:3d}/{_tot}  {_fr['phase']:9s} "
                  f"{_fr['n_lights']}L  {time.time()-t0:.1f}s", flush=True)
        if _fr is None:
            mse = float(np.mean(((arr / 255.0) - (gt / 255.0)) ** 2))
            print(f"view {v}: {args.spp} spp x depth {args.max_depth} [{args.backend}] "
                  f"in {time.time()-t0:.0f}s   PSNR {10*np.log10(1/max(mse,1e-12)):.2f} dB")


if __name__ == "__main__":
    main()
