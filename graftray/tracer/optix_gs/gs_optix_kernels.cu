// OptiX device programs: the pt_kernel of gs_pt_render.py with the warp BVH
// replaced by hardware traversal.
//
// The estimator is unchanged. Gaussians are custom primitives (one AABB each,
// the same 3-sigma boxes gaussian_aabbs builds); the intersection program
// reports the ray parameter where the gaussian's response peaks, and the
// any-hit program of the CLOSEST ray type accepts that hit with probability
// alpha -- stochastic transparency. OptiX's closest-hit semantics then return
// the nearest ACCEPTED gaussian, and every acceptance shrinks tmax so the
// traversal prunes everything behind it. The SHADOW ray type instead
// multiplies (1 - alpha) into a transmittance payload and keeps going,
// terminating once it drops below the same 0.005 floor the warp loop used.
#include <optix.h>
#include <cuda_runtime.h>
#include "params.h"

extern "C" {
__constant__ GsParams params;
}

#define PI_F 3.14159265358979f

// ---------------------------------------------------------------- vec math
static __forceinline__ __device__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
static __forceinline__ __device__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
static __forceinline__ __device__ float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
static __forceinline__ __device__ float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
static __forceinline__ __device__ float3 operator*(float s, float3 a) { return make_float3(a.x * s, a.y * s, a.z * s); }
static __forceinline__ __device__ float3 operator/(float3 a, float s) { return make_float3(a.x / s, a.y / s, a.z / s); }
static __forceinline__ __device__ float3 cwmul(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
static __forceinline__ __device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static __forceinline__ __device__ float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static __forceinline__ __device__ float length(float3 a) { return sqrtf(dot(a, a)); }
static __forceinline__ __device__ float3 normalize(float3 a) { return a / fmaxf(length(a), 1e-20f); }
static __forceinline__ __device__ float maxc(float3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
static __forceinline__ __device__ float3 clamp3(float3 a, float m) { return make_float3(fminf(a.x, m), fminf(a.y, m), fminf(a.z, m)); }

// ---------------------------------------------------------------- rng
// PCG32-style: 64-bit state, 32-bit output. Two payload registers carry it
// through a trace so the any-hit coin flips draw from the same stream.
struct Rng { unsigned long long state; };

static __forceinline__ __device__ unsigned int rng_next(Rng& r) {
    unsigned long long old = r.state;
    r.state = old * 6364136223846793005ULL + 1442695040888963407ULL;
    unsigned int xorshifted = (unsigned int)(((old >> 18u) ^ old) >> 27u);
    unsigned int rot = (unsigned int)(old >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}
static __forceinline__ __device__ float randf(Rng& r) {
    return (float)(rng_next(r) >> 8) * (1.0f / 16777216.0f);
}
static __forceinline__ __device__ Rng rng_init(unsigned int seed, unsigned long long tid) {
    Rng r; r.state = 0ULL;
    rng_next(r);
    r.state += (tid * 2654435761ULL) ^ ((unsigned long long)seed << 32);
    rng_next(r); rng_next(r);
    return r;
}

// ---------------------------------------------------------------- gaussian
// Where a gaussian's response along a ray peaks and the squared Mahalanobis
// distance there -- the closed form of gauss_ray in gs_pt_render.py.
static __forceinline__ __device__ float2 gauss_ray(float3 c, float4 q, float3 sc, float3 o, float3 d) {
    const float w_ = q.x, x_ = q.y, y_ = q.z, z_ = q.w;
    const float3 c0 = make_float3(1.f - 2.f * (y_ * y_ + z_ * z_), 2.f * (x_ * y_ + w_ * z_), 2.f * (x_ * z_ - w_ * y_));
    const float3 c1 = make_float3(2.f * (x_ * y_ - w_ * z_), 1.f - 2.f * (x_ * x_ + z_ * z_), 2.f * (y_ * z_ + w_ * x_));
    const float3 c2 = make_float3(2.f * (x_ * z_ + w_ * y_), 2.f * (y_ * z_ - w_ * x_), 1.f - 2.f * (x_ * x_ + y_ * y_));
    const float sx = fmaxf(sc.x, 1e-8f), sy = fmaxf(sc.y, 1e-8f), sz = fmaxf(sc.z, 1e-8f);
    const float3 p = o - c;
    const float3 pl = make_float3(dot(c0, p) / sx, dot(c1, p) / sy, dot(c2, p) / sz);
    const float3 dl = make_float3(dot(c0, d) / sx, dot(c1, d) / sy, dot(c2, d) / sz);
    const float den = fmaxf(dot(dl, dl), 1e-12f);
    const float pd = dot(pl, dl);
    return make_float2(-pd / den, fmaxf(dot(pl, pl) - pd * pd / den, 0.f));
}

// Bilinear, REPEAT wrap, glTF V-down, on a packed atlas -- _tex3 in gs_pt_video.py
static __forceinline__ __device__ float3 tex3(const GsAtlas& A, int mid, float u, float v) {
    const int off = A.off[mid], tw = A.w[mid], th = A.h[mid];
    const float uu = u - floorf(u), vv = v - floorf(v);
    const float x = uu * (float)tw - 0.5f;
    const float y = (1.f - vv) * (float)th - 0.5f;     // glTF V=0 is the LAST row
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    const float fx = x - (float)x0, fy = y - (float)y0;
    int x1 = (x0 + 1) % tw, y1 = (y0 + 1) % th;
    x0 = ((x0 % tw) + tw) % tw; y0 = ((y0 % th) + th) % th;
    x1 = ((x1 % tw) + tw) % tw; y1 = ((y1 % th) + th) % th;
    const float3 c00 = A.data[off + y0 * tw + x0], c10 = A.data[off + y0 * tw + x1];
    const float3 c01 = A.data[off + y1 * tw + x0], c11 = A.data[off + y1 * tw + x1];
    const float3 a = c00 * (1.f - fx) + c10 * fx;
    const float3 b = c01 * (1.f - fx) + c11 * fx;
    return a * (1.f - fy) + b * fy;
}

// ---------------------------------------------------------------- payload
// closest ray:  p0 hit index (-1 none)   p1 t bits   p2 from_mesh   p3 face
//               p4 u bits   p5 v bits    p6/p7 rng state (lo/hi)   p8 skip index
// shadow ray:   p0 vis bits   p8 skip index
enum { RAY_CLOSEST = 0, RAY_SHADOW = 1, RAY_TYPE_COUNT = 2 };

static __forceinline__ __device__ Rng payload_rng() {
    Rng r; r.state = ((unsigned long long)optixGetPayload_7() << 32) | optixGetPayload_6(); return r;
}
static __forceinline__ __device__ void payload_set_rng(const Rng& r) {
    optixSetPayload_6((unsigned int)(r.state & 0xffffffffULL));
    optixSetPayload_7((unsigned int)(r.state >> 32));
}

// ---------------------------------------------------------------- programs
extern "C" __global__ void __intersection__gauss() {
    const int prim = optixGetPrimitiveIndex();
    if (prim == (int)optixGetPayload_8()) return;          // the gaussian we left from
    const float3 o = optixGetWorldRayOrigin();
    const float3 d = optixGetWorldRayDirection();
    const float2 tg = gauss_ray(params.xyz[prim], params.quats[prim], params.scales[prim], o, d);
    if (tg.y >= 9.0f) return;                              // past 3 sigma, matching the AABBs
    const float alpha = __expf(-0.5f * tg.y) * params.opacity[prim];
    if (alpha < 0.01f) return;
    // OptiX discards a report outside (tmin, tmax] itself, which is the
    // t <= 1e-4 / t >= best_t pair of tests in the warp loop
    optixReportIntersection(tg.x, 0, __float_as_uint(alpha));
}

extern "C" __global__ void __anyhit__gauss_closest() {
    const float alpha = __uint_as_float(optixGetAttribute_0());
    Rng r = payload_rng();
    const float u = randf(r);
    payload_set_rng(r);
    if (u >= alpha) optixIgnoreIntersection();
    // else: accepted -- tmax shrinks to this t, traversal continues for nearer hits
}

extern "C" __global__ void __closesthit__gauss() {
    optixSetPayload_0((unsigned int)optixGetPrimitiveIndex());
    optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_2(0u);
}

extern "C" __global__ void __anyhit__gauss_shadow() {
    const float alpha = __uint_as_float(optixGetAttribute_0());
    float vis = __uint_as_float(optixGetPayload_0()) * (1.0f - alpha);   // transmittance product
    if (vis < 0.005f) {
        optixSetPayload_0(__float_as_uint(0.0f));
        optixTerminateRay();
    } else {
        optixSetPayload_0(__float_as_uint(vis));
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __closesthit__mesh() {
    optixSetPayload_0(0xffffffffu);
    optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_2(1u);
    optixSetPayload_3((unsigned int)optixGetPrimitiveIndex());
    const float2 bc = optixGetTriangleBarycentrics();
    optixSetPayload_4(__float_as_uint(bc.x));
    optixSetPayload_5(__float_as_uint(bc.y));
}

extern "C" __global__ void __anyhit__mesh_shadow() {
    optixSetPayload_0(__float_as_uint(0.0f));           // the object is opaque
    optixTerminateRay();
}

extern "C" __global__ void __miss__ms() {}

// ---------------------------------------------------------------- tracing
struct Hit { int idx; float t; int from_mesh; int face; float bu, bv; };

static __forceinline__ __device__ Hit trace_closest(float3 o, float3 d, float tmax, int skip, Rng& rng) {
    unsigned int p0 = 0xffffffffu, p1 = __float_as_uint(1e30f), p2 = 0, p3 = 0, p4 = 0, p5 = 0;
    unsigned int p6 = (unsigned int)(rng.state & 0xffffffffULL), p7 = (unsigned int)(rng.state >> 32);
    unsigned int p8 = (unsigned int)skip;
    optixTrace(params.handle, o, d, 1.0e-4f, tmax, 0.0f, OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_NONE, RAY_CLOSEST, RAY_TYPE_COUNT, RAY_CLOSEST,
               p0, p1, p2, p3, p4, p5, p6, p7, p8);
    rng.state = ((unsigned long long)p7 << 32) | p6;
    Hit h;
    h.idx = (int)p0; h.t = __uint_as_float(p1); h.from_mesh = (int)p2; h.face = (int)p3;
    h.bu = __uint_as_float(p4); h.bv = __uint_as_float(p5);
    return h;
}

static __forceinline__ __device__ float trace_shadow(float3 o, float3 d, float tmax, int skip) {
    unsigned int p0 = __float_as_uint(1.0f), p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0, p7 = 0;
    unsigned int p8 = (unsigned int)skip;
    optixTrace(params.handle, o, d, 1.0e-4f, tmax, 0.0f, OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_NONE, RAY_SHADOW, RAY_TYPE_COUNT, RAY_SHADOW,
               p0, p1, p2, p3, p4, p5, p6, p7, p8);
    return __uint_as_float(p0);
}

// Where a shadow ray towards a light at distance r starts, and how far it
// looks. A gaussian hit steps shadow_eps along the light direction (a
// volumetric neighbourhood wants a loose offset, see gs_pt_render.py); a mesh
// hit does the same in mesh_shadow 0, or in mode 1 leaves from 2 mm off its
// own normal because at grazing incidence the loose offset slides along the
// facet into the next one (gs_pt_video.py).
static __forceinline__ __device__ void shadow_origin(int from_mesh, float3 hit_p, float3 hit_s, float3 n,
                                                     float3 ld, float r, float3& s_o, float& s_max) {
    if (from_mesh > 0 && params.mesh_shadow > 0) {
        s_o = hit_s + n * 0.002f + ld * 0.002f;
        s_max = r - 0.004f;
    } else {
        s_o = hit_p + ld * params.shadow_eps;
        s_max = r - 2.f * params.shadow_eps;
    }
}

// Cook-Torrance over Lambert, exactly as the warp kernel evaluates it
struct Bsdf { float3 f; float pdf; };

static __forceinline__ __device__ Bsdf eval_bsdf(float3 n, float3 v, float3 l, float NoV, float a_g, float a2,
                                                 float3 F0, float3 refl_d, float G1v, float p_spec) {
    const float NoL = dot(n, l);
    const float3 h = normalize(l + v);
    const float NoH = fmaxf(dot(n, h), 1e-4f);
    const float VoH = fmaxf(dot(v, h), 1e-4f);
    const float dnm = NoH * NoH * (a2 - 1.f) + 1.f;
    const float D = a2 / (PI_F * dnm * dnm);
    const float k_s = a_g * 0.5f;
    const float G = (NoL / (NoL * (1.f - k_s) + k_s)) * (NoV / (NoV * (1.f - k_s) + k_s));
    // (1 - VoH)^5 by multiplication: VoH can round to just above 1, and under
    // --use_fast_math powf of a negative base is NaN (warp's pow was not)
    const float om = fmaxf(1.f - VoH, 0.f);
    const float fr5 = om * om * om * om * om;
    const float3 one = make_float3(1.f, 1.f, 1.f);
    const float3 F = F0 + (one - F0) * fr5;
    const float3 spec = F * (D * G / (4.f * NoL * NoV));
    const float3 diff = cwmul(one - F, refl_d) / PI_F;
    Bsdf b;
    b.f = diff + spec;
    b.pdf = p_spec * (G1v * D / (4.f * NoV)) + (1.f - p_spec) * (NoL / PI_F);
    return b;
}

extern "C" __global__ void __raygen__rg() {
    const uint3 idx = optixGetLaunchIndex();
    const int px = idx.x, py = idx.y;
    const int s = idx.z + params.spp_offset;
    const int pix = py * params.width + px;
    const unsigned long long tid = (unsigned long long)pix * (unsigned long long)params.spp + s;
    Rng rng = rng_init((unsigned int)params.seed, tid);

    const float jx = randf(rng), jy = randf(rng);
    const float dx = ((float)px + jx - params.cx) / params.fx;
    const float dy = ((float)py + jy - params.cy) / params.fy;
    float3 ray_o = params.cam_pos;
    float3 ray_d = normalize(params.cam_x * dx + params.cam_y * dy + params.cam_z);

    float3 accum = make_float3(0.f, 0.f, 0.f);
    float3 weight = make_float3(1.f, 1.f, 1.f);
    int prev_idx = -1;
    float pdf_b_prev = 0.f;
    int prev_mesh = 0;                         // the vertex this ray left was on the object

    for (int depth = 0; depth < params.max_depth; ++depth) {
        // ---- nearest emitter-rect hit (analytic, one-sided) ----
        float rect_t = 1e30f; int rect_i = -1;
        for (int k = 0; k < params.n_rects; ++k) {
            const float denom = dot(ray_d, params.rect_n[k]);
            if (denom < -1e-6f) {
                const float t = dot(params.rect_c[k] - ray_o, params.rect_n[k]) / denom;
                if (t > 1e-4f && t < rect_t) {
                    const float3 p = ray_o + ray_d * t;
                    const float a = dot(p - params.rect_c[k], params.rect_u[k]);
                    const float b = dot(p - params.rect_c[k], params.rect_v[k]);
                    if (fabsf(a) <= params.rect_hs[k].x && fabsf(b) <= params.rect_hs[k].y) { rect_t = t; rect_i = k; }
                }
            }
        }

        // ---- nearest accepted gaussian / object hit, bounded by the rect ----
        const Hit h = trace_closest(ray_o, ray_d, rect_t, prev_idx, rng);
        const bool hit_any = (h.idx >= 0) || (h.from_mesh > 0);
        const float best_t = hit_any ? h.t : 1e30f;

        // ---- emitter closer than any surface ----
        if (rect_i >= 0 && rect_t < best_t) {
            const float3 L = params.rect_L[rect_i];
            if (depth == 0) {
                accum = accum + cwmul(weight, L);
            } else {
                const float cos_l = -dot(ray_d, params.rect_n[rect_i]);
                const float A = 4.f * params.rect_hs[rect_i].x * params.rect_hs[rect_i].y;
                const float pdf_l = (rect_t * rect_t) / fmaxf(A * cos_l, 1e-6f);
                const float w_mis = (pdf_b_prev * pdf_b_prev) / fmaxf(pdf_b_prev * pdf_b_prev + pdf_l * pdf_l, 1e-12f);
                float3 add = cwmul(weight, L) * w_mis;
                if (params.clamp_ind > 0.f) add = clamp3(add, params.clamp_ind);
                accum = accum + add;
            }
            break;
        }
        if (!hit_any) break;
        // ---- ablation switches (abl_mode 0: no effect) ----
        if ((params.abl_mode & 1) && depth > 0 && !prev_mesh && h.from_mesh > 0) break;
        if ((params.abl_mode & 2) && h.from_mesh == 0 && params.gs_rad != nullptr) {
            float3 add = cwmul(weight, params.gs_rad[h.idx]);
            if (depth > 0 && params.clamp_ind > 0.f) add = clamp3(add, params.clamp_ind);
            accum = accum + add;
            break;
        }

        if (depth == 0 && params.out_first != nullptr && s == 0) params.out_first[pix] = h.idx;
        if (params.acc_den != nullptr && h.from_mesh == 0 && h.idx >= 0) {
            const float3 rimg = params.ratio_img[pix];
            atomicAdd(&params.acc_num[h.idx].x, rimg.x);
            atomicAdd(&params.acc_num[h.idx].y, rimg.y);
            atomicAdd(&params.acc_num[h.idx].z, rimg.z);
            atomicAdd(&params.acc_den[h.idx], 1.0f);
        }

        // ---- surface interaction ----
        const float3 hit_p = ray_o + ray_d * best_t;
        float3 hit_s = hit_p;                  // where shadow rays start
        float3 n, alb; float met, rgh;
        if (h.from_mesh > 0) {
            const int3 tri = params.m_tris[h.face];
            // OptiX barycentrics: p = (1-u-v) v0 + u v1 + v v2
            const float w1 = h.bu, w2 = h.bv, w0 = 1.f - w1 - w2;
            n = normalize(params.m_nrm[tri.x] * w0 + params.m_nrm[tri.y] * w1 + params.m_nrm[tri.z] * w2);
            alb = params.m_alb[tri.x] * w0 + params.m_alb[tri.y] * w1 + params.m_alb[tri.z] * w2;
            rgh = params.m_rgh[tri.x] * w0 + params.m_rgh[tri.y] * w1 + params.m_rgh[tri.z] * w2;
            met = params.m_met[tri.x] * w0 + params.m_met[tri.y] * w1 + params.m_met[tri.z] * w2;
            if (params.use_tex > 0) {
                const int mid = params.m_mat[tri.x];
                const float2 uv0 = params.m_uv[tri.x], uv1 = params.m_uv[tri.y], uv2 = params.m_uv[tri.z];
                const float u = uv0.x * w0 + uv1.x * w1 + uv2.x * w2;
                const float vv = uv0.y * w0 + uv1.y * w1 + uv2.y * w2;
                if (params.bc.off[mid] >= 0) alb = tex3(params.bc, mid, u, vv);
                if (params.mr.off[mid] >= 0) {
                    const float3 rm = tex3(params.mr, mid, u, vv);
                    rgh = fminf(fmaxf(rm.x, 0.02f), 1.f);
                    met = fminf(fmaxf(rm.y, 0.f), params.m_met[tri.x] + 1.f);
                }
                if (params.nm.off[mid] >= 0 && params.use_tex > 1) {
                    const float3 ts = tex3(params.nm, mid, u, vv);
                    const float3 ta = params.m_tan[tri.x] * w0 + params.m_tan[tri.y] * w1 + params.m_tan[tri.z] * w2;
                    const float3 bi = params.m_bit[tri.x] * w0 + params.m_bit[tri.y] * w1 + params.m_bit[tri.z] * w2;
                    const float3 nn = ta * ts.x + bi * ts.y + n * ts.z;
                    if (length(nn) > 1e-6f) n = normalize(nn);
                }
            }
            if (params.term_fix > 0) {
                // Lift the shadow-ray origin onto the surface the smoothed vertex
                // normals imply (Hanika, "Hacking the Shadow Terminator"), capped
                // at 2 cm -- see gs_pt_video.py for why only the shadow origin moves
                float3 tu = hit_p - params.m_pos[tri.x];
                float3 tv = hit_p - params.m_pos[tri.y];
                float3 tw = hit_p - params.m_pos[tri.z];
                tu = tu - params.m_nrm[tri.x] * fminf(0.f, dot(tu, params.m_nrm[tri.x]));
                tv = tv - params.m_nrm[tri.y] * fminf(0.f, dot(tv, params.m_nrm[tri.y]));
                tw = tw - params.m_nrm[tri.z] * fminf(0.f, dot(tw, params.m_nrm[tri.z]));
                float3 lift = tu * w0 + tv * w1 + tw * w2;
                const float ll = length(lift);
                if (ll > 0.02f) lift = lift * (0.02f / ll);
                hit_s = hit_p + lift;
            }
        } else {
            n = params.normals[h.idx]; alb = params.albedo[h.idx];
            met = params.metallic[h.idx]; rgh = params.roughness[h.idx];
        }
        if (dot(n, ray_d) > 0.f) n = -n;
        const float3 v = -ray_d;
        const float NoV = fmaxf(dot(n, v), 1e-4f);
        rgh = fmaxf(rgh, 0.03f);
        const float a_g = rgh * rgh;
        const float a2 = a_g * a_g;
        const float3 refl_d = alb * (1.f - met);
        const float3 F0 = make_float3(0.04f, 0.04f, 0.04f) * (1.f - met) + alb * met;
        const float F0_avg = (F0.x + F0.y + F0.z) / 3.f;
        const float G1v = 2.f * NoV / (NoV + sqrtf(a2 + (1.f - a2) * NoV * NoV));
        const float p_spec = fminf(fmaxf(F0_avg + 0.5f * (1.f - rgh), 0.05f), 0.9f);

        // ---- NEE: one random point on every rect ----
        for (int k = 0; k < params.n_rects; ++k) {
            // a dark rect adds exactly zero here; skipping it only saves the
            // shadow ray (per-emitter basis renders carry J-1 dark rects)
            const float3 Lk = params.rect_L[k];
            if (Lk.x <= 0.f && Lk.y <= 0.f && Lk.z <= 0.f) continue;
            const float3 q = params.rect_c[k]
                + params.rect_u[k] * ((randf(rng) * 2.f - 1.f) * params.rect_hs[k].x)
                + params.rect_v[k] * ((randf(rng) * 2.f - 1.f) * params.rect_hs[k].y);
            const float3 to_l = q - hit_p;
            const float r2 = dot(to_l, to_l);
            const float r = sqrtf(r2);
            const float3 ld = to_l / fmaxf(r, 1e-6f);
            const float cos_x = dot(n, ld);
            const float cos_l = dot(params.rect_n[k], -ld);
            if (cos_x > 0.f && cos_l > 0.f) {
                float3 s_o; float s_max;
                shadow_origin(h.from_mesh, hit_p, hit_s, n, ld, r, s_o, s_max);
                const float vis = trace_shadow(s_o, ld, s_max, h.from_mesh > 0 ? -1 : h.idx);
                if (vis > 1e-4f) {
                    const Bsdf b = eval_bsdf(n, v, ld, NoV, a_g, a2, F0, refl_d, G1v, p_spec);
                    const float A = 4.f * params.rect_hs[k].x * params.rect_hs[k].y;
                    const float pdf_l = r2 / fmaxf(A * cos_l, 1e-6f);
                    const float w_mis = (pdf_l * pdf_l) / fmaxf(pdf_l * pdf_l + b.pdf * b.pdf, 1e-12f);
                    const float geom = A * cos_x * cos_l / fmaxf(r2, 0.1225f);
                    float3 add = cwmul(weight, cwmul(b.f, params.rect_L[k])) * (geom * w_mis * vis);
                    if (depth > 0 && params.clamp_ind > 0.f) add = clamp3(add, params.clamp_ind);
                    accum = accum + add;
                }
            }
        }

        // ---- NEE: delta point lights (rgb_split's ball lights) ----
        // pl_sample > 0: params.pl_sample lights drawn from pl_cdf (luminance), each weighted 1/(N p_k);
        // 0: the full loop (no random numbers consumed, identical to before)
        const int n_iter = params.pl_sample > 0 ? params.pl_sample : params.n_pl;
        for (int it = 0; it < n_iter; ++it) {
            int k = it;
            float w_sel = 1.f;
            if (params.pl_sample > 0) {
                const float u = randf(rng);
                k = 0;
                while (k < params.n_pl - 1 && params.pl_cdf[k] <= u) ++k;
                const float pk = params.pl_cdf[k] - (k > 0 ? params.pl_cdf[k - 1] : 0.f);
                if (pk <= 0.f) continue;
                w_sel = 1.f / (params.pl_sample * pk);
            }
            const float3 to_l = params.pl_pos[k] - hit_p;
            const float r2 = dot(to_l, to_l);
            const float r = sqrtf(r2);
            const float3 ld = to_l / fmaxf(r, 1e-6f);
            const float cos_x = dot(n, ld);
            if (cos_x > 0.f) {
                float3 s_o; float s_max;
                shadow_origin(h.from_mesh, hit_p, hit_s, n, ld, r, s_o, s_max);
                if (params.pl_shadow_len > 0.f) s_max = fminf(s_max, params.pl_shadow_len);
                const float vis = trace_shadow(s_o, ld, s_max, h.from_mesh > 0 ? -1 : h.idx);
                if (vis > 1e-4f) {
                    const Bsdf b = eval_bsdf(n, v, ld, NoV, a_g, a2, F0, refl_d, G1v, p_spec);
                    float3 add = cwmul(weight, cwmul(b.f, params.pl_I[k])) * (cos_x / fmaxf(r2, 0.1225f) * vis * w_sel);
                    if (depth > 0 && params.clamp_ind > 0.f) add = clamp3(add, params.clamp_ind);
                    accum = accum + add;
                }
            }
        }

        // ---- continue: sample the diffuse/GGX mixture ----
        if (depth + 1 >= params.max_depth) break;
        float3 helper = make_float3(0.f, 1.f, 0.f);
        if (fabsf(n.y) > 0.9f) helper = make_float3(1.f, 0.f, 0.f);
        const float3 t_vec = normalize(cross(n, helper));
        const float3 b_vec = cross(n, t_vec);
        const float u0 = randf(rng), u1 = randf(rng);
        float3 new_d;
        if (randf(rng) < p_spec) {
            // GGX VNDF half-vector sample (Heitz 2018)
            const float3 vl = make_float3(dot(v, t_vec), dot(v, b_vec), dot(v, n));
            const float3 Vh = normalize(make_float3(a_g * vl.x, a_g * vl.y, vl.z));
            const float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
            float3 T1 = make_float3(1.f, 0.f, 0.f);
            if (lensq > 1e-7f) T1 = make_float3(-Vh.y, Vh.x, 0.f) / sqrtf(lensq);
            const float3 T2 = cross(Vh, T1);
            const float rr_ = sqrtf(u0);
            const float phi = 2.f * PI_F * u1;
            const float p1 = rr_ * cosf(phi);
            float p2 = rr_ * sinf(phi);
            const float sfac = 0.5f * (1.f + Vh.z);
            p2 = (1.f - sfac) * sqrtf(fmaxf(0.f, 1.f - p1 * p1)) + sfac * p2;
            const float3 Nh = T1 * p1 + T2 * p2 + Vh * sqrtf(fmaxf(0.f, 1.f - p1 * p1 - p2 * p2));
            const float3 hl = normalize(make_float3(a_g * Nh.x, a_g * Nh.y, fmaxf(1e-6f, Nh.z)));
            const float3 hh = normalize(t_vec * hl.x + b_vec * hl.y + n * hl.z);
            new_d = normalize(hh * (2.f * dot(v, hh)) - v);
        } else {
            const float rr = sqrtf(u0);
            const float phi = 2.f * PI_F * u1;
            new_d = normalize(t_vec * (rr * cosf(phi)) + b_vec * (rr * sinf(phi)) + n * sqrtf(fmaxf(0.f, 1.f - u0)));
        }
        const float NoL = dot(n, new_d);
        if (NoL <= 1e-4f) break;
        const Bsdf b = eval_bsdf(n, v, new_d, NoV, a_g, a2, F0, refl_d, G1v, p_spec);
        if (b.pdf < 1e-6f) break;
        weight = cwmul(weight, b.f) * (NoL / b.pdf);
        if (maxc(weight) < 1e-3f) break;
        if (params.rr_start > 0 && depth + 1 >= params.rr_start) {
            const float q_rr = fminf(fmaxf(maxc(weight), 0.05f), 0.95f);
            if (randf(rng) > q_rr) break;
            weight = weight / q_rr;
        }
        pdf_b_prev = b.pdf;
        prev_mesh = h.from_mesh > 0 ? 1 : 0;
        if (h.from_mesh > 0) {
            ray_o = hit_p + n * 1e-4f;
            prev_idx = -1;
        } else {
            const float3 sc = params.scales[h.idx];
            const float s_avg = (sc.x + sc.y + sc.z) / 3.f;
            ray_o = hit_p + n * (s_avg * 2.f);
            prev_idx = h.idx;
        }
        ray_d = new_d;
    }

    const float3 c = accum / (float)params.spp;
    atomicAdd(&params.out[pix].x, c.x);
    atomicAdd(&params.out[pix].y, c.y);
    atomicAdd(&params.out[pix].z, c.z);
}
