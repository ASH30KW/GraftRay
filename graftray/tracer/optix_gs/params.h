// Launch parameters shared by the OptiX device programs and the host binding.
// Everything the warp pt_kernels of gs_pt_render.py / gs_pt_video.py received
// as arguments travels here as raw device pointers; the layout of every array
// matches the torch tensor the Python side hands over (float32, contiguous).
#pragma once

#include <optix.h>
#include <cuda_runtime.h>

#define GS_MAX_RECTS 64
#define GS_MAX_PL 64

// One packed texture atlas (gs_pt_video.py's _atlas): per material an offset
// into `data` (-1 = no map) and the map's size.
struct GsAtlas {
    const float3* data;
    const int* off;
    const int* w;
    const int* h;
};

struct GsParams {
    // ---- gaussians ----
    const float3* xyz;
    const float4* quats;        // (w, x, y, z), the 3DGS convention
    const float3* scales;
    const float*  opacity;
    const float3* normals;
    const float3* albedo;
    const float*  metallic;
    const float*  roughness;

    // ---- inserted triangle object (optional) ----
    int           has_mesh;
    const int3*   m_tris;
    const float3* m_pos;        // vertex positions, for the terminator fix
    const float3* m_nrm;
    const float3* m_alb;
    const float*  m_rgh;
    const float*  m_met;
    // per-pixel textures: 0 off, 1 baseColor + metalRough, 2 also the normal map
    int           use_tex;
    const float2* m_uv;
    const int*    m_mat;        // material id per vertex
    const float3* m_tan;
    const float3* m_bit;
    GsAtlas       bc, nm, mr;

    // ---- camera ----
    float3 cam_pos, cam_x, cam_y, cam_z;
    float  fx, fy, cx, cy;
    int    width, height;

    // ---- emitter rects ----
    int    n_rects;
    float3 rect_c[GS_MAX_RECTS];
    float3 rect_u[GS_MAX_RECTS];
    float3 rect_v[GS_MAX_RECTS];
    float3 rect_n[GS_MAX_RECTS];
    float2 rect_hs[GS_MAX_RECTS];
    float3 rect_L[GS_MAX_RECTS];

    // ---- delta point lights (the light timeline of gs_pt_video.py) ----
    int    n_pl;
    float3 pl_pos[GS_MAX_PL];
    float3 pl_I[GS_MAX_PL];
    // shadow rays towards point lights stop after this many metres (<= 0:
    // full length). Lets a distant-envmap proxy (lights far outside the room)
    // be shadowed by the inserted object and nearby furniture but not by the
    // walls the probe already saw through.
    float  pl_shadow_len;
    // > 0: per shading point, NEE samples this many point lights (with
    // replacement, p_k ~ luminance of I_k, weight 1 / (pl_sample * p_k))
    // instead of looping over all n_pl -- unbiased, cheaper for big sets.
    // 0 (default): every light, the original loop.
    int    pl_sample;
    float  pl_cdf[GS_MAX_PL];

    // ---- integrator ----
    int    spp;            // total samples per pixel (weight of one sample = 1/spp)
    int    spp_offset;     // first sample index of this launch (chunked launches)
    int    max_depth;
    int    rr_start;
    float  shadow_eps;
    // where a shadow ray leaves a MESH hit: 0 = shadow_eps along the light
    // direction like a gaussian (gs_pt_render.py), 1 = 2 mm off the normal
    // with tmax pulled in by the same amount (gs_pt_video.py)
    int    mesh_shadow;
    int    term_fix;       // Hanika's shadow-terminator lift on mesh hits
    int    seed;
    float  clamp_ind;

    // ---- outputs ----
    float3* out;           // (H*W) accumulated radiance, atomically added
    int*    out_first;     // (H*W) or nullptr: gaussian the camera ray resolved to (sample 0)
    const float3* ratio_img;  // path replay for a material fit, see gs_pt_render.py
    float3* acc_num;          // or nullptr
    float*  acc_den;          // or nullptr

    // ---- ablation switches (0 = the normal estimator, every other field unused) ----
    // bit 1: a path leaving a gaussian that hits the inserted object ends there -- the
    //        object still shadows the room (shadow rays) but reflects nothing onto it
    // bit 2: gaussians are emitters with their own 3DGS colour (gs_rad) and scatter
    //        nothing -- the room neither receives light nor the object's shadow
    int           abl_mode;
    const float3* gs_rad;

    OptixTraversableHandle handle;
};
