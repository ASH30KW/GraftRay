// Host side of the OptiX gaussian path tracer: context, acceleration
// structures, pipeline, shader binding table and the launch. Exposed to
// Python through pybind11 as a torch extension so scene arrays can be handed
// over as CUDA tensors without copies.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "params.h"

#define OPTIX_CHECK(call)                                                                  \
    do {                                                                                   \
        OptixResult res = call;                                                            \
        if (res != OPTIX_SUCCESS) {                                                        \
            std::ostringstream ss;                                                         \
            ss << "OptiX call '" << #call << "' failed: " << optixGetErrorName(res)        \
               << " (" << optixGetErrorString(res) << ")";                                \
            throw std::runtime_error(ss.str());                                            \
        }                                                                                  \
    } while (0)

#define CUDA_CHECK(call)                                                                   \
    do {                                                                                   \
        cudaError_t err = call;                                                            \
        if (err != cudaSuccess) {                                                          \
            std::ostringstream ss;                                                         \
            ss << "CUDA call '" << #call << "' failed: " << cudaGetErrorString(err);       \
            throw std::runtime_error(ss.str());                                            \
        }                                                                                  \
    } while (0)

namespace {

template <typename T>
struct SbtRecord {
    __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};
struct Empty {};
typedef SbtRecord<Empty> EmptyRecord;

struct State {
    OptixDeviceContext context = nullptr;
    OptixModule module = nullptr;
    OptixPipeline pipeline = nullptr;
    OptixProgramGroup pg_raygen = nullptr, pg_miss = nullptr;
    OptixProgramGroup pg_hit[4] = {nullptr, nullptr, nullptr, nullptr};
    OptixShaderBindingTable sbt = {};
    CUdeviceptr d_raygen = 0, d_miss = 0, d_hit = 0;
    CUdeviceptr d_params = 0;

    // scene
    CUdeviceptr d_gas_gauss = 0, d_gas_mesh = 0, d_ias = 0, d_instances = 0;
    OptixTraversableHandle gas_gauss = 0, gas_mesh = 0, ias = 0;
    bool built = false;
    bool has_mesh = false;
};

State g;

void context_log_cb(unsigned int level, const char* tag, const char* message, void*) {
    if (level <= 3) fprintf(stderr, "[optix %u][%s] %s\n", level, tag, message);
}

void ensure_context() {
    if (g.context) return;
    CUDA_CHECK(cudaFree(0));
    OPTIX_CHECK(optixInit());
    OptixDeviceContextOptions opts = {};
    opts.logCallbackFunction = &context_log_cb;
    opts.logCallbackLevel = 3;
    CUcontext cu_ctx = 0;   // current context
    OPTIX_CHECK(optixDeviceContextCreate(cu_ctx, &opts, &g.context));
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}

void init(const std::string& ptx_path) {
    ensure_context();
    if (g.pipeline) return;
    const std::string ptx = read_file(ptx_path);

    OptixModuleCompileOptions mopts = {};
    mopts.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mopts.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    mopts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions popts = {};
    popts.usesMotionBlur = 0;
    popts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    popts.numPayloadValues = 9;
    popts.numAttributeValues = 2;
    popts.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    popts.pipelineLaunchParamsVariableName = "params";
    popts.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM | OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    char log[4096]; size_t log_size = sizeof(log);
    OPTIX_CHECK(optixModuleCreateFromPTX(g.context, &mopts, &popts, ptx.c_str(), ptx.size(),
                                         log, &log_size, &g.module));
    if (log_size > 1) fprintf(stderr, "[optix module] %s\n", log);

    OptixProgramGroupOptions pgopts = {};
    OptixProgramGroupDesc d = {};

    d.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    d.raygen.module = g.module; d.raygen.entryFunctionName = "__raygen__rg";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.context, &d, 1, &pgopts, log, &log_size, &g.pg_raygen));

    d = {}; d.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    d.miss.module = g.module; d.miss.entryFunctionName = "__miss__ms";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.context, &d, 1, &pgopts, log, &log_size, &g.pg_miss));

    // hit groups: [gauss/closest, gauss/shadow, mesh/closest, mesh/shadow]
    d = {}; d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    d.hitgroup.moduleIS = g.module; d.hitgroup.entryFunctionNameIS = "__intersection__gauss";
    d.hitgroup.moduleAH = g.module; d.hitgroup.entryFunctionNameAH = "__anyhit__gauss_closest";
    d.hitgroup.moduleCH = g.module; d.hitgroup.entryFunctionNameCH = "__closesthit__gauss";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.context, &d, 1, &pgopts, log, &log_size, &g.pg_hit[0]));

    d = {}; d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    d.hitgroup.moduleIS = g.module; d.hitgroup.entryFunctionNameIS = "__intersection__gauss";
    d.hitgroup.moduleAH = g.module; d.hitgroup.entryFunctionNameAH = "__anyhit__gauss_shadow";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.context, &d, 1, &pgopts, log, &log_size, &g.pg_hit[1]));

    d = {}; d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    d.hitgroup.moduleCH = g.module; d.hitgroup.entryFunctionNameCH = "__closesthit__mesh";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.context, &d, 1, &pgopts, log, &log_size, &g.pg_hit[2]));

    d = {}; d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    d.hitgroup.moduleAH = g.module; d.hitgroup.entryFunctionNameAH = "__anyhit__mesh_shadow";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(g.context, &d, 1, &pgopts, log, &log_size, &g.pg_hit[3]));

    std::vector<OptixProgramGroup> groups = {g.pg_raygen, g.pg_miss, g.pg_hit[0], g.pg_hit[1], g.pg_hit[2], g.pg_hit[3]};
    OptixPipelineLinkOptions lopts = {};
    lopts.maxTraceDepth = 1;              // raygen traces iteratively, never recursively
    lopts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    log_size = sizeof(log);
    OPTIX_CHECK(optixPipelineCreate(g.context, &popts, &lopts, groups.data(), (unsigned)groups.size(),
                                    log, &log_size, &g.pipeline));

    OptixStackSizes ss = {};
    for (auto pg : groups) OPTIX_CHECK(optixUtilAccumulateStackSizes(pg, &ss));
    unsigned int dc_trav = 0, dc_state = 0, cont = 0;
    OPTIX_CHECK(optixUtilComputeStackSizes(&ss, 1, 0, 0, &dc_trav, &dc_state, &cont));
    OPTIX_CHECK(optixPipelineSetStackSize(g.pipeline, dc_trav, dc_state, cont, 2));

    // SBT: header-only records, everything else rides in params
    EmptyRecord rg, ms, hg[4];
    OPTIX_CHECK(optixSbtRecordPackHeader(g.pg_raygen, &rg));
    OPTIX_CHECK(optixSbtRecordPackHeader(g.pg_miss, &ms));
    for (int i = 0; i < 4; ++i) OPTIX_CHECK(optixSbtRecordPackHeader(g.pg_hit[i], &hg[i]));
    CUDA_CHECK(cudaMalloc((void**)&g.d_raygen, sizeof(EmptyRecord)));
    CUDA_CHECK(cudaMalloc((void**)&g.d_miss, 2 * sizeof(EmptyRecord)));
    CUDA_CHECK(cudaMalloc((void**)&g.d_hit, 4 * sizeof(EmptyRecord)));
    EmptyRecord ms2[2] = {ms, ms};
    CUDA_CHECK(cudaMemcpy((void*)g.d_raygen, &rg, sizeof(rg), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)g.d_miss, ms2, sizeof(ms2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)g.d_hit, hg, sizeof(hg), cudaMemcpyHostToDevice));
    g.sbt.raygenRecord = g.d_raygen;
    g.sbt.missRecordBase = g.d_miss;
    g.sbt.missRecordStrideInBytes = sizeof(EmptyRecord);
    g.sbt.missRecordCount = 2;
    g.sbt.hitgroupRecordBase = g.d_hit;
    g.sbt.hitgroupRecordStrideInBytes = sizeof(EmptyRecord);
    g.sbt.hitgroupRecordCount = 4;

    CUDA_CHECK(cudaMalloc((void**)&g.d_params, sizeof(GsParams)));
}

OptixTraversableHandle build_gas(OptixBuildInput& bi, CUdeviceptr& d_out) {
    OptixAccelBuildOptions opts = {};
    opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    opts.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(g.context, &opts, &bi, 1, &sizes));
    CUdeviceptr d_temp = 0, d_full = 0;
    CUDA_CHECK(cudaMalloc((void**)&d_temp, sizes.tempSizeInBytes));
    // compacted size is written next to the uncompacted output
    CUDA_CHECK(cudaMalloc((void**)&d_full, sizes.outputSizeInBytes + 8));
    OptixAccelEmitDesc emit = {};
    emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = d_full + sizes.outputSizeInBytes;
    OptixTraversableHandle handle = 0;
    OPTIX_CHECK(optixAccelBuild(g.context, 0, &opts, &bi, 1, d_temp, sizes.tempSizeInBytes,
                                d_full, sizes.outputSizeInBytes, &handle, &emit, 1));
    size_t compacted = 0;
    CUDA_CHECK(cudaMemcpy(&compacted, (void*)emit.result, sizeof(size_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree((void*)d_temp));
    if (compacted < sizes.outputSizeInBytes) {
        CUDA_CHECK(cudaMalloc((void**)&d_out, compacted));
        OPTIX_CHECK(optixAccelCompact(g.context, 0, handle, d_out, compacted, &handle));
        CUDA_CHECK(cudaFree((void*)d_full));
    } else {
        d_out = d_full;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    return handle;
}

void free_scene() {
    if (g.d_gas_gauss) { cudaFree((void*)g.d_gas_gauss); g.d_gas_gauss = 0; }
    if (g.d_gas_mesh) { cudaFree((void*)g.d_gas_mesh); g.d_gas_mesh = 0; }
    if (g.d_ias) { cudaFree((void*)g.d_ias); g.d_ias = 0; }
    if (g.d_instances) { cudaFree((void*)g.d_instances); g.d_instances = 0; }
    g.built = false; g.has_mesh = false;
}

// aabbs: (N, 6) float32 cuda [minx miny minz maxx maxy maxz]
// mesh_v: (V, 3) float32 cuda, mesh_f: (F, 3) int32 cuda (both may be empty)
void build_scene(torch::Tensor aabbs, torch::Tensor mesh_v, torch::Tensor mesh_f) {
    if (!g.pipeline) throw std::runtime_error("init() first");
    TORCH_CHECK(aabbs.is_cuda() && aabbs.dtype() == torch::kFloat32 && aabbs.is_contiguous()
                && aabbs.dim() == 2 && aabbs.size(1) == 6, "aabbs must be (N,6) float32 cuda contiguous");
    free_scene();

    // ---- gaussians: one custom primitive per AABB ----
    CUdeviceptr d_aabb = (CUdeviceptr)aabbs.data_ptr<float>();
    unsigned int flags_g = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    bi.customPrimitiveArray.aabbBuffers = &d_aabb;
    bi.customPrimitiveArray.numPrimitives = (unsigned)aabbs.size(0);
    bi.customPrimitiveArray.strideInBytes = 6 * sizeof(float);
    bi.customPrimitiveArray.flags = &flags_g;
    bi.customPrimitiveArray.numSbtRecords = 1;
    g.gas_gauss = build_gas(bi, g.d_gas_gauss);

    // ---- inserted object: built-in triangles ----
    g.has_mesh = mesh_f.numel() > 0;
    if (g.has_mesh) {
        TORCH_CHECK(mesh_v.is_cuda() && mesh_v.dtype() == torch::kFloat32 && mesh_v.is_contiguous(), "mesh_v");
        TORCH_CHECK(mesh_f.is_cuda() && mesh_f.dtype() == torch::kInt32 && mesh_f.is_contiguous(), "mesh_f");
        CUdeviceptr d_v = (CUdeviceptr)mesh_v.data_ptr<float>();
        unsigned int flags_m = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
        OptixBuildInput bm = {};
        bm.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        bm.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        bm.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
        bm.triangleArray.numVertices = (unsigned)mesh_v.size(0);
        bm.triangleArray.vertexBuffers = &d_v;
        bm.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        bm.triangleArray.indexStrideInBytes = 3 * sizeof(int);
        bm.triangleArray.numIndexTriplets = (unsigned)mesh_f.size(0);
        bm.triangleArray.indexBuffer = (CUdeviceptr)mesh_f.data_ptr<int>();
        bm.triangleArray.flags = &flags_m;
        bm.triangleArray.numSbtRecords = 1;
        g.gas_mesh = build_gas(bm, g.d_gas_mesh);
    }

    // ---- one IAS over both, identity transforms, SBT offsets 0 / 2 ----
    std::vector<OptixInstance> inst;
    const float I[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    OptixInstance a = {};
    memcpy(a.transform, I, sizeof(I));
    a.instanceId = 0; a.sbtOffset = 0; a.visibilityMask = 255;
    a.flags = OPTIX_INSTANCE_FLAG_NONE; a.traversableHandle = g.gas_gauss;
    inst.push_back(a);
    if (g.has_mesh) {
        OptixInstance b = a;
        b.instanceId = 1; b.sbtOffset = 2; b.traversableHandle = g.gas_mesh;
        inst.push_back(b);
    }
    CUDA_CHECK(cudaMalloc((void**)&g.d_instances, inst.size() * sizeof(OptixInstance)));
    CUDA_CHECK(cudaMemcpy((void*)g.d_instances, inst.data(), inst.size() * sizeof(OptixInstance), cudaMemcpyHostToDevice));
    OptixBuildInput bii = {};
    bii.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    bii.instanceArray.instances = g.d_instances;
    bii.instanceArray.numInstances = (unsigned)inst.size();
    g.ias = build_gas(bii, g.d_ias);
    g.built = true;
}

// Interactive object moves: rebuild only the mesh GAS and the IAS, keep the
// (static, millions of primitives) gaussian GAS. show=false leaves the mesh out
// of the IAS and turns has_mesh off -- the "without object" pass of a
// differential composite from the same scene. The shading attributes
// (set_object) still describe the mesh and must follow the vertices.
void rebuild_mesh(torch::Tensor mesh_v, torch::Tensor mesh_f, bool show) {
    if (!g.built || !g.gas_gauss) throw std::runtime_error("build_scene() first");
    if (g.d_gas_mesh) { cudaFree((void*)g.d_gas_mesh); g.d_gas_mesh = 0; g.gas_mesh = 0; }
    if (g.d_ias) { cudaFree((void*)g.d_ias); g.d_ias = 0; }
    if (g.d_instances) { cudaFree((void*)g.d_instances); g.d_instances = 0; }
    g.has_mesh = show && mesh_f.numel() > 0;
    if (g.has_mesh) {
        TORCH_CHECK(mesh_v.is_cuda() && mesh_v.dtype() == torch::kFloat32 && mesh_v.is_contiguous(), "mesh_v");
        TORCH_CHECK(mesh_f.is_cuda() && mesh_f.dtype() == torch::kInt32 && mesh_f.is_contiguous(), "mesh_f");
        CUdeviceptr d_v = (CUdeviceptr)mesh_v.data_ptr<float>();
        unsigned int flags_m = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
        OptixBuildInput bm = {};
        bm.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        bm.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        bm.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
        bm.triangleArray.numVertices = (unsigned)mesh_v.size(0);
        bm.triangleArray.vertexBuffers = &d_v;
        bm.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        bm.triangleArray.indexStrideInBytes = 3 * sizeof(int);
        bm.triangleArray.numIndexTriplets = (unsigned)mesh_f.size(0);
        bm.triangleArray.indexBuffer = (CUdeviceptr)mesh_f.data_ptr<int>();
        bm.triangleArray.flags = &flags_m;
        bm.triangleArray.numSbtRecords = 1;
        g.gas_mesh = build_gas(bm, g.d_gas_mesh);
    }
    std::vector<OptixInstance> inst;
    const float I[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    OptixInstance a = {};
    memcpy(a.transform, I, sizeof(I));
    a.instanceId = 0; a.sbtOffset = 0; a.visibilityMask = 255;
    a.flags = OPTIX_INSTANCE_FLAG_NONE; a.traversableHandle = g.gas_gauss;
    inst.push_back(a);
    if (g.has_mesh) {
        OptixInstance b = a;
        b.instanceId = 1; b.sbtOffset = 2; b.traversableHandle = g.gas_mesh;
        inst.push_back(b);
    }
    CUDA_CHECK(cudaMalloc((void**)&g.d_instances, inst.size() * sizeof(OptixInstance)));
    CUDA_CHECK(cudaMemcpy((void*)g.d_instances, inst.data(), inst.size() * sizeof(OptixInstance), cudaMemcpyHostToDevice));
    OptixBuildInput bii = {};
    bii.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    bii.instanceArray.instances = g.d_instances;
    bii.instanceArray.numInstances = (unsigned)inst.size();
    g.ias = build_gas(bii, g.d_ias);
}

float3 f3(torch::Tensor t) {
    auto a = t.to(torch::kCPU).contiguous().to(torch::kFloat32);
    const float* p = a.data_ptr<float>();
    return make_float3(p[0], p[1], p[2]);
}

// The scene arrays are set once and referenced from every launch; the
// tensors are kept alive here (leaked on purpose: torch's allocator may be
// gone before a static destructor would run).
struct Scene {
    torch::Tensor xyz, quats, scales, opacity, normals, albedo, metallic, roughness;
    torch::Tensor m_tris, m_pos, m_nrm, m_alb, m_rgh, m_met;
    int use_tex = 0;
    torch::Tensor m_uv, m_mat, m_tan, m_bit;
    torch::Tensor atlas[3][4];     // bc / nm / mr  x  data / off / w / h
    std::vector<float3> pl_pos, pl_I;
    float pl_shadow_len = 0.f;
    int pl_sample = 0;                 // 0 = loop over every point light (default)
    std::vector<float> pl_cdf;
    int abl_mode = 0;              // ablation switches, see params.h
    torch::Tensor gs_rad = torch::empty({0});
};
Scene* S = new Scene();

const float3* ptr3(const torch::Tensor& t) { return t.numel() ? (const float3*)t.data_ptr<float>() : nullptr; }
const float* ptr1(const torch::Tensor& t) { return t.numel() ? (const float*)t.data_ptr<float>() : nullptr; }
const int* ptri(const torch::Tensor& t) { return t.numel() ? (const int*)t.data_ptr<int>() : nullptr; }

torch::Tensor cf(torch::Tensor t) {        // cuda float32 contiguous
    return t.to(torch::kCUDA, torch::kFloat32).contiguous();
}
torch::Tensor ci(torch::Tensor t) {        // cuda int32 contiguous
    return t.to(torch::kCUDA, torch::kInt32).contiguous();
}

void set_gaussians(torch::Tensor xyz, torch::Tensor quats, torch::Tensor scales, torch::Tensor opacity,
                   torch::Tensor normals, torch::Tensor albedo, torch::Tensor metallic, torch::Tensor roughness) {
    S->xyz = cf(xyz); S->quats = cf(quats); S->scales = cf(scales); S->opacity = cf(opacity);
    S->normals = cf(normals); S->albedo = cf(albedo); S->metallic = cf(metallic); S->roughness = cf(roughness);
}

// Vertex attributes of the object build_scene() received (empty tensors when
// there is none).
void set_object(torch::Tensor tris, torch::Tensor pos, torch::Tensor nrm, torch::Tensor alb,
                torch::Tensor rgh, torch::Tensor met) {
    S->m_tris = ci(tris); S->m_pos = cf(pos); S->m_nrm = cf(nrm); S->m_alb = cf(alb);
    S->m_rgh = cf(rgh); S->m_met = cf(met);
}

// use_tex 0 turns them off; the atlases are (data (P,3) f32, off/w/h (M,) i32).
void set_object_textures(int64_t use_tex, torch::Tensor uv, torch::Tensor mat, torch::Tensor tan, torch::Tensor bit,
                         std::vector<torch::Tensor> bc, std::vector<torch::Tensor> nm, std::vector<torch::Tensor> mr) {
    S->use_tex = (int)use_tex;
    S->m_uv = cf(uv); S->m_mat = ci(mat); S->m_tan = cf(tan); S->m_bit = cf(bit);
    std::vector<torch::Tensor>* src[3] = {&bc, &nm, &mr};
    for (int a = 0; a < 3; ++a) {
        if (src[a]->size() != 4) throw std::runtime_error("atlas = [data, off, w, h]");
        S->atlas[a][0] = cf((*src[a])[0]);
        for (int j = 1; j < 4; ++j) S->atlas[a][j] = ci((*src[a])[j]);
    }
}

void set_point_lights(torch::Tensor pos, torch::Tensor I, double shadow_len) {
    const int n = (int)pos.size(0);
    S->pl_shadow_len = (float)shadow_len;
    if (n > GS_MAX_PL) throw std::runtime_error("too many point lights");
    auto p = pos.to(torch::kCPU, torch::kFloat32).contiguous(), i = I.to(torch::kCPU, torch::kFloat32).contiguous();
    S->pl_pos.resize(n); S->pl_I.resize(n);
    for (int k = 0; k < n; ++k) {
        S->pl_pos[k] = make_float3(p.data_ptr<float>()[3 * k], p.data_ptr<float>()[3 * k + 1], p.data_ptr<float>()[3 * k + 2]);
        S->pl_I[k] = make_float3(i.data_ptr<float>()[3 * k], i.data_ptr<float>()[3 * k + 1], i.data_ptr<float>()[3 * k + 2]);
    }
    // luminance CDF for --pl-sample (unused while pl_sample == 0)
    S->pl_cdf.assign(n, 0.f); double tot = 0.0;
    for (int k = 0; k < n; ++k) tot += std::max(0.0, 0.2126 * S->pl_I[k].x + 0.7152 * S->pl_I[k].y + 0.0722 * S->pl_I[k].z);
    double acc = 0.0;
    for (int k = 0; k < n; ++k) {
        acc += std::max(0.0, 0.2126 * S->pl_I[k].x + 0.7152 * S->pl_I[k].y + 0.0722 * S->pl_I[k].z);
        S->pl_cdf[k] = tot > 0 ? (float)(acc / tot) : (float)(k + 1) / n;
    }
    if (n) S->pl_cdf[n - 1] = 1.f;
}

void set_pl_sample(int64_t n) { S->pl_sample = (int)n; }

void set_ablation(int64_t mode, torch::Tensor gs_rad) {
    S->abl_mode = (int)mode;
    S->gs_rad = gs_rad.numel() ? cf(gs_rad) : torch::empty({0});
}

// Launches over (width, height, spp_chunk) samples until spp is covered.
// Returns the GPU time of the launches in seconds (events on the torch stream).
double render(
    torch::Tensor cam_pos, torch::Tensor cam_x, torch::Tensor cam_y, torch::Tensor cam_z,
    double fx, double fy, double cx, double cy, int64_t width, int64_t height,
    torch::Tensor rect_c, torch::Tensor rect_u, torch::Tensor rect_v, torch::Tensor rect_n,
    torch::Tensor rect_hs, torch::Tensor rect_L,
    int64_t spp, int64_t max_depth, int64_t rr_start, double shadow_eps, int64_t mesh_shadow, int64_t term_fix,
    int64_t seed, double clamp_ind,
    torch::Tensor out, torch::Tensor out_first, torch::Tensor ratio_img, torch::Tensor acc_num, torch::Tensor acc_den,
    int64_t spp_chunk)
{
    if (!g.built) throw std::runtime_error("build_scene() first");
    if (!S->xyz.numel()) throw std::runtime_error("set_gaussians() first");
    GsParams p = {};
    p.xyz = ptr3(S->xyz);
    p.quats = (const float4*)S->quats.data_ptr<float>();
    p.scales = ptr3(S->scales);
    p.opacity = ptr1(S->opacity);
    p.normals = ptr3(S->normals);
    p.albedo = ptr3(S->albedo);
    p.metallic = ptr1(S->metallic);
    p.roughness = ptr1(S->roughness);
    p.has_mesh = g.has_mesh ? 1 : 0;
    if (g.has_mesh && !S->m_tris.numel()) throw std::runtime_error("set_object() first");
    p.m_tris = (const int3*)ptri(S->m_tris);
    p.m_pos = ptr3(S->m_pos); p.m_nrm = ptr3(S->m_nrm); p.m_alb = ptr3(S->m_alb);
    p.m_rgh = ptr1(S->m_rgh); p.m_met = ptr1(S->m_met);
    p.use_tex = S->use_tex;
    if (S->use_tex > 0) {
        p.m_uv = (const float2*)ptr1(S->m_uv); p.m_mat = ptri(S->m_mat);
        p.m_tan = ptr3(S->m_tan); p.m_bit = ptr3(S->m_bit);
        GsAtlas* dst[3] = {&p.bc, &p.nm, &p.mr};
        for (int a = 0; a < 3; ++a) {
            dst[a]->data = ptr3(S->atlas[a][0]); dst[a]->off = ptri(S->atlas[a][1]);
            dst[a]->w = ptri(S->atlas[a][2]); dst[a]->h = ptri(S->atlas[a][3]);
        }
    }
    p.cam_pos = f3(cam_pos); p.cam_x = f3(cam_x); p.cam_y = f3(cam_y); p.cam_z = f3(cam_z);
    p.fx = (float)fx; p.fy = (float)fy; p.cx = (float)cx; p.cy = (float)cy;
    p.width = (int)width; p.height = (int)height;

    const int nr = (int)rect_c.size(0);
    if (nr > GS_MAX_RECTS) throw std::runtime_error("too many rects");
    p.n_rects = nr;
    auto rc = rect_c.to(torch::kCPU).contiguous(), ru = rect_u.to(torch::kCPU).contiguous(),
         rv = rect_v.to(torch::kCPU).contiguous(), rn = rect_n.to(torch::kCPU).contiguous(),
         rh = rect_hs.to(torch::kCPU).contiguous(), rl = rect_L.to(torch::kCPU).contiguous();
    for (int k = 0; k < nr; ++k) {
        const float* c = rc.data_ptr<float>() + 3 * k; p.rect_c[k] = make_float3(c[0], c[1], c[2]);
        const float* u = ru.data_ptr<float>() + 3 * k; p.rect_u[k] = make_float3(u[0], u[1], u[2]);
        const float* v = rv.data_ptr<float>() + 3 * k; p.rect_v[k] = make_float3(v[0], v[1], v[2]);
        const float* n = rn.data_ptr<float>() + 3 * k; p.rect_n[k] = make_float3(n[0], n[1], n[2]);
        const float* h = rh.data_ptr<float>() + 2 * k; p.rect_hs[k] = make_float2(h[0], h[1]);
        const float* l = rl.data_ptr<float>() + 3 * k; p.rect_L[k] = make_float3(l[0], l[1], l[2]);
    }
    p.n_pl = (int)S->pl_pos.size();
    for (int k = 0; k < p.n_pl; ++k) { p.pl_pos[k] = S->pl_pos[k]; p.pl_I[k] = S->pl_I[k]; }
    p.pl_shadow_len = S->pl_shadow_len;
    p.pl_sample = (S->pl_sample > 0 && p.n_pl > 0) ? S->pl_sample : 0;
    for (int k = 0; k < p.n_pl; ++k) p.pl_cdf[k] = k < (int)S->pl_cdf.size() ? S->pl_cdf[k] : 1.f;
    p.abl_mode = S->abl_mode;
    p.gs_rad = ptr3(S->gs_rad);

    p.spp = (int)spp; p.max_depth = (int)max_depth; p.rr_start = (int)rr_start;
    p.shadow_eps = (float)shadow_eps; p.mesh_shadow = (int)mesh_shadow; p.term_fix = (int)term_fix;
    p.seed = (int)seed; p.clamp_ind = (float)clamp_ind;
    p.out = (float3*)out.data_ptr<float>();
    p.out_first = out_first.numel() ? out_first.data_ptr<int>() : nullptr;
    p.ratio_img = ptr3(ratio_img);
    p.acc_num = acc_num.numel() ? (float3*)acc_num.data_ptr<float>() : nullptr;
    p.acc_den = acc_den.numel() ? acc_den.data_ptr<float>() : nullptr;
    p.handle = g.ias;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int64_t s0 = 0; s0 < spp; s0 += spp_chunk) {
        const int64_t n = std::min(spp_chunk, spp - s0);
        p.spp_offset = (int)s0;
        CUDA_CHECK(cudaMemcpyAsync((void*)g.d_params, &p, sizeof(GsParams), cudaMemcpyHostToDevice, stream));
        OPTIX_CHECK(optixLaunch(g.pipeline, stream, g.d_params, sizeof(GsParams), &g.sbt,
                                (unsigned)width, (unsigned)height, (unsigned)n));
        // the params buffer is reused by the next chunk: wait for this one
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms * 1e-3;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init", &init, "create the OptiX context and pipeline from a PTX file");
    m.def("build_scene", &build_scene, "build the acceleration structures");
    m.def("rebuild_mesh", &rebuild_mesh, "rebuild only the object mesh GAS + IAS (show=false: leave the mesh out)");
    m.def("set_gaussians", &set_gaussians, "per-gaussian arrays referenced by every launch");
    m.def("set_object", &set_object, "vertex attributes of the inserted object");
    m.def("set_object_textures", &set_object_textures, "per-pixel textures of the inserted object");
    m.def("set_point_lights", &set_point_lights, "delta point lights (may be empty)",
          py::arg("pos"), py::arg("I"), py::arg("shadow_len") = 0.0);
    m.def("set_pl_sample", &set_pl_sample, "NEE over N luminance-sampled point lights per shading point (0 = all, default)");
    m.def("set_ablation", &set_ablation, "ablation switches (0 = off) and per-gaussian emitted radiance",
          py::arg("mode"), py::arg("gs_rad"));
    m.def("render", &render, "launch the path tracer; returns the GPU seconds spent in the launches",
          py::call_guard<py::gil_scoped_release>());   // other Python threads (a viewer's WebSocket) keep running
}
