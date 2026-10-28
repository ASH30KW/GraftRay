"""OptiX backend for the gaussian path tracer (gs_pt_render.py's estimator on
hardware ray traversal).

    from graftray.tracer.optix_gs import setup
    C = setup(xyz, quats, scales, opacity, normals, albedo, metal, rough,
              obj=obj)             # compiles on first use, builds the GAS/IAS
    secs = C.render(...)           # GPU seconds spent in the launches

The device programs are compiled to PTX by nvcc (cached under
$GRAFTRAY_CACHE/optix_gs, default ~/.cache/graftray/optix_gs, keyed on
mtime); the host binding is a torch extension JIT-built under
$TORCH_EXTENSIONS_DIR (default ~/.cache/torch_extensions) like r3dg_bvh.

The OptiX 7.5 headers are NOT shipped (NVIDIA licence): point OPTIX_INCLUDE
at the include/ folder of https://github.com/NVIDIA/optix-dev (tag v7.5.0)
or of an OptiX SDK 7.5 install, or clone optix-dev next to this file
(optix-dev/include). See docs/INSTALL.md.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_OPTIX_INC = Path(os.environ.get("OPTIX_INCLUDE", _HERE / "optix-dev" / "include"))
_CACHE = Path(os.environ.get("GRAFTRAY_CACHE", Path.home() / ".cache" / "graftray")) / "optix_gs"
_C = None
_PTX = _CACHE / "gs_optix_kernels.ptx"


def _check_optix_headers():
    if not (_OPTIX_INC / "optix.h").exists():
        raise FileNotFoundError(
            f"OptiX headers not found at {_OPTIX_INC}. Clone https://github.com/NVIDIA/optix-dev "
            "(git clone -b v7.5.0 https://github.com/NVIDIA/optix-dev graftray/tracer/optix_gs/optix-dev) "
            "or set OPTIX_INCLUDE to an OptiX 7.5 SDK include/ folder (docs/INSTALL.md).")


def _cuda_home() -> Path:
    from torch.utils.cpp_extension import CUDA_HOME
    return Path(os.environ.get("CUDA_HOME") or CUDA_HOME)


def _build_ptx(arch: str | None = None) -> Path:
    # OPTIX_GS_ARCH picks the PTX target (default sm_86, the local 3090); a
    # cluster with A100/H100 sets sm_80, which the driver JITs forward to sm_90.
    arch = arch or os.environ.get("OPTIX_GS_ARCH", "sm_86")
    _check_optix_headers()
    _CACHE.mkdir(parents=True, exist_ok=True)
    ptx = _PTX if arch == "sm_86" else _CACHE / f"gs_optix_kernels_{arch}.ptx"
    src = _HERE / "gs_optix_kernels.cu"
    deps = [src, _HERE / "params.h"]
    if ptx.exists() and ptx.stat().st_mtime >= max(d.stat().st_mtime for d in deps):
        return ptx
    nvcc = _cuda_home() / "bin" / "nvcc"
    cmd = [str(nvcc), "-ptx", f"-arch={arch}", "-O3", "--use_fast_math", "-std=c++17",
           "-rdc=true", "-lineinfo",
           f"-I{_OPTIX_INC}", f"-I{_cuda_home() / 'include'}",
           str(src), "-o", str(ptx)]
    print("[optix_gs] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return ptx


def load():
    global _C
    if _C is not None:
        return _C
    import torch  # noqa: F401
    from torch.utils.cpp_extension import load as _load
    ptx = _build_ptx()
    _C = _load(
        name="gs_optix",
        sources=[str(_HERE / "gs_optix.cpp")],
        extra_include_paths=[str(_OPTIX_INC), str(_HERE)],
        extra_cflags=["-O3"],
        extra_ldflags=["-lcuda", "-ldl"],
        with_cuda=True,
        verbose=False,
    )
    _C.init(str(ptx))
    return _C


def aabb_sigma(opacity, adaptive: bool, alpha_min: float = 0.01):
    """How many standard deviations each gaussian's AABB spans. The tracer
    rejects a candidate past 3 sigma AND below alpha_min, so a gaussian of
    opacity o never responds beyond d^2 = 2 ln(o / alpha_min); with `adaptive`
    the box shrinks to that (3DGRT's opacity-adaptive proxy)."""
    import numpy as np
    if not adaptive:
        return 3.0
    o = np.asarray(opacity, np.float64).reshape(-1)
    d2 = 2.0 * np.log(np.maximum(o, 1e-12) / alpha_min)
    return np.sqrt(np.clip(d2, 1e-6, 9.0)).astype(np.float32)[:, None]


def setup(xyz, quats, scales, opacity, normals, albedo, metallic, roughness,
          obj=None, adaptive_aabb: bool = False):
    """Build the acceleration structures and hand every scene array to the
    extension. numpy inputs; `obj` is the dict gs_pt_render.py builds from a
    glb (V, F, N, A, R, M, optionally UV / MAT / T / B / materials)."""
    import numpy as np
    import torch
    from graftray.tracer.gs_path_tracer_bvh import gaussian_aabbs

    C = load()
    lo, up = gaussian_aabbs(xyz, quats, scales, sigma=aabb_sigma(opacity, adaptive_aabb))
    aabb6 = torch.from_numpy(np.ascontiguousarray(np.concatenate([lo, up], 1), dtype=np.float32)).cuda()
    _SCENE_CACHE["aabb6"] = aabb6
    f32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).cuda()
    i32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.int32)).cuda()
    if obj is not None:
        mv, mf = f32(obj["V"]), i32(obj["F"].reshape(-1, 3))
    else:
        mv, mf = torch.zeros(0, 3, device="cuda"), torch.zeros(0, 3, dtype=torch.int32, device="cuda")
    C.build_scene(aabb6, mv, mf)
    C.set_gaussians(f32(xyz), f32(quats), f32(scales), f32(np.reshape(opacity, -1)),
                    f32(normals), f32(albedo), f32(np.reshape(metallic, -1)),
                    f32(np.reshape(roughness, -1)))
    if obj is not None:
        C.set_object(mf, mv, f32(obj["N"]), f32(obj["A"]), f32(np.reshape(obj["R"], -1)),
                     f32(np.reshape(obj["M"], -1)))
    else:
        e = torch.zeros(0, device="cuda")
        C.set_object(mf, e, e, e, e, e)
    C.set_point_lights(torch.zeros(0, 3), torch.zeros(0, 3))
    return C


_SCENE_CACHE = {}


def refit_object(C, obj, V_new, N_new):
    """Rebuild the acceleration structure with the object's vertices moved
    (rigid per-frame motion). The gaussian AABBs are static and reused from
    the last setup() call; only the mesh changes."""
    import numpy as np
    import torch
    f32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).cuda()
    i32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.int32)).cuda()
    mv, mf = f32(V_new), i32(obj["F"].reshape(-1, 3))
    C.build_scene(_SCENE_CACHE["aabb6"], mv, mf)
    C.set_object(mf, mv, f32(N_new), f32(obj["A"]), f32(np.reshape(obj["R"], -1)),
                 f32(np.reshape(obj["M"], -1)))


def set_textures(C, obj, use_tex: int):
    """Pack the glb's baseColor / normal / metalRough maps into atlases (the
    layout gs_pt_video.py's kernel samples) and hand them over."""
    import numpy as np
    import torch
    f32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).cuda()
    i32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.int32)).cuda()

    def atlas(key):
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
                im = np.concatenate([im, np.zeros((im.shape[0], im.shape[1],
                                                   3 - im.shape[2]), np.float32)], 2)
            off.append(cur); hs.append(im.shape[0]); ws.append(im.shape[1])
            data.append(im[..., :3].reshape(-1, 3))
            cur += im.shape[0] * im.shape[1]
        flat = np.concatenate(data, 0) if data else np.zeros((1, 3), np.float32)
        return [f32(flat), i32(off), i32(ws), i32(hs)], sum(o >= 0 for o in off)

    bc, n_bc = atlas("basecolor")
    nm, n_nm = atlas("normal")
    mr, n_mr = atlas("metalrough")
    C.set_object_textures(int(use_tex), f32(obj["UV"]), i32(obj["MAT"]), f32(obj["T"]),
                          f32(obj["B"]), bc, nm, mr)
    return n_bc, n_nm, n_mr
