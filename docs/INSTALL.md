# Installation

GraftRay needs two Python environments: the main one (tracer, lights, insertion, viewer, benchmark) and one for the
RGB↔X material prior, whose diffusers / transformers versions conflict with the main stack.

## 1. Main environment

```bash
conda env create -f environment.yml
conda activate graftray
pip install -e .
export CUDA_HOME=$CONDA_PREFIX          # the conda CUDA 12.1 toolkit; must match torch.version.cuda
```

Tested: Ubuntu 22.04/24.04, Python 3.10, PyTorch 2.5.1 + CUDA 12.1, gsplat 1.5.3, warp-lang 1.14, RTX 3090.
Other RTX GPUs work; set `TORCH_CUDA_ARCH_LIST` (e.g. `8.6`, `8.9`) and `OPTIX_GS_ARCH` (PTX target, default
`sm_86`; use `sm_80` on A100/H100, the driver JITs it forward) for your card.

## 2. OptiX headers

The hardware path tracer (`graftray/tracer/optix_gs`) compiles against the OptiX 7.5 headers. They are not
redistributed in this repository (NVIDIA licence). Either clone NVIDIA's header-only repository into the expected place

```bash
git clone -b v7.5.0 https://github.com/NVIDIA/optix-dev graftray/tracer/optix_gs/optix-dev
```

or install the [OptiX SDK 7.5](https://developer.nvidia.com/designworks/optix/downloads/legacy) and point
`OPTIX_INCLUDE` at its `include/` folder. The OptiX runtime itself ships with the NVIDIA driver (R515 or newer).

## 3. CUDA extensions (built on first use)

| component | what is built | where it is cached |
|---|---|---|
| `graftray.tracer.optix_gs` | device programs: `nvcc -ptx` | `$GRAFTRAY_CACHE/optix_gs` (default `~/.cache/graftray/optix_gs`) |
| `graftray.tracer.optix_gs` | host binding (`gs_optix.cpp`) | `$TORCH_EXTENSIONS_DIR/gs_optix` |
| `graftray.tracer.r3dg_bvh` | CUDA LBVH ray tracer | `$TORCH_EXTENSIONS_DIR/_r3dg_bvh` |
| gsplat | rasteriser kernels | gsplat's own JIT cache |

The first OptiX render takes about a minute to compile. Smoke test:

```bash
python -c "from graftray.tracer import optix_gs; optix_gs.load(); from graftray.tracer import r3dg_bvh; print('ok')"
```

The Warp backend (`--backend warp`) of the path tracer needs no OptiX and serves as a slower fallback.

## 4. RGB↔X prior environment

Materials and normals are back-projected from [RGB↔X](https://github.com/zheng95z/rgbx) predictions
(`scripts/run_rgbx.py`). Create the environment from the RGB↔X repository and point GraftRay at its `rgb2x` folder:

```bash
git clone https://github.com/zheng95z/rgbx third_party/rgbx
conda env create -f third_party/rgbx/environment.yml -n rgbx      # diffusers 0.20, transformers 4.40
export GRAFTRAY_RGBX_DIR=$PWD/third_party/rgbx/rgb2x                 # default: <repo>/third_party/rgbx/rgb2x
conda run -n rgbx python scripts/run_rgbx.py <views_dir> --seeds 0 1 2 3 4
```

The scripts in `scripts/` add the repository to `sys.path`, so the RGB↔X environment does not need `pip install`.
The model weights (`zheng95z/rgb-to-x`) are downloaded from Hugging Face on first use.

**DiffusionRenderer** ([nv-tlabs/diffusion-renderer](https://github.com/nv-tlabs/diffusion-renderer), the academic
release; NVIDIA Source Code License, non-commercial) can replace RGB↔X as the prior (paper, supplementary). Run its inverse renderer on the captured frames, then
`python -m graftray.materials.dr_backproject_batch` converts its outputs (`basecolor`, `normal`, `roughness`,
`metallic` passes) into the same per-Gaussian files; see that module's docstring for the expected folder layout
and the `GRAFTRAY_*` environment variables that locate it.

## 5. Optional components

| feature | dependency | notes |
|---|---|---|
| light marking with SAM in the viewer | [segment-anything](https://github.com/facebookresearch/segment-anything) + `sam_vit_h_4b8939.pth` | checkpoint at `checkpoints/sam_vit_h_4b8939.pth` or `GRAFTRAY_SAM_CKPT` |
| denoising (`--denoise`) | [Intel OIDN](https://www.openimagedenoise.org/) via the `oidn` Python package | CPU; in `environment.yml` |
| benchmark ground truth | [Mitsuba 3](https://www.mitsuba-renderer.org/) (`cuda_ad_rgb` variant) | `pip install -e .[bench]` |
| benchmark metrics | `torchmetrics[image]`, `lpips` | `pip install -e .[bench]` |
| viewer tour recording | `playwright` + `playwright install chromium` | `pip install -e .[record]` |
| textured insert previews (`graftray.composite.insert_glb_textured`, `insert_object*`) and viewer object thumbnails (`graftray.viewer.pt_thumbs`) | [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | optional; not needed by the path tracer |
| hash-grid BRDF experiment (`graftray.tracer.gs_hashgrid_brdf`) | [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) | not needed by the paper pipeline |

Scene reconstruction itself is not part of this repository: train 3DGS / 2DGS with your tool of choice (e.g.
[gsplat](https://github.com/nerfstudio-project/gsplat), [2DGS](https://github.com/hbb1/2d-gaussian-splatting)) and
export a standard 3DGS `.ply` (2DGS surfels are read as flat Gaussians).

## Environment variables

| variable | default | used for |
|---|---|---|
| `GRAFTRAY_DATA` | `<repo>/data` | data root of scene configs and the viewer |
| `GRAFTRAY_SCENES` | `<repo>/configs` | scene configs listed in the viewer's scene menu |
| `GRAFTRAY_CACHE` | `~/.cache/graftray` | OptiX PTX cache |
| `OPTIX_INCLUDE` | `graftray/tracer/optix_gs/optix-dev/include` | OptiX 7.5 headers |
| `OPTIX_GS_ARCH` | `sm_86` | PTX target |
| `GRAFTRAY_RGBX_DIR` | `<repo>/third_party/rgbx/rgb2x` | RGB↔X code |
| `GRAFTRAY_SAM_CKPT` | `<repo>/checkpoints/sam_vit_h_4b8939.pth` | SAM in the viewer |
| `GRAFTRAY_OBJECTS` | `<repo>/data/objects` | glb library of the tour recorder |
| `CUDA_HOME`, `TORCH_EXTENSIONS_DIR`, `TORCH_CUDA_ARCH_LIST` | | standard PyTorch JIT settings |
