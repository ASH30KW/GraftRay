# GraftRay: Physically Based Mesh Insertion into Gaussian Splatting Scenes via Path Tracing

**Jinxin Ai · Matthias Nießner**
Technical University of Munich

[arXiv](https://arxiv.org/abs/2610.37036) &nbsp;·&nbsp; [Project page](https://www.jinxinai.org/graftray/) &nbsp;·&nbsp; [Video](https://www.youtube.com/watch?v=Q63ylHDkbTo)

![GraftRay teaser](assets/teaser.jpg)

Official implementation of the paper.

Inserting virtual objects into scenes reconstructed with 2D or 3D Gaussian Splatting (2DGS/3DGS) matters for content
creation, AR and synthetic data, and a realistic insertion must be lit by the scene and cast shadows onto it. Existing
methods harmonize appearance in image space or approximate the illumination with an environment map, which cannot
represent the near-field windows and lamps that dominate indoor lighting. GraftRay is a method for physically
consistent mesh insertion into 2D/3D Gaussian scenes. It lifts materials and normals from diffusion-based 2D priors
onto the Gaussians, models windows and lamps as analytic area emitters, and recovers their absolute radiance from
ordinary LDR captures by treating saturated pixels as censored observations. A path tracer over Gaussians and meshes
then produces view-consistent shading, interreflections and soft shadows, composited onto the original reconstruction.
On FIPT, GraftRay outperforms recent baselines such as ComGS and EAG-PT in fidelity and shadow accuracy at competitive
cost.

Pipeline: RGB↔X (or DiffusionRenderer) priors on virtual views → back-projection of materials and normals onto the
Gaussians → light marking (2D boxes or SAM in the viewer) + radiance fit → hybrid Gaussian + mesh path tracing
(OptiX) → differential compositing.

![Lifting materials and normals onto the Gaussians](assets/pipeline.jpg)

*Materials and normals from the RGB↔X prior are back-projected onto the Gaussians along each camera ray (Fig. 2 of the paper).*

What the command-line tools do (each is a script in `scripts/`; `--help` lists every option):

1. `render_views.py`, `run_rgbx.py`: render virtual views of the 3DGS and run the RGB↔X prior on them.
2. `backproject_materials.py`, `backproject_normals.py`: aggregate albedo, roughness, metallic and normals onto the Gaussians.
3. `mark_lights.py`, `fit_lights.py`: turn marked light regions into rectangular area lights and fit their radiance.
4. `insert.py`: path-trace dataset views with a `.glb` object inserted.
5. `render_video.py`, `composite.py`: render camera tours with and without the objects, then composite them over the 3DGS.
6. `viewer.py`: interactive path-traced viewer for placing objects, marking lights with SAM and recording tours.
7. `bench_gt.py`, `score.py`: Mitsuba ground truth and metrics of the insertion benchmark.

> **Status.** This is the first public code release. Preprocessed scenes are not included (see [Data](#data)).
> Script interfaces may still change. Issues and questions are welcome.

## Repository layout

```
scripts/                   Command-line entry points (thin wrappers around python -m graftray.<module>)
graftray/
├── tracer/                Path tracer: OptiX (optix_gs/) and Warp backends, r3dg_bvh LBVH, gs_pt_render / gs_pt_video
├── materials/             Virtual views, RGB↔X / DiffusionRenderer runners, back-projection onto Gaussians
├── lights/                Light marking (box_light_select), rect fitting, radiance fit (fit_light_gspt), apply_fit
├── composite/             Differential compositing and insertion helpers
├── io/                    cameras.json / PLY / light-file I/O
├── bench/                 Benchmark ground truth (Mitsuba) and scoring
├── viewer/                Interactive viewer: launcher, WebSocket server, pt_viewer.html, tour recorder
├── legacy/                Older helpers (irradiance volume, per-Gaussian albedo fit); imported by measure_coverage and train_pbr_gsplat only
└── paths.py               Repository / data roots and the script table
configs/                   Scene configs for the viewer (example_scene.json)
docs/                      INSTALL, PIPELINE (walkthrough, file formats, benchmark), SCENE_CONFIG, VIEWER
assets/                    README images
```

## Installation

Requires Linux and an NVIDIA RTX GPU with a driver that supports OptiX 7.5 (R515 or newer). Tested on Ubuntu with
Python 3.10, PyTorch 2.5.1 + CUDA 12.1 and an RTX 3090 (sm_86).

### conda + pip

```bash
git clone https://github.com/ASH30KW/GraftRay.git && cd GraftRay
conda env create -f environment.yml          # Python 3.10, CUDA 12.1 toolkit, PyTorch 2.5.1, gsplat, warp, oidn, ...
conda activate graftray
pip install -e .
export CUDA_HOME=$CONDA_PREFIX               # the toolkit that matches torch.version.cuda (for the JIT builds)

# OptiX 7.5 headers (not redistributed here, NVIDIA licence)
git clone -b v7.5.0 https://github.com/NVIDIA/optix-dev graftray/tracer/optix_gs/optix-dev
#   ...or: export OPTIX_INCLUDE=/path/to/NVIDIA-OptiX-SDK-7.5.0/include
```

The CUDA parts are compiled on first use. The OptiX device programs are compiled to PTX with `nvcc` and cached in
`~/.cache/graftray/optix_gs`. The OptiX host binding and the `r3dg_bvh` ray tracer are built as PyTorch
extensions, cached in `$TORCH_EXTENSIONS_DIR`. The first OptiX render takes about a minute to compile. For other
GPUs, set `TORCH_CUDA_ARCH_LIST` and `OPTIX_GS_ARCH`. The material prior needs a second environment (RGB↔X). See
[docs/INSTALL.md](docs/INSTALL.md) for both, plus the optional components.

## Required model weights / external code

The repository ships **source only**. None of the following is included.

| component | needed for | how to get it |
| --- | --- | --- |
| [RGB↔X](https://github.com/zheng95z/rgbx) | material / normal prior (`scripts/run_rgbx.py`) | `git clone https://github.com/zheng95z/rgbx third_party/rgbx`, then create its conda env (`third_party/rgbx/environment.yml`). The weights (`zheng95z/rgb-to-x`) download from Hugging Face on first use. Set `GRAFTRAY_RGBX_DIR` if the checkout is elsewhere. Adobe Research License (non-commercial) |
| [DiffusionRenderer](https://github.com/nv-tlabs/diffusion-renderer) | alternative prior (paper supplementary) | Install and run its inverse renderer as described in its README, then convert the outputs with `python -m graftray.materials.dr_backproject_batch`. NVIDIA Source Code License (non-commercial) |
| [Segment Anything](https://github.com/facebookresearch/segment-anything) ViT-H | light marking with SAM in the viewer | `pip install segment-anything`, then download [`sam_vit_h_4b8939.pth`](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) to `checkpoints/` (or set `GRAFTRAY_SAM_CKPT`) |
| [OptiX 7.5 headers](https://github.com/NVIDIA/optix-dev) | hardware path tracer | `git clone -b v7.5.0 https://github.com/NVIDIA/optix-dev graftray/tracer/optix_gs/optix-dev` (or `OPTIX_INCLUDE`). The OptiX runtime ships with the NVIDIA driver |

Scene reconstruction is not part of this repository. Train 3DGS or 2DGS with your tool of choice (e.g.
[gsplat](https://github.com/nerfstudio-project/gsplat)) and export a standard 3DGS `.ply`.

## Data

The benchmark of the paper uses third-party scenes that **we are not permitted to redistribute**. Obtain them from
their original sources under their terms. Our derived files (fitted lights, scene configs, object placements) will be
released where the licences permit.

| source | our scenes | official page / download | licence / terms |
| --- | --- | --- | --- |
| **FIPT**, Factorized Inverse Path Tracing (Wu et al., CVPR 2023), synthetic | `bathroom`, `bedroom`, `kitchen`, `livingroom` | [project page](https://jerrypiglet.github.io/fipt-ucsd/) · [code](https://github.com/lwwu2/fipt). The official data link (`mclab.ucsd.edu/FIPT_data_release`) currently returns 403; the authors' backup is [`indoor_synthetic.zip`](https://drive.google.com/file/d/1Bd-NH5wOba5m-ajyUUtqyYYgYounAysM/view), linked from [rui-indoorinv-data (branch `fipt`)](https://github.com/Jerrypiglet/rui-indoorinv-data/tree/fipt) | No data licence is stated. The scenes are built from [Benedikt Bitterli's rendering resources](https://benedikt-bitterli.me/resources/), each under its own licence (CC0 or CC BY 3.0) |
| **FIPT-Real** (same paper), real captures | `classroom`, `conference` | backup [`indoor_real.zip`](https://drive.google.com/file/d/1qeq3Ta1fEnQzasuNK5mZj0ynyBek4mOA/view) from the same [rui-indoorinv-data](https://github.com/Jerrypiglet/rui-indoorinv-data/tree/fipt) page | No licence is stated; ask the FIPT authors |
| **NFINITE** synthetic interiors | `bathroom8289`, `dressing8705` | NFINITE | NFINITE |
| **ScanNet++** (Yeshwanth et al., ICCV 2023) | `0a7cc12c0e`, `1ada7a0617`, `8b5caf3398`, `a24858e51e`, `bde1e479ad` | [scannetpp.mlsg.cit.tum.de](https://scannetpp.mlsg.cit.tum.de/scannetpp/), apply for access via the [registration page](https://scannetpp.mlsg.cit.tum.de/scannetpp/register) | [ScanNet++ Terms of Use](https://scannetpp.mlsg.cit.tum.de/scannetpp/static/scannetpp-terms-of-use.pdf) (non-commercial research and education; application required) |
| **Generated scenes** made with [SpAItial](https://spaitial.ai/)'s world model | `Designer Bath Laundry Nook`, `Classic Library Interior`, `Academic Dorm Room Set`, `Plant-Wall Bedroom Retreat`, `Coastal Loft Living` | Generated by us in SpAItial's app. They are **not** in SpAItial's [public gallery](https://spaitial.ai/gallery) and cannot currently be downloaded anywhere | [SpAItial Terms](https://spaitial.ai/terms) |
| **Inserted objects** | all objects in the benchmark arrangements | [HSSD object models](https://huggingface.co/datasets/hssd/hssd-models) ([Habitat Synthetic Scenes Dataset](https://3dlg-hcvc.github.io/hssd/), gated on Hugging Face). The `A_` / `D_` / `E_` file-name prefixes are our own quality tiers | CC BY-NC 4.0 |

**Expected layout.** Scene configs and the viewer resolve relative paths against `data/` (or `$GRAFTRAY_DATA`):

```
data/
├── <scene>/
│   ├── point_cloud.ply          trained 3DGS / 2DGS of the scene
│   ├── dataset/                 cameras.json + images/ (virtual views, scripts/render_views.py)
│   ├── materials/               albedo.pt roughness.pt metallic.pt normal_world.pt (scripts/backproject_*.py)
│   ├── lights/                  light_fit.json emission_box.pt (scripts/mark_lights.py, scripts/fit_lights.py)
│   └── objects.json             object placement (viewer "Save objects")
└── objects/                     *.glb library
```

No source needs a dedicated converter. Train a 3DGS or 2DGS on the source's posed images. Both a vanilla 3DGS
`cameras.json` and our own `cameras.json` schema are read (`graftray.io.cameras_io`). `python -m graftray.io.ply_upright`
reports and fixes the scene's up axis: ScanNet++ is -Z up, Replica / Hypersim +Z, COLMAP-style captures -Y. Then run
the steps of [docs/PIPELINE.md](docs/PIPELINE.md). The Mitsuba ground truth of the FIPT scenes is rendered from the
FIPT `test.xml` with `scripts/bench_gt.py` ([docs/PIPELINE.md#benchmark](docs/PIPELINE.md#benchmark)). Scene
configs are described in [docs/SCENE_CONFIG.md](docs/SCENE_CONFIG.md).

## Usage

The command below was verified end-to-end on the FIPT bedroom, prepared in the layout above as `data/fipt_bedroom`
(RTX 3090, about 70 s including the one-time OptiX build). It inserts a `.glb` armchair standing on the floor and
path-traces dataset view 50 at 64 spp with OIDN denoising:

```bash
S=data/fipt_bedroom
python scripts/insert.py --ply $S/point_cloud.ply --dataset $S/dataset --materials-dir $S/materials \
    --normals-pt $S/materials/normal_world.pt --light $S/lights/light_fit.json \
    --emitter-pt $S/lights/emission_box.pt --clear-emitter-slab 0.15 --albedo-scale 1.2 \
    --glb data/objects/armchair.glb --no-flip-y --object-pos -1.2 0.0 0.3 --object-yaw 30 \
    --views 50 --spp 64 --backend optix --denoise --out outputs/fipt_bedroom/insert
```

Outputs: `render_view0050.png` (tone-mapped), `hdr_view0050.npy` (linear HDR) and `compare_view0050.png` (next to the
dataset image). The full chain from a trained 3DGS (priors, back-projection, lights, tours, composite) is in
[docs/PIPELINE.md](docs/PIPELINE.md#walkthrough).

Interactive viewer on a scene config (then open `http://localhost:8765/`; the WebSocket uses port 8766):

```bash
python scripts/viewer.py configs/example_scene.json --port 8765
```

### Options

`scripts/insert.py` (stills) and `scripts/render_video.py` (tours, viewer backend) share the scene and tracer options:

| flag | default | meaning |
| --- | --- | --- |
| `--ply`, `--dataset` | | trained 3DGS `.ply`; folder with `cameras.json` |
| `--materials-dir`, `--normals-pt` | | per-Gaussian `albedo/roughness/metallic.pt`; per-Gaussian normals |
| `--light`, `--emitter-pt` | | rect-light file; mask of the Gaussians that belong to the lights |
| `--clear-emitter-slab` | 0 | make Gaussians within this many metres in front of each light transparent (paper: 0.15) |
| `--albedo-scale` | 1.0 | global albedo multiplier (paper: 1.2 for RGB↔X albedo) |
| `--glb`, `--object-pos X Y Z`, `--object-yaw` | | one object and its floor position / rotation (degrees) |
| `--glb-json` | | several objects, the viewer's `objects.json` format (`render_video.py`) |
| `--no-flip-y` | off | the glb is already +Y up, as in +Y-up scenes; by default it is flipped for -Y-up scenes |
| `--views` | 50 100 | dataset views to render (`insert.py`) |
| `--spp`, `--max-depth` | 64, 64 | samples per pixel, path-length cap |
| `--backend` | warp | `optix` (RTX hardware) or `warp` (software fallback) |
| `--denoise` | off | OIDN in linear HDR, guided by albedo and normal |
| `--camera-waypoints`, `--camera-lookat`, `--tour-frames`, `--render-size`, `--fov-deg`, `--world-up` | | camera tour (`render_video.py`) |
| `--save-hdr` | off | keep the linear HDR of every tour frame (needed by `composite.py`) |

`scripts/composite.py` takes `--hdr-with` / `--hdr-without` (the two tours), the same camera options and `--video`.
`scripts/viewer.py` takes a scene config or its name, `--port`, `--list`, and passes extra arguments through to
`graftray.tracer.gs_pt_video --serve`.

### Notes

- Up axis: `--no-flip-y` and `--world-up 0 1 0` are for +Y-up scenes. COLMAP-style -Y-up scenes use the default flip
  and `--world-up 0 -1 0`. `render_views.py` defaults to `0 -1 0`.
- The Warp backend needs no OptiX and serves as a slower fallback (`--backend warp`).
- Denoising runs on the CPU (`oidn`). The first OptiX call compiles the device programs (about a minute).
- On a remote GPU machine, forward both viewer ports: `ssh -L 8765:localhost:8765 -L 8766:localhost:8766 <machine>`.

## Acknowledgements

GraftRay builds on these projects:

- [gsplat](https://github.com/nerfstudio-project/gsplat): rasterisation of the Gaussians
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting): scene representation and `.ply` format
- [RGB↔X](https://github.com/zheng95z/rgbx): material and normal prior
- [DiffusionRenderer](https://github.com/nv-tlabs/diffusion-renderer): alternative prior
- [Segment Anything](https://github.com/facebookresearch/segment-anything): light marking in the viewer
- [LBVH](https://github.com/ToruNiina/lbvh), as used in [Relightable 3D Gaussians](https://github.com/NJU-3DV/Relightable3DGaussian): `graftray/tracer/r3dg_bvh`
- [Intel Open Image Denoise](https://www.openimagedenoise.org/): denoising
- [NVIDIA OptiX](https://developer.nvidia.com/rtx/ray-tracing/optix) and [NVIDIA Warp](https://github.com/NVIDIA/warp): ray tracing
- [Mitsuba 3](https://www.mitsuba-renderer.org/): benchmark ground truth

Please cite the underlying papers when using this code.

## Citation

```bibtex
@article{ai2026graftray,
  title   = {GraftRay: Physically Based Mesh Insertion into Gaussian Splatting Scenes via Path Tracing},
  author  = {Ai, Jinxin and Nie{\ss}ner, Matthias},
  journal = {arXiv preprint arXiv:2610.37036},
  year    = {2026}
}
```

## License

GraftRay's own code is released under the [MIT License](LICENSE). Third-party code keeps its own licence:
`graftray/tracer/r3dg_bvh` (MIT, Toru Niina). External dependencies and priors have their own terms, some of them
non-commercial. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
