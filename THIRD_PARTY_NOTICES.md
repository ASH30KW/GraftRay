# Third-party notices

GraftRay's own code is released under the MIT licence (see [LICENSE](LICENSE)). The components below are third-party
work. Each keeps its own licence. Some of them are **non-commercial**, which restricts what you may do with the
complete pipeline even though GraftRay's own code is MIT.

## Code included in this repository

| component | where | origin | licence |
|---|---|---|---|
| LBVH ray tracer | `graftray/tracer/r3dg_bvh/` | [ToruNiina/lbvh](https://github.com/ToruNiina/lbvh), as modified and given a PyTorch binding in the `bvh/` folder of [Relightable 3D Gaussians](https://github.com/NJU-3DV/Relightable3DGaussian) (R3DG); further CUDA 12 fixes by us | MIT, Copyright (c) 2019 Toru Niina. The text is in [`graftray/tracer/r3dg_bvh/LICENCE`](graftray/tracer/r3dg_bvh/LICENCE), the same file as R3DG's [`bvh/LICENCE`](https://github.com/NJU-3DV/Relightable3DGaussian/blob/main/bvh/LICENCE) |

Note on `r3dg_bvh`: the R3DG repository as a whole is under the
[Gaussian-Splatting licence](https://github.com/NJU-3DV/Relightable3DGaussian/blob/main/LICENSE.md), which permits
non-commercial use only. Its `bvh/` folder, the only part we use, ships its own MIT `LICENCE`. We distribute
`r3dg_bvh` under that MIT notice. It is **not** covered by GraftRay's own LICENSE.

## Not included: fetched or installed by the user

| component | used for | licence |
|---|---|---|
| [NVIDIA OptiX 7.5 headers](https://github.com/NVIDIA/optix-dev) | hardware path tracer (`graftray/tracer/optix_gs`) | [NVIDIA SDK licence](https://github.com/NVIDIA/optix-dev/blob/main/LICENSE.txt). The headers are **not redistributed** here; clone them yourself (docs/INSTALL.md) |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | rasterisation (pip dependency) | [Apache-2.0](https://github.com/nerfstudio-project/gsplat/blob/main/LICENSE) |
| [NVIDIA Warp](https://github.com/NVIDIA/warp) | Warp path-tracer backend (pip dependency) | Apache-2.0 |
| [RGB↔X](https://github.com/zheng95z/rgbx) (code and the `zheng95z/rgb-to-x` weights) | material / normal prior (separate environment) | [Adobe Research License](https://github.com/zheng95z/rgbx/blob/main/LICENSE): **non-commercial research only** |
| [DiffusionRenderer](https://github.com/nv-tlabs/diffusion-renderer) (the academic, SVD-based release we used) | alternative material prior | [NVIDIA Source Code License](https://github.com/nv-tlabs/diffusion-renderer/blob/main/LICENSE.txt): **non-commercial**. Its weights also fall under the Stability AI Community License of Stable Video Diffusion. The Cosmos-based release ([cosmos-transfer1-diffusion-renderer](https://github.com/nv-tlabs/cosmos-transfer1-diffusion-renderer)) is Apache-2.0 code with weights under the NVIDIA Open Model License |
| [Segment Anything](https://github.com/facebookresearch/segment-anything) (code and ViT-H checkpoint) | light marking in the viewer | [Apache-2.0](https://github.com/facebookresearch/segment-anything/blob/main/LICENSE) |
| [Intel Open Image Denoise](https://github.com/RenderKit/oidn) via the [`oidn`](https://pypi.org/project/oidn/) Python binding ([sxysxy/OIDN-python](https://github.com/sxysxy/OIDN-python), not Intel's) | `--denoise` | OIDN: [Apache-2.0](https://github.com/RenderKit/oidn/blob/master/LICENSE.txt); binding: [Apache-2.0](https://github.com/sxysxy/OIDN-python/blob/main/LICENSE) |
| [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3) | benchmark ground truth (optional) | BSD-style, see its [LICENSE](https://github.com/mitsuba-renderer/mitsuba3/blob/master/LICENSE) |

## Data

No scenes or object assets are distributed with this repository. The licences and terms of the benchmark sources
are listed in the [README](README.md#data).
