# Pipeline

Input: a trained 3DGS or 2DGS scene (`point_cloud.ply`, standard 3DGS attributes; 2DGS surfels are read as flat
Gaussians). Every step below is a script in `scripts/` or a module run with `python -m`; `--help` documents all
options. Paths in the examples follow the README quickstart (`S` scene folder, `PLY`, `DS`).

| step | paper section | script / module |
|---|---|---|
| 1a virtual views | 3.1 | `scripts/render_views.py` (`graftray.materials.render_for_rgbx`) |
| 1b RGB↔X prior, S seeds | 3.1 | `scripts/run_rgbx.py` (`graftray.materials.run_rgb2x`) |
| 2a materials → Gaussians | 3.1 visibility + aggregation | `scripts/backproject_materials.py` (`graftray.materials.median_mdepth_allseeds_mt`) |
| 2b normals → Gaussians | 3.1 | `scripts/backproject_normals.py` (`graftray.materials.normal_mdepth_allseeds_mt`) |
| 3a emitter candidates | 3.2 | `scripts/mark_lights.py` (`graftray.lights.box_light_select`), or SAM in the viewer |
| 3b rect file | | `graftray.lights.spec_to_windows` |
| 3c radiance | 3.5 | `scripts/fit_lights.py` (`graftray.lights.fit_light_gspt`) + `graftray.lights.apply_fit` |
| 4 insertion, stills | 3.3–3.4 | `scripts/insert.py` (`graftray.tracer.gs_pt_render`) |
| 5a tours / sweeps / viewer | 3.3–3.4 | `scripts/render_video.py` (`graftray.tracer.gs_pt_video`) |
| 5b differential composite | 3.6 | `scripts/composite.py` (`graftray.composite.composite_differential`) |
| benchmark | 4 | `scripts/bench_gt.py`, `scripts/score.py` (`graftray.bench`) |

## Walkthrough

The whole chain on one scene, from a trained 3DGS to a composited camera tour. `S` is the scene folder, `PLY` the
trained 3DGS (or 2DGS) and `DS` the folder of virtual views. The objects in `$S/objects.json` are written by the
viewer's *Save objects* (format under [File formats](#file-formats)). `--no-flip-y` / `--world-up 0 1 0` are for
+Y-up scenes; for -Y-up (COLMAP-style) scenes drop `--no-flip-y` and pass `--world-up 0 -1 0`.

```bash
S=data/my_room                      # scene folder
PLY=$S/point_cloud.ply              # trained 3DGS (or 2DGS) scene
DS=$S/views                         # virtual views rendered from the 3DGS: cameras.json + images/ (docs/PIPELINE.md)

# 1. prior: render virtual views and run RGB<->X on them (RGB<->X environment, several seeds)
python scripts/render_views.py $PLY --out $DS --n-views 200 --world-up 0 1 0
python scripts/run_rgbx.py $DS --seeds 0 1 2 3 4

# 2. back-projection of materials and normals onto the Gaussians
python scripts/backproject_materials.py $PLY $DS --out-dir $S/materials --nseeds 5
python scripts/backproject_normals.py   $PLY $DS --out $S/materials/normal_world.pt --nseeds 5

# 3. lights: mark light regions (2D boxes per view in $S/lights/marks.json), fit rects, then their radiance
python scripts/mark_lights.py --ply $PLY --dataset $DS --spec $S/lights/marks.json \
    --out $S/lights/light_spec_box.json --emission-out $S/lights/emission_box.pt
python -m graftray.lights.spec_to_windows $S/lights/light_spec_box.json --out $S/lights/rects.json
python scripts/fit_lights.py --ply $PLY --dataset $DS --materials-dir $S/materials \
    --normals-pt $S/materials/normal_world.pt --light $S/lights/rects.json \
    --emitter-pt $S/lights/emission_box.pt --clear-emitter-slab 0.15 --out $S/lights/fit
python -m graftray.lights.apply_fit --light $S/lights/rects.json --result $S/lights/fit/result.json \
    --mode rgb --out $S/lights/light_fit.json

# 4. insertion: path-trace dataset views with a glb placed on the floor
python scripts/insert.py --ply $PLY --dataset $DS --materials-dir $S/materials \
    --normals-pt $S/materials/normal_world.pt --light $S/lights/light_fit.json \
    --emitter-pt $S/lights/emission_box.pt --clear-emitter-slab 0.15 \
    --glb data/objects/chair.glb --no-flip-y --object-pos 1.0 0.0 2.0 --object-yaw 30 \
    --views 50 --spp 256 --backend optix --denoise --out outputs/my_room/insert

# 5. camera tour with and without the objects (linear HDR), then the differential composite
SCENE="--ply $PLY --dataset $DS --materials-dir $S/materials --normals-pt $S/materials/normal_world.pt \
       --light $S/lights/light_fit.json --emitter-pt $S/lights/emission_box.pt --clear-emitter-slab 0.15"
CAM="--camera-waypoints 1.2 1.55 0.9  1.1 1.52 2.0 --camera-lookat 0 0.95 3.5  -1.4 1.0 1.6 \
     --tour-frames 120 --render-size 1280 720 --fov-deg 70"
python scripts/render_video.py $SCENE $CAM --backend optix --object-perpixel --glb-json $S/objects.json \
    --spp 256 --save-hdr --out outputs/my_room/with
python scripts/render_video.py $SCENE $CAM --backend optix --spp 256 --save-hdr --out outputs/my_room/without
python scripts/composite.py --ply $PLY --materials-dir $S/materials --glb-json $S/objects.json $CAM \
    --hdr-with outputs/my_room/with --hdr-without outputs/my_room/without \
    --frame 0 --frame-end 120 --video --out outputs/my_room/composite
```

## 1. Prior

`render_views.py` rasterises the 3DGS from `--n-views` cameras spread through the room (eye-level walkthrough plus
ceiling views) into `<out>/images/` and writes `cameras.json` / `transforms.json`. `--world-up` must match the
scene (`0 1 0` for +Y up, `0 -1 0` for COLMAP-style -Y up). `run_rgbx.py` (RGB↔X environment, docs/INSTALL.md)
writes `<out>/rgbx/<aov>/seed_KK/<view>.png` for `albedo normal roughness metallic irradiance`.

Additional views of poorly covered regions can be added with `graftray.materials.add_uncovered_views`,
`add_ceiling_views`, `add_hole_views`; `graftray.materials.measure_coverage` reports the coverage and
`graftray.materials.knn_fill_uncovered` fills Gaussians no view saw from their neighbours.

## 2. Back-projection

For every view, the median depth (transmittance 1/2) is rendered; a Gaussian takes a pixel's prediction only if
its camera depth is within `--depth-tol` (relative) of it. Predictions are averaged over views per seed, then the
per-channel median over seeds is taken (`--nseeds`). Output: `albedo.pt roughness.pt metallic.pt irradiance.pt
coverage.pt` (`(N,3)` / `(N,)` float tensors in `.ply` order) and `normal_world.pt` (`(N,3)` unit world-space
normals; `--fallback-normals` gives geometric normals, `graftray.tracer.gs_normals`, for unseen Gaussians).

DiffusionRenderer outputs are converted to the same files by `graftray.materials.dr_backproject_batch`.

## 3. Lights

**Marking.** Lights (windows, lamps, ceiling panels) are marked in 2D: either interactively with SAM in the viewer
(docs/VIEWER.md; *Save scene lights* writes the rect file and emitter mask directly) or as boxes in a spec file

```json
{"detections_imagespace": {"50": [{"kind": "window", "label": "left window", "bbox_frac": [0.12, 0.20, 0.38, 0.71]}],
                           "100": [{"kind": "lamp", "bbox_frac": [0.55, 0.05, 0.70, 0.18]}]}}
```

(view index into `cameras.json` frames → boxes as fractions `x0 y0 x1 y1` of the image). `mark_lights.py`
back-projects every box to the visible Gaussians, fits a plane by weighted RANSAC, takes the in-plane extent and
merges detections of the same light from several views. It writes the candidates (`lights_3d`) and an `(N,3)`
emitter mask of the selected Gaussians (`--emission-out`); `graftray.lights.spec_to_windows` turns the candidates
into the rect file below.

**Radiance.** `fit_lights.py` renders one unit-radiance basis image per emitter with the path tracer for
`--views` + `--holdout` dataset views (`--spp`, OptiX by default), then solves the radiance by censored least
squares in display space (clipped pixels only bound the solution from below). `result.json` holds the shared white
(`L_white`), shared RGB (`L_rgb`) and per-emitter (`L_free`) solutions with their hold-out PSNR;
`graftray.lights.apply_fit --mode white|rgb|free` writes the renderable light file. Bases are rendered in parallel
on `--gpus`, and `graftray.lights.basis_helper` adds workers on other machines sharing the filesystem.
`--clear-emitter-slab` makes the Gaussians in a thin slab in front of each emitter transparent (glass, curtains),
`--albedo-scale` rescales the prior's albedo (1.2 for RGB↔X in the paper).

## 4. Insertion

`insert.py` path-traces dataset views (`--views`) with one glb (`--glb`, `--object-pos`, `--object-yaw`,
`--object-scale`, `--snap-floor`) or a placement file (`--placement-json`). Gaussians are traced as 3σ AABB custom
primitives with stochastic transparency; shadow rays accumulate transmittance; emitters are sampled with NEE.
`--backend optix|warp`, `--spp`, `--max-depth`, `--denoise` (OIDN with albedo/normal guides), `--res`.

## 5. Tours and compositing

`render_video.py` renders camera tours through `--camera-waypoints` / `--camera-lookat` (`--tour-frames` frames,
or one still per waypoint with `--camera-stills`), multiple objects (`--glb-json`), animated objects
(`--object-motion`, morph animations baked with `graftray.composite.bake_glb_morph`), and with `--serve` it is the
viewer backend. `--save-hdr` keeps the linear HDR of every frame (`hdr_fNNNN.npy`).

`composite.py` combines a with-objects and a without-objects render of the same cameras with the original 3DGS
rasterisation:

    out = M · k·I_with + (1 − M) · I_3dgs · (I_with / I_without)

(`M` object coverage, `k` exposure matching the tracer to the 3DGS image). `--video` assembles an mp4.

## Benchmark

`bench_gt.py` (Mitsuba 3) path-traces the FIPT ground-truth scene (`--scene`, the folder with `test.xml`) with the
objects of an objects json inserted, along the same camera tour, writing `ref/` (scene only), `gt/` (with objects)
and `mask/`. `score.py` scores a method's composites (`--renders` format string, `--bg-dir` the shared 3DGS
background) on full-image, object, insertion-delta (ΔPSNR), shadow (IoU, boundary F, depth / penumbra ratios) and
colour metrics, and merges them into `--db`.

## File formats

**`cameras.json`** (dataset folders)

```json
{"convention": "opencv", "world_up": [0, 1, 0],
 "intrinsics": {"w": 800, "h": 800, "fx": 627.9, "fy": 627.9, "cx": 400.0, "cy": 400.0, "fov_deg_x": 65.0},
 "frames": [{"file_path": "images/render_0000.png", "c2w": [[...4x4...]], "w2c": [[...4x4...]]}, ...]}
```

OpenCV camera axes (+X right, +Y down, +Z forward), world units in metres.

**Per-Gaussian tensors**: `torch.save`d float32 tensors, row *i* = Gaussian *i* of the `.ply`.

**Rect-light file** (`--light`)

```json
{"type": "area_uniform",
 "windows": [{"name": "window 1", "center": [x, y, z], "u": [..], "v": [..], "normal": [..],
              "half_size": [hu, hv], "radiance_rgb": [r, g, b]}]}
```

One-sided rectangles: centre, unit in-plane axes `u`, `v`, half extents in metres, `normal` pointing into the room,
linear radiance (W m⁻² sr⁻¹ up to the global exposure). `graftray.io.light_schema` documents the extended
`graftray.light/1` schema (spheres, textures, distant lights) and converts older formats.

**Objects file** (`--glb-json`, viewer `objects.json`)

```json
[{"name": "armchair", "glb": "objects/armchair.glb", "place_xz": [2.25, -0.58], "floor_y": 0.0,
  "yaw": -20, "scale": 1.0, "flip_y": false}]
```

`place_xz` / `floor_y` position the object's base on the floor (or `place_xyz` for a free 3D position), `yaw` in
degrees about the world up axis.
