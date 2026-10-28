# Scene configs

A scene config (`configs/*.json`) collects the inputs of one prepared scene for the viewer. Relative paths resolve
against `root` if the config has one (itself relative to the config file), else against `$GRAFTRAY_DATA`
(default `<repo>/data`). The viewer runs with that directory as its working directory, so relative `glb` paths in
the objects file resolve against it as well.

| key | required | meaning |
|---|---|---|
| `name` | | scene name (default: file name) |
| `ply` | yes | trained 3DGS / 2DGS `.ply` |
| `dataset` | yes | folder with `cameras.json` (+ `images/`) of the scene, see [PIPELINE.md](PIPELINE.md#file-formats) |
| `materials` | yes | folder with the per-Gaussian `albedo.pt`, `roughness.pt`, `metallic.pt` |
| `normals` | | per-Gaussian normals (default `<materials>/normal_world.pt`) |
| `light` | yes | rect-light file (`windows`), e.g. the output of `graftray.lights.apply_fit` |
| `emitter` | | `(N,3)` emitter mask `.pt` of the Gaussians that belong to the lights (`box_light_select --emission-out`) |
| `objects` | | objects json the scene starts with (copied into the state dir on first open) |
| `objects_dir` | | folder of `.glb` files the page can place |
| `camera` | | `{"eye": [x,y,z], "look": [x,y,z]}` start view |
| `world_up` | | world up vector of the scene, e.g. `[0, 1, 0]` or `[0, -1, 0]` |
| `flip_y` | | flip the (+Y-up) glb objects upside down on load: `true` (default) for -Y-up scenes such as COLMAP-style captures, `false` for +Y-up scenes (`--no-flip-y`) |
| `albedo_scale` | | global albedo multiplier (`--albedo-scale`; the paper uses 1.2 for RGB↔X albedo) |
| `clear_emitter_slab` | | thickness (m) of the slab in front of each emitter whose Gaussians are made transparent (default 0.15) |
| `render_size`, `fov_deg` | | viewer image size and horizontal field of view |
| `render_args` | | extra `gs_pt_video` arguments, e.g. `["--per-window-radiance"]` |
| `state` | | where objects, edited lights and saved views live (default `<repo>/viewer_state/<name>`) |

`configs/example_scene.json` is the FIPT bedroom of the paper, laid out as

```
data/
  fipt_bedroom/
    point_cloud.ply
    dataset/        cameras.json, images/
    materials/      albedo.pt roughness.pt metallic.pt normal_world.pt coverage.pt
    lights/         light_fit.json emission_box.pt
    objects.json
  objects/          *.glb
```
