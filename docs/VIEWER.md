# Interactive path-traced viewer

```bash
python -m graftray.viewer.pt_viewer_launch configs/example_scene.json --port 8765
# or by name, for configs in $GRAFTRAY_SCENES (default configs/):
python -m graftray.viewer.pt_viewer_launch example_scene
```

Open `http://localhost:8765/` (the page talks to a WebSocket on port 8766). On a remote GPU machine, forward both
ports (`ssh -L 8765:localhost:8765 -L 8766:localhost:8766 <machine>`).

The launcher starts `graftray.tracer.gs_pt_video --serve` with the scene of the config (see
[SCENE_CONFIG.md](SCENE_CONFIG.md)); extra arguments after the config are passed through to it. The image is
path-traced progressively with the OptiX backend and denoised with OIDN; moving the camera or an object restarts
the accumulation.

What the page offers (press `I` in the page for the key help):

- **Camera**: mouse and keyboard navigation, `H` back to the start view, *Save view* appends the camera to
  `<state>/views/views.json` (camera tours for `render_video.py` / `composite.py` can be built from it).
- **Objects**: *Place…* a glb from the library (`objects_dir` of the config) by clicking where it should stand,
  move / turn / tilt it (`M`, arrows, `T G V B`, `R`), *Save objects* writes `<state>/objects.json` (the format of
  `--glb-json`).
- **Lights added with objects**: point lights, area panels, lamps lit at their bulb.
- **Scene lights**: *Pick with SAM* (`K`) — click on a window or lamp, SAM segments it, *Confirm* back-projects the
  mask to the surface Gaussians and fits a rectangle (weighted RANSAC plane + extent), as in the paper's emitter
  initialisation. Lights can be scaled, pushed / pulled along their normal, merged or removed; *Save scene lights*
  writes `<state>/scene_lights.json` + `<state>/scene_emitter.pt`, which the scene uses after a restart and which
  can be passed to `scripts/fit_lights.py --light ... --emitter-pt ...` to estimate their radiance.
- **Scene menu**: every config in `$GRAFTRAY_SCENES`; switching restarts the viewer on that scene (about a
  minute, the acceleration structures are rebuilt).

SAM needs `segment-anything` and the ViT-H checkpoint (`checkpoints/sam_vit_h_4b8939.pth` or `GRAFTRAY_SAM_CKPT`).

`python -m graftray.viewer.pt_record_ui` records a session or a scripted camera tour of a running viewer in a headless browser
(Playwright), and `graftray.composite.pt_insert_anim` renders the "objects drop in one by one" animation from a
running viewer.
