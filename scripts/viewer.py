#!/usr/bin/env python
"""Interactive path-traced viewer on a scene config (configs/*.json, docs/SCENE_CONFIG.md).

    python scripts/viewer.py configs/example_scene.json --port 8765      # then open http://localhost:8765/

Thin wrapper around `python -m graftray.viewer.pt_viewer_launch`; every argument is passed through.
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
runpy.run_module("graftray.viewer.pt_viewer_launch", run_name="__main__", alter_sys=True)
