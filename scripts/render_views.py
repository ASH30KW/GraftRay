#!/usr/bin/env python
"""Step 1a. Render virtual views of a 3DGS scene for the intrinsic-image prior (images/ + cameras.json).

Thin wrapper around `python -m graftray.materials.render_for_rgbx`; every argument is passed through (see --help).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
runpy.run_module("graftray.materials.render_for_rgbx", run_name="__main__", alter_sys=True)
