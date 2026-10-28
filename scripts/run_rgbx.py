#!/usr/bin/env python
"""Step 1b. Run the RGB<->X prior (rgb2x) on the rendered views, optionally with several seeds.
Needs the RGB<->X environment and GRAFTRAY_RGBX_DIR (docs/INSTALL.md).

Thin wrapper around `python -m graftray.materials.run_rgb2x`; every argument is passed through (see --help).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
runpy.run_module("graftray.materials.run_rgb2x", run_name="__main__", alter_sys=True)
