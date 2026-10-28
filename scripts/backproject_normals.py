#!/usr/bin/env python
"""Step 2b. Back-project the predicted normals onto the Gaussians -> normal_world.pt.

Thin wrapper around `python -m graftray.materials.normal_mdepth_allseeds_mt`; every argument is passed through (see --help).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
runpy.run_module("graftray.materials.normal_mdepth_allseeds_mt", run_name="__main__", alter_sys=True)
