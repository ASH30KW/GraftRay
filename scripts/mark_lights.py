#!/usr/bin/env python
"""Step 3a. Turn user-marked light regions (2D boxes/masks per view) into analytic area-light rectangles:
back-projection to the visible Gaussians, weighted RANSAC plane, PCA extent. (The viewer's SAM tool does the same interactively.)

Thin wrapper around `python -m graftray.lights.box_light_select`; every argument is passed through (see --help).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
runpy.run_module("graftray.lights.box_light_select", run_name="__main__", alter_sys=True)
