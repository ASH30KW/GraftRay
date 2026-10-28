#!/usr/bin/env python
"""Step 4. Insert glb meshes and path-trace the scene from dataset views (Warp or OptiX backend).

Thin wrapper around `python -m graftray.tracer.gs_pt_render`; every argument is passed through (see --help).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
runpy.run_module("graftray.tracer.gs_pt_render", run_name="__main__", alter_sys=True)
