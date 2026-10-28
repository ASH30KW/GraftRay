#!/usr/bin/env python
"""Step 5a. Path-trace camera tours / sweeps / stills with inserted objects (also the interactive viewer backend, --serve).

Thin wrapper around `python -m graftray.tracer.gs_pt_video`; every argument is passed through (see --help).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
runpy.run_module("graftray.tracer.gs_pt_video", run_name="__main__", alter_sys=True)
