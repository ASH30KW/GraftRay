#!/usr/bin/env python
"""Step 5b. Differential compositing of the path-traced insertion onto the original 3DGS rendering.

Thin wrapper around `python -m graftray.composite.composite_differential`; every argument is passed through (see --help).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
runpy.run_module("graftray.composite.composite_differential", run_name="__main__", alter_sys=True)
