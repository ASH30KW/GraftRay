#!/usr/bin/env python
"""Step 3b. Estimate the emitters' radiance from unit-radiance basis renders of the Gaussian path tracer
(censored least squares against the captured views).

Thin wrapper around `python -m graftray.lights.fit_light_gspt`; every argument is passed through (see --help).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
runpy.run_module("graftray.lights.fit_light_gspt", run_name="__main__", alter_sys=True)
