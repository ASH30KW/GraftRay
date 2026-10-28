#!/usr/bin/env python
"""Benchmark: Mitsuba ground truth of a camera tour with the inserted objects (FIPT synthetic scenes).

Thin wrapper around `python -m graftray.bench.bench_tour_gt`; every argument is passed through (see --help).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
runpy.run_module("graftray.bench.bench_tour_gt", run_name="__main__", alter_sys=True)
