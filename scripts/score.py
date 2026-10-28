#!/usr/bin/env python
"""Benchmark: score insertion composites against the Mitsuba GT (full / object / delta / shadow / colour metrics).

Thin wrapper around `python -m graftray.bench.bench_tour_score`; every argument is passed through (see --help).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
runpy.run_module("graftray.bench.bench_tour_score", run_name="__main__", alter_sys=True)
