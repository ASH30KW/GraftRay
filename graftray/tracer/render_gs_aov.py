"""Render views using per-Gaussian AOV values (from project_aovs_to_gs.py)
as the Gaussian colour. Sanity-checks that the projection produced sensible
per-Gaussian materials by re-rasterising them and comparing to the input.

Uncovered Gaussians (coverage == 0) have their opacity zeroed so they don't
inject black holes into the visualisation.

Usage:
    python -m graftray.tracer.render_gs_aov <scene.ply> <dataset_dir> --aov albedo
    python -m graftray.tracer.render_gs_aov <scene.ply> <dataset_dir> --aov albedo --indices 0 50 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat  # noqa: E402

DEVICE = "cuda"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    ap.add_argument("dataset")
    ap.add_argument("--aov", default="albedo",
                    choices=["albedo", "normal", "roughness", "metallic", "irradiance"])
    ap.add_argument("--indices", type=int, nargs="*", default=[0, 50, 100, 150],
                    help="Camera indices in cameras.json to render")
    ap.add_argument("--out-dir", help="Output dir (default <dataset>/gs_aov_renders/<aov>/)")
    ap.add_argument("--hide-uncovered", action="store_true", default=True,
                    help="Zero opacity for Gaussians with 0-view coverage (default ON)")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    colors = torch.load(dataset / f"{args.aov}.pt").numpy().astype(np.float32)  # (N, 3)
    coverage = torch.load(dataset / "coverage.pt").numpy()

    xyz, quats, scales, opacity, _, _ = load_ply_gsplat(Path(args.ply))
    if args.hide_uncovered:
        opacity = opacity * (coverage >= 1).astype(np.float32)

    cams = json.load(open(dataset / "cameras.json"))
    K_np = np.array([
        [cams["intrinsics"]["fx"], 0, cams["intrinsics"]["cx"]],
        [0, cams["intrinsics"]["fy"], cams["intrinsics"]["cy"]],
        [0, 0, 1.0],
    ], dtype=np.float32)
    W = int(cams["intrinsics"]["w"])
    H = int(cams["intrinsics"]["h"])

    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)
    colors_t = torch.from_numpy(colors).to(DEVICE)
    K_t = torch.from_numpy(K_np).to(DEVICE).unsqueeze(0)

    out_dir = Path(args.out_dir) if args.out_dir else (
        dataset / "gs_aov_renders" / args.aov)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_total = len(cams["frames"])
    for vi in args.indices:
        if vi < 0 or vi >= n_total:
            print(f"  skip view {vi} (out of range 0..{n_total - 1})")
            continue
        fr = cams["frames"][vi]
        w2c = np.array(fr["w2c"], dtype=np.float32)
        viewmat_t = torch.from_numpy(w2c).to(DEVICE).unsqueeze(0)
        rgb, _, _ = rasterization(
            means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
            colors=colors_t,
            viewmats=viewmat_t, Ks=K_t, width=W, height=H,
            sh_degree=None, near_plane=0.01, render_mode="RGB",
        )
        img = (rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        out_path = out_dir / f"r_{vi:04d}_{args.aov}.png"
        Image.fromarray(img, "RGB").save(out_path)
        print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
