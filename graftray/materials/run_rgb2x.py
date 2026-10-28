"""Run RGB→X (Zeng et al. SIGGRAPH 2024) on every PNG in <dataset>/images and
write the 5 predicted intrinsic channels per view: albedo, normal, roughness,
metallic, irradiance.

Multi-seed: pass --seeds N1 N2 ... to run K independent samples per image. Each
seed K writes into <dataset>/rgbx/<aov>/seed_KK/r_NNNN.png so downstream code
can take a pixel-wise median across the K seeds (Tier-2 IIF-style robust step).

Output layout:
    Single seed (default):
        <dataset>/rgbx/<aov>/r_NNNN.png
    Multi-seed (--seeds 0 1 2 ... 15):
        <dataset>/rgbx/<aov>/seed_00/r_NNNN.png
        <dataset>/rgbx/<aov>/seed_01/r_NNNN.png
        ...

Needs the RGB↔X environment (diffusers 0.20.0, transformers 4.40.2,
huggingface_hub 0.25.0, as in rgbx/environment.yml); see docs/INSTALL.md.
Set GRAFTRAY_RGBX_DIR to the rgbx/rgb2x folder of the RGB↔X checkout.

Usage:
    python -m graftray.materials.run_rgb2x <dataset_dir>
    python -m graftray.materials.run_rgb2x <dataset_dir> --limit 1
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import torch
import torchvision
from diffusers import DDIMScheduler

RGBX_DIR = Path(os.environ.get("GRAFTRAY_RGBX_DIR",   # checkout of https://github.com/zheng95z/rgbx
                               __import__("graftray.paths", fromlist=["paths"]).REPO_ROOT / "third_party" / "rgbx" / "rgb2x"))
sys.path.insert(0, str(RGBX_DIR))
from load_image import load_ldr_image  # noqa: E402
from pipeline_rgb2x import StableDiffusionAOVMatEstPipeline  # noqa: E402

AOVS = ["albedo", "normal", "roughness", "metallic", "irradiance"]
PROMPTS = {
    "albedo": "Albedo (diffuse basecolor)",
    "normal": "Camera-space Normal",
    "roughness": "Roughness",
    "metallic": "Metallicness",
    "irradiance": "Irradiance (diffuse lighting)",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="Dataset dir containing images/")
    ap.add_argument("--seed", type=int, default=42, help="Single-seed mode")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="Multi-seed mode: K seeds → K samples per image under seed_KK/. "
                         "Tier-2 IIF: --seeds 0 1 ... 15")
    ap.add_argument("--steps", type=int, default=50, help="DDIM steps (default 50)")
    ap.add_argument("--aovs", nargs="+", default=AOVS,
                    help=f"AOV subset (default: {AOVS})")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process only the first N images (smoke-test)")
    ap.add_argument("--shard", type=int, default=0,
                    help="this worker's index (0-based) for a multi-GPU array job")
    ap.add_argument("--num-shards", type=int, default=1,
                    help="number of workers; each takes images[shard::num_shards]")
    ap.add_argument("--model", default="zheng95z/rgb-to-x",
                    help="HF id or a local snapshot dir (offline nodes need the dir)")
    ap.add_argument("--out-root", default=None,
                    help="where rgbx/ goes (default: <dataset>/rgbx)")
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-run even if output PNG already exists (default skip)")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    img_dir = dataset / "images"
    out_root = Path(args.out_root) if args.out_root else dataset / "rgbx"
    out_root.mkdir(parents=True, exist_ok=True)

    seeds = args.seeds if args.seeds is not None else [args.seed]
    multi_seed = args.seeds is not None
    for aov in args.aovs:
        (out_root / aov).mkdir(parents=True, exist_ok=True)
        if multi_seed:
            for s in seeds:
                (out_root / aov / f"seed_{s:02d}").mkdir(parents=True, exist_ok=True)

    imgs = sorted(img_dir.glob("*.png"))
    if args.limit is not None:
        imgs = imgs[: args.limit]
    if args.num_shards > 1:
        imgs = imgs[args.shard::args.num_shards]
        print(f"shard {args.shard}/{args.num_shards}: {len(imgs)} images")
    print(f"Found {len(imgs)} images in {img_dir}; AOVs: {args.aovs}; "
          f"seeds: {seeds}; steps={args.steps}")

    print("Loading rgb-to-x pipeline (may download ~5 GB on first run)…")
    pipe = StableDiffusionAOVMatEstPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        **({} if Path(args.model).is_dir() else
           {"cache_dir": str(RGBX_DIR / "model_cache")}),
    ).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(
        pipe.scheduler.config, rescale_betas_zero_snr=True, timestep_spacing="trailing"
    )
    pipe.set_progress_bar_config(disable=True)
    print("Model ready.")

    t0 = time.time()
    total_units = len(imgs) * len(seeds)
    done_units = 0
    for i, img_path in enumerate(imgs):
        photo = load_ldr_image(str(img_path), from_srgb=True).to("cuda")
        H, W = int(photo.shape[1]), int(photo.shape[2])
        nH, nW = (H // 8) * 8, (W // 8) * 8
        if (nH, nW) != (H, W):
            photo = torchvision.transforms.Resize((nH, nW))(photo)

        for seed in seeds:
            # Same generator across all AOVs for this (image, seed) — matches the gradio demo.
            generator = torch.Generator(device="cuda").manual_seed(seed)
            for aov in args.aovs:
                if multi_seed:
                    out_path = out_root / aov / f"seed_{seed:02d}" / img_path.name
                else:
                    out_path = out_root / aov / img_path.name
                if out_path.exists() and not args.overwrite:
                    continue
                gen = pipe(
                    prompt=PROMPTS[aov],
                    photo=photo,
                    num_inference_steps=args.steps,
                    height=nH,
                    width=nW,
                    generator=generator,
                    required_aovs=[aov],
                ).images[0][0]
                if (nH, nW) != (H, W):
                    gen = torchvision.transforms.Resize((H, W))(gen)
                gen.save(out_path)
            done_units += 1
            if done_units % 5 == 0 or done_units == total_units:
                elapsed = time.time() - t0
                eta = elapsed / done_units * (total_units - done_units)
                print(f"  img {i + 1}/{len(imgs)} seed {seed:02d}  "
                      f"unit {done_units}/{total_units}  "
                      f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    print(f"Done in {time.time() - t0:.0f}s. Output: {out_root}")


if __name__ == "__main__":
    main()
