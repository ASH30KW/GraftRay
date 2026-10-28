"""Train per-Gaussian PBR (albedo, roughness, metallic) on a frozen 3DGS .ply.

This is GS-IR-lite: we keep the geometry from the trained .ply, attach three
new learnable features to every Gaussian, and fit them so that the analytic
shading (Cook-Torrance against a fixed SH-L2 envmap) reproduces the
rendered multi-view dataset.

Light source: SH-L2 projection of a cubemap rendered from the scene center.
We use SH-L2 for both diffuse and a cheap ambient-specular term — the
environment is genuinely just blurry indirect light from a captured room,
so a 9-coef approximation captures most of what matters, and it keeps the
shader differentiable + fast without prefiltering.

What we LEARN per Gaussian (N total):
    albedo:    (N, 3)  base color
    log_rough: (N,)    log roughness (sigmoid'd back to (0, 1))
    logit_met: (N,)    logit metallic (sigmoid'd back to (0, 1))

What stays FROZEN: positions, scales, quats, opacity. (Geometry is solved.)

Inputs:
    --ply       trained 3DGS .ply
    --dataset   dir with transforms_train.json + train/r_*.png
    --out       output dir (default: outputs/pbr/<scene>/)
    --iters     training iterations (default 2000)
    --batch     views per iter (default 1 — one image / step)

Outputs:
    <out>/pbr.npz                    per-Gaussian albedo/roughness/metallic
    <out>/envmap_sh.npy              (9, 3) SH-L2 light coefs (kept fixed)
    <out>/preview/iter_*.png         side-by-side renders during training
    <out>/loss.csv                   loss log

Run:
    python -m graftray.tracer.train_pbr_gsplat \
        --ply inputs/rooms/ply/Modern_Minimalist_Living_Room.ply \
        --dataset inputs/rooms/relightable_datasets/Modern_Minimalist_Living_Room
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat.rendering import rasterization

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(__import__("graftray.paths", fromlist=["paths"]).SRC))   # repo root
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat, look_at_view, FACE_CAMS
from graftray.legacy.bake_irradiance_volume import (
    sh_l2_basis, COS_A, build_face_sh_weights, render_probes_batched,
    project_to_sh, FACE_RES,
)

DEVICE = "cuda"
PI = math.pi


# ---------- envmap (fixed) ----------

def bake_envmap_sh(xyz, quats, scales, opacity, colors_sh, sh_degree, eye):
    """Render a cubemap from `eye`, project to L2 SH irradiance coefs."""
    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)
    colors_t = torch.from_numpy(colors_sh).to(DEVICE)
    faces_order = list(FACE_CAMS.keys())
    eyes = np.asarray(eye, dtype=np.float32)[None]
    rendered = render_probes_batched(faces_order, eyes,
                                     means_t, quats_t, scales_t, opa_t, colors_t,
                                     sh_degree)
    weights = build_face_sh_weights()
    sh = project_to_sh(rendered, weights, faces_order)[0]  # (9, 3)
    return sh.astype(np.float32)


# ---------- per-Gaussian geometry helpers ----------

def quat_to_R(q: torch.Tensor) -> torch.Tensor:
    """(N, 4) wxyz quaternion → (N, 3, 3) rotation matrix."""
    w, x, y, z = q.unbind(-1)
    R = torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], dim=-2)
    return R


def gaussian_normals(quats: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Per-Gaussian world-space normal: rotated unit vector along smallest scale.

    3DGS disk-normal heuristic — works because anisotropic Gaussians flatten
    along their smallest axis, so that axis approximates the surface normal.
    """
    R = quat_to_R(quats)                                  # (N, 3, 3)
    min_axis = scales.argmin(dim=-1)                      # (N,)
    cols = R[torch.arange(R.shape[0], device=R.device), :, min_axis]  # (N, 3)
    return cols / cols.norm(dim=-1, keepdim=True).clamp_min(1e-8)


# ---------- SH evaluation (torch) ----------

def sh_l2_eval_torch(d: torch.Tensor, sh_coefs: torch.Tensor) -> torch.Tensor:
    """Eval (9, 3) SH at directions d of shape (..., 3). Returns (..., 3)."""
    x, y, z = d.unbind(-1)
    ones = torch.ones_like(x)
    B = torch.stack([
        0.282095 * ones,
        0.488603 * y,
        0.488603 * z,
        0.488603 * x,
        1.092548 * x * y,
        1.092548 * y * z,
        0.315392 * (3 * z * z - 1),
        1.092548 * x * z,
        0.546274 * (x * x - y * y),
    ], dim=-1)                                            # (..., 9)
    return torch.einsum('...k,kc->...c', B, sh_coefs).clamp_min(0.0)


# ---------- shading ----------

def shade_per_gaussian(positions, normals, albedo, roughness, metallic,
                       cam_pos, env_sh):
    """Cook-Torrance-ish shading at the Gaussian centers for ONE camera view.

    All inputs are torch tensors. Returns (N, 3) shaded color per Gaussian.
    See module docstring — diffuse uses SH-L2(N), ambient specular uses
    SH-L2(R) modulated by (1 - roughness) and Schlick Fresnel. Cheap, but
    differentiable and enough signal to disentangle albedo/roughness/metallic.
    """
    V = cam_pos[None] - positions
    V = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-8)        # (N, 3)
    NoV = (normals * V).sum(dim=-1, keepdim=True)               # (N, 1)
    # Flip the disk-normal sign per Gaussian so it faces this camera. We don't
    # know the "outward" side of a Gaussian disk a priori; this picks the side
    # consistent with the view and is the standard trick in GS-IR / 2DGS.
    N = torch.where(NoV < 0, -normals, normals)
    NoV = NoV.abs().clamp_min(1e-4)

    # Reflection direction (V coming from surface to camera; R goes from
    # surface to env in the mirror direction).
    R = 2.0 * NoV * N - V                                       # (N, 3)
    R = R / R.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    diff_irr = sh_l2_eval_torch(N, env_sh) / PI                 # Lambertian
    spec_irr = sh_l2_eval_torch(R, env_sh)

    F0 = 0.04 * (1 - metallic).unsqueeze(-1) + albedo * metallic.unsqueeze(-1)
    fresnel = F0 + (1 - F0) * (1 - NoV).pow(5)                  # Schlick
    diffuse = albedo * (1 - metallic.unsqueeze(-1)) * diff_irr
    specular = fresnel * spec_irr * (1 - roughness.unsqueeze(-1))
    return (diffuse + specular).clamp_min(0.0)


# ---------- dataset ----------

class ViewDataset:
    """transforms.json (NeRF-Synthetic style) → camera pos + viewmat + image."""

    def __init__(self, transforms_path: Path):
        with open(transforms_path) as f:
            meta = json.load(f)
        self.root = transforms_path.parent
        self.fx = meta["fl_x"]; self.fy = meta["fl_y"]
        self.cx = meta["cx"]; self.cy = meta["cy"]
        self.w = meta["w"]; self.h = meta["h"]
        self.frames = meta["frames"]
        # Pre-load images (small dataset, fits in memory)
        self.imgs = []
        self.c2w = []
        for fr in self.frames:
            img_path = self.root / (fr["file_path"] + ".png")
            im = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
            self.imgs.append(im)
            self.c2w.append(np.asarray(fr["transform_matrix"], dtype=np.float32))
        self.imgs = np.stack(self.imgs)                         # (V, H, W, 3)
        self.c2w = np.stack(self.c2w)                           # (V, 4, 4), OpenGL c2w

    def __len__(self):
        return len(self.frames)

    def view(self, i):
        """Return (image torch (H,W,3), w2c torch (4,4), cam_pos torch (3,))."""
        # OpenGL c2w → OpenCV w2c: flip camera Y/Z back, then invert.
        flip = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
        c2w_cv = (self.c2w[i] @ flip).astype(np.float32)
        w2c = np.linalg.inv(c2w_cv).astype(np.float32)
        cam_pos = c2w_cv[:3, 3]
        return (torch.from_numpy(self.imgs[i]).to(DEVICE),
                torch.from_numpy(w2c).to(DEVICE),
                torch.from_numpy(cam_pos).to(DEVICE))


# ---------- training ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--dataset", required=True, help="Dataset dir with transforms_train.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--lr-albedo", type=float, default=1e-2)
    ap.add_argument("--lr-rough", type=float, default=5e-3)
    ap.add_argument("--lr-metal", type=float, default=5e-3)
    ap.add_argument("--preview-every", type=int, default=200)
    args = ap.parse_args()

    ply_path = Path(args.ply)
    dataset_dir = Path(args.dataset)
    out_dir = Path(args.out) if args.out else (__import__("graftray.paths", fromlist=["paths"]).SRC / "outputs" / "pbr" / ply_path.stem)
    (out_dir / "preview").mkdir(parents=True, exist_ok=True)

    # ---- load geometry ----
    xyz, quats, scales, opacity, colors_sh, sh_degree = load_ply_gsplat(ply_path)
    n = xyz.shape[0]

    # ---- bake fixed envmap (SH-L2 of scene-center cubemap) ----
    bbox_lo = np.percentile(xyz[opacity > 0.1], 5, axis=0)
    bbox_hi = np.percentile(xyz[opacity > 0.1], 95, axis=0)
    center = (bbox_lo + bbox_hi) * 0.5
    print(f"Baking envmap at scene center {center} ...")
    env_sh_np = bake_envmap_sh(xyz, quats, scales, opacity, colors_sh, sh_degree, center)
    np.save(out_dir / "envmap_sh.npy", env_sh_np)
    env_sh = torch.from_numpy(env_sh_np).to(DEVICE)             # (9, 3)
    print(f"  envmap SH norm per channel: {env_sh.norm(dim=0).tolist()}")

    # ---- to torch (geometry frozen) ----
    means_t = torch.from_numpy(xyz).to(DEVICE)
    quats_t = torch.from_numpy(quats).to(DEVICE)
    scales_t = torch.from_numpy(scales).to(DEVICE)
    opa_t = torch.from_numpy(opacity).to(DEVICE)
    normals = gaussian_normals(quats_t, scales_t)               # (N, 3)

    # ---- learnable PBR params ----
    # Init albedo from the SH degree-0 color (gamma-corrected), so the first
    # forward already looks roughly right and training converges faster.
    SH_C0 = 0.282095
    init_albedo = (colors_sh[:, 0, :] * SH_C0 + 0.5).clip(1e-3, 1.0)
    init_albedo = np.power(init_albedo, 2.2).astype(np.float32)   # sRGB → linear
    albedo = torch.nn.Parameter(torch.from_numpy(init_albedo).to(DEVICE))
    log_roughness = torch.nn.Parameter(torch.full((n,), math.log(0.5), device=DEVICE))
    logit_metallic = torch.nn.Parameter(torch.full((n,), -3.0, device=DEVICE))  # sigmoid(-3)=0.047

    opt = torch.optim.Adam([
        {"params": [albedo],         "lr": args.lr_albedo},
        {"params": [log_roughness],  "lr": args.lr_rough},
        {"params": [logit_metallic], "lr": args.lr_metal},
    ])

    # ---- dataset ----
    ds = ViewDataset(dataset_dir / "transforms_train.json")
    print(f"Loaded {len(ds)} training views, {ds.h}x{ds.w}")

    # ---- train ----
    loss_log = []
    t0 = time.time()
    for it in range(args.iters):
        idx = int(torch.randint(len(ds), ()).item())
        gt_img, w2c, cam_pos = ds.view(idx)
        rough = torch.sigmoid(log_roughness).clamp(0.04, 1.0)
        metal = torch.sigmoid(logit_metallic).clamp(0.0, 1.0)
        shaded = shade_per_gaussian(means_t, normals,
                                    albedo.clamp(0.0, 1.0), rough, metal,
                                    cam_pos, env_sh)            # (N, 3)
        K = torch.tensor([[ds.fx, 0, ds.cx], [0, ds.fy, ds.cy], [0, 0, 1]],
                         dtype=torch.float32, device=DEVICE).unsqueeze(0)
        rgb, _, _ = rasterization(
            means=means_t, quats=quats_t, scales=scales_t, opacities=opa_t,
            colors=shaded, viewmats=w2c.unsqueeze(0), Ks=K,
            width=ds.w, height=ds.h, sh_degree=None, near_plane=0.01,
            render_mode="RGB",
        )                                                       # (1, H, W, 3)
        pred = rgb[0].clamp(0, 1)
        loss = F.l1_loss(pred, gt_img)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        loss_log.append((it, loss.item()))

        if (it + 1) % 50 == 0 or it == 0:
            dt = time.time() - t0
            print(f"  iter {it + 1:5d}/{args.iters}  loss {loss.item():.4f}  "
                  f"({(it + 1) / dt:.1f} it/s)")

        if (it + 1) % args.preview_every == 0 or it + 1 == args.iters:
            side = torch.cat([gt_img, pred], dim=1).cpu().detach().numpy()
            Image.fromarray((side * 255).clip(0, 255).astype(np.uint8)).save(
                out_dir / "preview" / f"iter_{it + 1:05d}_v{idx:03d}.png")

    # ---- save ----
    np.savez_compressed(out_dir / "pbr.npz",
                        albedo=albedo.detach().cpu().numpy().clip(0, 1),
                        roughness=torch.sigmoid(log_roughness).detach().cpu().numpy(),
                        metallic=torch.sigmoid(logit_metallic).detach().cpu().numpy(),
                        normals=normals.detach().cpu().numpy())
    with open(out_dir / "loss.csv", "w") as f:
        f.write("iter,loss\n")
        for it, l in loss_log:
            f.write(f"{it},{l}\n")
    print(f"Done. Saved PBR params to {out_dir / 'pbr.npz'}")


if __name__ == "__main__":
    main()
