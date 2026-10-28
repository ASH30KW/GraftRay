"""Materials as a hash-grid field over world position, IIF's representation.

Our materials are a per-Gaussian table: 2M independent rows, one per splat.
Nothing ties neighbours together, so the optimiser is free to give every
Gaussian on a flat white ceiling its own value — which is exactly what it did,
absorbing the shading cache's Monte-Carlo noise as coloured speckle and costing
about 2 dB.

IIF stores materials as a function of position instead. Two Gaussians a
centimetre apart hash into the same grid cells, so moving one moves its
neighbourhood with it: smoothness is not a penalty added to the loss, it is
something the representation cannot violate. Baking that field to per-Gaussian
values (as `field_to_gaussians.py` does) keeps the numbers and throws the
constraint away — the constraint is the part that prevents the overfit.

Same architecture as IIF's ProbabilisticBRDF (32-level HashGrid, 2 features
per level, 19-bit table, FullyFusedMLP 64x2), queried at the Gaussian centres
each step so the gradient reaches the grid.

    brdf = HashGridBRDF(bbox_min, bbox_max)
    brdf.warm_start(means, albedo0, rough0, metal0)   # match a given init
    albedo, roughness, metallic = brdf(means)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class HashGridBRDF(nn.Module):
    """Per-position albedo / roughness / metallic on a tiny-cuda-nn hash grid."""

    def __init__(self, voxel_min: float, voxel_max: float, n_levels: int = 32,
                 log2_hashmap_size: int = 19, base_resolution: int = 16,
                 per_level_scale: float = 1.3, n_neurons: int = 64,
                 n_hidden_layers: int = 2):
        super().__init__()
        import tinycudann as tcnn
        self.mlp = tcnn.NetworkWithInputEncoding(
            n_input_dims=3, n_output_dims=5,
            encoding_config={
                "otype": "HashGrid",
                "n_levels": n_levels,
                "n_features_per_level": 2,
                "log2_hashmap_size": log2_hashmap_size,
                "base_resolution": base_resolution,
                "per_level_scale": per_level_scale,
            },
            network_config={
                "otype": "FullyFusedMLP",
                "activation": "ReLU",
                "output_activation": "None",
                "n_neurons": n_neurons,
                "n_hidden_layers": n_hidden_layers,
            })
        self.register_buffer("voxel_min", torch.tensor(float(voxel_min)))
        self.register_buffer("voxel_max", torch.tensor(float(voxel_max)))

    def forward(self, position: torch.Tensor, chunk: int = 0):
        """(B,3) world positions -> albedo (B,3), roughness (B,), metallic (B,).

        tiny-cuda-nn keeps a fused activation buffer per call, so querying all
        2M splats at once needs more memory than the fit has left. `chunk`
        splits the query; autograd still stitches the pieces into one graph, so
        the gradient reaching the grid is unchanged.
        """
        p = (position - self.voxel_min) / (self.voxel_max - self.voxel_min)
        p = p * 2 - 1
        if chunk and len(p) > chunk:
            m = torch.cat([self.mlp(p[i:i + chunk]).sigmoid().float()
                           for i in range(0, len(p), chunk)], dim=0)
        else:
            m = self.mlp(p).sigmoid().float()
        return m[..., :3], m[..., 3] * 0.98 + 0.02, m[..., 4]

    @torch.no_grad()
    def _targets(self, albedo, roughness, metallic):
        eps = 1e-4
        inv = lambda x: torch.log(x.clamp(eps, 1 - eps) / (1 - x.clamp(eps, 1 - eps)))
        return torch.cat([inv(albedo.clamp(0, 1)),
                          inv(((roughness.clamp(0.02, 1.0) - 0.02) / 0.98)).unsqueeze(-1),
                          inv(metallic.clamp(0, 1)).unsqueeze(-1)], dim=-1)

    def warm_start(self, means: torch.Tensor, albedo, roughness, metallic,
                   iters: int = 400, batch: int = 262144, lr: float = 1e-2,
                   verbose: bool = True):
        """Fit the grid to a per-Gaussian init so both start from the same place.

        Without this the field starts at sigmoid(random) and the comparison
        against the table-based runs would be measuring the initialisation, not
        the representation. Note the fit is deliberately imperfect: the grid
        cannot reproduce per-Gaussian noise, and that gap IS the prior.
        """
        p = (means - self.voxel_min) / (self.voxel_max - self.voxel_min)
        tgt = self._targets(albedo, roughness, metallic)
        opt = torch.optim.Adam(self.mlp.parameters(), lr=lr)
        N = len(means)
        for it in range(iters):
            idx = torch.randint(0, N, (batch,), device=means.device)
            pred = self.mlp(p[idx] * 2 - 1).float()
            loss = torch.nn.functional.mse_loss(pred, tgt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            if verbose and (it + 1) % 100 == 0:
                print(f"  warm-start {it+1}/{iters}  logit-mse {loss.item():.5f}")
        if verbose:
            with torch.no_grad():
                a, r, m = self(means[:200000])
                print(f"  warm-start done: albedo {a.mean(0).cpu().numpy().round(3)} "
                      f"(target {albedo[:200000].mean(0).cpu().numpy().round(3)}), "
                      f"rough {r.mean():.3f} (target {roughness[:200000].mean():.3f})")
        return self


def scene_bbox(xyz: np.ndarray, pad: float = 0.05):
    """Cubic bbox with a little padding, matching IIF's single-scalar convention."""
    lo, hi = float(xyz.min()), float(xyz.max())
    s = (hi - lo) * pad
    return lo - s, hi + s
