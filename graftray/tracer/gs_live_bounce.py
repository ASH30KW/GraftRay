"""One bounce of indirect light, traced inside the fitting loop.

The baked `--gs-indirect` term is a per-Gaussian scalar irradiance computed
once, before the materials are optimised, and then held constant for every
step. That is inconsistent in two ways: the bounce carries no direction (a
single value stands in for the whole hemisphere), and the radiance it gathers
was produced by the *initial* materials, so as albedo moves the indirect term
no longer corresponds to it. IIF has neither problem — it samples the BRDF and
intersects afresh every iteration, terminating at the measured surface light
field.

This closes the second gap while keeping the cost bearable. Ray *geometry* is
frozen: directions are sampled once per Gaussian and traced once, since the
splats do not move during a material fit. Only the *radiance* carried along
those rays is re-gathered each time it is asked for, from the current
materials. So the bounce follows the optimisation without paying for a BVH
traversal per step.

    tracer = LiveBounce(xyz, quats, scales, opacity, normals, samples=16)
    gi = tracer.gather(src_rgb)          # (N,3), differentiable in src_rgb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graftray.tracer.gs_path_tracer_bvh import gaussian_aabbs  # noqa: E402

# real SH basis, bands 0-2
_C0 = 0.28209479177387814
_C1 = 0.4886025119029199
_C2 = (1.0925484305920792, 0.31539156525252005, 0.5462742152960396)


def _sh9(d: torch.Tensor) -> torch.Tensor:
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    return torch.stack([
        torch.full_like(x, _C0),
        -_C1 * y, _C1 * z, -_C1 * x,
        _C2[0] * x * y, -_C2[0] * y * z,
        _C2[1] * (3.0 * z * z - 1.0),
        -_C2[0] * x * z, _C2[2] * (x * x - y * y),
    ], dim=-1)


# Lambertian convolution coefficients per band (A_l), for irradiance from radiance SH
SH_A = [3.141593, 2.094395, 2.094395, 2.094395,
        0.785398, 0.785398, 0.785398, 0.785398, 0.785398]


def env_brdf_approx(NoV: torch.Tensor, rough: torch.Tensor):
    """Analytic fit of the split-sum environment BRDF LUT (Lazarov 2013).

    Returns (A, B) such that the specular integral is F0 * A + B. This is the
    DFG half of Karis' split-sum -- the piece that carries the GGX normal
    distribution, the Smith geometry term and the Fresnel weighting into an
    image-based read. The previous stand-in here was `Fresnel(NoV) *
    (1 - roughness)`, which has neither D nor G in it and is not energy
    conserving, so roughness had almost nothing to explain on the indirect
    channel.
    """
    c0 = torch.tensor([-1.0, -0.0275, -0.572, 0.022], device=NoV.device)
    c1 = torch.tensor([1.0, 0.0425, 1.04, -0.04], device=NoV.device)
    r = rough.unsqueeze(-1) * c0 + c1                              # (...,4)
    a004 = torch.minimum(r[..., 0] * r[..., 0],
                         torch.exp2(-9.28 * NoV.squeeze(-1))) * r[..., 0] + r[..., 1]
    A = -1.04 * a004 + r[..., 2]
    B = 1.04 * a004 + r[..., 3]
    return A.unsqueeze(-1), B.unsqueeze(-1)


def shade_indirect_sh(sh: torch.Tensor, n: torch.Tensor, v: torch.Tensor,
                      albedo: torch.Tensor, metallic: torch.Tensor,
                      roughness: torch.Tensor) -> torch.Tensor:
    """Cook-Torrance indirect from a per-Gaussian SH-L2 radiance probe.

    Split-sum, the same factorisation UE4 and IIF use:

        L_spec = PrefilteredRadiance(reflect(v, n), roughness) * (F0 * A + B)

    Two things the scalar `indirect * albedo * (1 - metallic)` bake cannot do
    and this can:
      * a metal gets indirect light at all (the old factor zeroed it exactly),
      * roughness changes the indirect appearance, so it has something to fit.

    Prefiltering: an SH-L2 probe is convolved with a Gaussian lobe of angular
    width sigma ~ alpha = roughness^2, which damps band l by
    exp(-l(l+1) sigma^2 / 2). A mirror reads the raw band-2 probe; a fully rough
    surface collapses to the DC term, which is what a very wide lobe integrates
    to. L2 cannot represent a sharp lobe, so this is only honest for the rough
    dielectrics that dominate an indoor scene -- which is what it is used on.

    Energy: the diffuse half is weighted by (1 - specular energy), so the two
    lobes share the incoming light instead of both taking all of it.
    """
    A_l = torch.tensor(SH_A, dtype=torch.float32, device=sh.device).view(1, 9, 1)
    Yn = _sh9(n).unsqueeze(-1)                                    # (N,9,1)
    irr = (A_l * sh * Yn).sum(dim=1).clamp_min(0)                 # (N,3)

    NoV = (n * v).sum(-1, keepdim=True).clamp_min(1e-4)
    refl = 2.0 * NoV * n - v
    refl = refl / refl.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # roughness-dependent band damping = lobe prefilter
    sig2 = (roughness.clamp(0.02, 1.0) ** 2).pow(2).unsqueeze(-1)  # alpha^2, (N,1)
    l_idx = torch.tensor([0., 1., 1., 1., 2., 2., 2., 2., 2.],
                         device=sh.device).view(1, 9, 1)
    damp = torch.exp(-l_idx * (l_idx + 1.0) * sig2.unsqueeze(1) * 0.5)   # (N,9,1)
    L_refl = ((sh * damp) * _sh9(refl).unsqueeze(-1)).sum(dim=1).clamp_min(0)

    m = metallic.unsqueeze(-1)
    F0 = 0.04 * (1.0 - m) + albedo * m
    A, B = env_brdf_approx(NoV, roughness.clamp(0.02, 1.0))
    spec = L_refl * (F0 * A + B)

    kD = (1.0 - (F0 * A + B).clamp(0.0, 1.0)) * (1.0 - m)
    diffuse = irr / math.pi * albedo * kD
    return diffuse + spec


@wp.kernel
def hit_index_kernel(
    bvh_id: wp.uint64,
    xyz: wp.array(dtype=wp.vec3),
    scales: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32),
    normals: wp.array(dtype=wp.vec3),
    recv_idx: wp.array(dtype=wp.int32),
    n_samples: wp.int32,
    seed: wp.int32,
    hit_alpha_thresh: wp.float32,
    out_hit: wp.array(dtype=wp.int32),
    out_cos: wp.array(dtype=wp.float32),
    out_dir: wp.array(dtype=wp.vec3),
):
    """Cosine-sample the receiver hemisphere and record which Gaussian is hit.

    Only the index is returned; the radiance lookup happens in torch so it stays
    differentiable with respect to the materials being fitted.
    """
    tid = wp.tid()
    recv_i = tid / n_samples
    gi = recv_idx[recv_i]
    rng = wp.rand_init(seed, tid)

    n = normals[gi]
    s_avg = (scales[gi][0] + scales[gi][1] + scales[gi][2]) / 3.0
    o = xyz[gi] + n * (s_avg * 2.0)

    u0 = wp.randf(rng)
    u1 = wp.randf(rng)
    r = wp.sqrt(u0)
    phi = 2.0 * 3.14159265358979 * u1
    lx = r * wp.cos(phi)
    ly = r * wp.sin(phi)
    lz = wp.sqrt(wp.max(0.0, 1.0 - u0))

    helper = wp.vec3(0.0, 1.0, 0.0)
    if wp.abs(n[1]) > 0.9:
        helper = wp.vec3(1.0, 0.0, 0.0)
    t_vec = wp.normalize(wp.cross(n, helper))
    b_vec = wp.cross(n, t_vec)
    d = wp.normalize(t_vec * lx + b_vec * ly + n * lz)

    query = wp.bvh_query_ray(bvh_id, o, d)
    best_t = wp.float32(1.0e30)
    best_i = wp.int32(-1)
    cand = wp.int32(-1)
    while wp.bvh_query_next(query, cand):
        if cand == gi:
            continue
        c = xyz[cand]
        t = wp.dot(c - o, d)
        if t <= 1.0e-4 or t >= best_t:
            continue
        closest = o + d * t
        perp = wp.length(c - closest)
        sc = scales[cand]
        sc_avg = (sc[0] + sc[1] + sc[2]) / 3.0
        if perp >= sc_avg * 2.5:
            continue
        fall = wp.exp(-(perp / wp.max(sc_avg, 1.0e-6))
                      * (perp / wp.max(sc_avg, 1.0e-6)) * 0.5)
        if fall * opacities[cand] < hit_alpha_thresh:
            continue
        best_t = t
        best_i = cand

    out_hit[tid] = best_i
    out_cos[tid] = lz          # cosine weight, already the sampling pdf
    out_dir[tid] = d           # kept so the gather can also project to SH


class LiveBounce:
    """Frozen bounce geometry, radiance re-gathered from current materials."""

    def __init__(self, xyz, quats, scales, opacity, normals, samples=16,
                 hit_alpha_thresh=0.05, seed=0, device="cuda:0", chunk=400_000):
        wp.init()
        self.N = len(xyz)
        self.S = int(samples)
        self.device = device
        self._chunk = int(chunk)
        self._thresh = float(hit_alpha_thresh)

        lo, up = gaussian_aabbs(xyz, quats, scales, sigma=3.0)
        bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device=device),
                     wp.array(up, dtype=wp.vec3, device=device))
        xyz_wp = wp.array(xyz.astype(np.float32), dtype=wp.vec3, device=device)
        sc_wp = wp.array(scales.astype(np.float32), dtype=wp.vec3, device=device)
        op_wp = wp.array(opacity.astype(np.float32).reshape(-1), dtype=wp.float32,
                         device=device)
        nrm = normals.astype(np.float32)
        nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-8)
        nrm_wp = wp.array(np.ascontiguousarray(nrm), dtype=wp.vec3, device=device)
        self._wp = (bvh, xyz_wp, sc_wp, op_wp, nrm_wp)
        self.retrace(seed=seed, verbose=True)

    def retrace(self, seed=0, verbose=False):
        """Re-sample the bounce directions and re-trace, keeping the materials.

        Used between EM rounds: the geometry is constant within a round, but a
        fresh seed both decorrelates the estimate and re-couples the transport
        to the materials fitted so far."""
        bvh, xyz_wp, sc_wp, op_wp, nrm_wp = self._wp
        device, chunk = self.device, self._chunk

        hits = torch.empty(self.N * self.S, dtype=torch.int32, device="cuda")
        dirs = torch.empty(self.N * self.S, 3, dtype=torch.float32, device="cuda")
        for s in range(0, self.N, chunk):
            e = min(s + chunk, self.N)
            idx = torch.arange(s, e, dtype=torch.int32, device="cuda").contiguous()
            n_out = (e - s) * self.S
            h = torch.empty(n_out, dtype=torch.int32, device="cuda")
            c = torch.empty(n_out, dtype=torch.float32, device="cuda")
            dd = torch.empty(n_out, 3, dtype=torch.float32, device="cuda")
            wp.launch(hit_index_kernel, dim=n_out,
                      inputs=[bvh.id, xyz_wp, sc_wp, op_wp, nrm_wp,
                              wp.from_torch(idx, dtype=wp.int32),
                              self.S, int(seed) + s, self._thresh,
                              wp.from_torch(h, dtype=wp.int32),
                              wp.from_torch(c, dtype=wp.float32),
                              wp.from_torch(dd, dtype=wp.vec3)],
                      device=device)
            wp.synchronize_device(device)
            hits[s * self.S:e * self.S] = h
            dirs[s * self.S:e * self.S] = dd

        self.hit = hits.long().view(self.N, self.S)
        self.valid = self.hit >= 0
        self.hit_c = self.hit.clamp(min=0)
        self.dirs = dirs.view(self.N, self.S, 3)

        # SH-L2 basis of every bounce direction, precomputed once. Projecting the
        # gathered radiance onto it turns the bounce into a directional probe, so
        # the indirect term can carry a specular lobe instead of only a Lambert
        # one -- the piece the scalar bake structurally cannot represent.
        self.Y = _sh9(self.dirs.reshape(-1, 3)).view(self.N, self.S, 9)

        if verbose:
            cover = float(self.valid.any(dim=1).float().mean()) * 100.0
            print(f"LiveBounce: {self.N:,} receivers x {self.S} rays, "
                  f"{float(self.valid.float().mean())*100:.1f}% of rays hit, "
                  f"{cover:.1f}% of gaussians see something")

    def gather(self, src_rgb: torch.Tensor) -> torch.Tensor:
        """Mean radiance over the receiver hemisphere, given current source colours.

        Cosine sampling already carries the cosine/pi weight, so the estimator is
        the plain mean over samples — misses contribute zero (no environment).
        """
        vals = src_rgb[self.hit_c]                       # (N, S, 3)
        vals = vals * self.valid.unsqueeze(-1)
        return vals.mean(dim=1)

    def gather_multi(self, src_rgb: torch.Tensor, reflect_rgb: torch.Tensor,
                     depth: int = 2) -> torch.Tensor:
        """Multi-bounce incoming radiance by iterating the SAME transport operator.

        gather() is a linear operator G: outgoing-radiance field -> mean incoming
        radiance per receiver. One bounce is G(src). The measured failure of the
        single bounce on this scene is the ceiling: its light is sun -> floor ->
        ceiling, i.e. structurally SECOND bounce, and a global scale cannot
        manufacture that spatial distribution (54% of the holdout views look at
        the ceiling; they are the 2.6 dB collapses).

        Radiosity fixed point with frozen ray geometry:
            I_1 = G(src)
            I_k = G(src + reflect * I_{k-1})
        where reflect = albedo*(1-metal): a hit Gaussian re-emits its diffusely
        reflected incoming on top of its direct radiance. Each extra bounce is
        ONE extra gather -- no new rays, no new memory. Interior bounces are
        Lambert (metallic is capped at 0.05 here; the receiver's Cook-Torrance
        read happens in shade_indirect_sh on the FINAL field).

        Returns the last-bounce SOURCE field (src + reflect * I_{depth-1}), so
        callers can feed it to gather()/gather_sh() for the receiver read.
        """
        if depth <= 1:
            return src_rgb
        I = self.gather(src_rgb)
        for _ in range(depth - 2):
            I = self.gather(src_rgb + reflect_rgb * I)
        return src_rgb + reflect_rgb * I

    def gather_sh(self, src_rgb: torch.Tensor) -> torch.Tensor:
        """Project the same bounce onto SH-L2: (N, 9, 3) radiance coefficients.

        Cosine-weighted samples are divided by their pdf (cos/pi) so the estimate
        is of radiance rather than irradiance, which is what a reflection-lobe
        lookup needs.
        """
        vals = src_rgb[self.hit_c] * self.valid.unsqueeze(-1)        # (N,S,3)
        w = math.pi / max(self.S, 1)
        return torch.einsum("nsk,nsc->nkc", self.Y, vals) * w
