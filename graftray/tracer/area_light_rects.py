"""Free rectangular area lights — the 11 numbers per light we optimise.

One `FreeRectLights` holds W independent rectangular emitters. Each rectangle
carries exactly four learnable quantities, and nothing else:

    c        centre, world metres                                   (3)
    R        orientation, axis-angle DELTA from the grounded frame   (3)
    (su, sv) half-extents, stored as log                             (2)
    L_e      radiance, linear RGB, stored as log                     (3)
                                                                    ----
                                                                     11

Why these four and not more
---------------------------
The rectangle's *frame* is initialised from a grounded plane (VLM window
detection, or a PCA of the emitter Gaussians), so R is a small correction to a
known orientation rather than a free rotation searched from scratch — that is
what keeps 3 numbers well behaved instead of the 6 you get from two free
in-plane vectors (which carry only 2 useful degrees of freedom and are
degenerate under roll about the normal).

L_e is a RADIANCE, not a total intensity. The Monte-Carlo weight carries the
area A = 4*su*sv, so a sample's contribution is

    I_sample = L_e * A / m          (m = samples drawn on that rectangle)

which means growing a rectangle really does send more power into the room —
the physically correct coupling between size and brightness. Parameterising by
total intensity instead would make size affect only the penumbra, and the fit
would have no reason to get it right.

What is deliberately NOT in here
--------------------------------
Materials, camera response, indirect-light gain and shadow visibility all live
outside this class. Visibility in particular is precomputed per sample point
and refreshed periodically rather than differentiated, so it does not appear as
a parameter.

The degeneracy to watch
-----------------------
For a rectangle seen from far away only the product L_e * A is observable —
size alone shows up in the penumbra, which our lagged shadow rows barely see.
`clamp_()` therefore bounds both the centre displacement and the half-extents;
without those bounds the area collapses while the radiance climbs.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def rodrigues(rv: torch.Tensor) -> torch.Tensor:
    """(W,3) axis-angle -> (W,3,3) rotation matrices.

    theta is built as sqrt(sum(rv^2) + eps) rather than `rv.norm()`: the norm's
    gradient at rv = 0 is NaN, and `rot` IS initialised at exactly zero, so the
    very first backward pass would poison every light parameter.
    """
    th = (rv * rv).sum(dim=1, keepdim=True).add(1e-12).sqrt()          # (W,1)
    k = rv / th
    O = torch.zeros_like(th)
    K = torch.stack([
        torch.cat([O, -k[:, 2:3], k[:, 1:2]], dim=1),
        torch.cat([k[:, 2:3], O, -k[:, 0:1]], dim=1),
        torch.cat([-k[:, 1:2], k[:, 0:1], O], dim=1)], dim=1)          # (W,3,3)
    th_ = th.unsqueeze(-1)
    I3 = torch.eye(3, device=rv.device, dtype=rv.dtype).expand_as(K)
    return I3 + th_.sin() * K + (1 - th_.cos()) * (K @ K)


def orthonormal_frame(u, v, n):
    """Gram-Schmidt (u, v) into an orthonormal [u, v, n] with n facing as given.

    The grounded planes arrive from a VLM detection or a PCA, so u and v are
    only approximately orthogonal and n only approximately their cross product.
    """
    u = u / (np.linalg.norm(u) + 1e-9)
    v = v - float(np.dot(v, u)) * u
    v = v / (np.linalg.norm(v) + 1e-9)
    n_uv = np.cross(u, v)
    if float(np.dot(n_uv, n)) < 0:          # keep the normal pointing into the room
        v, n_uv = -v, -n_uv
    return np.stack([u, v, n_uv]).astype(np.float32)


class FreeRectLights:
    """W rectangular area lights, 11 learnable numbers each.

    Args:
        windows: list of (centre, normal, u, v, half_size) as the portal branch
            builds them — grounded planes, numpy, world space.
        init_power: total intensity the whole set starts at; split into a
            radiance via L_e = init_power / sum(A_k).
        c_range: metres each centre may drift from its grounded init.
        hs_range: each half-extent is bounded to [init/hs_range, init*hs_range].
    """

    def __init__(self, windows, init_power, device, c_range=0.5, hs_range=2.0):
        self.W = len(windows)
        self.device = device
        self.c_range, self.hs_range = c_range, hs_range

        frames0 = [orthonormal_frame(u, v, n) for (_, n, u, v, _) in windows]
        self.frame0 = torch.tensor(np.stack(frames0), dtype=torch.float32,
                                   device=device)                      # (W,3,3)

        c0 = np.stack([w[0] for w in windows]).astype(np.float32)       # (W,3)
        hs0 = np.stack([np.asarray(w[4], np.float32) for w in windows])  # (W,2)
        area0 = float((4.0 * hs0[:, 0] * hs0[:, 1]).sum())
        Le0 = (init_power / area0) * np.array([1.0, 0.95, 0.85], np.float32)

        def P(x):
            return torch.nn.Parameter(torch.tensor(x, dtype=torch.float32,
                                                   device=device))

        self.params = {
            "c":     P(c0),                                    # (W,3) metres
            "rot":   P(np.zeros((self.W, 3), np.float32)),      # (W,3) axis-angle
            "loghs": P(np.log(np.clip(hs0, 1e-2, None))),       # (W,2) log metres
            "logLe": P(np.log(np.tile(Le0, (self.W, 1)))),      # (W,3) log radiance
        }
        # bounds, captured from the init (see the degeneracy note in the module
        # docstring). Kept as tensors so clamp_ is a single fused op.
        self._c_lo = self.params["c"].detach().clone() - c_range
        self._c_hi = self.params["c"].detach().clone() + c_range
        self._hs_lo = self.params["loghs"].detach().clone() - math.log(hs_range)
        self._hs_hi = self.params["loghs"].detach().clone() + math.log(hs_range)

    # ---- the model ------------------------------------------------------

    def frames(self):
        """(W,3,3); row k of light w is that light's current [u, v, n]."""
        R = rodrigues(self.params["rot"])
        return (R[:, None] @ self.frame0[:, :, :, None]).squeeze(-1)

    def half_sizes(self):
        """(W,2) half-extents (su, sv) in metres."""
        return self.params["loghs"].exp()

    def areas(self):
        """(W,) rectangle areas A_k = 4 * su * sv."""
        return 4.0 * self.half_sizes().prod(dim=1)

    def area_total(self):
        return self.areas().sum()

    def radiances(self):
        """(W,3) linear RGB radiance L_e."""
        return self.params["logLe"].exp()

    def intensities(self):
        """(W,3) total emitted intensity per rectangle, L_e * A."""
        return self.radiances() * self.areas().unsqueeze(1)

    def geom(self, ab):
        """Place a fixed local sample grid on every rectangle.

        Args:
            ab: (S,2) sample coordinates in [-1, 1]^2, shared by all lights.
        Returns:
            pts: (W*S, 3) world sample points, light-major.
            nrm: (W*S, 3) the emitting rectangle's normal at each sample.
        """
        F = self.frames()
        hs = self.half_sizes()
        pts = (self.params["c"][:, None, :]
               + ab[None, :, 0:1] * hs[:, None, 0:1] * F[:, None, 0, :]
               + ab[None, :, 1:2] * hs[:, None, 1:2] * F[:, None, 1, :]
               ).reshape(-1, 3)
        nrm = F[:, None, 2, :].expand(self.W, ab.shape[0], 3).reshape(-1, 3)
        return pts, nrm.contiguous()

    def sample_intensity(self, sel, n_ab):
        """(m,3) per-sample intensity for m sample indices drawn from geom().

        The per-rectangle area estimator is

            sum_k  A_k / m_k  *  sum_{i in k} L_e,k

        so a sample landing on light k is worth L_e,k * A_k / m_k, where m_k
        counts how many of the m drawn samples landed on that light. A_k stays
        differentiable, which is what couples size to emitted power.
        """
        wi = torch.div(sel, n_ab, rounding_mode="floor")
        m_k = torch.bincount(wi, minlength=self.W).clamp_min(1).float()
        return (self.radiances() * (self.areas() / m_k).unsqueeze(1))[wi]

    # ---- optimisation ---------------------------------------------------

    def param_groups(self, lrs):
        """Optimiser groups, one per parameter kind.

        c is in metres, rot in radians, loghs/logLe in log units — they do NOT
        share a scale, and Adam moves each parameter by ~lr per step regardless
        of gradient magnitude. A single shared lr therefore spins the rectangles
        at a fixed rate (2e-2 rad = 1.1 deg per step) while the radiance is
        still crawling: drift, not convergence.
        """
        return [{"params": [self.params[k]], "lr": float(lr)}
                for k, lr in zip(("c", "rot", "loghs", "logLe"), lrs)]

    @torch.no_grad()
    def clamp_(self):
        """Hold the centres and half-extents inside their init-relative bounds."""
        self.params["c"].clamp_(min=self._c_lo, max=self._c_hi)
        self.params["loghs"].clamp_(min=self._hs_lo, max=self._hs_hi)

    # ---- readout --------------------------------------------------------

    def describe(self, lrs=None):
        s = (f"Portal FREE-param: {self.W} area light(s), {11 * self.W} learnable "
             f"scalars (c 3 + R 3 + half_size 2 + L_e RGB 3 each); "
             f"|c| <= {self.c_range} m, half_size in "
             f"[init/{self.hs_range:g}, init*{self.hs_range:g}]")
        if lrs is not None:
            s += (f"\nPortal FREE-param lr: c={lrs[0]:g} rot={lrs[1]:g} "
                  f"(={math.degrees(lrs[1]):.2f} deg/step) "
                  f"hs={lrs[2]:g} Le={lrs[3]:g}")
        return s

    @torch.no_grad()
    def log_lines(self):
        """One compact line per light, for the training log."""
        c = self.params["c"].cpu().numpy().round(2)
        hs = self.half_sizes().cpu().numpy().round(2)
        Le = self.radiances().cpu().numpy().round(1)
        deg = np.degrees(self.params["rot"].norm(dim=1).cpu().numpy()).round(1)
        return [f"      L{k}: c={c[k].tolist()} hs={hs[k].tolist()} "
                f"Le={Le[k].tolist()} rot={deg[k]:.1f}deg" for k in range(self.W)]

    @torch.no_grad()
    def snapshot(self):
        """Everything the caller needs to save the fit, as numpy."""
        F = self.frames().cpu().numpy()                      # (W,3,3)
        hs = self.half_sizes().cpu().numpy()                 # (W,2)
        Le = self.radiances().cpu().numpy()                  # (W,3)
        A = self.areas().cpu().numpy()                       # (W,)
        return {"frames": F,
                "centers": self.params["c"].cpu().numpy(),
                "half_sizes": hs,
                "radiances": Le,
                "areas": A,
                "intensities": Le * A[:, None],              # (W,3) L_e * A
                "rot": self.params["rot"].cpu().numpy()}

    def records(self):
        """Per-light JSON records (the 11 numbers plus what they imply)."""
        s = self.snapshot()
        return [{"center": [float(x) for x in s["centers"][k]],
                 "u": [float(x) for x in s["frames"][k, 0]],
                 "v": [float(x) for x in s["frames"][k, 1]],
                 "normal": [float(x) for x in s["frames"][k, 2]],
                 "half_size": [float(s["half_sizes"][k, 0]),
                               float(s["half_sizes"][k, 1])],
                 "area_m2": float(s["areas"][k]),
                 "radiance_rgb": [float(x) for x in s["radiances"][k]],
                 "intensity_rgb_linear_total":
                     [float(x) for x in s["intensities"][k]],
                 "rot_axis_angle": [float(x) for x in s["rot"][k]]}
                for k in range(self.W)]
