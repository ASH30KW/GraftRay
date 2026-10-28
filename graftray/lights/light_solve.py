"""Display-space radiance solve shared by fit_light_mitsuba.py / fit_light_gspt.py.

The image is linear in the emitter radiances: pixel = M @ v with M the basis
renders at unit radiance. The fit is in sRGB display space, with clipped png
pixels CENSORED (they only say "at least clip_at"). Per colour channel this is

    argmin_{v >= 0}  |f(Mu v) - yu|^2 + |max(0, clip_at - f(Mc v))|^2

with f = linear_to_srgb, Mu/yu the unclipped rows and Mc the clipped ones.
With J unknowns (one per emitter) and millions of rows the cost is entirely in
the residual/Jacobian sweeps, so they run on the GPU in torch and the tiny
J x J normal equations are solved with Levenberg-Marquardt on the host.
"""
import numpy as np
import torch


def _f(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _df(x):
    # derivative of _f, zero where the display value is clipped
    inside = (x > 0) & (x < 1)
    xc = x.clamp(1e-6, 1)
    return torch.where(x <= 0.0031308, torch.full_like(x, 12.92),
                       1.055 / 2.4 * xc ** (1 / 2.4 - 1)) * inside


def solve_channel(Mu, yu, Mc, clip_at=0.98, x0=10.0, lo=0.0, hi=200.0,
                  iters=100, device="cuda"):
    """Mu (n, J), yu (n,), Mc (m, J) numpy -> v (J,) numpy."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    Mu = torch.as_tensor(np.ascontiguousarray(Mu), dtype=torch.float32, device=dev)
    yu = torch.as_tensor(np.ascontiguousarray(yu), dtype=torch.float32, device=dev)
    Mc = torch.as_tensor(np.ascontiguousarray(Mc), dtype=torch.float32, device=dev)
    J = Mu.shape[1]
    v = torch.full((J,), float(x0), dtype=torch.float64, device=dev)

    def terms(v):
        """cost, gradient J^T r, Gauss-Newton Hessian J^T J (float64)."""
        pu = Mu @ v.float()
        r = _f(pu) - yu
        w = _df(pu)
        Jw = Mu * w[:, None]
        cost = (r.double() ** 2).sum()
        g = (Jw.T @ r).double()
        H = (Jw.T @ Jw).double()
        if Mc.shape[0]:
            pc = Mc @ v.float()
            rc = (clip_at - _f(pc)).clamp_min(0)
            wc = -_df(pc) * (rc > 0)
            Jc = Mc * wc[:, None]
            cost = cost + (rc.double() ** 2).sum()
            g = g + (Jc.T @ rc).double()
            H = H + (Jc.T @ Jc).double()
        return cost, g, H

    lam = 1e-3
    cost, g, H = terms(v)
    for _ in range(iters):
        step = torch.linalg.solve(H + lam * torch.diag(torch.diag(H)) + 1e-12 * torch.eye(J, device=dev, dtype=torch.float64), -g)
        v_new = (v + step).clamp(lo, hi)
        c_new, g_new, H_new = terms(v_new)
        if c_new < cost:
            converged = (v_new - v).abs().max() < 1e-7 * (1 + v.abs().max())
            v, cost, g, H = v_new, c_new, g_new, H_new
            lam = max(lam / 3, 1e-9)
            if converged:
                break
        else:
            lam *= 10
            if lam > 1e12:
                break
    return v.cpu().numpy()


def solve_white(B, Y, Bc, clip_at=0.98, **kw):
    """One shared white radiance for every emitter: a 1-unknown problem over
    all channels at once. B (n,3,J), Y (n,3), Bc (m,3,J)."""
    Mu = B.sum(-1).reshape(-1, 1); yu = Y.reshape(-1)
    Mc = Bc.sum(-1).reshape(-1, 1)
    return float(solve_channel(Mu, yu, Mc, clip_at, **kw)[0])


def solve_all(B, Y, Bc, clip_at=0.98, **kw):
    """Returns (L1 scalar, L3 (3,), L6 (J,3))."""
    J = B.shape[-1]
    L6 = np.stack([solve_channel(B[:, c, :], Y[:, c], Bc[:, c, :], clip_at, **kw)
                   for c in range(3)], 1)
    L3 = np.array([solve_channel(B[:, c, :].sum(-1, keepdims=True), Y[:, c],
                                 Bc[:, c, :].sum(-1, keepdims=True), clip_at, **kw)[0]
                   for c in range(3)])
    L1 = solve_white(B, Y, Bc, clip_at, **kw)
    return L1, L3, L6
