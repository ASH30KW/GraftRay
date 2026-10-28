"""lights.json v1 — every light source is an AREA EMITTER.

The legacy light.json mixes five per---light-type conventions (point / rect /
portal / gs / env), stores TOTAL radiant intensity (so resizing a panel does
not change its brightness), lets `rect` radiate from both faces because it has
no normal, encodes the sun as "a point light 50 m away" whose 50^2 factor
lives in the consumers, and parks GI correction terms (indirect_scale) inside
the light record. This module defines one unified schema and converts every
legacy record into it, exactly (converted specs sample to the same irradiance
as the legacy consumers, see `verify`).

Schema (graftray.light/1):

    {
      "schema": "graftray.light/1",
      "units":  {"length": "m", "radiance": "W/(m^2 sr) linear RGB"},
      "lights": [
        {"id": "window_0", "kind": "window|luminaire|lamp|emitter",
         "shape": {"type": "rect",           # rect | sphere | gaussians
                   "center": [x,y,z], "u": [..], "v": [..],
                   "half_size": [hu, hv]},   # sphere: center + radius
         "emission": {
            "radiance_rgb": [r,g,b],         # W/m^2/sr — PER AREA, not total
            "texture": {"res": 8, "radiance_rgb": [[[...]]]},   # optional
            "profile": "cosine",             # cosine | uniform
            "normal": [x,y,z],               # required for rect
            "two_sided": true},              # legacy behaviour; aim for false
         "sampling": {"min_dist": 0.35}},    # legacy 1/r^2 clamp, optional
        ...
      ],
      "distant": {                           # far field, separated from lights
        "sun": {"direction": [..],           # propagation dir (window -> room)
                "irradiance_rgb": [r,g,b],   # W/m^2 at the scene — no 50^2
                "anchor": [x,y,z]},          # for point-compat sampling only
        "light_samples": [...]               # legacy env-IBL fixed samples
      },
      "gi":       {"indirect_scale": [..], "gi_couple_k": .., "env_sh": ..},
      "interior": {"emission_pt": .., "groups": [..], "points": [..]},
      "meta":     {"converted_from": "portal", "final_loss": ..}
    }

Unit conversions used by the converter (M samples on a rect of area A):
    legacy per-sample intensity  I_k = I_total / M         (+ |cos_e| if portal)
    area-light MC estimate       E   = (A/M) sum L(uv) cos_e cos_r / r^2
    =>  radiance L = I_total / A;  texture: L(uv) = tex(uv) / A
    portal with W windows sharing one texture at weight 1/(M*W):
        per-window L_w(uv) = tex(uv) / (W * A_w)
    point with radius R (sphere):  L = I / (pi R^2)
    sun:  consumers place I_sun*50^2 at 50 m => E == sun_intensity_rgb, so
          irradiance_rgb = sun_intensity_rgb verbatim.

Consumers call `load_any(path)` (accepts legacy or v1) + `v1_to_samples(spec)`
and shade each sample like a point light with the returned per-sample
intensity, normal and r2_min — bit-compatible with what eval_light_fit /
insert_object_sweep build today.

CLI:
    python -m graftray.io.light_schema convert <variant>/light.json        # -> lights.json
    python -m graftray.io.light_schema show    <variant>/lights.json
    python -m graftray.io.light_schema verify  <variant>/light.json        # legacy == v1?
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

SCHEMA = "graftray.light/1"
DEFAULT_BULB_RADIUS = 0.05      # m — legacy point lights become small spheres
SUN_DIST = 50.0                 # legacy point-compat placement distance


def rect_area(hs) -> float:
    return 4.0 * float(hs[0]) * float(hs[1])


def _is_v1(spec: dict) -> bool:
    # "insertgs.light/1": the same schema as written by the pre-release code
    return str(spec.get("schema", "")).split("/")[0] in ("graftray.light", "insertgs.light")


# ---------------------------------------------------------------- converter
def legacy_to_v1(legacy: dict) -> dict:
    t = legacy.get("type")
    out = {"schema": SCHEMA,
           "units": {"length": "m", "radiance": "W/(m^2 sr) linear RGB"},
           "lights": [], "distant": {}, "gi": {}, "interior": {},
           "meta": {"converted_from": t}}
    if legacy.get("final_loss") is not None:
        out["meta"]["final_loss"] = legacy["final_loss"]
    for k in ("indirect_scale", "gi_couple_k", "env_sh"):
        if legacy.get(k) is not None:
            out["gi"][k] = legacy[k]

    if t == "rect":
        A = rect_area(legacy["half_size"])
        u, v = np.array(legacy["u"]), np.array(legacy["v"])
        n = np.cross(u, v); n /= (np.linalg.norm(n) + 1e-9)
        em = {"radiance_rgb": (np.array(legacy["intensity_rgb_linear_total"])
                               / A).tolist(),
              # legacy rect has no normal and no emitter cosine -> uniform,
              # two-sided; n is provided so a consumer CAN single-side it.
              "profile": "uniform", "normal": n.tolist(), "two_sided": True}
        tex = legacy.get("texture_rgb_linear")
        if tex is not None:
            em["texture"] = {"res": len(tex),
                             "radiance_rgb": (np.array(tex) / A).tolist()}
        out["lights"].append({"id": "rect_0", "kind": "luminaire",
                              "shape": {"type": "rect",
                                        "center": legacy["center"],
                                        "u": legacy["u"], "v": legacy["v"],
                                        "half_size": legacy["half_size"]},
                              "emission": em})

    elif t == "portal":
        wins = legacy.get("windows") or [{
            "center": legacy["center"], "normal": legacy["normal"],
            "u": legacy["u"], "v": legacy["v"],
            "half_size": legacy["half_size"]}]
        W = len(wins)
        tex = np.array(legacy["texture_rgb_linear"], dtype=np.float64)
        for i, w in enumerate(wins):
            A_w = rect_area(w["half_size"])
            L_w = tex / (W * A_w)               # shared tex, weight 1/(M*W)
            out["lights"].append({
                "id": f"window_{i}", "kind": "window",
                "shape": {"type": "rect", "center": w["center"],
                          "u": w["u"], "v": w["v"],
                          "half_size": w["half_size"]},
                "emission": {"radiance_rgb": L_w.mean(axis=(0, 1)).tolist(),
                             "texture": {"res": tex.shape[0],
                                         "radiance_rgb": L_w.tolist()},
                             # legacy cos_e uses .abs() -> two-sided cosine
                             "profile": "cosine", "normal": w["normal"],
                             "two_sided": True},
                "sampling": {"min_dist": float(legacy.get("min_dist", 0.35))}})
        if legacy.get("sun_dir") and legacy.get("sun_intensity_rgb"):
            out["distant"]["sun"] = {
                "direction": legacy["sun_dir"],
                "irradiance_rgb": legacy["sun_intensity_rgb"],
                "anchor": legacy["center"]}
        for k_src, k_dst in (("interior_emission_pt", "emission_pt"),
                             ("interior_groups", "groups"),
                             ("interior_points", "points")):
            if legacy.get(k_src) is not None:
                out["interior"][k_dst] = legacy[k_src]

    elif t == "gs":
        out["lights"].append({
            "id": "gaussians_0", "kind": "emitter",
            "shape": {"type": "gaussians",
                      "emission_pt": legacy["emission_pt"],
                      "disk": bool(legacy.get("disk", False))},
            # per-Gaussian values stay radiant intensity [W/sr]; a per-splat
            # area is not well defined enough to fake a radiance here.
            "emission": {"units": "radiant_intensity_rgb",
                         "profile": ("cosine" if legacy.get("disk")
                                     else "uniform"),
                         "two_sided": True},
            "sampling": {"min_dist": float(legacy.get("min_dist", 0.35))}})
        out["meta"]["n_candidates"] = legacy.get("n_candidates")

    elif t == "point" and legacy.get("cubemap"):        # env-IBL fit
        out["distant"]["light_samples"] = legacy["lights"]
        out["distant"]["cubemap"] = legacy["cubemap"]
        out["distant"]["exposure"] = legacy.get("exposure")

    elif t == "point":
        pts = legacy.get("lights") or [
            {"position": legacy["position"],
             "intensity_rgb_linear": legacy["intensity_rgb_linear"]}]
        r = DEFAULT_BULB_RADIUS
        for i, l in enumerate(pts):
            out["lights"].append({
                "id": f"bulb_{i}", "kind": "lamp",
                "shape": {"type": "sphere", "center": l["position"],
                          "radius": r},
                "emission": {"radiance_rgb":
                             (np.array(l["intensity_rgb_linear"])
                              / (math.pi * r * r)).tolist(),
                             "profile": "uniform", "two_sided": True}})
    else:
        raise SystemExit(f"unknown legacy light type: {t!r}")
    return out


def load_any(path) -> dict:
    """Read a light spec; legacy records are converted on the fly."""
    spec = json.load(open(path))
    return spec if _is_v1(spec) else legacy_to_v1(spec)


# ------------------------------------------------------------------ sampler
def v1_to_samples(spec: dict, M: int = 64, device: str = "cuda",
                  seed: int = 11, stratified: bool = True):
    """-> list of (pos(3,), intensity_rgb(3,), normal(3,)|None, r2_min) torch
    tensors: point-light samples whose sum reproduces each area light's
    contribution. `intensity` folds the 1/M weight — consumers just sum
    shade_point_light_pbr(..., pos, I, 1.0, r2_min=r2m, light_normal=n).
    Uniform-profile lights return normal=None (no emitter cosine), matching
    the legacy rect behaviour; cosine-profile lights return their normal.
    """
    import torch
    import torch.nn.functional as F
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    samples = []
    for li in spec.get("lights", []):
        sh, em = li["shape"], li["emission"]
        r2m = float(li.get("sampling", {}).get("min_dist", 0.0)) ** 2
        r2m = max(r2m, 1e-4)
        if sh["type"] == "rect":
            A = rect_area(sh["half_size"])
            if stratified:
                g = max(1, int(math.sqrt(M)))
                gx, gy = torch.meshgrid(torch.arange(g, device=dev),
                                        torch.arange(g, device=dev),
                                        indexing="ij")
                ab = torch.stack([
                    (gx.flatten() + torch.rand(g * g, generator=gen,
                                               device=dev)) / g * 2 - 1,
                    (gy.flatten() + torch.rand(g * g, generator=gen,
                                               device=dev)) / g * 2 - 1], 1)
            else:
                ab = torch.rand(M, 2, generator=gen, device=dev) * 2 - 1
            m = ab.shape[0]
            c = torch.tensor(sh["center"], dtype=torch.float32, device=dev)
            u = torch.tensor(sh["u"], dtype=torch.float32, device=dev)
            v = torch.tensor(sh["v"], dtype=torch.float32, device=dev)
            pts = (c[None] + ab[:, 0:1] * sh["half_size"][0] * u[None]
                   + ab[:, 1:2] * sh["half_size"][1] * v[None])
            tex = em.get("texture")
            if tex is not None:
                tex_t = torch.tensor(tex["radiance_rgb"], dtype=torch.float32,
                                     device=dev).permute(2, 0, 1).unsqueeze(0)
                L = F.grid_sample(tex_t, ab.view(1, -1, 1, 2), mode="bilinear",
                                  align_corners=True)[0, :, :, 0].T   # (m,3)
            else:
                L = torch.tensor(em["radiance_rgb"], dtype=torch.float32,
                                 device=dev).unsqueeze(0).expand(m, -1)
            I = L * (A / m)                     # radiance -> per-sample W/sr
            n = (torch.tensor(em["normal"], dtype=torch.float32, device=dev)
                 if em.get("profile") == "cosine" else None)
            samples += [(pts[j], I[j], n, r2m) for j in range(m)]
        elif sh["type"] == "sphere":
            c = torch.tensor(sh["center"], dtype=torch.float32, device=dev)
            I = torch.tensor(em["radiance_rgb"], dtype=torch.float32,
                             device=dev) * (math.pi * sh["radius"] ** 2)
            samples.append((c, I, None, max(r2m, sh["radius"] ** 2)))
        elif sh["type"] == "gaussians":
            raise NotImplementedError(
                "gaussians lights need the .pt + importance sampling — use "
                "the consumer's own path (insert_object_sweep type=gs)")
    sun = spec.get("distant", {}).get("sun")
    if sun:
        import torch as _t
        d = _t.tensor(sun["direction"], dtype=_t.float32, device=dev)
        anchor = _t.tensor(sun.get("anchor", [0, 0, 0]), dtype=_t.float32,
                           device=dev)
        I = _t.tensor(sun["irradiance_rgb"], dtype=_t.float32,
                      device=dev) * (SUN_DIST ** 2)
        samples.append((anchor - d * SUN_DIST, I, None, 1e-4))
    for l in spec.get("distant", {}).get("light_samples", []):
        import torch as _t
        samples.append((_t.tensor(l["position"], dtype=_t.float32, device=dev),
                        _t.tensor(l["intensity_rgb_linear"], dtype=_t.float32,
                                  device=dev), None, 1e-4))
    return samples


# ------------------------------------------------------------------- verify
def _bilerp(tex: np.ndarray, ab: np.ndarray) -> np.ndarray:
    """align_corners=True bilinear lookup, tex (R,R,3), ab (m,2) in [-1,1].
    Mirrors torch grid_sample: ab[:,0]=x indexes tex axis 1, ab[:,1]=y axis 0."""
    R = tex.shape[0]
    x = (ab[:, 0] + 1) / 2 * (R - 1)
    y = (ab[:, 1] + 1) / 2 * (R - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, R - 1), np.minimum(y0 + 1, R - 1)
    wx, wy = (x - x0)[:, None], (y - y0)[:, None]
    return ((tex[y0, x0] * (1 - wx) + tex[y0, x1] * wx) * (1 - wy)
            + (tex[y1, x0] * (1 - wx) + tex[y1, x1] * wx) * wy)


def _legacy_samples_np(legacy: dict, M: int, rng: np.random.RandomState):
    """(pos(m,3), I(m,3), normal(m,3)|None, r2_min) straight from the
    CONSUMER formulas (eval_light_fit rect / insert_object_sweep portal)."""
    t = legacy["type"]
    outs = []
    if t == "rect":
        c, u, v = (np.array(legacy[k]) for k in ("center", "u", "v"))
        hs = legacy["half_size"]
        ab = rng.rand(M, 2) * 2 - 1
        pts = c[None] + ab[:, 0:1] * hs[0] * u[None] + ab[:, 1:2] * hs[1] * v[None]
        tex = legacy.get("texture_rgb_linear")
        I = (_bilerp(np.array(tex), ab) / M if tex is not None
             else np.tile(np.array(legacy["intensity_rgb_linear_total"]) / M,
                          (M, 1)))
        outs.append((pts, I, None, 1e-4))
    elif t == "portal":
        wins = legacy.get("windows") or [{
            "center": legacy["center"], "normal": legacy["normal"],
            "u": legacy["u"], "v": legacy["v"],
            "half_size": legacy["half_size"]}]
        Wn = len(wins)
        tex = np.array(legacy["texture_rgb_linear"])
        r2m = float(legacy.get("min_dist", 0.35)) ** 2
        for w in wins:
            ab = rng.rand(M, 2) * 2 - 1
            c, u, v = (np.array(w[k]) for k in ("center", "u", "v"))
            hs = w["half_size"]
            pts = (c[None] + ab[:, 0:1] * hs[0] * u[None]
                   + ab[:, 1:2] * hs[1] * v[None])
            I = _bilerp(tex, ab) / (M * Wn)     # weight 1/P_tot, P_tot=M*W
            n = np.tile(np.array(w["normal"]), (M, 1))
            outs.append((pts, I, n, r2m))
        if legacy.get("sun_dir") and legacy.get("sun_intensity_rgb"):
            p = (np.array(legacy["center"])
                 - np.array(legacy["sun_dir"]) * SUN_DIST)[None]
            outs.append((p, np.array(legacy["sun_intensity_rgb"])[None]
                         * SUN_DIST ** 2, None, 1e-4))
    else:
        raise SystemExit(f"verify supports rect/portal, got {t!r}")
    return outs


def _irradiance_np(groups, X: np.ndarray, N: np.ndarray) -> np.ndarray:
    """E at receivers X with normals N: sum I * |cos_e| * max(0,NoL) / r^2 —
    the E_i of shade_point_light_pbr, receiver cosine included."""
    E = np.zeros_like(X)
    for pts, I, n, r2m in groups:
        d = pts[:, None, :] - X[None, :, :]                 # (m,R,3)
        r2 = np.maximum((d * d).sum(-1, keepdims=True), r2m)
        L = d / np.sqrt(r2)
        NoL = np.maximum((L * N[None]).sum(-1, keepdims=True), 0.0)
        w = NoL / r2
        if n is not None:
            w = w * np.abs((L * n[:, None, :]).sum(-1, keepdims=True))
        E += (I[:, None, :] * w).sum(0)
    return E


def _v1_intensity_at_uv(v1: dict, li: dict, ab: np.ndarray) -> np.ndarray:
    """Per-sample intensity the v1 sampler would emit at uv positions ab —
    the exact-arithmetic mirror of v1_to_samples' rect branch."""
    A = rect_area(li["shape"]["half_size"])
    tex = li["emission"].get("texture")
    L = (_bilerp(np.array(tex["radiance_rgb"]), ab) if tex is not None
         else np.tile(li["emission"]["radiance_rgb"], (len(ab), 1)))
    return L * (A / len(ab))


def cmd_verify(path: Path, M: int = 4096, n_recv: int = 128) -> None:
    """Two checks: (1) EXACT — legacy and v1 per-sample intensities evaluated
    on the SAME uv points must agree to float precision (this is the gate:
    it catches any wrong area / weight / texture scaling); (2) MC irradiance
    cross-check with independent sample sets, report-only (its residual is
    estimator noise, ~2% near a large unclamped panel)."""
    legacy = json.load(open(path))
    v1 = legacy_to_v1(legacy)

    # ---- (1) exact common-uv check: same ab into both formulas ----
    rng = np.random.RandomState(0)
    rects = [li for li in v1["lights"] if li["shape"]["type"] == "rect"]
    Wn = len(rects) if legacy["type"] == "portal" else 1
    tex_leg = legacy.get("texture_rgb_linear")
    m = 1024
    ab = np.random.RandomState(5).rand(m, 2) * 2 - 1
    worst = 0.0
    for li in rects:
        if legacy["type"] == "portal":
            I_leg = _bilerp(np.array(tex_leg), ab) / (m * Wn)
        elif tex_leg is not None:
            I_leg = _bilerp(np.array(tex_leg), ab) / m
        else:
            I_leg = np.tile(np.array(legacy["intensity_rgb_linear_total"])
                            / m, (m, 1))
        I_v1 = _v1_intensity_at_uv(v1, li, ab)
        worst = max(worst, float(np.abs(I_v1 - I_leg).max()
                                 / max(np.abs(I_leg).max(), 1e-12)))
    print(f"{path}")
    print(f"  exact common-uv intensity check: max rel {worst:.2e} "
          f"({len(rects)} rect light(s))")
    if worst > 1e-4:
        print("  MISMATCH — conversion factors wrong")
        sys.exit(1)

    # ---- (2) MC irradiance sanity (independent samples, report-only) ----
    leg = _legacy_samples_np(legacy, 4 * M, rng)
    import torch
    v1s = v1_to_samples(v1, M=M, device="cpu", seed=1, stratified=True)
    grp: dict = {}
    for p, I, n, r2m in v1s:                    # group by (normal id, r2m)
        key = (id(n) if n is not None else None, r2m)
        grp.setdefault(key, ([], [], n, r2m))
        grp[key][0].append(p.numpy()); grp[key][1].append(I.numpy())
    v1g = [(np.stack(ps), np.stack(Is),
            (np.tile(n.numpy(), (len(ps), 1)) if n is not None else None), r2m)
           for ps, Is, n, r2m in grp.values()]
    lo = np.min([p.min(0) for p, *_ in leg], axis=0) - 2.0
    hi = np.max([p.max(0) for p, *_ in leg], axis=0) + 2.0
    X = rng.rand(n_recv * 4, 3) * (hi - lo) + lo
    # near-field receivers make the 1/r^2 MC estimate diverge between two
    # independent sample sets (worst without a min_dist clamp) — that is MC
    # noise, not a conversion error, so keep receivers >= 0.5 m from every
    # emitter sample.
    allp = np.concatenate([p for p, *_ in leg], axis=0)[::4]
    dmin = np.sqrt(((X[:, None, :] - allp[None, :, :]) ** 2)
                   .sum(-1)).min(axis=1)
    X = X[dmin > 0.5][:n_recv]
    n_recv = X.shape[0]
    N = rng.randn(n_recv, 3); N /= np.linalg.norm(N, axis=1, keepdims=True)
    E_l, E_v = _irradiance_np(leg, X, N), _irradiance_np(v1g, X, N)
    # near-zero receivers (facing away / edge-on) have meaningless relative
    # error — a systematic conversion bug would show on the lit ones anyway
    keep = E_l.mean(axis=1) > 0.05 * E_l.mean()
    E_l, E_v = E_l[keep], E_v[keep]
    rel = np.abs(E_v - E_l) / np.abs(E_l)
    print(f"  MC cross-check legacy({4*M}) vs v1({M}) at "
          f"{int(keep.sum())} lit receivers: mean E {E_l.mean():.4f} vs "
          f"{E_v.mean():.4f}, rel diff mean {rel.mean():.3%} "
          f"p99 {np.percentile(rel, 99):.3%}")
    print("  OK" if np.percentile(rel, 99) < 0.05
          else "  WARN: MC residual above 5% — inspect manually")


# ---------------------------------------------------------------------- CLI
def cmd_show(path: Path) -> None:
    spec = load_any(path)
    for li in spec["lights"]:
        sh, em = li["shape"], li["emission"]
        if sh["type"] == "rect":
            A = rect_area(sh["half_size"])
            Lm = np.array(em["radiance_rgb"]).mean()
            P = math.pi * Lm * A * (2 if em.get("two_sided") else 1)
            print(f"  {li['id']:12s} {li['kind']:9s} rect "
                  f"{2*sh['half_size'][0]:.2f}x{2*sh['half_size'][1]:.2f} m  "
                  f"L~{Lm:.1f} W/m2/sr  P~{P:.0f} W ({em['profile']})")
        elif sh["type"] == "sphere":
            print(f"  {li['id']:12s} {li['kind']:9s} sphere r={sh['radius']} m  "
                  f"L~{np.array(em['radiance_rgb']).mean():.1f}")
        else:
            print(f"  {li['id']:12s} {li['kind']:9s} {sh['type']} "
                  f"({sh.get('emission_pt')})")
    sun = spec.get("distant", {}).get("sun")
    if sun:
        print(f"  sun          E={np.round(sun['irradiance_rgb'], 2).tolist()} "
              f"W/m2  dir={np.round(sun['direction'], 3).tolist()}")
    if spec.get("gi"):
        print(f"  gi (NOT part of the light): {list(spec['gi'])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["convert", "show", "verify"])
    ap.add_argument("path", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=None,
                    help="convert: output (default <dir>/lights.json)")
    args = ap.parse_args()
    if args.cmd == "convert":
        v1 = legacy_to_v1(json.load(open(args.path)))
        out = args.out or args.path.parent / "lights.json"
        json.dump(v1, open(out, "w"), indent=1)
        print(f"wrote {out}")
        cmd_show(out)
    elif args.cmd == "show":
        cmd_show(args.path)
    else:
        cmd_verify(args.path)


if __name__ == "__main__":
    main()
