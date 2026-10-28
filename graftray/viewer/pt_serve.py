"""Interactive path-traced viewer: gs_pt_video.py --serve PORT.

gs_pt_video.py builds the scene once (gaussians + materials + fitted area
lights + the --glb-json objects, OptiX acceleration structures) and hands it
here. No bake: every frame is the path tracer itself, accumulated
progressively -- each pass adds --spp-step samples per pixel until the target
spp is reached, and any change (camera, object, settings) restarts the
accumulation. The browser page (pt_viewer.html) sends the camera and the
object edits over a WebSocket and gets JPEG frames back.

View modes
    pt         the path-traced image (room + objects) as the tracer sees it
    composite  the differential composite of composite_differential.py:
               room = 3DGS x (with / without), objects = k x with. Needs a
               second, object-free pass per sample batch (the mesh is left out
               of the IAS: OX.rebuild_mesh(show=False)), so it converges at
               half the rate
    3dgs       the trained 3DGS render (gsplat), for reference

Objects move rigidly about their json anchor (place_xz, floor_y): drag on the
horizontal plane through the grab point, turn about +Y, lift / lower. Only the
mesh GAS and the IAS are rebuilt per move (OX.rebuild_mesh), the gaussian GAS
stays. "save" writes the edited placement as a --glb-json file.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp


@wp.kernel
def _cast(mesh_id: wp.uint64, o: wp.vec3, cx_: wp.vec3, cy_: wp.vec3, cz_: wp.vec3,
          fx_: float, fy_: float, px_: float, py_: float, W_: int,
          t_out: wp.array(dtype=wp.float32), f_out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    x = float(i % W_) + 0.5
    y = float(i // W_) + 0.5
    d = wp.normalize(cx_ * ((x - px_) / fx_) + cy_ * ((y - py_) / fy_) + cz_)
    t = float(0.0); u = float(0.0); v = float(0.0); sg = float(0.0)
    n = wp.vec3(); f = int(0)
    if wp.mesh_query_ray(mesh_id, o, d, 1.0e6, t, u, v, sg, n, f):
        t_out[i] = t; f_out[i] = f
    else:
        t_out[i] = 1.0e30; f_out[i] = -1


def _rot_y(deg):
    r = np.radians(deg); c, s = np.cos(r), np.sin(r)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def _rot_x(deg):
    r = np.radians(deg); c, s = np.cos(r), np.sin(r)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)


def _rot_axis(axis, deg):
    """Rodrigues: rotation by deg about the unit axis."""
    a = np.asarray(axis, np.float64); a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.radians(deg)
    return (np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K).astype(np.float32)


def _spec_frame(sp):
    """A glb spec's placement (load_glb_pbr_multi): world = E Rx(rot_x) Ry(yaw) s v + t
    (E = rot_world, the viewer's tilts; identity if absent). Returns t, and the world
    axis its yaw turns about (E Rx e_y): a viewer turn about that axis is exactly a
    change of the spec's yaw."""
    if "place_xyz" in sp:
        t = np.array(sp["place_xyz"], np.float32)
    else:
        t = np.array([sp["place_xz"][0], sp.get("floor_y", 0.0), sp["place_xz"][1]], np.float32)
    E = np.asarray(sp["rot_world"], np.float32).reshape(3, 3) if sp.get("rot_world") is not None else np.eye(3, dtype=np.float32)
    return t, E @ _rot_x(float(sp.get("rot_x", 0.0))) @ np.array([0, 1, 0], np.float32)


def serve(C):
    """C: gs_pt_video.main()'s locals after the scene setup."""
    import cv2
    from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
    import websockets
    from gsplat.rendering import rasterization
    from graftray.tracer.optix_gs import set_textures
    from graftray.tracer.relight_moving_light import linear_to_srgb, srgb_to_linear

    import faulthandler, signal, sys as _sys
    faulthandler.register(signal.SIGUSR1, file=_sys.stderr, all_threads=True)   # kill -USR1 <pid>: all stacks to the log
    faulthandler.enable(file=_sys.stderr, all_threads=True)                     # a hard crash leaves its stack in the log
    args, OX, obj = C["args"], C["OX"], C["obj"]
    if OX is None:
        raise SystemExit("--serve needs --backend optix")
    use_tex = C["use_tex"]
    ox_rects, ox_empty = C["ox_rects"], C["ox_empty"]
    dev = "cuda:0"
    up = np.array(args.world_up, np.float32); up /= np.linalg.norm(up)
    TILTED = float(np.abs(up).max()) < 0.9999   # e.g. FIPT-Real: COLMAP frame, floor normal off the axes (frame.json)
    FRAME = Path(args.serve_state) / "frame.json" if args.serve_state else None
    FWD = np.array(json.load(open(FRAME))["world_fwd"], np.float64) if FRAME is not None and FRAME.exists() else None

    # ---- objects: per-glb vertex ranges, placements, local frames ----
    # (all rebuilt by load_objects() when the page adds / removes a glb)
    f32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).cuda()
    i32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.int32)).cuda()
    if use_tex == 0 and args.object_perpixel:
        use_tex = 1 if args.no_object_normalmap else 2
    specs = list(C.get("specs") or [])
    ranges, PLACE, ANCH = [], [], []
    V0 = N0 = T0 = B0 = face_obj = mf_t = wmesh = None
    GEO = {"mv": None}
    LIB = Path(args.serve_objects)

    # every glb is read from disk once: adding / removing an object re-assembles the
    # scene from this cache instead of re-reading (and re-sampling the textures of) all
    import graftray.composite.insert_object as _io
    if not getattr(_io, "_PT_CACHED", False):
        _orig_load = _io.load_glb_pbr
        _glb_cache = {}

        _RENAMED = {"desk_chair_x2": "chair.glb"}      # library renames that are not a plain _x2 strip

        def _resolve(glb_path):
            """A renamed library file (e.g. armchair_x2.glb -> armchair.glb): same folder,
            the name without _x2, or any case-insensitive stem match."""
            p_ = Path(glb_path)
            if p_.exists() or not p_.parent.is_dir():
                return p_
            stem = p_.stem.lower()
            if stem in _RENAMED:
                return p_.parent / _RENAMED[stem]
            for c_ in (stem, stem.replace("_x2", "")):
                for q_ in p_.parent.glob("*.glb"):
                    if q_.stem.lower() == c_:
                        print(f"[objects] {p_.name} missing -> using {q_.name}", flush=True)
                        return q_
            return p_

        def _cached_load(glb_path, flip_y=True, flip_mode="mirror"):
            glb_path = _resolve(glb_path)
            k_ = (str(Path(glb_path).resolve()), bool(flip_y), str(flip_mode))
            if k_ not in _glb_cache:
                _glb_cache[k_] = _orig_load(glb_path, flip_y=flip_y, flip_mode=flip_mode)
                while len(_glb_cache) > 32:                 # a loaded glb holds its full-res textures: keep RAM bounded
                    _glb_cache.pop(next(iter(_glb_cache)))
            else:
                _glb_cache[k_] = _glb_cache.pop(k_)         # most recently used last
            d_ = dict(_glb_cache[k_])
            d_["materials"] = [dict(m_) for m_ in d_["materials"]]
            return d_
        _io.load_glb_pbr = _cached_load
        _io.load_glb_pbr_uncached = _orig_load       # thumbnails: read once, not kept
        _io._PT_CACHED = True
    TEX = {}
    GPU_TEX = {}                  # id(texture array) -> (array, GPU copy, h, w)

    def build_textures():
        """Texture atlases + UV / material ids: uploaded once per object set (a move only
        changes positions, normals, tangents)."""
        TEX.clear()
        if use_tex <= 0 or obj is None:
            return

        def gpu_img(im):
            """A texture on the GPU as (h*w, 3) float32, uploaded once per image array
            (the glb cache hands out the same arrays for every re-assembly)."""
            k_ = id(im)
            hit = GPU_TEX.get(k_)
            if hit is not None and hit[0] is im:
                return hit[1], hit[2], hit[3]
            a_ = np.asarray(im, np.float32)
            if a_.ndim == 2:
                a_ = a_[..., None]
            t_ = torch.from_numpy(np.ascontiguousarray(a_)).to(dev)
            if t_.shape[2] < 3:
                t_ = torch.cat([t_, torch.zeros(t_.shape[0], t_.shape[1], 3 - t_.shape[2], device=dev)], 2)
            flat_ = t_[..., :3].reshape(-1, 3).contiguous()
            GPU_TEX[k_] = (im, flat_, a_.shape[0], a_.shape[1])
            return flat_, a_.shape[0], a_.shape[1]

        def atlas(key):
            data, off, ws, hs, cur = [], [], [], [], 0
            for m_ in obj["materials"]:
                im = m_.get(key)
                if im is None:
                    off.append(-1); ws.append(1); hs.append(1); continue
                flat_, h_, w_ = gpu_img(im)
                off.append(cur); hs.append(h_); ws.append(w_)
                data.append(flat_); cur += h_ * w_
            flat = torch.cat(data, 0) if data else torch.zeros(1, 3, device=dev)
            return [flat, i32(off), i32(ws), i32(hs)]
        live = {id(m_.get(k_)) for m_ in obj["materials"] for k_ in ("basecolor", "normal", "metalrough") if m_.get(k_) is not None}
        for k_ in [k_ for k_ in GPU_TEX if k_ not in live]:     # textures of removed objects
            del GPU_TEX[k_]
        TEX.update(uv=f32(obj["UV"]), mat=i32(obj["MAT"]), bc=atlas("basecolor"), nm=atlas("normal"),
                   mr=atlas("metalrough"), A=f32(obj["A"]), R=f32(np.reshape(obj["R"], -1)), M=f32(np.reshape(obj["M"], -1)))

    def lamp_parts(oi):
        """(bulb vertex mask, shade vertex mask) of glb oi, over its own vertex range: the bulb
        is its glass / bulb / emissive material nearest the top (else none), the shade the
        smallest other part whose bbox holds the bulb centre."""
        _, a_, b_ = ranges[oi]
        V_ = obj["V"][a_:b_]; M_ = obj["MAT"][a_:b_]; mats = sorted(set(M_.tolist()))
        name = lambda k: (str(obj["materials"][k].get("mat_name", "")) + " " + str(obj["materials"][k].get("name", ""))).lower()
        box = {k: (V_[M_ == k].min(0), V_[M_ == k].max(0)) for k in mats}
        lo_, hi_ = V_.min(0), V_.max(0); h_ = float((hi_ - lo_) @ up) or 1.0
        cand = [k for k in mats if any(w_ in name(k) for w_ in ("glass", "bulb", "emiss", "lamp_light", "light", "transparent", "diffuser"))]
        bulb = max(cand, key=lambda k: float(((box[k][0] + box[k][1]) / 2 - lo_) @ up)) if cand else None
        vol = lambda k: float(np.prod(np.maximum(box[k][1] - box[k][0], 1e-3)))
        if bulb is not None:
            c_ = (box[bulb][0] + box[bulb][1]) / 2
            inside = [k for k in mats if k != bulb and np.all(box[k][0] <= c_ + 1e-4) and np.all(c_ <= box[k][1] + 1e-4)]
            shade = min(inside, key=vol) if inside else None
            if shade is not None and vol(shade) > 0.5 * float(np.prod(np.maximum(hi_ - lo_, 1e-3))):
                shade = None                              # that is the whole lamp body (a desk lamp's head): no shade
        else:                                            # no bulb part: the shade is the top part (not a
            # tiny finial), the light at its centre
            wide = [k for k in mats if np.linalg.norm((box[k][1] - box[k][0]) - up * ((box[k][1] - box[k][0]) @ up))
                    >= 0.4 * np.linalg.norm((hi_ - lo_) - up * ((hi_ - lo_) @ up))]
            top = max(wide or mats, key=lambda k: float(((box[k][0] + box[k][1]) / 2) @ up))
            shade = top if len(mats) > 1 else None
            c_ = (box[top][0] + box[top][1]) / 2 if shade is not None else (lo_ + hi_) / 2 + up * (0.25 * h_)
        return (M_ == bulb) if bulb is not None else None, (M_ == shade) if shade is not None else None, c_

    def visible_faces():
        """obj faces minus the bulbs of lit lamps: OptiX has no glass, a bulb mesh would wrap its light."""
        F_ = obj["F"].reshape(-1, 3)
        hide = np.zeros(len(obj["V"]), bool)
        for l_ in LIGHTS:
            at = l_.get("attach")
            oi = next((i_ for i_, r_ in enumerate(ranges) if at and r_[0] == at["obj"]), None)
            if oi is None:
                continue
            bm, _, _ = lamp_parts(oi)
            if bm is not None:
                hide[ranges[oi][1]:ranges[oi][2]] |= bm
        return F_[~hide[F_[:, 0]]] if hide.any() else F_

    def refresh_faces():
        nonlocal mf_t
        if obj is not None:
            mf_t = i32(visible_faces()); apply_objects()

    def load_objects(new_specs, pre=None):
        """(Re)load the scene's glbs from a --glb-json style spec list."""
        nonlocal obj, specs, ranges, PLACE, ANCH, V0, N0, T0, B0, face_obj, mf_t, wmesh
        specs = [dict(sp) for sp in new_specs]
        if TILTED:                       # a tilted world up (frame.json): glbs without a viewer tilt stand on the floor's normal
            for sp in specs:
                if sp.get("rot_world") is None:
                    a = _rot_x(float(sp.get("rot_x", 0.0))).astype(np.float64) @ np.array([0, 1.0, 0])
                    a *= float(np.sign(a @ up)) or 1.0
                    ax_ = np.cross(a, up.astype(np.float64)); s_ = np.linalg.norm(ax_)
                    if s_ > 1e-8:
                        sp["rot_world"] = np.round(_rot_axis(ax_ / s_, np.degrees(np.arctan2(s_, a @ up))), 6).tolist()
                        pre = None
        SEL["obj"] = None
        if not specs:
            obj = None; ranges = []; PLACE = []; ANCH = []; wmesh = None
            OX.rebuild_mesh(torch.zeros(0, 3, device=dev), torch.zeros(0, 3, dtype=torch.int32, device=dev), False)
            return
        if pre is None:
            from graftray.composite.insert_object import load_glb_pbr_multi
            pre = load_glb_pbr_multi(specs, flip_y_default=args.flip_y, base_dir=Path.cwd(), max_edge=args.object_max_edge)
        g = pre
        N = g["vnrms"].astype(np.float32)
        obj = {"V": g["verts"].astype(np.float32), "F": g["faces"].astype(np.int32),
               "N": N / np.linalg.norm(N, axis=1, keepdims=True).clip(1e-8),
               "A": g["vcols"].astype(np.float32)[:, :3], "R": g["vrough"].astype(np.float32).reshape(-1),
               "M": g["vmetal"].astype(np.float32).reshape(-1), "UV": g["vuv"].astype(np.float32),
               "MAT": g["vmat"].astype(np.int32).reshape(-1), "T": g["vtangent"].astype(np.float32),
               "B": g["vbitangent"].astype(np.float32), "materials": g["materials"]}
        ranges = list(g["obj_ranges"])
        V0, N0, T0, B0 = obj["V"].copy(), obj["N"].copy(), obj["T"].copy(), obj["B"].copy()
        # per glb, all about its anchor: world offset, world rotation R, scale factor; "yaw" is
        # R's angle about the yaw axis while it has not been tilted (then it folds into the spec's yaw)
        PLACE = [{"off": np.zeros(3, np.float64), "R": np.eye(3), "yaw": 0.0, "tilted": False, "scale": 1.0} for _ in ranges]
        ANCH = [_spec_frame(sp) for sp in specs]
        face_obj = np.zeros(len(obj["F"]), np.int32)
        for oi, (_, a, b) in enumerate(ranges):
            face_obj[(obj["F"][:, 0] >= a) & (obj["F"][:, 0] < b)] = oi
        mf_t = i32(visible_faces())
        wmesh = wp.Mesh(wp.array(V0, dtype=wp.vec3, device=dev), wp.array(obj["F"].reshape(-1), dtype=wp.int32, device=dev))
        t_ = time.time(); build_textures()
        apply_objects()
        print(f"[objects] {len(ranges)} glbs, {len(obj['F']):,} tris; textures {time.time() - t_:.1f}s", flush=True)

    def turn(oi, deg_cw):
        """Turn glb oi in place: about the vertical through its bbox centre, deg_cw clockwise
        seen from above (any world up, any spec pre-rotation). Folded into the spec's yaw
        (about its axis ax) plus the offset that keeps that centre where it is."""
        a_, b_ = ranges[oi][1], ranges[oi][2]
        Vo = obj["V"][a_:b_]
        p = (Vo.min(0) + Vo.max(0)) / 2.0
        c, ax = ANCH[oi]
        d_ax = -float(deg_cw) * float(np.sign(ax @ up) or 1.0)   # +angle about up = counter-clockwise from above
        rotate_about(oi, _rot_axis(ax, d_ax).astype(np.float64), p)
        PLACE[oi]["yaw"] += d_ax

    def rotate_about(oi, Rd, p):
        """Apply the world rotation Rd to glb oi about the point p."""
        c, _ = ANCH[oi]; P_ = PLACE[oi]
        P_["off"] = Rd @ (c + P_["off"] - p) + p - c
        P_["R"] = Rd @ P_["R"]

    def bbox_centre(oi):
        a_, b_ = ranges[oi][1], ranges[oi][2]
        Vo = obj["V"][a_:b_].astype(np.float64)
        return (Vo.min(0) + Vo.max(0)) / 2.0

    def obj_up(oi):
        """The glb's own up axis in the world now."""
        _, ax = ANCH[oi]
        a = PLACE[oi]["R"] @ ax.astype(np.float64)
        return a * (float(np.sign(ax @ up)) or 1.0)

    def tilt(oi, d_pitch, d_roll):
        """Tilt glb oi about its bbox centre, relative to the view: d_pitch (deg) tips its
        top away from the camera, d_roll (deg) to the right."""
        f = np.asarray(S["fwd"], np.float64); f = f - up * (f @ up)
        f = f / (np.linalg.norm(f) or 1.0); r = np.cross(f, up.astype(np.float64))
        Rd = _rot_axis(r, -d_pitch).astype(np.float64) @ _rot_axis(f, d_roll).astype(np.float64)
        rotate_about(oi, Rd, bbox_centre(oi))
        PLACE[oi]["tilted"] = True

    def upright(oi):
        """Undo every tilt: turn the glb's up back onto the world up (the yaw is kept)."""
        a = obj_up(oi); u = up.astype(np.float64); ax_ = np.cross(a, u); s_ = np.linalg.norm(ax_)
        if s_ > 1e-8:
            rotate_about(oi, _rot_axis(ax_ / s_, np.degrees(np.arctan2(s_, a @ u))).astype(np.float64), bbox_centre(oi))
        PLACE[oi]["tilted"] = True       # R is not a pure yaw of the spec any more (it may carry a spec tilt)

    def rescale(oi, k):
        """Scale glb oi by k about the centre of its base (stays standing where it is)."""
        a_, b_ = ranges[oi][1], ranges[oi][2]
        Vo = obj["V"][a_:b_].astype(np.float64)
        p = (Vo.min(0) + Vo.max(0)) / 2.0
        q = p + up * ((Vo @ up).min() - p @ up)
        c, _ = ANCH[oi]; P_ = PLACE[oi]
        k = float(np.clip(P_["scale"] * k, 0.05, 20.0)) / P_["scale"]
        P_["off"] = k * (c + P_["off"] - q) + q - c
        P_["scale"] *= k

    def placement(oi):
        sp = placed_specs()[oi]
        t, _ = _spec_frame(sp)
        a = obj_up(oi)
        yaw = float(sp.get("yaw", 0.0))
        if PLACE[oi]["tilted"]:                  # its heading: the spec's yaw + R's turn about the yaw axis
            _, ax = ANCH[oi]; ax = ax.astype(np.float64)
            f0 = np.cross(ax, [1.0, 0, 0] if abs(ax[0]) < 0.9 else [0, 0, 1.0]); f1 = PLACE[oi]["R"] @ f0
            f1 = f1 - ax * (f1 @ ax)
            yaw = (yaw + np.degrees(np.arctan2(np.cross(f0, f1) @ ax, f0 @ f1)) + 180.0) % 360.0 - 180.0
        return {"obj": oi, "name": ranges[oi][0], "pos": [round(float(v), 3) for v in t],
                "h": round(float(t @ up), 3), "yaw": round(float(yaw), 1), "scale": sp["scale"],
                "tilt": round(float(np.degrees(np.arccos(np.clip(a @ up, -1, 1)))), 1)}

    def placed_specs():
        """The spec list with the current drags / turns / lifts folded in."""
        out = []
        for oi, sp in enumerate(specs):
            P_ = PLACE[oi] if oi < len(PLACE) else {"off": np.zeros(3), "R": np.eye(3), "yaw": 0.0, "tilted": False, "scale": 1.0}
            q = dict(sp, scale=round(float(sp.get("scale", 1.0)) * P_["scale"], 4))
            if P_["tilted"]:                     # a general rotation: into rot_world, the spec's yaw stays
                E0 = np.asarray(sp["rot_world"], np.float64).reshape(3, 3) if sp.get("rot_world") is not None else np.eye(3)
                q["rot_world"] = np.round(P_["R"] @ E0, 6).tolist()
            else:                                # a pure turn about the yaw axis: folds into the yaw
                q["yaw"] = round(sp.get("yaw", 0.0) + P_["yaw"], 2)
            if "place_xyz" in sp:
                q["place_xyz"] = [round(float(v), 4) for v in np.asarray(sp["place_xyz"]) + P_["off"]]
            else:
                q["place_xz"] = [round(sp["place_xz"][0] + P_["off"][0], 4), round(sp["place_xz"][1] + P_["off"][2], 4)]
                q["floor_y"] = round(sp.get("floor_y", 0.0) + P_["off"][1], 4)
            out.append(q)
        return out

    def apply_objects():
        """Re-place every glb from PLACE, upload to OptiX + the pick mesh."""
        V, N, T, B = V0.copy(), N0.copy(), T0.copy(), B0.copy()
        for oi, (_, a, b) in enumerate(ranges):
            P_ = PLACE[oi]; c, ax = ANCH[oi]
            R = P_["R"].astype(np.float32); sc = P_["scale"]  # about the anchor: stays on its surface
            V[a:b] = ((V0[a:b] - c) @ R.T) * sc + c + P_["off"].astype(np.float32)
            N[a:b] = N0[a:b] @ R.T; T[a:b] = T0[a:b] @ R.T; B[a:b] = B0[a:b] @ R.T
        obj["V"], obj["N"], obj["T"], obj["B"] = V, N, T, B
        GEO["mv"] = f32(V)
        OX.rebuild_mesh(GEO["mv"], mf_t, True)
        if not TEX:
            build_textures()
        A_t = TEX.get("A", None)
        OX.set_object(mf_t, GEO["mv"], f32(N), A_t if A_t is not None else f32(obj["A"]),
                      TEX["R"] if "R" in TEX else f32(np.reshape(obj["R"], -1)),
                      TEX["M"] if "M" in TEX else f32(np.reshape(obj["M"], -1)))
        if use_tex > 0:
            OX.set_object_textures(int(use_tex), TEX["uv"], TEX["mat"], f32(T), f32(B), TEX["bc"], TEX["nm"], TEX["mr"])
        wmesh.points.assign(wp.array(V, dtype=wp.vec3, device=dev)); wmesh.refit()

    # ---- 3DGS raster (composite + reference) and denoiser guides ----
    xyz = torch.from_numpy(C["xyz"]).float().to(dev)
    quats = torch.from_numpy(C["quats"]).float().to(dev)
    scales = torch.from_numpy(C["scales"]).float().to(dev)
    op_orig = torch.from_numpy(np.asarray(C.get("opacity_orig", C["opacity"])).reshape(-1)).float().to(dev)
    op_pt = torch.from_numpy(np.asarray(C["opacity"]).reshape(-1)).float().to(dev)
    sh = torch.from_numpy(np.asarray(C["colors_sh"], np.float32)).to(dev)
    sh_deg = int(round(np.sqrt(sh.shape[1]))) - 1
    guide = torch.cat([torch.from_numpy(np.ascontiguousarray(C["albedo"])).float(),
                       torch.from_numpy(np.ascontiguousarray(C["normals"])).float(),
                       torch.from_numpy(np.asarray(C["rough"]).reshape(-1, 1)).float(),
                       torch.from_numpy(np.asarray(C["metal"]).reshape(-1, 1)).float()], 1).to(dev)
    from graftray.tracer.gbuffer_forward import build_gbuffer
    from graftray.tracer.surfel_pt_render import make_denoiser
    denoise = make_denoiser()

    # ---- top-down map: gaussian density in a band around the capture's eye height ----
    import base64
    A_ = np.array([0, 0, 1.0]) if abs(up[2]) < 0.9 else np.array([1.0, 0, 0])
    A_ = np.cross(A_, up) if FWD is None else FWD - up * (FWD @ up)   # frame.json: along the walls
    A_ /= np.linalg.norm(A_); B_ = np.cross(up, A_)       # the page's horizontal basis
    try:
        _c2ws = [np.array(f["c2w"], np.float64) for f in json.load(open(Path(args.dataset) / "cameras.json"))["frames"]]
        cams = np.array([c_[:3, 3] for c_ in _c2ws])
        cam_f = np.array([c_[:3, 2] for c_ in _c2ws])            # OpenCV: +z looks forward
    except Exception:
        cams = np.zeros((0, 3)); cam_f = np.zeros((0, 3))
    P_ = np.asarray(C["xyz"], np.float64)
    opa_ = np.asarray(C.get("opacity_orig", C["opacity"])).reshape(-1)
    opa_ = 1 / (1 + np.exp(-opa_)) if opa_.min() < 0 else opa_
    hc = float(np.median(cams @ up)) if len(cams) else float(np.median(P_ @ up))
    hh = P_ @ up
    sel = (opa_ > 0.3) & (hh > hc - 1.1) & (hh < hc + 0.6)
    a_, b_ = P_[sel] @ A_, P_[sel] @ B_
    if len(cams):
        ca, cb = cams @ A_, cams @ B_
        lo = np.array([min(np.percentile(a_, 0.5), ca.min()), min(np.percentile(b_, 0.5), cb.min())]) - 0.5
        hi = np.array([max(np.percentile(a_, 99.5), ca.max()), max(np.percentile(b_, 99.5), cb.max())]) + 0.5
    else:
        lo = np.array([np.percentile(a_, 0.5), np.percentile(b_, 0.5)]) - 0.5
        hi = np.array([np.percentile(a_, 99.5), np.percentile(b_, 99.5)]) + 0.5
    MS = 480 / max(hi - lo)                                       # px per metre
    mw, mh = int((hi[0] - lo[0]) * MS) + 1, int((hi[1] - lo[1]) * MS) + 1
    den = np.zeros((mh, mw), np.float32)
    ia, ib = ((a_ - lo[0]) * MS).astype(int), ((b_ - lo[1]) * MS).astype(int)
    ok_ = (ia >= 0) & (ia < mw) & (ib >= 0) & (ib < mh)
    np.add.at(den, (ib[ok_], ia[ok_]), 1)
    den = np.clip(np.log1p(den) / max(np.log1p(np.percentile(den[den > 0], 97)), 1e-6), 0, 1) if (den > 0).any() else den
    mimg = np.stack([28 + den * 200, 29 + den * 196, 32 + den * 186], -1)
    if len(cams):
        ja, jb = ((cams @ A_ - lo[0]) * MS).astype(int), ((cams @ B_ - lo[1]) * MS).astype(int)
        ok2 = (ja >= 0) & (ja < mw) & (jb >= 0) & (jb < mh)
        pass                                                       # the capture cameras: drawn by the page
    _, png = cv2.imencode(".png", mimg[..., ::-1].astype(np.uint8))
    MAP = {"png": "data:image/png;base64," + base64.b64encode(png.tobytes()).decode(), "lo": lo.tolist(),
           "scale": float(MS), "w": mw, "h": mh, "A": A_.tolist(), "B": B_.tolist(), "eye_h": hc,
           "cams": np.round(np.concatenate([cams, cam_f], 1), 3).tolist() if len(cams) else []}
    try:
        from graftray.viewer.pt_viewer_launch import menu_scenes as _scenes
        SCENES = list(_scenes())
    except Exception:
        SCENES = []

    # ---- shared state ----
    c2w0 = None
    if C.get("TOUR") is not None:
        c2w0 = np.linalg.inv(C["TOUR"][0])
    else:
        c2w0 = np.array(json.load(open(Path(args.dataset) / "cameras.json"))["frames"][args.views[0]]["c2w"], np.float64)
    W0, H0 = (args.render_size or [960, 540])
    S = {"pos": c2w0[:3, 3].astype(float).tolist(), "fwd": c2w0[:3, 2].astype(float).tolist(),
         "W": int(W0), "H": int(H0), "fov": float(args.fov_deg or 60.0),
         "spp_target": int(args.spp), "spp_step": int(args.serve_spp_step), "max_depth": int(args.max_depth),
         "denoise": bool(args.denoise), "mode": "3dgs", "exposure": float(args.exposure), "k": 1.0,
         "roi": True, "roi_margin": 0.35,
         "ver": 0, "obj_ver": 0}
    if args.serve_init:
        _init = json.loads(open(args.serve_init).read() if Path(args.serve_init).exists() else args.serve_init)
        for k_ in ("W", "H", "fov", "spp_target", "spp_step", "max_depth", "denoise", "mode", "exposure", "k", "roi", "roi_margin", "pos", "fwd"):
            if k_ in _init:
                S[k_] = _init[k_]
    SESSION = f"{time.time():.0f}"           # a restarted server: the page drops its old camera
    lock = threading.Lock()
    cmds = []
    frame = {"jpg": None, "info": None, "n": 0}
    loop_ref = {}

    def w2c_c2w(pos, fwd):
        f = np.asarray(fwd, np.float64); f /= max(np.linalg.norm(f), 1e-9)
        r = np.cross(f, up); r /= max(np.linalg.norm(r), 1e-9)
        d = np.cross(f, r)
        c2w = np.eye(4); c2w[:3, :3] = np.stack([r, d, f], 1); c2w[:3, 3] = pos
        return c2w.astype(np.float32)

    def intr(W, H, fov):
        fx = (W / 2.0) / np.tan(np.radians(fov) / 2.0)
        return fx, fx, W / 2.0, H / 2.0

    # ---- lights the page adds: point lights (OptiX delta lights) and one-sided area rects, both
    # in the "with" pass only, like the objects: in composite mode what they light shows up through
    # the with / without ratio. Kept in <state>/lights.json.
    LIGHTS = []
    LSEL = {"i": None}
    LPATH = Path(args.serve_state) / "lights.json" if args.serve_state else None
    if LPATH is not None and LPATH.exists():
        try:
            LIGHTS.extend(json.load(open(LPATH)))
            print(f"[lights] {len(LIGHTS)} from {LPATH}", flush=True)
        except Exception as e_:
            print(f"[lights] {LPATH}: {e_}", flush=True)

    def follow_lamps():
        """Attached lights sit at their lamp's bulb (the glb may have moved / turned / scaled)."""
        for l_ in LIGHTS:
            at = l_.get("attach")
            if not at or obj is None:
                continue
            oi = next((i_ for i_, r_ in enumerate(ranges) if r_[0] == at["obj"]), None)
            if oi is None:
                continue
            _, _, c_ = lamp_parts(oi)
            l_["pos"] = (np.asarray(c_, np.float64) + up * float(at.get("dy", 0.0))).round(4).tolist()

    FACET_LOG = {}
    SPOT_CACHE = {}

    def spot_opening(oi, bm, c_):
        """(centre, outward axis, radius) of a lamp head's opening: from the bulb centre, the
        directions that escape the lamp's own body are the opening; the rim is where the body's
        vertices around that axis end. Cached until the glb moves."""
        a_, b_ = ranges[oi][1], ranges[oi][2]
        key = (oi, round(float(obj["V"][a_:b_].sum()), 3))
        if key in SPOT_CACHE:
            return SPOT_CACHE[key]
        import trimesh
        Vo = obj["V"][a_:b_].astype(np.float64); F_ = obj["F"].reshape(-1, 3)
        Fo = F_[(F_[:, 0] >= a_) & (F_[:, 0] < b_)] - a_
        Fo = Fo[~bm[Fo[:, 0]]]                                   # the body without the bulb
        tm = trimesh.Trimesh(Vo, Fo, process=False)
        R_ = 0.5 * float(np.linalg.norm(Vo.max(0) - Vo.min(0)))
        n_ = 600; i_ = np.arange(n_) + 0.5; ph = np.arccos(1 - 2 * i_ / n_); th = np.pi * (1 + 5 ** 0.5) * i_
        D_ = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)
        hit = np.zeros(n_, bool)
        _, ri, _ = tm.ray.intersects_location(np.tile(c_, (n_, 1)), D_, multiple_hits=False)
        hit[ri] = True
        if hit.all():
            ax = -up.astype(np.float64)
        else:
            ax = D_[~hit].mean(0); ax = ax / (np.linalg.norm(ax) or 1.0)
        d_ = Vo - c_; s_ = d_ @ ax; r_ = np.linalg.norm(d_ - np.outer(s_, ax), axis=1)
        near = (np.linalg.norm(d_, axis=1) < 0.6 * R_) & (s_ > 0) & (r_ < 0.5 * R_)
        if near.sum() >= 3:
            # inside the head: 70% of the way from the bulb to the rim, sized to the head's inner wall there
            t_rim = float(np.percentile(s_[near], 95)); t_ = 0.7 * t_rim
            ring = near & (np.abs(s_ - t_) < 0.05 * R_)
            if ring.sum() >= 3:                           # centre on the wall ring, radius to its inner side
                perp = d_[ring] - np.outer(s_[ring], ax); off = perp.mean(0)
                ro = float(np.linalg.norm(perp - off, axis=1).min()) * 0.9
            else:
                off, ro = np.zeros(3), 0.02
        else:
            t_, off, ro = 0.0, np.zeros(3), 0.02
        out_ = (c_ + ax * t_ + off, ax, max(ro, 0.01))
        if len(SPOT_CACHE) > 16:
            SPOT_CACHE.clear()
        SPOT_CACHE[key] = out_
        return out_

    def shade_facets(l_, N_=16, eps=0.004):
        """One-sided area rects wrapping a lit lamp's shade, facing out: the light a
        translucent shade gives off (soft, sideways). Per angular sector of the shade's
        vertices about the lamp axis: its outer radius at the bottom and at the top."""
        at = l_.get("attach") or {}
        oi = next((i_ for i_, r_ in enumerate(ranges) if r_[0] == at.get("obj")), None)
        if oi is None:
            return []
        bm, sm, c_ = lamp_parts(oi)
        if sm is None:
            if bm is None:
                return []
            # a bulb in a head, no shade (desk lamp): one rect across the head's opening, facing out of
            # it, with the flux a point light of intensity `power` would send into that hemisphere
            _, ax, _ = spot_opening(oi, bm, c_)
            e1 = np.cross(ax, [1.0, 0, 0] if abs(ax[0]) < 0.9 else [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
            # on the bulb's face towards the opening, the bulb's cross-section: always inside the head
            Vb = obj["V"][ranges[oi][1]:ranges[oi][2]][bm].astype(np.float64); d_ = Vb - c_
            h1 = max(float((d_ @ e1).max() - (d_ @ e1).min()), 0.01) / 2; h2 = max(float((d_ @ e2).max() - (d_ @ e2).min()), 0.01) / 2
            ctr = c_ + ax * (float((d_ @ ax).max()) + 0.003) + e1 * float(((d_ @ e1).max() + (d_ @ e1).min()) / 2) \
                + e2 * float(((d_ @ e2).max() + (d_ @ e2).min()) / 2)
            hs_ = float(np.sqrt(h1 * h2))
            L_s = l_["power"] * 2 * np.pi / (np.pi * 4 * h1 * h2)
            key_ = (at.get("obj"), "spot", tuple(np.round(ctr, 3)), round(float(hs_), 3))
            if FACET_LOG.get(at.get("obj")) != key_:
                FACET_LOG[at.get("obj")] = key_
                print(f"[lamp] {at.get('obj')}: spot light across the opening at {np.round(ctr, 3).tolist()} "
                      f"facing {np.round(ax, 2).tolist()}, half {hs_:.3f} m (L {L_s:.1f})", flush=True)
            return [(ctr, e1, e2, ax, [h1, h2], [c * L_s for c in l_["color"]])]
        Vs = obj["V"][ranges[oi][1]:ranges[oi][2]][sm].astype(np.float64)
        a_ = obj_up(oi); a_ /= np.linalg.norm(a_)
        e1 = np.cross(a_, [1.0, 0, 0] if abs(a_[0]) < 0.9 else [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(a_, e1)
        d_ = Vs - c_; h_ = d_ @ a_; rv = d_ - np.outer(h_, a_); r_ = np.linalg.norm(rv, axis=1)
        th = np.arctan2(rv @ e2, rv @ e1) % (2 * np.pi); sec = np.minimum((th / (2 * np.pi) * N_).astype(int), N_ - 1)
        out_ = []
        # opening radiance: the flux a point light of intensity `power` at the bulb sends through an
        # opening (solid angle w), spread over its area A -> I w / (pi A); the sides `glow` x 1/4 of it
        hh_ = max(h_.max(), -h_.min(), 1e-3); rr_ = float(np.percentile(r_, 50))
        w_ = 2 * np.pi * (1 - hh_ / np.hypot(hh_, rr_)); A_ = np.pi * rr_ ** 2
        L_open = l_["power"] * w_ / (np.pi * A_)
        L_ = [c * L_open * 0.25 * float(at["glow"]) for c in l_["color"]]
        for k in range(N_):
            m_ = sec == k
            if m_.sum() < 3:
                continue
            hk, rk = h_[m_], r_[m_]; lo_, hi_ = hk.min(), hk.max(); band = 0.2 * (hi_ - lo_) + 1e-4
            rb = rk[hk <= lo_ + band].max() + eps; rt = rk[hk >= hi_ - band].max() + eps
            ph = (k + 0.5) / N_ * 2 * np.pi; d = np.cos(ph) * e1 + np.sin(ph) * e2; t = -np.sin(ph) * e1 + np.cos(ph) * e2
            Pb = c_ + a_ * lo_ + d * rb; Pt = c_ + a_ * hi_ + d * rt
            v = Pt - Pb; hl = np.linalg.norm(v) / 2
            if hl < 1e-4:
                continue
            v /= 2 * hl; n = np.cross(t, v)
            if n @ d < 0:
                n = -n
            out_.append(((Pb + Pt) / 2, t, v, n, [0.5 * (rb + rt) * np.tan(np.pi / N_), hl], L_))
        # the two openings: squares of the opening's area, facing up / down the axis
        L_o = [c * L_open for c in l_["color"]]
        for sgn, hh in ((1.0, h_.max()), (-1.0, h_.min())):
            band = 0.1 * (h_.max() - h_.min()) + 1e-4
            ring = r_[np.abs(h_ - hh) <= band]
            if len(ring) < 3:
                continue
            ro = float(np.percentile(ring, 20)) * 0.95          # inner rim, not the outer lip
            hs_ = ro * np.sqrt(np.pi) / 2                      # square of the disc's area
            out_.append((c_ + a_ * (hh + sgn * 0.003), e1, e2, a_ * sgn, [hs_, hs_], L_o))
        key_ = (at.get("obj"), len(out_), round(float(L_open), 2))
        if FACET_LOG.get(at.get("obj")) != key_:
            FACET_LOG[at.get("obj")] = key_
            print(f"[lamp] {at.get('obj')}: {len(out_) - 2} side facets (L {L_[0]:.2f}) + openings at "
                  f"{[np.round(o_[0], 3).tolist() for o_ in out_[-2:]]} n {[np.round(o_[3], 2).tolist() for o_ in out_[-2:]]} "
                  f"half {[round(o_[4][0], 3) for o_ in out_[-2:]]} (L {L_open:.2f})", flush=True)
        return out_

    def light_arrays():
        """(point pos, point I, rect list with the added area lights and lamp-shade facets appended)."""
        follow_lamps()
        present = {r_[0] for r_ in ranges}
        live = [l_ for l_ in LIGHTS if not l_.get("attach") or l_["attach"].get("obj") in present]
        pts = [l_ for l_ in live if l_["kind"] == "point" and not (l_.get("attach") and shade_facets(l_))]
        P_ = torch.tensor([l_["pos"] for l_ in pts], dtype=torch.float32).reshape(-1, 3)
        I_ = torch.tensor([[c_ * l_["power"] for c_ in l_["color"]] for l_ in pts], dtype=torch.float32).reshape(-1, 3)
        rs = [l_ for l_ in live if l_["kind"] == "area"]
        extra = [f_ for l_ in live if l_.get("attach") for f_ in shade_facets(l_)]
        if not rs and not extra:
            return P_, I_, ox_rects
        for l_ in rs:
            n_ = np.asarray(l_["n"], np.float64); n_ /= np.linalg.norm(n_)
            a_ = np.cross(n_, [0, 0, 1.0] if abs(n_[2]) < 0.9 else [1.0, 0, 0]); a_ /= np.linalg.norm(a_); b_ = np.cross(n_, a_)
            extra.append((l_["pos"], a_, b_, n_, [l_["size"][0] / 2, l_["size"][1] / 2], [c_ * l_["power"] for c_ in l_["color"]]))
        cols = [torch.from_numpy(np.array([e_[k] for e_ in extra], np.float32)).cuda() for k in range(6)]
        return P_, I_, [torch.cat([ox_rects[k].reshape(-1, *cols[k].shape[1:]), cols[k]], 0) for k in range(6)]

    def light_marks(c2w, W, H, fov):
        fx, fy, cx, cy = intr(W, H, fov); w2c = np.linalg.inv(c2w.astype(np.float64)); out_ = []
        for i_, l_ in enumerate(LIGHTS):
            q_ = w2c[:3, :3] @ np.asarray(l_["pos"]) + w2c[:3, 3]
            if q_[2] > 0.05:
                out_.append([i_, round(fx * q_[0] / q_[2] + cx, 1), round(fy * q_[1] / q_[2] + cy, 1), l_["kind"]])
        return out_

    def lights_msg(msg=None, changed=True):
        r_ = {"t": "lights", "items": [f"{l_['kind']} {i_ + 1}" + (f" ({l_['attach']['obj']})" if l_.get("attach") else "")
                                       for i_, l_ in enumerate(LIGHTS)],
              "sel": -1 if LSEL["i"] is None else LSEL["i"],
              "cur": LIGHTS[LSEL["i"]] if LSEL["i"] is not None else None, "changed": changed}
        if msg:
            r_["msg"] = msg
        return r_

    def save_lights():
        if LPATH is not None:
            json.dump(LIGHTS, open(LPATH, "w"), indent=1)

    def surface_at(px, py):
        """World point + normal (towards the camera) of the room surface under a pixel."""
        c2w = w2c_c2w(S["pos"], S["fwd"]); W_, H_ = S["W"], S["H"]
        _, dep = raster(c2w, W_, H_, S["fov"], "rgb"); dep = dep.cpu().numpy()
        fx, fy, cx, cy = intr(W_, H_, S["fov"])
        def P(x_, y_):
            x_ = int(min(max(x_, 0), W_ - 1)); y_ = int(min(max(y_, 0), H_ - 1)); z_ = float(dep[y_, x_])
            z_ = z_ if 0.05 < z_ < 50 else 2.0
            return c2w[:3, :3] @ np.array([(x_ + 0.5 - cx) / fx * z_, (y_ + 0.5 - cy) / fy * z_, z_]) + c2w[:3, 3]
        p0 = P(px, py); s_ = max(2, W_ // 128)
        n_ = np.cross(P(px + s_, py) - P(px - s_, py), P(px, py + s_) - P(px, py - s_))
        n_ = n_ / (np.linalg.norm(n_) or 1.0)
        if n_ @ (c2w[:3, 3] - p0) < 0:
            n_ = -n_
        u_ = up.astype(np.float64)                 # the depth-gradient normal is noisy: snap ceilings / floors
        if abs(n_ @ u_) > 0.6:                     # to the vertical, walls to the horizontal
            n_ = u_ * np.sign(n_ @ u_)
        elif abs(n_ @ u_) < 0.4:
            n_ = n_ - u_ * (n_ @ u_); n_ /= np.linalg.norm(n_)
        return p0.astype(np.float64), n_

    def trace(c2w, W, H, fov, spp, depth, seed, show, roi=None):
        """roi (x0, y0, w, h): trace only that window of the W x H image -- the
        same camera with the principal point shifted, so no kernel change."""
        P_, I_, rects_w = light_arrays()          # set every pass: a removed light must not linger in OptiX
        if show:
            OX.set_point_lights(P_, I_, 0.0); rects = rects_w
        else:
            OX.set_point_lights(P_[:0], I_[:0], 0.0); rects = ox_rects
        if obj is not None:
            OX.rebuild_mesh(GEO["mv"], mf_t, bool(show))
        fx, fy, cx, cy = intr(W, H, fov)
        if roi is not None:
            x0, y0, W, H = roi; cx -= x0; cy -= y0
        out = torch.zeros(H * W, 3, device=dev)
        c = lambda i: torch.from_numpy(c2w[:3, i].copy())
        OX.render(c(3), c(0), c(1), c(2), float(fx), float(fy), float(cx), float(cy), W, H, *rects,
                  int(spp), int(depth), args.rr_start, float(args.shadow_eps), 1,
                  0 if args.no_terminator_fix else 1, int(seed), float(args.clamp), out,
                  torch.zeros(0, dtype=torch.int32, device=dev), ox_empty[0], ox_empty[0], ox_empty[1], args.spp_chunk)
        torch.cuda.synchronize()
        return out.reshape(H, W, 3)

    def raster(c2w, W, H, fov, mode):
        fx, fy, cx, cy = intr(W, H, fov)
        K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=torch.float32, device=dev)[None]
        w2c = torch.linalg.inv(torch.from_numpy(c2w).to(dev))[None]
        with torch.no_grad():
            if mode == "rgb":
                img, _, _ = rasterization(xyz, quats, scales, op_orig, sh, w2c, K, W, H, sh_degree=sh_deg,
                                          near_plane=0.01, render_mode="RGB+ED")
                return img[0, ..., :3].clamp(0, 1), img[0, ..., 3]
            gb = build_gbuffer(xyz, quats, scales, op_pt, guide, w2c[0], K, W, H)
            return gb["alb"].reshape(H, W, 3), gb["nrm"].reshape(H, W, 3)

    def obj_mask(c2w, W, H, fov, depth_gs):
        fx, fy, cx, cy = intr(W, H, fov)
        t = wp.zeros(W * H, dtype=wp.float32, device=dev); f = wp.zeros(W * H, dtype=wp.int32, device=dev)
        wp.launch(_cast, dim=W * H, device=dev, inputs=[wmesh.id, wp.vec3(*c2w[:3, 3].tolist()),
                  wp.vec3(*c2w[:3, 0].tolist()), wp.vec3(*c2w[:3, 1].tolist()), wp.vec3(*c2w[:3, 2].tolist()),
                  float(fx), float(fy), float(cx), float(cy), W, t, f])
        tt = wp.to_torch(t).reshape(H, W)
        ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
        cosang = 1.0 / torch.sqrt(((xs + 0.5 - cx) / fx) ** 2 + ((ys + 0.5 - cy) / fy) ** 2 + 1)
        return (tt < 1e29) & (tt * cosang < depth_gs + 1e-3)

    def glow_image(c2w, W, H, fov, depth_gs):
        """Radiance added where the camera sees a lit lamp's shade (the PT has no emissive
        meshes: a translucent shade glowing from inside is painted on)."""
        G_ = torch.zeros(H, W, 3, device=dev)
        lit = [l_ for l_ in LIGHTS if l_.get("attach") and float(l_["attach"].get("glow", 0)) > 0]
        if not lit or obj is None or wmesh is None:
            return G_
        fx, fy, cx, cy = intr(W, H, fov)
        t = wp.zeros(W * H, dtype=wp.float32, device=dev); f = wp.zeros(W * H, dtype=wp.int32, device=dev)
        wp.launch(_cast, dim=W * H, device=dev, inputs=[wmesh.id, wp.vec3(*c2w[:3, 3].tolist()),
                  wp.vec3(*c2w[:3, 0].tolist()), wp.vec3(*c2w[:3, 1].tolist()), wp.vec3(*c2w[:3, 2].tolist()),
                  float(fx), float(fy), float(cx), float(cy), W, t, f])
        tt = wp.to_torch(t).reshape(H, W); ff = wp.to_torch(f).reshape(H, W).long()
        ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
        cosang = 1.0 / torch.sqrt(((xs + 0.5 - cx) / fx) ** 2 + ((ys + 0.5 - cy) / fy) ** 2 + 1)
        seen = (tt < 1e29) & (tt * cosang < depth_gs + 1e-3)
        F_ = torch.from_numpy(obj["F"].reshape(-1, 3)[:, 0].astype(np.int64)).to(dev)
        vtx = F_[ff.clamp(0, len(F_) - 1)]
        for l_ in lit:
            oi = next((i_ for i_, r_ in enumerate(ranges) if r_[0] == l_["attach"]["obj"]), None)
            if oi is None:
                continue
            _, sm, _ = lamp_parts(oi)
            if sm is None:
                continue
            shade_v = torch.zeros(len(obj["V"]), dtype=torch.bool, device=dev)
            shade_v[ranges[oi][1]:ranges[oi][2]] = torch.from_numpy(sm).to(dev)
            m_ = seen & shade_v[vtx]
            G_[m_] += torch.tensor([c_ * l_["power"] * float(l_["attach"]["glow"]) for c_ in l_["color"]], device=dev)
        return G_

    def compute_roi(c2w, W, H, fov, margin):
        """Screen window of the objects' projected bbox, grown by margin x its size
        on every side (1.5x below: the floor shadow) -- shadows / reflections
        further out are cut. None when no object is in view."""
        fx, fy, cx, cy = intr(W, H, fov)
        w2c = np.linalg.inv(c2w.astype(np.float64))
        P = obj["V"] @ w2c[:3, :3].T + w2c[:3, 3]
        P = P[P[:, 2] > 0.05]
        if len(P) == 0:
            return None
        u = fx * P[:, 0] / P[:, 2] + cx; v = fy * P[:, 1] / P[:, 2] + cy
        x0, x1, y0, y1 = u.min(), u.max(), v.min(), v.max()
        if x1 < 0 or y1 < 0 or x0 > W or y0 > H:
            return None
        s = max(x1 - x0, y1 - y0) * margin
        x0 = int(max(0, np.floor(x0 - s))); x1 = int(min(W, np.ceil(x1 + s)))
        y0 = int(max(0, np.floor(y0 - s))); y1 = int(min(H, np.ceil(y1 + 1.5 * s)))
        return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))

    def dn(img, alb, nrm):
        return torch.from_numpy(denoise(np.clip(img.cpu().numpy(), 0, None), alb.cpu().numpy(), nrm.cpu().numpy())).to(dev)

    def pick_ray(x, y):
        c2w = w2c_c2w(S["pos"], S["fwd"]); fx, fy, cx, cy = intr(S["W"], S["H"], S["fov"])
        d = c2w[:3, :3] @ np.array([(x + 0.5 - cx) / fx, (y + 0.5 - cy) / fy, 1.0], np.float32)
        return c2w[:3, 3].astype(np.float64), d / np.linalg.norm(d)

    # ---- scene lights: the light json's windows / lamps (rects) and the Gaussians cleared for them ----
    # Editable at run time: on/off, radiance, size, the clearing slab's thickness, new ones marked by a
    # box on the image (box_light_select's selection + rect fit on the current view). The PT opacities
    # are recomputed and handed to OptiX (set_gaussians: no rebuild), the rects to every launch.
    from types import SimpleNamespace
    OPO = np.asarray(C.get("opacity_orig", C["opacity"]), np.float32).reshape(-1)
    DCL = np.asarray(C.get("dc_lum", np.ones(len(OPO))), np.float32).reshape(-1)
    EM0 = (C["em"].max(dim=1).values > 0).numpy() if C.get("em") is not None else np.zeros(len(OPO), bool)
    EMX = np.zeros(len(OPO), bool)                     # Gaussians of lights marked in the viewer
    KEEP_DARK = float(getattr(args, "slab_keep_dark", 0.45))
    SLW = []
    for r_ in C.get("recs") or []:
        w_ = r_["w"]
        SLW.append({"name": str(w_.get("name", f"light {len(SLW) + 1}")), "center": list(map(float, w_["center"])),
                    "u": list(map(float, w_["u"])), "v": list(map(float, w_["v"])), "normal": list(map(float, w_["normal"] if w_.get("normal") is not None
                                                   else np.cross(w_["u"], w_["v"]) / np.linalg.norm(np.cross(w_["u"], w_["v"])))),
                    "half_size": list(map(float, w_["half_size"])), "L": [float(x) for x in np.asarray(r_["L"]).reshape(-1)[:3]],
                    "on": True, "thick": float(w_.get("clear_thick", args.clear_emitter_slab))})
    SLS = {"sel": None, "gt": None, "cleared": None}

    def sl_opacity():
        """PT opacity: the original, minus the emitter Gaussians, minus each lit rect's slab (dark frame kept)."""
        op_ = OPO.copy(); clr = EM0 | EMX
        X_ = np.asarray(C["xyz"], np.float32)
        for w_ in SLW:
            if not w_["on"] or w_["thick"] <= 0:
                continue
            c_ = np.asarray(w_["center"], np.float32); d_ = X_ - c_
            un = lambda a: np.asarray(a, np.float32) / (np.linalg.norm(a) + 1e-9)
            sl = (np.abs(d_ @ un(w_["u"])) <= w_["half_size"][0]) & (np.abs(d_ @ un(w_["v"])) <= w_["half_size"][1]) \
                & (np.abs(d_ @ un(w_["normal"])) <= w_["thick"]) & (DCL >= KEEP_DARK)
            clr |= sl
        op_[clr] = 0.0
        return op_, clr

    def sl_apply():
        """Push the scene lights to OptiX: opacities and rects."""
        nonlocal ox_rects, op_pt
        if SLS["gt"] is None:
            SLS["gt"] = [f32(C["xyz"]), f32(C["quats"]), f32(C["scales"]), f32(C["normals"]), f32(C["albedo"]),
                         f32(np.reshape(C["metal"], -1)), f32(np.reshape(C["rough"], -1))]
        op_, clr = sl_opacity()
        g_ = SLS["gt"]
        OX.set_gaussians(g_[0], g_[1], g_[2], f32(op_), g_[3], g_[4], g_[5], g_[6])
        op_pt = torch.from_numpy(op_).float().to(dev)
        SLS["cleared"] = torch.from_numpy(clr.astype(np.float32)).to(dev)
        on = [w_ for w_ in SLW if w_["on"]]
        if on:
            ox_rects = [torch.from_numpy(np.array([w_[k] for w_ in on], np.float32)).cuda()
                        for k in ("center", "u", "v", "normal", "half_size", "L")]
        else:
            ox_rects = [torch.zeros(0, 3, device=dev)] * 4 + [torch.zeros(0, 2, device=dev), torch.zeros(0, 3, device=dev)]
        with lock:
            S["ver"] += 1

    def sl_msg(msg=None):
        r_ = {"t": "slights", "items": [{k_: w_[k_] for k_ in ("name", "on", "L", "half_size", "thick")} for w_ in SLW],
              "sel": -1 if SLS["sel"] is None else SLS["sel"], "cleared": int((EM0 | EMX).sum())}
        if msg:
            r_["msg"] = msg
        return r_

    def sl_marks(c2w, W, H, fov):
        """Screen corners of every rect (for the page's outlines)."""
        fx, fy, cx, cy = intr(W, H, fov); w2c = np.linalg.inv(c2w.astype(np.float64)); out_ = []
        for i_, w_ in enumerate(SLW):
            c_, u_, v_ = (np.asarray(w_[k], np.float64) for k in ("center", "u", "v")); hs = w_["half_size"]
            pts = []
            for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                q_ = w2c[:3, :3] @ (c_ + u_ * a_ * hs[0] + v_ * b_ * hs[1]) + w2c[:3, 3]
                if q_[2] < 0.05:
                    pts = None; break
                pts.append([round(fx * q_[0] / q_[2] + cx, 1), round(fy * q_[1] / q_[2] + cy, 1)])
            if pts:
                out_.append([i_, int(w_["on"]), pts])
        return out_

    def sl_mark(x0, y0, x1, y1, kind):
        """A new light from a box on the current view (box_light_select's selection and rect fit)."""
        import graftray.lights.box_light_select as BLS
        c2w = w2c_c2w(S["pos"], S["fwd"]); W_, H_ = S["W"], S["H"]
        fx, fy, cx, cy = intr(W_, H_, S["fov"])
        _, dep = raster(c2w, W_, H_, S["fov"], "rgb")
        w2c = np.linalg.inv(c2w.astype(np.float64)).astype(np.float32)
        K_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
        ns = SimpleNamespace(dilate=0.0, depth_front=0.10, depth_back=0.20, opacity_thresh=0.05, plane_tol=0.05,
                             ransac_iters=300, extent_tol=0.02, min_gaussians=100, size_quantile=0.0, margin=1.0)
        X_ = np.asarray(C["xyz"], np.float32)
        idx = BLS.gaussians_in_box(X_, OPO, w2c, K_, W_, H_, (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)),
                                   dep.cpu().numpy(), ns)
        if len(idx) < ns.min_gaussians:
            return {"t": "status", "msg": f"only {len(idx)} Gaussians in that box -- draw it over the window / lamp"}
        room = np.asarray(S["pos"], np.float64)
        rf = BLS.fit_rect(X_[idx].astype(np.float64), OPO[idx].astype(np.float64), room, up.astype(np.float64), ns,
                          np.random.default_rng(0))
        EMX[idx[rf["inl"]]] = True
        Ls = [w_["L"] for w_ in SLW if w_["on"]]
        L0 = list(map(float, np.median(np.array(Ls), 0))) if Ls else [10.0, 10.0, 10.0]
        SLW.append({"name": f"{kind} {len(SLW) + 1} (marked)", "center": rf["center"].tolist(), "u": rf["u"].tolist(),
                    "v": rf["v"].tolist(), "normal": rf["normal"].tolist(), "half_size": [float(h_) for h_ in rf["half_size"]],
                    "L": L0, "on": True, "thick": float(args.clear_emitter_slab), "kind": kind})
        SLS["sel"] = len(SLW) - 1; sl_apply()
        hs = SLW[-1]["half_size"]
        print(f"[slight] marked {kind}: {2 * hs[0]:.2f} x {2 * hs[1]:.2f} m at {np.round(rf['center'], 2).tolist()}, "
              f"{int(rf['inl'].sum())} Gaussians, plane rms {rf['rms']:.3f}", flush=True)
        return sl_msg(f"marked {kind} {len(SLW)}: {2 * hs[0]:.2f} x {2 * hs[1]:.2f} m (radiance from the others -- fit it later)")

    # ---- SAM picks (light_picker.py's logic): click on a window / lamp in the 3DGS view, SAM segments it
    # from the + / - clicks, confirm -> surface Gaussians under the mask -> RANSAC rect with the kind's
    # orientation prior (window vertical, ceiling light horizontal); a pick can be added to the selected light.
    SAMS = {"pred": None, "key": None, "pts": [], "labels": [], "masks": None, "scores": None, "k": 0,
            "rgb": None, "depth": None, "c2w": None, "WH": None}
    SAM_CKPT = __import__("os").environ.get("GRAFTRAY_SAM_CKPT", str(__import__("graftray.paths", fromlist=["paths"]).REPO_ROOT / "checkpoints" / "sam_vit_h_4b8939.pth"))

    def sam_frame():
        """The 3DGS image SAM sees: the current view at <= 1024 px (the PT preview may be 128 px)."""
        key = (tuple(np.round(S["pos"], 5)), tuple(np.round(S["fwd"], 5)), S["W"], S["H"], S["fov"])
        if SAMS["key"] != key:
            k_ = 1024.0 / max(S["W"], S["H"]); Wp, Hp = int(round(S["W"] * k_)), int(round(S["H"] * k_))
            c2w = w2c_c2w(S["pos"], S["fwd"])
            with torch.no_grad():
                rgb, dep = raster(c2w, Wp, Hp, S["fov"], "rgb")
            SAMS.update(key=key, rgb=(rgb.cpu().numpy() * 255 + 0.5).astype(np.uint8), depth=dep.cpu().numpy(),
                        c2w=c2w, WH=(Wp, Hp), pts=[], labels=[], masks=None, emb=False)
        if SAMS["pred"] is None:
            from segment_anything import sam_model_registry, SamPredictor
            t_ = time.time()
            SAMS["pred"] = SamPredictor(sam_model_registry["vit_h"](checkpoint=SAM_CKPT).to(dev).eval())
            print(f"[slight] SAM vit_h loaded ({time.time() - t_:.1f}s)", flush=True)
        if not SAMS["emb"]:
            with torch.no_grad():
                SAMS["pred"].set_image(SAMS["rgb"])
            SAMS["emb"] = True

    def sam_run():
        with torch.no_grad():
            masks, scores, _ = SAMS["pred"].predict(point_coords=np.array(SAMS["pts"], np.float32),
                                                    point_labels=np.array(SAMS["labels"], np.int32),
                                                    multimask_output=len(SAMS["pts"]) == 1)
        o_ = np.argsort(-scores)
        SAMS.update(masks=[masks[i] for i in o_], scores=[float(scores[i]) for i in o_], k=0)

    def sam_msg(msg=None):
        import base64, io
        from PIL import Image
        r_ = {"t": "slmask", "png": None, "pts": [[x / SAMS["WH"][0], y / SAMS["WH"][1]] for x, y in SAMS["pts"]] if SAMS["WH"] else [],
              "labels": SAMS["labels"], "k": SAMS["k"], "n": len(SAMS["masks"] or [])}
        if SAMS["masks"]:
            m_ = SAMS["masks"][SAMS["k"]]; a_ = np.zeros((*m_.shape, 4), np.uint8); a_[m_] = (106, 208, 255, 120)
            b_ = io.BytesIO(); Image.fromarray(a_, "RGBA").save(b_, format="PNG")
            r_["png"] = "data:image/png;base64," + base64.b64encode(b_.getvalue()).decode()
            r_["score"] = round(SAMS["scores"][SAMS["k"]], 3)
        if msg:
            r_["msg"] = msg
        return r_

    def wq(x, w, q):
        o_ = np.argsort(x); c_ = np.cumsum(w[o_]) / w.sum()
        return float(x[o_][np.searchsorted(c_, q).clip(0, len(x) - 1)])

    def sl_refit(w_, cam_pos):
        """light_picker's refit: fit_rect, then the kind's prior on the orientation."""
        import graftray.lights.box_light_select as BLS
        geo = SimpleNamespace(plane_tol=0.05, ransac_iters=300, extent_tol=0.02, min_gaussians=50, size_quantile=0.0, margin=1.0)
        X_ = np.asarray(C["xyz"], np.float64); P = X_[w_["idx"]]; wt = OPO[w_["idx"]].astype(np.float64)
        upv = up.astype(np.float64); cam_pos = np.asarray(cam_pos, np.float64)
        r = BLS.fit_rect(P, wt, cam_pos, upv, geo, np.random.default_rng(0))
        n = np.asarray(r["normal"], np.float64)
        if w_["kind"] in ("window", "ceiling_light"):
            if w_["kind"] == "window":
                n = n - (n @ upv) * upv
                if np.linalg.norm(n) < 1e-6:
                    n = cam_pos - P.mean(0); n = n - (n @ upv) * upv
                n /= np.linalg.norm(n); v = upv.copy(); u = np.cross(v, n)
            else:
                n = upv.copy(); e = np.array([1.0, 0, 0]) if abs(upv[0]) < 0.9 else np.array([0, 0, 1.0])
                u = e - (e @ n) * n; u /= np.linalg.norm(u); v = np.cross(n, u)
            if n @ (cam_pos - np.asarray(r["center"])) < 0:       # emit towards the side it was picked from
                n = -n; u = -u
            h = P @ n; d0 = wq(h, wt, 0.5); inl = np.abs(h - d0) < geo.plane_tol
            if inl.sum() < 10:
                inl = np.ones(len(P), bool)
            du, dv = P[inl] @ u, P[inl] @ v
            lo = np.array([wq(du, wt[inl], 0.0), wq(dv, wt[inl], 0.0)]); hi = np.array([wq(du, wt[inl], 1.0), wq(dv, wt[inl], 1.0)])
            hs = 0.5 * (hi - lo); mid = 0.5 * (hi + lo)
            r = dict(center=n * d0 + u * mid[0] + v * mid[1], u=u, v=v, normal=n, half_size=hs,
                     rms=float(np.sqrt(np.average((h[inl] - d0) ** 2, weights=wt[inl]))))
        for k_ in ("center", "u", "v", "normal"):
            w_[k_] = [float(x) for x in np.asarray(r[k_]).reshape(-1)[:3]]
        w_["half_size"] = [float(max(x, 0.02)) for x in np.asarray(r["half_size"]).reshape(-1)[:2]]
        return float(r["rms"])

    def sam_confirm(kind, into):
        if not SAMS["masks"]:
            return {"t": "status", "msg": "click on a window / lamp first"}
        mask = SAMS["masks"][SAMS["k"]]; Wp, Hp = SAMS["WH"]; fx, fy, cx, cy = intr(Wp, Hp, S["fov"])
        X_ = np.asarray(C["xyz"], np.float32); w2c = np.linalg.inv(SAMS["c2w"].astype(np.float64))
        cam = X_ @ w2c[:3, :3].T.astype(np.float32) + w2c[:3, 3].astype(np.float32); z = cam[:, 2]; ok = z > 0.05
        u_ = fx * cam[:, 0] / np.where(ok, z, 1) + cx; v_ = fy * cam[:, 1] / np.where(ok, z, 1) + cy
        ok &= (u_ >= 0) & (u_ < Wp) & (v_ >= 0) & (v_ < Hp) & (OPO > 0.05)
        idx = np.nonzero(ok)[0]; ui = u_[idx].astype(int); vi = v_[idx].astype(int)
        inm = mask[vi, ui]; idx, ui, vi = idx[inm], ui[inm], vi[inm]
        dp = SAMS["depth"][vi, ui]
        idx = idx[(dp > 0.1) & (z[idx] > dp - 0.10) & (z[idx] < dp + 0.20)]
        if len(idx) < 50:
            return {"t": "status", "msg": f"only {len(idx)} surface Gaussians under the mask -- add clicks or try another mask (Tab)"}
        cam_pos = SAMS["c2w"][:3, 3]
        if 0 <= into < len(SLW):
            w_ = SLW[into]; w_["idx"] = np.union1d(w_.get("idx", np.zeros(0, np.int64)), idx)
        else:
            Ls = [x["L"] for x in SLW if x["on"]]
            w_ = {"name": f"{kind} {len(SLW) + 1}", "kind": kind, "idx": idx, "on": True,
                  "L": list(map(float, np.median(np.array(Ls), 0))) if Ls else [10.0, 10.0, 10.0],
                  "thick": float(args.clear_emitter_slab)}
            SLW.append(w_)
        w_.setdefault("kind", kind)
        rms = sl_refit(w_, cam_pos)
        EMX[w_["idx"]] = True
        SLS["sel"] = SLW.index(w_); sl_apply()
        SAMS.update(pts=[], labels=[], masks=None)
        hs = w_["half_size"]
        print(f"[slight] SAM pick -> {w_['name']}: {len(w_['idx']):,} Gaussians, {2 * hs[0]:.2f} x {2 * hs[1]:.2f} m, "
              f"plane rms {100 * rms:.1f} cm", flush=True)
        return sl_msg(f"{w_['name']}: {2 * hs[0]:.2f} x {2 * hs[1]:.2f} m, {len(w_['idx']):,} Gaussians, plane rms {100 * rms:.1f} cm")

    def sl_save():
        st = Path(args.serve_state) if args.serve_state else Path(args.out)
        on = [w_ for w_ in SLW if w_["on"]]
        if not on:                                    # rect_records needs at least one rect to restart from
            return sl_msg("nothing saved: no light is on -- pick at least one (K) before saving")
        L_mean = np.mean([w_["L"] for w_ in on], 0).tolist() if on else [0.0, 0.0, 0.0]
        js = {"type": "area_uniform", "radiance_rgb_linear": L_mean, "edited_in": "pt_viewer",
              "windows": [{"name": w_["name"], "center": w_["center"], "u": w_["u"], "v": w_["v"], "normal": w_["normal"],
                           "half_size": w_["half_size"], "radiance_rgb": w_["L"], "clear_thick": w_["thick"],
                           "kind": w_.get("kind", "window")} for w_ in on]}
        json.dump(js, open(st / "scene_lights.json", "w"), indent=1)
        em_ = torch.zeros(len(OPO), 3); em_[torch.from_numpy(EM0 | EMX)] = 1.0
        torch.save(em_, st / "scene_emitter.pt")
        return sl_msg(f"saved {len(on)} lights -> {st / 'scene_lights.json'} (+ scene_emitter.pt); a restart of this scene uses them")

    drag = {}
    THUMBS_BUSY = [False]
    THUMBS_FAILED = set()                          # glbs that cannot be read: not retried on every re-list
    SEL = {"obj": None}                     # the selected object (click, the page's list, or none)

    import os as _os
    VX = Path(_os.environ["GRAFTRAY_VIEWS_EXPORT"]) if _os.environ.get("GRAFTRAY_VIEWS_EXPORT") else None

    def handle(m):
        """Object / utility commands, run on the render thread. Returns a reply dict or None."""
        t = m.get("t")
        if obj is None and t in ("pick", "drag", "rotate", "lift", "focus", "remove"):
            return {"t": "status", "msg": "no objects loaded (--glb-json)"}
        if t == "pick":
            o, d = pick_ray(float(m["x"]), float(m["y"]))
            # single-ray cast through the kernel (1 thread)
            tb = wp.zeros(1, dtype=wp.float32, device=dev); fb = wp.zeros(1, dtype=wp.int32, device=dev)
            c2w = w2c_c2w(S["pos"], S["fwd"]); fx, fy, cx, cy = intr(S["W"], S["H"], S["fov"])
            px, py = float(m["x"]), float(m["y"])
            wp.launch(_cast, dim=1, device=dev, inputs=[wmesh.id, wp.vec3(*c2w[:3, 3].tolist()),
                      wp.vec3(*c2w[:3, 0].tolist()), wp.vec3(*c2w[:3, 1].tolist()), wp.vec3(*c2w[:3, 2].tolist()),
                      float(fx), float(fy), float(cx - px + 0.5), float(cy - py + 0.5), 1, tb, fb])
            tt, ff = float(tb.numpy()[0]), int(fb.numpy()[0])
            if ff < 0:
                drag.clear(); return {"t": "picked", "obj": -1}
            oi = int(face_obj[ff]); hit = o + d * tt
            drag.clear(); drag.update(obj=oi, h=float(hit @ up), grab=hit, off0=PLACE[oi]["off"].copy()); SEL["obj"] = oi
            replies.append((m.get("_ws"), {"t": "placed", **placement(oi)}))   # the readout of the picked object
            return {"t": "picked", "obj": oi, "name": ranges[oi][0]}
        if t == "drag" and drag.get("obj") is not None:
            o, d = pick_ray(float(m["x"]), float(m["y"]))
            if abs(d @ up) < 1e-6:
                return None
            s = (drag["h"] - o @ up) / (d @ up)                # the plane through the grab point, normal = up
            if s <= 0:
                return None
            hit = o + d * s; dl = hit - drag["grab"]
            oi = drag["obj"]
            PLACE[oi]["off"] = drag["off0"] + dl
            return "moved"
        if t == "select":
            oi = int(m.get("obj", -1))
            SEL["obj"] = oi if 0 <= oi < len(ranges) else None; drag.clear()
            return {"t": "placed", **placement(SEL["obj"])} if SEL["obj"] is not None else {"t": "placed", "obj": -1}
        if t == "nudge":
            oi = SEL["obj"]
            if oi is None:
                return {"t": "status", "msg": "select an object first (list, or M + click)"}
            dv = np.array(m.get("d", [m.get("dx", 0), 0, m.get("dz", 0)]), np.float64)
            dv = dv - up * (dv @ up)                               # horizontal part
            PLACE[oi]["off"] = PLACE[oi]["off"] + dv + up * float(m.get("dy", 0))
            if float(m.get("dyaw", 0)):
                turn(oi, float(m.get("dyaw", 0)))
            if float(m.get("dpitch", 0)) or float(m.get("droll", 0)):
                tilt(oi, float(m.get("dpitch", 0)), float(m.get("droll", 0)))
                print(f"[tilt] {ranges[oi][0]}: pitch {m.get('dpitch', 0)} roll {m.get('droll', 0)}", flush=True)
            if m.get("upright"):
                upright(oi)
            if float(m.get("dscale", 1.0)) != 1.0:
                rescale(oi, float(m.get("dscale", 1.0)))
            return ("moved", {"t": "placed", **placement(oi)})
        if t in ("rotate", "lift"):
            oi = SEL["obj"] if SEL["obj"] is not None else (0 if ranges else None)
            if oi is None:
                return None
            if t == "rotate":
                turn(oi, float(m.get("ddeg", 15.0)))
            else:
                PLACE[oi]["off"] = PLACE[oi]["off"] + up * float(m.get("dy", 0.05))
            return "moved"
        if t == "focus" and SEL["obj"] is not None and not m.get("all"):
            oi = SEL["obj"]; a_, b_ = ranges[oi][1], ranges[oi][2]
            c_ = ((obj["V"][a_:b_].min(0) + obj["V"][a_:b_].max(0)) / 2).tolist()
            r_ = float(np.linalg.norm(obj["V"][a_:b_].max(0) - obj["V"][a_:b_].min(0)) / 2)
            return {"t": "focus", "centers": [c_], "radii": [r_], "names": [ranges[oi][0]]}
        if t == "focus":
            cs = [((obj["V"][a:b].min(0) + obj["V"][a:b].max(0)) / 2).tolist() for _, a, b in ranges]
            rs = [float(np.linalg.norm(obj["V"][a:b].max(0) - obj["V"][a:b].min(0)) / 2) for _, a, b in ranges]
            return {"t": "focus", "centers": cs, "radii": rs, "names": [r[0] for r in ranges]}
        if t == "lib":
            # recursive: category sub-folders show as "category/name.glb"
            items = sorted(str(p_.relative_to(LIB)) for p_ in LIB.rglob("*.glb")
                           if ".thumbs" not in p_.parts) if LIB.is_dir() else []
            from graftray.viewer.pt_thumbs import thumb_path
            thumbs, missing = {}, []
            for rel_ in items:
                tp = thumb_path(LIB, rel_)
                if tp.exists() and tp.stat().st_mtime >= (LIB / rel_).stat().st_mtime:
                    thumbs[rel_] = f"/thumbs/{rel_}.png?v={int(tp.stat().st_mtime)}"
                elif rel_ not in THUMBS_FAILED:
                    missing.append(rel_)
            if missing and not THUMBS_BUSY[0]:
                THUMBS_BUSY[0] = True

                def _make(ws__=m.get("_ws"), todo=list(missing)):
                    from graftray.viewer.pt_thumbs import ensure_thumb
                    for rel_ in todo:
                        if ensure_thumb(LIB, rel_) is None:
                            THUMBS_FAILED.add(rel_)
                    THUMBS_BUSY[0] = False
                    with lock:
                        cmds.append((ws__, {"t": "lib"}))           # re-list: the page gets the new thumbnails
                    ev_ = loop_ref.get("ev")
                    if ev_ is not None:
                        loop_ref["loop"].call_soon_threadsafe(ev_.set)
                threading.Thread(target=_make, daemon=True).start()
            return {"t": "lib", "dir": str(LIB), "items": items, "thumbs": thumbs, "pending": len(missing),
                    "objects": [r[0] for r in ranges]}
        if t == "add":
            f = (LIB / str(m.get("file", ""))).resolve()
            if not f.exists() or LIB.resolve() not in f.parents:
                return {"t": "status", "msg": f"not found: {f}"}
            # on the surface a little below the view centre, turned to face the camera
            c2w = w2c_c2w(S["pos"], S["fwd"]); W_, H_ = S["W"], S["H"]
            _, dep = raster(c2w, W_, H_, S["fov"], "rgb")
            fx, fy, cx, cy = intr(W_, H_, S["fov"])
            # the clicked pixel (page's place mode), else a little below the view centre
            px = float(m["x"]) if "x" in m else W_ / 2.0
            py = float(m["y"]) if "y" in m else H_ * 0.72
            px = min(max(px, 0.0), W_ - 1.0); py = min(max(py, 0.0), H_ - 1.0)
            z = float(dep[int(py), int(px)])
            if not (0.2 < z < 20.0):
                z = 2.0
            p = c2w[:3, :3] @ np.array([(px + 0.5 - cx) / fx * z, (py + 0.5 - cy) / fy * z, z]) + c2w[:3, 3]
            # an object in the scene under the click: stand on it instead of the room surface
            if obj is not None and wmesh is not None:
                o_, d_ = pick_ray(px, py)
                tb = wp.zeros(1, dtype=wp.float32, device=dev); fb = wp.zeros(1, dtype=wp.int32, device=dev)
                wp.launch(_cast, dim=1, device=dev, inputs=[wmesh.id, wp.vec3(*c2w[:3, 3].tolist()),
                          wp.vec3(*c2w[:3, 0].tolist()), wp.vec3(*c2w[:3, 1].tolist()), wp.vec3(*c2w[:3, 2].tolist()),
                          float(fx), float(fy), float(cx - px), float(cy - py), 1, tb, fb])
                tt = float(tb.numpy()[0])
                if tt < 1e29 and tt < np.linalg.norm(p - c2w[:3, 3]):
                    p = o_ + d_ * tt
            fh = np.asarray(S["fwd"], np.float64); fh = fh - up * (fh @ up); fh /= max(np.linalg.norm(fh), 1e-9)
            # how a glb (+Y up, front +Z) stands in this world: Y-up worlds as is, -Y-up flipped by a
            # 180 deg turn about X (no mirror), Z-up worlds a +-90 deg pre-rotation about X
            if abs(up[1]) >= 0.9:
                rot_x, flip = 0.0, bool(up[1] < 0)
            else:
                rot_x, flip = (-90.0 if up[2] < 0 else 90.0), False
            F_ = np.diag([1.0, -1.0, -1.0]) if flip else np.eye(3)
            front = [(_rot_x(rot_x) @ _rot_y(y_) @ F_ @ np.array([0, 0, 1.0])) @ -fh for y_ in range(0, 360)]
            yaw = float(np.argmax(front))                          # its front towards the camera
            rel = f.relative_to(LIB.resolve())
            base = "_".join(list(rel.parent.parts) + [f.stem.replace("_x2", "")])   # chair/a.glb -> chair_a
            names = [sp.get("name") for sp in specs]
            name, k_ = base, 2
            while name in names:
                name = f"{base}_{k_}"; k_ += 1
            new = placed_specs() + [dict(name=name, glb=str(f), place_xyz=[round(float(v), 4) for v in p],
                                         yaw=round(yaw, 1), rot_x=rot_x, scale=1.0, flip_y=flip, flip_mode="rotate")]
            print(f"[add] {f.name} pixel ({px:.0f},{py:.0f}) of {W_}x{H_}, cam {np.round(S['pos'], 2).tolist()} "
                  f"depth {z:.2f} -> {np.round(p, 3).tolist()}", flush=True)
            t_ = time.time(); load_objects(new); drag.clear()
            return {"t": "objects", "names": [r[0] for r in ranges],
                    "msg": f"added {name} ({time.time() - t_:.1f}s)", "changed": True}
        if t == "sl_list":
            return sl_msg()
        if t == "sl_view":
            S["sl_cleared"] = bool(m.get("cleared", False)); return {"t": "status", "msg": "", "changed": True}
        if t == "sl_mark":
            return sl_mark(float(m["x0"]), float(m["y0"]), float(m["x1"]), float(m["y1"]), str(m.get("kind", "window")))
        if t == "sl_save":
            return sl_save()
        if t == "sam_click":
            sam_frame()
            SAMS["pts"].append([float(m["x"]) * SAMS["WH"][0], float(m["y"]) * SAMS["WH"][1]])
            SAMS["labels"].append(1 if m.get("pos", True) else 0); sam_run()
            return sam_msg()
        if t == "sam_cycle" and SAMS["masks"]:
            SAMS["k"] = (SAMS["k"] + 1) % len(SAMS["masks"]); return sam_msg()
        if t == "sam_undo":
            if SAMS["pts"]:
                SAMS["pts"].pop(); SAMS["labels"].pop()
                if SAMS["pts"]:
                    sam_frame(); sam_run()
                else:
                    SAMS["masks"] = None
            return sam_msg()
        if t == "sam_clear":
            SAMS.update(pts=[], labels=[], masks=None); return sam_msg()
        if t == "sam_confirm":
            r_ = sam_confirm(str(m.get("kind", "window")), int(m.get("into", -1)))
            if r_.get("t") == "slights":
                replies.append((m.get("_ws"), sam_msg()))
            return r_
        if t in ("sl_sel", "sl_set", "sl_del", "sl_nudge"):
            i_ = int(m.get("i", SLS["sel"] if SLS["sel"] is not None else -1))
            if not (0 <= i_ < len(SLW)):
                SLS["sel"] = None; return sl_msg()
            SLS["sel"] = i_; w_ = SLW[i_]
            if t == "sl_sel":
                return sl_msg()
            if t == "sl_del":
                SLW.pop(i_); SLS["sel"] = None
                EMX[:] = False                                # only the remaining picked lights keep theirs
                for x_ in SLW:
                    if x_.get("idx") is not None:
                        EMX[x_["idx"]] = True
                sl_apply(); return sl_msg(f"removed light {i_ + 1}")
            if t == "sl_set":
                if "on" in m: w_["on"] = bool(m["on"])
                if "L" in m: w_["L"] = [max(0.0, float(x)) for x in m["L"]][:3]
                if "thick" in m: w_["thick"] = float(np.clip(float(m["thick"]), 0.0, 2.0))
                if "half_size" in m: w_["half_size"] = [float(np.clip(float(x), 0.02, 10.0)) for x in m["half_size"]][:2]
            else:                                         # move along the rect's own axes (u, v, normal), metres
                for k_, ax in (("du", "u"), ("dv", "v"), ("dn", "normal")):
                    if float(m.get(k_, 0)):
                        a_ = np.asarray(w_[ax], np.float64); a_ /= np.linalg.norm(a_)
                        w_["center"] = (np.asarray(w_["center"]) + a_ * float(m[k_])).tolist()
            sl_apply(); return sl_msg()
        if t == "setobjs":                            # replace the whole object list (scripted animations)
            load_objects([dict(sp) for sp in m.get("specs", [])]); drag.clear()
            return {"t": "objects", "names": [r[0] for r in ranges], "changed": True}
        if t == "ladd":
            kind = "area" if m.get("kind") == "area" else "point"
            p0, n_ = surface_at(float(m.get("x", S["W"] / 2)), float(m.get("y", S["H"] / 2)))
            if kind == "point":
                L_ = {"kind": "point", "pos": (p0 + n_ * 0.3).round(4).tolist(), "power": 5.0, "color": [1.0, 0.9, 0.75]}
            else:
                L_ = {"kind": "area", "pos": (p0 + n_ * 0.01).round(4).tolist(), "n": n_.round(4).tolist(),
                      "size": [0.4, 0.4], "power": 10.0, "color": [1.0, 0.9, 0.75]}
            LIGHTS.append(L_); LSEL["i"] = len(LIGHTS) - 1; SEL["obj"] = None; save_lights()
            print(f"[light] + {kind} at {L_['pos']}", flush=True)
            return lights_msg(f"added {kind} light {len(LIGHTS)}")
        if t == "lamp":
            oi = SEL["obj"]
            if oi is None:
                return {"t": "status", "msg": "select the lamp first (list, or M + click)"}
            nm = ranges[oi][0]
            old = [i_ for i_, l_ in enumerate(LIGHTS) if (l_.get("attach") or {}).get("obj") == nm]
            if old:                                   # it is lit: switch it off
                for i_ in reversed(old):
                    LIGHTS.pop(i_)
                LSEL["i"] = None; save_lights(); refresh_faces()
                return lights_msg(f"{nm} switched off")
            bm, sm, c_ = lamp_parts(oi)
            LIGHTS.append({"kind": "point", "pos": np.round(c_, 4).tolist(), "power": 3.0, "color": [1.0, 0.85, 0.65],
                           "attach": {"obj": nm, "glow": 1.0 if sm is not None else 0.0}})
            LSEL["i"] = len(LIGHTS) - 1; save_lights(); refresh_faces()
            parts = ("bulb hidden" if bm is not None else "no bulb part found") + (
                ", shade wrapped in area lights" if sm is not None else ", a down-facing light under the bulb" if bm is not None else ", no shade: a point light")
            print(f"[lamp] {nm}: light at {np.round(c_, 3).tolist()} ({parts})", flush=True)
            return lights_msg(f"{nm} lit ({parts})")
        if t == "lsel":
            i_ = int(m.get("i", -1)); LSEL["i"] = i_ if 0 <= i_ < len(LIGHTS) else None
            if LSEL["i"] is not None:
                SEL["obj"] = None
            return lights_msg(changed=False)
        if t in ("lset", "lnudge", "ldel"):
            i_ = LSEL["i"]
            if i_ is None or i_ >= len(LIGHTS):
                return {"t": "status", "msg": "select a light first"}
            L_ = LIGHTS[i_]
            if t == "ldel":
                LIGHTS.pop(i_); LSEL["i"] = None; save_lights()
                if L_.get("attach"):
                    refresh_faces()
                return lights_msg(f"removed light {i_ + 1}")
            if t == "lset":
                if "power" in m:
                    L_["power"] = float(np.clip(float(m["power"]), 0.0, 1e4))
                if "color" in m:
                    L_["color"] = [float(np.clip(c_, 0, 1)) for c_ in m["color"]][:3]
                if "glow" in m and L_.get("attach"):
                    L_["attach"]["glow"] = float(np.clip(float(m["glow"]), 0.0, 10.0))
                if "size" in m and L_["kind"] == "area":
                    L_["size"] = [float(np.clip(float(m["size"]), 0.02, 5.0))] * 2
            elif L_.get("attach"):                   # a lamp's light: only up / down inside the lamp
                L_["attach"]["dy"] = round(float(L_["attach"].get("dy", 0.0)) + float(m.get("dy", 0)), 4)
            else:
                dv = np.array(m.get("d", [0, 0, 0]), np.float64); dv = dv - up * (dv @ up)
                L_["pos"] = (np.asarray(L_["pos"]) + dv + up * float(m.get("dy", 0))).round(4).tolist()
            save_lights()
            return lights_msg()
        if t == "remove":
            oi = SEL["obj"] if SEL["obj"] is not None else drag.get("obj")
            if oi is None:
                return {"t": "status", "msg": "select an object first (list, or M + click)"}
            new = [sp for i_, sp in enumerate(placed_specs()) if i_ != oi]
            gone = ranges[oi][0]
            n_l = len(LIGHTS); LIGHTS[:] = [l_ for l_ in LIGHTS if (l_.get("attach") or {}).get("obj") != gone]
            if len(LIGHTS) != n_l:                   # a lit lamp goes with its light
                LSEL["i"] = None; save_lights()
            load_objects(new); drag.clear()
            if len(LIGHTS) != n_l:
                replies.append((m.get("_ws"), {k_: v_ for k_, v_ in lights_msg().items() if k_ != "changed"}))
            return {"t": "objects", "names": [r[0] for r in ranges], "msg": f"removed {gone}", "changed": True}
        if t == "scene":
            name = str(m.get("name", ""))
            if name not in SCENES:
                return {"t": "status", "msg": f"unknown scene {name}"}
            if args.serve_state:
                json.dump(placed_specs(), open(Path(args.serve_state) / "objects.json", "w"), indent=1)
            save_lights()
            print(f"[scene] switching to {name}", flush=True)
            import os, sys as _sys
            launcher = str(__import__("graftray.paths", fromlist=["paths"]).script("pt_viewer_launch.py"))
            os.execv(_sys.executable, [_sys.executable, "-u", launcher, name, "--port", str(args.serve)])
        if t in ("save_view", "clear_views"):
            if VX is None:
                return {"t": "status", "msg": "no views export for this scene"}
            vj = VX / "views.json"
            V_ = json.load(open(vj)) if vj.exists() and t == "save_view" else {}
            if t == "clear_views" or not V_.get("eyes"):
                V_ = {"scene": VX.parent.name, "eyes": [], "looks": [], "world_up": [round(float(x), 4) for x in up],
                      "render_size": [S["W"], S["H"]], "fov_deg": S["fov"], "src_frames": [], "src_files": [],
                      "objects": [sp_.get("name") for sp_ in placed_specs()], "per_view": [],
                      "note": "saved in the PT viewer (Save view): eye / look of the viewer camera, roll-free (world_up); "
                              "src_frames = nearest capture camera (check_views.py compares the 3DGS there with its photo)"}
            if t == "clear_views":
                json.dump(V_, open(vj, "w"), indent=1)
                return {"t": "status", "msg": f"cleared {vj}"}
            eye = np.asarray(S["pos"], np.float64); f_ = np.asarray(S["fwd"], np.float64); f_ /= np.linalg.norm(f_)
            fr_ = json.load(open(Path(args.dataset) / "cameras.json"))["frames"]
            C_ = np.array([fr["c2w"] for fr in fr_], np.float64)
            sc_ = np.linalg.norm(C_[:, :3, 3] - eye, axis=1) + 0.5 * (1.0 - C_[:, :3, 2] @ f_)
            k_ = int(np.argmin(sc_)); off_ = float(np.degrees(np.arccos(np.clip(C_[k_, :3, 2] @ f_, -1, 1))))
            fx_, fy_, cx_, cy_ = intr(S["W"], S["H"], S["fov"])
            if [S["W"], S["H"]] != list(V_["render_size"]) or abs(S["fov"] - V_["fov_deg"]) > 1e-3:
                return {"t": "status", "msg": f"view not saved: size/fov {S['W']}x{S['H']}/{S['fov']:.1f} differs from the file's "
                        f"{V_['render_size']}/{V_['fov_deg']:.1f} (Clear views first, or set them back)"}
            V_["eyes"].append([round(float(x), 4) for x in eye]); V_["looks"].append([round(float(x), 4) for x in eye + f_])
            V_["src_frames"].append(k_); V_["src_files"].append(fr_[k_]["file_path"])
            V_["objects"] = [sp_.get("name") for sp_ in placed_specs()]
            V_["K"] = [[fx_, 0.0, cx_], [0.0, fy_, cy_], [0.0, 0.0, 1.0]]
            V_["per_view"].append({"off": round(off_, 2), "src_dist_m": round(float(np.linalg.norm(C_[k_, :3, 3] - eye)), 3),
                                   "fwd": [round(float(x), 4) for x in f_]})
            json.dump(V_, open(vj, "w"), indent=1)
            return {"t": "status", "msg": f"view {len(V_['eyes'])} saved to {vj} (nearest capture {fr_[k_]['file_path']}, {off_:.0f} deg)"}
        if t == "save":
            out = Path(args.out) / "objects_edited.json"
            sp2 = placed_specs()
            if VX is not None:                       # the scene's views/objects.json (the insert scripts' input)
                json.dump(sp2, open(VX / "objects.json", "w"), indent=1)
            if args.serve_state:
                json.dump(sp2, open(Path(args.serve_state) / "objects.json", "w"), indent=1)
            Path(args.out).mkdir(parents=True, exist_ok=True)
            json.dump(sp2, open(out, "w"), indent=1)
            save_lights(); json.dump(LIGHTS, open(Path(args.out) / "lights_edited.json", "w"), indent=1)
            cam = {"pos": S["pos"], "fwd": S["fwd"], "fov": S["fov"], "W": S["W"], "H": S["H"]}
            json.dump(cam, open(Path(args.out) / "camera_edited.json", "w"), indent=1)
            return {"t": "status", "msg": f"saved {out} + camera_edited.json" + (f" + {VX / 'objects.json'}" if VX is not None else "")}
        if t == "snapshot":
            p = Path(args.out) / f"snapshot_{time.strftime('%H%M%S')}.jpg"
            Path(args.out).mkdir(parents=True, exist_ok=True)
            if frame["jpg"]:
                open(p, "wb").write(frame["jpg"])
            return {"t": "status", "msg": f"saved {p}"}
        return None

    replies = []

    # ---- render thread: progressive accumulation ----
    def render_loop():
        acc = {"ver": -1, "n": 0, "with": None, "wo": None, "gs": None, "mask": None, "guides": None}
        while True:
            with lock:
                todo = list(cmds); cmds.clear()
            moved = False
            for ws_, m in todo:
                try:
                    m["_ws"] = ws_
                    r = handle(m)
                except Exception as e_:               # a bad command must not take the viewer down
                    import traceback; traceback.print_exc()
                    r = {"t": "status", "msg": f"error: {type(e_).__name__}: {e_}"}
                if isinstance(r, tuple):              # (moved, reply)
                    moved = True; replies.append((ws_, r[1]))
                elif r == "moved":
                    moved = True
                elif r is not None:
                    if isinstance(r, dict) and r.pop("changed", False):
                        with lock:
                            S["ver"] += 1; S["obj_ver"] += 1
                    replies.append((ws_, r))
            if replies:                       # deliver replies even while the image is converged (idle)
                ev_ = loop_ref.get("ev")
                if ev_ is not None:
                    loop_ref["loop"].call_soon_threadsafe(ev_.set)
            if moved:
                t_mv = time.time(); apply_objects()
                print(f"[move] objects updated in {1000 * (time.time() - t_mv):.0f} ms", flush=True)
                with lock:
                    S["ver"] += 1; S["obj_ver"] += 1
            with lock:
                st = dict(S)
            if st["ver"] != acc["ver"]:
                acc.update(ver=st["ver"], n=0, with_=None, wo=None, gs=None, mask=None, guides=None, glow=None, clr_img=None, t0=time.time())
                acc.pop("roi", None)
            W, H, fov = st["W"], st["H"], st["fov"]
            c2w = w2c_c2w(st["pos"], st["fwd"])
            if acc["n"] >= st["spp_target"] and acc.get("done"):
                time.sleep(0.02); continue
            t0 = time.time()
            if st["mode"] == "3dgs":
                img, _ = raster(c2w, W, H, fov, "rgb")
                disp = img; acc["n"] = st["spp_target"]
            else:
                if "roi" not in acc:
                    roi_ok = bool(st["roi"] and obj is not None and not LIGHTS)
                    acc["roi"] = compute_roi(c2w, W, H, fov, st["roi_margin"]) if roi_ok else None
                    acc["roi_on"] = roi_ok
                roi = acc["roi"]
                if acc["roi_on"] and roi is None:          # no object in view: nothing to trace
                    img, _ = raster(c2w, W, H, fov, "rgb"); disp = img; acc["n"] = st["spp_target"]
                    acc["k_match"] = 0.0
                else:
                    step = max(1, min(st["spp_step"], st["spp_target"] - acc["n"])) if acc["n"] < st["spp_target"] else 0
                    if step:
                        seed = st["ver"] * 100003 + acc["n"]
                        w_ = trace(c2w, W, H, fov, step, st["max_depth"], seed, True, roi)
                        acc["with_"] = w_ * step if acc.get("with_") is None else acc["with_"] + w_ * step
                        if st["mode"] == "composite":
                            o_ = trace(c2w, W, H, fov, step, st["max_depth"], seed, False, roi)   # same seed: paths that never
                            # meet the object are identical in both passes, the ratio is exactly 1 there
                            acc["wo"] = o_ * step if acc.get("wo") is None else acc["wo"] + o_ * step
                        acc["n"] += step
                    x0, y0, rw, rh = roi if roi is not None else (0, 0, W, H)
                    crop = (slice(y0, y0 + rh), slice(x0, x0 + rw))
                    I_w = acc["with_"] / acc["n"]
                    final = acc["n"] >= st["spp_target"]
                    if st["denoise"] and final:
                        if acc["guides"] is None:
                            acc["guides"] = tuple(g_[crop] for g_ in raster(c2w, W, H, fov, "gb"))
                        I_w = dn(I_w, *acc["guides"])
                    if acc["gs"] is None and (st["mode"] == "composite" or roi is not None):
                        acc["gs"] = raster(c2w, W, H, fov, "rgb")
                        acc["mask"] = obj_mask(c2w, W, H, fov, acc["gs"][1]) if obj is not None else \
                            torch.zeros(H, W, dtype=torch.bool, device=dev)
                    if st["mode"] == "composite":
                        I_o = acc["wo"] / acc["n"]
                        if st["denoise"] and final:
                            I_o = dn(I_o, *acc["guides"])
                        gs_rgb, _ = acc["gs"]; M = acc["mask"][crop]
                        gs_lin = srgb_to_linear(gs_rgb)
                        g_c = gs_lin[crop]
                        bg = (~M) & (I_o.amin(-1) > 1e-3) & (g_c.amin(-1) > 1e-3)
                        k_match = float(torch.median(g_c[bg] / I_o[bg])) if bg.any() else 1.0
                        ratio = (I_w / I_o.clamp_min(1e-4)).clamp(0, 4.0)
                        ratio = torch.where((I_o.amax(-1) < 1e-3)[..., None], torch.ones_like(ratio), ratio)
                        if roi is not None:
                            # fade the ratio to 1 over the window's last 16 px: no seam at its edge
                            yy = torch.arange(rh, device=dev)[:, None].float(); xx = torch.arange(rw, device=dev)[None].float()
                            d_e = torch.minimum(torch.minimum(yy, rh - 1 - yy), torch.minimum(xx, rw - 1 - xx))
                            fw = (d_e / 16.0).clamp(0, 1)[..., None]
                            ratio = 1 + (ratio - 1) * fw
                        full = torch.ones(H, W, 3, device=dev); full[crop] = ratio
                        room = linear_to_srgb((gs_lin * full).clamp(0, None))
                        objp = linear_to_srgb((st["k"] * st["exposure"] * I_w).clamp(0, None))
                        disp = room.clone()
                        disp[crop] = torch.where(M[..., None], objp, room[crop])
                        disp = disp.clamp(0, 1)
                        acc["k_match"] = k_match
                    else:
                        pt = linear_to_srgb((I_w * st["exposure"]).clamp(0, None)).clamp(0, 1)
                        if roi is None:
                            disp = pt
                        else:                                   # PT window over the 3DGS view
                            disp = acc["gs"][0].clone(); disp[crop] = pt
            if st.get("sl_cleared"):
                if SLS["cleared"] is None:
                    SLS["cleared"] = torch.from_numpy(sl_opacity()[1].astype(np.float32)).to(dev)
                if acc.get("clr_img") is None:
                    fx_, fy_, cx_, cy_ = intr(W, H, fov)
                    K_ = torch.tensor([[fx_, 0, cx_], [0, fy_, cy_], [0, 0, 1.0]], dtype=torch.float32, device=dev)[None]
                    w2c_ = torch.linalg.inv(torch.from_numpy(c2w).to(dev))[None]
                    cl_ = SLS["cleared"][:, None].expand(-1, 3).contiguous()
                    im_, _, _ = rasterization(xyz, quats, scales, op_orig, cl_, w2c_, K_, W, H, near_plane=0.01)
                    acc["clr_img"] = im_[0, ..., :1].clamp(0, 1)
                a_ = 0.65 * acc["clr_img"]
                disp = disp * (1 - a_) + torch.tensor([1.0, 0.15, 0.55], device=dev) * a_
            arr = (disp.cpu().numpy() * 255 + 0.5).astype(np.uint8)
            ok, jpg = cv2.imencode(".jpg", arr[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(args.serve_quality)])
            ms = 1000 * (time.time() - t0)
            info = {"t": "frame", "spp": int(acc["n"]), "target": int(st["spp_target"]), "ms": round(ms, 1),
                    "roi": list(acc["roi"]) if acc.get("roi") else None,
                    "objs": [[r_[0], *((obj["V"][r_[1]:r_[2]].min(0) + obj["V"][r_[1]:r_[2]].max(0)) / 2).round(3).tolist()]
                             for r_ in ranges] if obj is not None else [],
                    "lights": light_marks(c2w, W, H, fov),
                    "slrects": sl_marks(c2w, W, H, fov),
                    "W": W, "H": H, "mode": st["mode"], "k_match": round(acc.get("k_match", 0.0), 3),
                    "elapsed": round(time.time() - acc.get("t0", time.time()), 1)}
            with lock:
                frame["jpg"] = jpg.tobytes(); frame["info"] = json.dumps(info); frame["n"] += 1
            acc["done"] = acc["n"] >= st["spp_target"]
            ev = loop_ref.get("ev")
            if ev is not None:
                loop_ref["loop"].call_soon_threadsafe(ev.set)

    # ---- servers ----
    page_dir = str(Path(__file__).resolve().parent)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=page_dir, **k)

        def do_GET(self):
            if self.path.startswith("/thumbs/"):                 # object-library thumbnails
                from urllib.parse import unquote, urlparse
                rel_ = unquote(urlparse(self.path).path[len("/thumbs/"):])
                f_ = (LIB / ".thumbs" / rel_).resolve()
                if (LIB / ".thumbs").resolve() in f_.parents and f_.exists():
                    data = f_.read_bytes()
                    self.send_response(200); self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data))); self.send_header("Cache-Control", "max-age=86400")
                    self.end_headers(); self.wfile.write(data)
                else:
                    self.send_error(404)
                return
            if self.path in ("/", "/index.html"):
                self.path = "/pt_viewer.html"
            return super().do_GET()

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("0.0.0.0", args.serve), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    async def handler(ws):
        hello = {"t": "hello", "up": up.tolist(), "objects": [r[0] for r in ranges], "session": SESSION,
                 "map": MAP, "scenes": SCENES, "scene": args.serve_scene, "views_export": VX is not None,
                 "lights": {k_: v_ for k_, v_ in lights_msg(changed=False).items() if k_ != "changed"},
                 "slights": sl_msg(),
                 "home": {"pos": c2w0[:3, 3].astype(float).tolist(), "fwd": c2w0[:3, 2].astype(float).tolist()}}
        with lock:
            hello.update({k: S[k] for k in ("pos", "fwd", "W", "H", "fov", "spp_target", "spp_step",
                                              "max_depth", "denoise", "mode", "exposure", "k", "roi", "roi_margin")})
        await ws.send(json.dumps(hello))

        async def sender():
            last = -1
            while True:
                await loop_ref["ev"].wait(); loop_ref["ev"].clear()
                while replies:
                    w_, r = replies.pop(0)
                    try:
                        await w_.send(json.dumps(r))
                    except Exception:
                        pass
                if frame["n"] != last and frame["jpg"]:
                    last = frame["n"]
                    await ws.send(frame["info"]); await ws.send(frame["jpg"])

        task = asyncio.ensure_future(sender())
        try:
            async for msg in ws:
                try:
                    m = json.loads(msg)
                except Exception:
                    continue
                t = m.get("t")
                with lock:
                    if t == "pose":
                        S["pos"] = [float(v) for v in m["pos"]]; S["fwd"] = [float(v) for v in m["fwd"]]; S["ver"] += 1
                    elif t == "settings":
                        for k, typ in (("W", int), ("H", int), ("fov", float), ("spp_target", int), ("spp_step", int),
                                       ("max_depth", int), ("denoise", bool), ("mode", str), ("exposure", float), ("k", float),
                                       ("roi", bool), ("roi_margin", float)):
                            if k in m:
                                S[k] = typ(m[k])
                        S["ver"] += 1
                    else:
                        cmds.append((ws, m))
                loop_ref["loop"].call_soon_threadsafe(loop_ref["ev"].set)
        finally:
            task.cancel()

    async def ws_main():
        loop_ref["loop"] = asyncio.get_running_loop(); loop_ref["ev"] = asyncio.Event()
        async with websockets.serve(handler, "0.0.0.0", args.serve + 1, max_size=2 ** 24, max_queue=8,
                                    ping_interval=None):
            await asyncio.Future()

    threading.Thread(target=lambda: asyncio.run(ws_main()), daemon=True).start()
    print(f"PT viewer: http://localhost:{args.serve}/  (WebSocket :{args.serve + 1}); "
          f"{S['W']}x{S['H']}, target {S['spp_target']} spp in steps of {S['spp_step']}", flush=True)
    if obj is not None:
        load_objects(specs, pre=C["g"])
    render_loop()
