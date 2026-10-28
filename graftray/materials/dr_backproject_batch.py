#!/usr/bin/env python
"""Back-project DiffusionRenderer AOVs onto the trained 3DGS, for every case
under 02_gs/3dgs/.

Per case this builds the two things median_mdepth_allseeds_mt.py needs and then
runs it:

  cameras.json   intrinsics + per-view w2c, derived from the dataset's IIF
                 transforms_train.json (NeRF-style: camera_angle_x and a c2w
                 transform_matrix in the OpenGL convention).
  rgbx/<aov>/    the AOVs de-chunked back to one image per view.

Three things about this data had to be measured rather than assumed:

  * The splatfacto runs carry no cameras.json, and their ply sits at the case
    root rather than point_cloud/iteration_N/. Their dataparser_transforms.json
    is identity with scale 1.0, so the ply is in the dataset's own frame and the
    poses need no remapping.
  * The AOVs are 960x512 while the source is 2048x1161 -- a plain ANISOTROPIC
    resize of the full frame, not a crop or a letterbox (correlation against the
    diffusion rgb pass: 0.9973 stretched, 0.71 padded). So the intrinsics scale
    per axis and fx != fy, and nothing needs resampling: the AOVs are used at
    their own resolution.
  * inference wrote <chunk>.<frame>.<pass>.png with 12 frames per chunk
    overlapping by 3, so a view can appear twice. The copy further from a chunk
    edge is kept -- it had temporal context on both sides.

There is no irradiance pass. median_mdepth_allseeds_mt.py already guards each
AOV with `if p.exists()`, so it simply accumulates nothing for it; irradiance.pt
is written as zeros.

Usage:
    python -m graftray.materials.dr_backproject_batch [--only FAM/scene ...] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import os
from PIL import Image

# Roots are env-overridable (GRAFTRAY_GS_ROOT, GRAFTRAY_DR_OUT, GRAFTRAY_IMG_2048, GRAFTRAY_DR_IN);
# the defaults are relative to the working directory.
GS_ROOT = Path(os.environ.get('GRAFTRAY_GS_ROOT', 'data/02_gs/3dgs'))
DR_OUT = Path(os.environ.get('GRAFTRAY_DR_OUT',
                             'data/01_diffusion-render_output'))
IMG_2048 = Path(os.environ.get('GRAFTRAY_IMG_2048',
                               'data/01_image-data-2048'))
DR_IN = Path(os.environ.get('GRAFTRAY_DR_IN',
                            'data/01_diffusion-render_input'))
FAM2TAG = {'FIPT-Real': 'fiptreal', 'FIPT-Synthetic': 'fiptsyn',
           'Hypersim': 'hypersim', 'Replica': 'replica', 'ScanNet++': 'scannetpp'}
PY_GS = os.environ.get('GRAFTRAY_PYTHON', sys.executable)
HERE = Path(__file__).resolve().parent

N_FRAMES, OVERLAP = 12, 3
PASS2AOV = {'basecolor': 'albedo', 'normal': 'normal',
            'roughness': 'roughness', 'metallic': 'metallic'}


def dataset_dir(family: str, scene: str) -> Path:
    return IMG_2048 / f'{family}_2048' / scene


def build_cameras(family: str, scene: str, aov_w: int, aov_h: int) -> dict:
    """IIF transforms_train.json -> the cameras.json schema the tools read.

    transform_matrix is camera-to-world in the OpenGL convention (X right,
    Y up, Z backward); the projection wants world-to-camera in OpenCV
    (X right, Y down, Z forward), hence the sign flip on columns 1 and 2.
    """
    tj = dataset_dir(family, scene) / 'transforms_train.json'
    d = json.load(open(tj))
    probe = Image.open(dataset_dir(family, scene) / 'train' / 'Image' /
                       f"{Path(d['frames'][0]['file_path']).stem}.png")
    sw, sh = probe.size
    fx_src = 0.5 * sw / math.tan(0.5 * float(d['camera_angle_x']))
    # anisotropic: the AOVs are the full frame squashed to aov_w x aov_h
    fx = fx_src * aov_w / sw
    fy = fx_src * aov_h / sh
    frames = []
    for fr in d['frames']:
        c2w = np.array(fr['transform_matrix'], np.float64)
        c2w[:3, 1] *= -1.0
        c2w[:3, 2] *= -1.0                       # GL -> OpenCV
        w2c = np.linalg.inv(c2w)
        frames.append({'file_path': fr['file_path'],
                       'w2c': w2c.tolist()})          # 4x4: gsplat asserts on 3x4
    return {'intrinsics': {'fx': fx, 'fy': fy, 'cx': aov_w / 2.0,
                           'cy': aov_h / 2.0, 'w': aov_w, 'h': aov_h},
            'frames': frames}


def staged_stems(family: str, scene: str) -> list[str]:
    """Diffusion input order -> the dataset's own file stems.

    The stems are not a formula: Hypersim uses c00_0000, ScanNet++ skips numbers
    (0001, 0002, 0004). The staging dir resolves it, because dr_prepare.py wrote
    each frame as a SYMLINK to the source image -- so staged index i names the
    real stem, whatever the permutation and whatever the dataset calls its files.
    """
    tag = FAM2TAG[family]
    cand = sorted(DR_IN.glob(f'*_{tag}__{scene}'))
    if not cand:
        # alternative layout: inputs/<Family>/<scene>/0000.png … . These are copies,
        # not symlinks, but they were staged in transforms_train order and named
        # by that index, so the stem already IS the dataset stem.
        alt = DR_IN / family / scene
        if alt.is_dir():
            cand = [alt]
    if not cand:
        # Last resort: no staging dir at all (Hypersim/ai_010_006). The sibling
        # scenes all staged in transforms_train order, and correlating this
        # scene's diffusion rgb pass against its GT frames under that assumption
        # gives 0.98-0.999, so the dataset order IS the diffusion order here.
        tj = dataset_dir(family, scene) / 'transforms_train.json'
        if tj.is_file():
            stems = [Path(f['file_path']).stem
                     for f in json.load(open(tj))['frames']]
            print(f'    no staging dir; using transforms_train order '
                  f'({len(stems)} stems)', flush=True)
            return stems
        raise FileNotFoundError(f'no diffusion staging dir for {family}/{scene}')
    out = []
    for p in sorted(cand[0].glob('*.png')):
        out.append(Path(os.readlink(p)).stem if p.is_symlink() else p.stem)
    return out


def dechunk(scene_dir: Path, out_root: Path, stems: list[str]) -> int:
    """One image per view per AOV, picking the least edge-adjacent copy."""
    best: dict[int, tuple[float, int, int]] = {}
    for p in scene_dir.glob('*.basecolor.png'):
        c, f = int(p.name.split('.')[0]), int(p.name.split('.')[1])
        gi = c * (N_FRAMES - OVERLAP) + f
        if gi >= len(stems):
            continue
        margin = min(f, N_FRAMES - 1 - f)        # distance from the chunk edge
        if gi not in best or margin > best[gi][0]:
            best[gi] = (margin, c, f)
    for aov in PASS2AOV.values():
        d = out_root / aov
        if d.exists():
            shutil.rmtree(d)                     # stale names from an earlier run
        d.mkdir(parents=True, exist_ok=True)
    for gi, (_, c, f) in best.items():
        for ps, aov in PASS2AOV.items():
            src = scene_dir / f'{c:04d}.{f:04d}.{ps}.png'
            if src.is_file():
                (out_root / aov / f'{stems[gi]}.png').symlink_to(src)
    return len(best)


def run_case(case: Path, work_root: Path, dry: bool) -> str:
    family, scene = case.parent.name, case.name.rsplit('_', 1)[0]
    ply = case / 'point_cloud.ply'
    aovs = DR_OUT / family / scene
    if not ply.is_file():
        return 'no ply'
    if not aovs.is_dir() or not any(aovs.glob('*.basecolor.png')):
        return 'no AOVs'
    if not (dataset_dir(family, scene) / 'transforms_train.json').is_file():
        return 'no transforms_train.json'

    probe = next(iter(aovs.glob('*.basecolor.png')))
    aw, ah = Image.open(probe).size
    cams = build_cameras(family, scene, aw, ah)
    work = work_root / family / scene
    work.mkdir(parents=True, exist_ok=True)
    json.dump(cams, open(work / 'cameras.json', 'w'))

    stems = staged_stems(family, scene)
    dechunk(aovs, work / 'rgbx', stems)
    # A view only counts if its AOV name matches the stem the cameras use. Both
    # sides are checked here because a mismatch is otherwise SILENT: the
    # backprojection skips every view and still writes a full set of zeroed .pt
    # files, which is how a run of this reported success while doing nothing.
    have = {p.stem for p in (work / 'rgbx' / 'albedo').glob('*.png')}
    want = [Path(f['file_path']).stem for f in cams['frames']]
    matched = sum(st in have for st in want)
    if matched == 0:
        return (f'no view matched: cameras want stems like {want[:2]}, '
                f'AOVs are named like {sorted(have)[:2]}')
    if matched < len(want):
        print(f'    note: {matched}/{len(want)} views have AOVs', flush=True)
    if dry:
        return f'dry-run ({matched}/{len(want)} views, {aw}x{ah})'

    out = work / 'median_mdepth'
    cmd = [PY_GS, '-u', str(HERE / 'median_mdepth_allseeds_mt.py'),
           str(ply), str(work), '--out-dir', str(out), '--nseeds', '1']
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        (work / 'backproject.log').write_text(r.stdout + r.stderr)
        return f'FAILED (exit {r.returncode}, see {work}/backproject.log)'
    (work / 'backproject.log').write_text(r.stdout + r.stderr)
    import torch
    cov = torch.load(out / 'coverage.pt', weights_only=False)
    seen = float((cov > 0).float().mean())
    if seen == 0.0:
        return 'FAILED (coverage is zero: no gaussian saw any view)'
    made = sorted(p.name for p in out.glob('*.pt'))
    return (f'ok {seen*100:.0f}% of gaussians covered -> {out}  '
            f'[{", ".join(made)}]')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default='data/03_backproject')
    ap.add_argument('--only', nargs='*', default=None,
                    help='FAMILY/scene filters, e.g. Replica/office0')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    # _2dgs cases are accepted too: four Hypersim scenes have AOVs and full
    # training data but no finished 3DGS run, and their 2DGS splats are just
    # as usable as a Gaussian cloud for the light chain. The suffix stays in
    # the directory name so the representation is visible in the results.
    cases = sorted(GS_ROOT.glob('*/*_3dgs')) + sorted(GS_ROOT.glob('*/*_2dgs'))
    if args.only:
        want = set(args.only)
        cases = [c for c in cases
                 if f'{c.parent.name}/{c.name.rsplit("_", 1)[0]}' in want
                 or c.parent.name in want]
    work_root = Path(args.work)
    print(f'{len(cases)} case(s) -> {work_root}\n', flush=True)
    t0 = time.time()
    okc = 0
    for i, case in enumerate(cases, 1):
        tag = f'{case.parent.name}/{case.name}'
        print(f'[{i}/{len(cases)}] {tag}', flush=True)
        ts = time.time()
        try:
            msg = run_case(case, work_root, args.dry_run)
        except Exception as e:                    # keep the batch going
            import traceback; traceback.print_exc()
            msg = f'FAILED ({e})'
        okc += msg.startswith(('ok', 'dry-run'))
        print(f'    {msg}   [{time.time()-ts:.0f}s]', flush=True)
    print(f'\n{okc}/{len(cases)} succeeded in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
