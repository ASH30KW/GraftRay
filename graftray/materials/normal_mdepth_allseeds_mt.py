#!/usr/bin/env python
"""Multithreaded variant of normal_mdepth_allseeds.py — identical numerics.
PNG decode runs in a thread pool with one-view prefetch (see median_mdepth_allseeds_mt)."""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat
from graftray.materials.median_mdepth_allseeds import median_depth_map
from graftray.io.median_depth_vec import median_depth_map_vec
from gsplat.cuda._wrapper import fully_fused_projection
from PIL import Image

DEVICE="cuda"


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("ply"); ap.add_argument("dataset")
    ap.add_argument("--out",required=True)
    ap.add_argument("--rgbx",default="rgbx"); ap.add_argument("--nseeds",type=int,default=16)
    ap.add_argument("--depth-tol",type=float,default=0.05)
    ap.add_argument("--fallback-normals",default=None)
    ap.add_argument("--io-workers",type=int,default=8)
    ap.add_argument("--max-views",type=int,default=0,help="debug: stop after this many views (0=all)")
    ap.add_argument("--legacy-depth",action="store_true",help="use the original per-tile depth loop")
    args=ap.parse_args()
    depth_fn=median_depth_map if args.legacy_depth else median_depth_map_vec
    dataset=Path(args.dataset); rroot=dataset/args.rgbx
    cams=json.load(open(dataset/"cameras.json")); it=cams["intrinsics"]
    K=np.array([[it["fx"],0,it["cx"]],[0,it["fy"],it["cy"]],[0,0,1.]],np.float32)
    W,H=int(it["w"]),int(it["h"])
    seeds=[f"seed_{i:02d}" for i in range(args.nseeds)]
    if not sorted((rroot/"normal").glob("seed_*")):
        seeds=[""]      # seedless layout (DiffusionRenderer AOVs) — same
                        # fallback as median_mdepth_allseeds_mt.py
    flip=torch.tensor([1.,-1.,-1.],device=DEVICE)

    xyz,quats,scales,opa,_,_=load_ply_gsplat(Path(args.ply))
    m=torch.from_numpy(xyz).to(DEVICE); q=torch.from_numpy(quats).to(DEVICE)
    s=torch.from_numpy(scales).to(DEVICE); o=torch.from_numpy(opa).to(DEVICE); N=m.shape[0]
    sums={sd:torch.zeros((N,3),device=DEVICE) for sd in seeds}
    counts={sd:torch.zeros(N,device=DEVICE) for sd in seeds}

    ex=ThreadPoolExecutor(args.io_workers)
    def submit_view(fr):
        stem=Path(fr["file_path"]).stem
        seeds_here=[sd for sd in seeds if (rroot/"normal"/sd/f"{stem}.png").exists()]
        futs={sd:ex.submit(lambda p=rroot/"normal"/sd/f"{stem}.png": np.asarray(Image.open(p),np.float32)/255.)
              for sd in seeds_here}
        return fr,seeds_here,futs

    frames=cams["frames"]
    t0=time.time(); nv=0
    pending=submit_view(frames[0]) if frames else None
    for fi in range(len(frames)):
        fr,seeds_here,futs=pending
        pending=submit_view(frames[fi+1]) if fi+1<len(frames) else None
        if not seeds_here: continue
        w2c=np.array(fr["w2c"],np.float32); c2w=np.linalg.inv(w2c)
        Rc2w=torch.from_numpy(c2w[:3,:3].copy()).float().to(DEVICE)
        vm=torch.from_numpy(w2c).to(DEVICE)[None]; Ks=torch.from_numpy(K).to(DEVICE)[None]
        near=float(fr.get("near",0.01))   # a see-through view clips what stands between it and its target
        radii,means2d,depths,conics,_=fully_fused_projection(
            m,None,q,s,vm,Ks,W,H,eps2d=0.3,near_plane=near,packed=False,opacities=o)
        a_,b_,c_=conics[0,:,0].contiguous(),conics[0,:,1].contiguous(),conics[0,:,2].contiguous()
        depth_t=depth_fn(o,a_,b_,c_,means2d,depths,radii,W,H)
        w2c_t=torch.from_numpy(w2c).to(DEVICE)
        cam=m@w2c_t[:3,:3].T+w2c_t[:3,3]; z=cam[:,2]; zc=z.clamp(min=0.01)
        u=(K[0,0]*cam[:,0]/zc+K[0,2]).long(); v=(K[1,1]*cam[:,1]/zc+K[1,2]).long()
        us=u.clamp(0,W-1); vs=v.clamp(0,H-1); rz=depth_t[vs,us]
        vis=(z>near)&(u>=0)&(u<W)&(v>=0)&(v<H)&(rz>1e-4)&((rz-z).abs()/zc<args.depth_tol)
        vidx=vis.nonzero(as_tuple=True)[0]
        if vidx.numel()==0: continue
        vu=us[vidx]; vv=vs[vidx]
        for sd in seeds_here:
            img=torch.from_numpy(futs[sd].result()).to(DEVICE)
            n=2*img[vv,vu]-1                                   # GL camera
            n=n*flip                                           # -> CV camera
            n=n/ (n.norm(dim=1,keepdim=True)+1e-9)
            nw=n@Rc2w.T                                        # -> world
            sums[sd].index_add_(0,vidx,nw)
            counts[sd].index_add_(0,vidx,torch.ones(vidx.numel(),device=DEVICE))
        nv+=1
        if nv%40==0: print(f"  {nv} views {time.time()-t0:.0f}s",flush=True)
        if args.max_views and nv>=args.max_views: break
    ex.shutdown(wait=False)

    print("median across seeds…",flush=True)
    per=[]
    for sd in seeds:
        ps=sums[sd]/(sums[sd].norm(dim=1,keepdim=True)+1e-9)   # per-seed unit normal
        val=ps.cpu().numpy(); val[counts[sd].cpu().numpy()==0]=np.nan
        per.append(val)
    stack=np.stack(per)
    with np.errstate(all="ignore"): med=np.nanmedian(stack,axis=0)
    nan=np.isnan(med[:,0]); med=np.nan_to_num(med,nan=0.0)
    med=med/ (np.linalg.norm(med,axis=1,keepdims=True)+1e-9)
    nfill=int(nan.sum())
    if args.fallback_normals and Path(args.fallback_normals).exists():
        fb=np.load(args.fallback_normals).astype(np.float32)
        med[nan]=fb[nan]; print(f"filled {nfill} zero-coverage from {args.fallback_normals}")
    # Last gate: the geometric fallback can itself be NaN (gs_normals leaves NaN
    # for degenerate Gaussians -- 136k of them on Hypersim/ai_001_004), so the
    # fill can swap NaN for NaN. A single NaN normal poisons every shaded colour
    # and the whole light fit returns NaN, so no non-finite normal may leave here.
    bad = ~np.isfinite(med).all(axis=1)
    if bad.any():
        med[bad] = np.array([0.0, 1.0, 0.0], np.float32)
        print(f"sanitised {int(bad.sum())} non-finite normals -> +Y")
    torch.save(torch.from_numpy(med.astype(np.float32)),args.out)
    print(f"views {nv} | zero-coverage {nfill} | saved world-normal -> {args.out}")


if __name__=="__main__":
    main()
