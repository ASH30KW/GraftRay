#!/usr/bin/env python
"""Multithreaded variant of median_mdepth_allseeds.py — identical numerics.

Speedup over the original comes purely from IO scheduling:
  - all PNGs of a view are decoded in a thread pool (PIL releases the GIL)
  - the next view's PNGs are prefetched while the GPU works on the current view
Writes <out>/{albedo,normal,roughness,metallic,irradiance}.pt + coverage.pt
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat
from graftray.materials.median_mdepth_allseeds import median_depth_map, AOVS
from graftray.io.median_depth_vec import median_depth_map_vec
from gsplat.cuda._wrapper import fully_fused_projection
from PIL import Image

DEVICE="cuda"


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("ply"); ap.add_argument("dataset")
    ap.add_argument("--out-dir",required=True)
    ap.add_argument("--rgbx",default="rgbx"); ap.add_argument("--nseeds",type=int,default=16)
    ap.add_argument("--depth-tol",type=float,default=0.05)
    ap.add_argument("--io-workers",type=int,default=8)
    ap.add_argument("--max-views",type=int,default=0,help="debug: stop after this many views (0=all)")
    ap.add_argument("--legacy-depth",action="store_true",help="use the original per-tile depth loop")
    args=ap.parse_args()
    depth_fn=median_depth_map if args.legacy_depth else median_depth_map_vec
    dataset=Path(args.dataset); rroot=dataset/args.rgbx
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    cams=json.load(open(dataset/"cameras.json")); it=cams["intrinsics"]
    K=np.array([[it["fx"],0,it["cx"]],[0,it["fy"],it["cy"]],[0,0,1.]],np.float32)
    W,H=int(it["w"]),int(it["h"])
    if sorted((rroot/"albedo").glob("seed_*")):
        seeds=[f"seed_{i:02d}" for i in range(args.nseeds)]
    else:
        seeds=[""]
    def apath(aov,sd,stem):
        d=rroot/aov
        if sd: d=d/sd
        return d/f"{stem}.png"

    xyz,quats,scales,opa,_,_=load_ply_gsplat(Path(args.ply))
    m=torch.from_numpy(xyz).to(DEVICE); q=torch.from_numpy(quats).to(DEVICE)
    s=torch.from_numpy(scales).to(DEVICE); o=torch.from_numpy(opa).to(DEVICE); N=m.shape[0]
    sums={sd:{a:torch.zeros((N,3),device=DEVICE) for a in AOVS} for sd in seeds}
    counts={sd:torch.zeros(N,device=DEVICE) for sd in seeds}

    ex=ThreadPoolExecutor(args.io_workers)
    def submit_view(fr):
        stem=Path(fr["file_path"]).stem
        seeds_here=[sd for sd in seeds if apath("albedo",sd,stem).exists()]
        futs={}
        for sd in seeds_here:
            for a in AOVS:
                p=apath(a,sd,stem)
                if p.exists():
                    futs[(sd,a)]=ex.submit(lambda p=p: np.asarray(Image.open(p),np.float32)/255.)
        return fr,seeds_here,futs

    frames=cams["frames"]
    t0=time.time(); nv=0
    pending=submit_view(frames[0]) if frames else None
    for fi in range(len(frames)):
        fr,seeds_here,futs=pending
        pending=submit_view(frames[fi+1]) if fi+1<len(frames) else None
        if not seeds_here: continue
        w2c=np.array(fr["w2c"],np.float32)
        vm=torch.from_numpy(w2c).to(DEVICE)[None]; Ks=torch.from_numpy(K).to(DEVICE)[None]
        near=float(fr.get("near",0.01))   # a see-through view clips what stands between it and its target
        radii,means2d,depths,conics,_=fully_fused_projection(
            m,None,q,s,vm,Ks,W,H,eps2d=0.3,near_plane=near,packed=False,opacities=o)
        a_,b_,c_=conics[0,:,0].contiguous(),conics[0,:,1].contiguous(),conics[0,:,2].contiguous()
        depth_t=depth_fn(o,a_,b_,c_,means2d,depths,radii,W,H)               # ONCE per view
        w2c_t=torch.from_numpy(w2c).to(DEVICE)
        cam=m@w2c_t[:3,:3].T+w2c_t[:3,3]; z=cam[:,2]; zc=z.clamp(min=0.01)
        u=(K[0,0]*cam[:,0]/zc+K[0,2]).long(); v=(K[1,1]*cam[:,1]/zc+K[1,2]).long()
        us=u.clamp(0,W-1); vs=v.clamp(0,H-1)
        rz=depth_t[vs,us]
        vis=(z>near)&(u>=0)&(u<W)&(v>=0)&(v<H)&(rz>1e-4)&((rz-z).abs()/zc<args.depth_tol)
        vidx=vis.nonzero(as_tuple=True)[0]
        if vidx.numel()==0: continue
        vu=us[vidx]; vv=vs[vidx]
        for sd in seeds_here:                                               # reuse visibility
            for a in AOVS:
                f=futs.get((sd,a))
                if f is None: continue
                img=torch.from_numpy(f.result()).to(DEVICE)
                sums[sd][a].index_add_(0,vidx,img[vv,vu])
            counts[sd].index_add_(0,vidx,torch.ones(vidx.numel(),device=DEVICE))
        nv+=1
        if nv%40==0: print(f"  {nv} views  {time.time()-t0:.0f}s",flush=True)
        if args.max_views and nv>=args.max_views: break
    ex.shutdown(wait=False)

    print("computing median across seeds…",flush=True)
    tot_cov=torch.stack([counts[sd] for sd in seeds]).sum(0)
    for a in AOVS:
        per_seed=[]
        for sd in seeds:
            c=counts[sd].clamp(min=1)
            val=(sums[sd][a]/c[:,None]).cpu().numpy()
            val[counts[sd].cpu().numpy()==0]=np.nan
            per_seed.append(val)
        stack=np.stack(per_seed)                                            # (S,N,3)
        with np.errstate(all="ignore"): med=np.nanmedian(stack,axis=0)
        nz=int(np.isnan(med[:,0]).sum()); med=np.nan_to_num(med,nan=0.0).astype(np.float32)
        torch.save(torch.from_numpy(med),out/f"{a}.pt")
        print(f"  {a:10s} mean={med.mean():.3f} never-covered={nz}",flush=True)
    torch.save(tot_cov.int().cpu(),out/"coverage.pt")
    c=tot_cov.cpu().numpy()
    print(f"views {nv} | covered {100*(c>0).mean():.2f}% | cov sum mean={c.mean():.1f} -> {out}")


if __name__=="__main__":
    main()
