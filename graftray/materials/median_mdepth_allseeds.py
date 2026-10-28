#!/usr/bin/env python
"""All-16-seeds per-Gaussian median, with MEDIAN-DEPTH visibility.

Key efficiency: the median-depth map + visible-Gaussian set are geometry-only,
so they're computed ONCE per view and reused for all 16 seeds (only the AOV
image sampled differs). Then per-Gaussian median across the seeds.

Writes <out>/{albedo,normal,roughness,metallic,irradiance}.pt + coverage.pt
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from graftray.io.gs_to_cubemap_gsplat import load_ply_gsplat
from gsplat.cuda._wrapper import fully_fused_projection, isect_tiles, isect_offset_encode
from PIL import Image

DEVICE="cuda"; AMIN,AMAX=1/255,0.999; TILE=16
AOVS=["albedo","normal","roughness","metallic","irradiance"]


def median_depth_map(o,a_,b_,c_,means2d,depths,radii,W,H):
    tw,th=(W+TILE-1)//TILE,(H+TILE-1)//TILE
    _,iid,fid=isect_tiles(means2d,radii,depths,TILE,tw,th,sort=True,n_images=1)
    off=isect_offset_encode(iid,1,tw,th).flatten(); fid=fid.long()
    m2d=means2d[0]; dep=depths[0]; Ntot=fid.shape[0]
    md=torch.zeros((H,W),device=DEVICE)
    yy,xx=torch.meshgrid(torch.arange(TILE,device=DEVICE),torch.arange(TILE,device=DEVICE),indexing="ij")
    for ty in range(th):
        for tx in range(tw):
            k=ty*tw+tx; s0=int(off[k]); e0=int(off[k+1]) if k+1<off.numel() else Ntot
            if e0<=s0: continue
            gids=fid[s0:e0]; px0,py0=tx*TILE,ty*TILE
            pw=min(TILE,W-px0); ph=min(TILE,H-py0)
            cx=(px0+xx[:ph,:pw]+0.5).reshape(-1); cy=(py0+yy[:ph,:pw]+0.5).reshape(-1)
            dx=cx[:,None]-m2d[gids,0][None,:]; dy=cy[:,None]-m2d[gids,1][None,:]
            sig=0.5*(a_[gids][None,:]*dx*dx+c_[gids][None,:]*dy*dy)+b_[gids][None,:]*dx*dy
            al=torch.clamp(o[gids][None,:]*torch.exp(-sig),max=AMAX)
            al=torch.where((sig>=0)&(al>=AMIN),al,torch.zeros_like(al))
            cp=torch.cumprod(1.0-al,dim=1); crossed=cp<0.5
            has=crossed.any(dim=1); first=torch.argmax(crossed.int(),dim=1)
            dvals=dep[gids][first]
            ys=(py0+yy[:ph,:pw]).reshape(-1); xs=(px0+xx[:ph,:pw]).reshape(-1)
            md[ys[has],xs[has]]=dvals[has]
    return md


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("ply"); ap.add_argument("dataset")
    ap.add_argument("--out-dir",required=True)
    ap.add_argument("--rgbx",default="rgbx"); ap.add_argument("--nseeds",type=int,default=16)
    ap.add_argument("--depth-tol",type=float,default=0.05)
    ap.add_argument("--fuse",choices=["median","confidence"],default="median",
                    help="how to combine the rgb2x seeds. median: every seed is "
                         "one equal vote (robust, but blind to how confident a "
                         "prediction was). confidence: IIF-style soft weighting, "
                         "w = softmax(-residual/T) against the seed consensus, so "
                         "agreeing seeds dominate and outliers are suppressed.")
    ap.add_argument("--fuse-temp",type=float,default=0.05,
                    help="(confidence) softmax temperature on the residual. "
                         "Smaller = harder selection; at the limit it is a "
                         "nearest-to-consensus pick, large = plain mean.")
    args=ap.parse_args()
    dataset=Path(args.dataset); rroot=dataset/args.rgbx
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    cams=json.load(open(dataset/"cameras.json")); it=cams["intrinsics"]
    K=np.array([[it["fx"],0,it["cx"]],[0,it["fy"],it["cy"]],[0,0,1.]],np.float32)
    W,H=int(it["w"]),int(it["h"])
    # multi-seed layout = rgbx/albedo/seed_XX/<stem>.png; flat single-seed layout
    # = rgbx/albedo/<stem>.png (RGB→X run with a single default seed).
    if sorted((rroot/"albedo").glob("seed_*")):
        seeds=[f"seed_{i:02d}" for i in range(args.nseeds)]
    else:
        seeds=[""]                                                          # flat single-seed
    def apath(aov,sd,stem):
        d=rroot/aov
        if sd: d=d/sd
        return d/f"{stem}.png"

    xyz,quats,scales,opa,_,_=load_ply_gsplat(Path(args.ply))
    m=torch.from_numpy(xyz).to(DEVICE); q=torch.from_numpy(quats).to(DEVICE)
    s=torch.from_numpy(scales).to(DEVICE); o=torch.from_numpy(opa).to(DEVICE); N=m.shape[0]
    sums={sd:{a:torch.zeros((N,3),device=DEVICE) for a in AOVS} for sd in seeds}
    counts={sd:torch.zeros(N,device=DEVICE) for sd in seeds}

    t0=time.time(); nv=0
    for fi,fr in enumerate(cams["frames"]):
        stem=Path(fr["file_path"]).stem
        # which seeds have this frame (use albedo as proxy for all AOVs)
        seeds_here=[sd for sd in seeds if apath("albedo",sd,stem).exists()]
        if not seeds_here: continue
        w2c=np.array(fr["w2c"],np.float32)
        vm=torch.from_numpy(w2c).to(DEVICE)[None]; Ks=torch.from_numpy(K).to(DEVICE)[None]
        radii,means2d,depths,conics,_=fully_fused_projection(
            m,None,q,s,vm,Ks,W,H,eps2d=0.3,near_plane=0.01,packed=False,opacities=o)
        a_,b_,c_=conics[0,:,0].contiguous(),conics[0,:,1].contiguous(),conics[0,:,2].contiguous()
        depth_t=median_depth_map(o,a_,b_,c_,means2d,depths,radii,W,H)        # ONCE per view
        w2c_t=torch.from_numpy(w2c).to(DEVICE)
        cam=m@w2c_t[:3,:3].T+w2c_t[:3,3]; z=cam[:,2]; zc=z.clamp(min=0.01)
        u=(K[0,0]*cam[:,0]/zc+K[0,2]).long(); v=(K[1,1]*cam[:,1]/zc+K[1,2]).long()
        us=u.clamp(0,W-1); vs=v.clamp(0,H-1)
        rz=depth_t[vs,us]
        vis=(z>0.01)&(u>=0)&(u<W)&(v>=0)&(v<H)&(rz>1e-4)&((rz-z).abs()/zc<args.depth_tol)
        vidx=vis.nonzero(as_tuple=True)[0]
        if vidx.numel()==0: continue
        vu=us[vidx]; vv=vs[vidx]
        for sd in seeds_here:                                               # reuse visibility
            for a in AOVS:
                p=apath(a,sd,stem)
                if not p.exists(): continue
                img=torch.from_numpy(np.asarray(Image.open(p),np.float32)/255.).to(DEVICE)
                sums[sd][a].index_add_(0,vidx,img[vv,vu])
            counts[sd].index_add_(0,vidx,torch.ones(vidx.numel(),device=DEVICE))
        nv+=1
        if nv%40==0: print(f"  {nv} views  {time.time()-t0:.0f}s",flush=True)

    # per-seed albedo = sum/count; fuse across seeds (mask uncovered per seed)
    mode = "confidence-weighted" if args.fuse == "confidence" else "median"
    print(f"fusing seeds ({mode})…",flush=True)
    tot_cov=torch.stack([counts[sd] for sd in seeds]).sum(0)
    for a in AOVS:
        per_seed=[]
        for sd in seeds:
            c=counts[sd].clamp(min=1)
            val=(sums[sd][a]/c[:,None]).cpu().numpy()
            val[counts[sd].cpu().numpy()==0]=np.nan
            per_seed.append(val)
        stack=np.stack(per_seed)                                            # (S,N,3)
        if args.fuse == "confidence":
            # IIF's soft aggregation (aggregate_mat_cm_soft.py:196): a seed's
            # weight is softmax(-residual / T) against the consensus, so seeds
            # that agree with the others dominate and an outlier prediction is
            # suppressed instead of counting as one vote. The median treats
            # every seed equally and, taken per Gaussian, has no notion of
            # which prediction was confident.
            with np.errstate(all="ignore"):
                ref=np.nanmedian(stack,axis=0)                               # robust seed
                res=np.sqrt(np.nansum((stack-ref[None])**2,axis=-1))         # (S,N)
                w=np.exp(-res/max(args.fuse_temp,1e-6))
                w[np.isnan(stack[...,0])]=0.0
                wsum=w.sum(0)
                med=np.nansum(np.nan_to_num(stack,nan=0.0)*w[...,None],axis=0) \
                    /np.maximum(wsum,1e-9)[:,None]
                med[wsum<=0]=np.nan
                eff=(wsum**2)/np.maximum((w**2).sum(0),1e-9)                 # effective #seeds
            print(f"  {a:10s} eff.seeds {np.nanmean(eff[wsum>0]):.2f}/{len(seeds)}",
                  end="  ",flush=True)
        else:
            with np.errstate(all="ignore"): med=np.nanmedian(stack,axis=0)
        nz=int(np.isnan(med[:,0]).sum()); med=np.nan_to_num(med,nan=0.0).astype(np.float32)
        torch.save(torch.from_numpy(med),out/f"{a}.pt")
        print(f"  {a:10s} mean={med.mean():.3f} never-covered={nz}",flush=True)
    torch.save(tot_cov.int().cpu(),out/"coverage.pt")
    c=tot_cov.cpu().numpy()
    print(f"views {nv} | covered {100*(c>0).mean():.2f}% | cov sum mean={c.mean():.1f} -> {out}")


if __name__=="__main__":
    main()
