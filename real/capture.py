"""Real RGB-D patch transfer. Requires NumPy and Pillow only.
Input manifest pins the exact upstream revisions and Git object checksums.
The source's metric XYZ is written only to a separate evaluation file.
"""
from pathlib import Path
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import argparse, io, base64, json, hashlib, urllib.request
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RAW = ROOT/"captures"
OBS = ROOT/"patches"
NAMES = ("seqA","seqD","seqE")

def acquire(root,download):
    for e in json.loads((ROOT/"views.json").read_text()):
        f=root/e["local"]
        if not f.is_file():
            if not download: raise FileNotFoundError(f"{f} missing. Run python capture.py --download")
            url="https://raw.githubusercontent.com/{repo}/{ref}/{path}".format(**e)
            with urllib.request.urlopen(url,timeout=90) as r: b=r.read()
        else: b=f.read_bytes()
        digest=hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
        if digest!=e["sha"] or len(b)!=e["size"]:raise IOError("content differs: "+str(f))
        if not f.exists():
            f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)

def pose(q):
    a=np.eye(4);a[:3,3]=q[:3]
    x,y,z,w=q[3:]/np.linalg.norm(q[3:])
    a[:3,:3]=np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                       [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                       [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
    return a

def read(root,name):
    p=root/name;book=name=="seqE"
    K=np.array([[518.,0,325.5],[0,519.,253.5],[0,0,1.]]) if book else np.loadtxt(p/"0K")
    poses=np.loadtxt(p/"0p") if book else None
    data=[]
    for i,j in enumerate((0,1,2,3,4) if book else (0,2,4,6,8)):
        T=pose(poses[i]) if book else np.loadtxt(p/f"{j}p")
        assert np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=.001)
        c=Image.open(p/f"{j}c").convert("RGB")
        d=np.array(Image.open(p/f"{j}d")).astype(float)*.001
        assert c.size==(640,480) and d.shape==(480,640)
        d[(d<.1)|(d>8)]=0
        # Reduced for random access during patch matching and visualization.
        im=np.asarray(c.resize((320,240),Image.Resampling.BILINEAR),dtype=np.float32)/255
        data.append(dict(rgb=im,dep=d,K=K,T=T))
    return data

def xyz(frame,uv):
    x,y=uv.T
    z=frame["dep"][y,x]
    assert np.all(z>0)
    cam=(np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(frame["K"]).T)*z[:,None]
    T=frame["T"]
    return cam@T[:3,:3].T+T[:3,3]

def points(frame,query):
    # A pre-specified 8 x 6 grid. The validity bit screens unmeasurable centers.
    # Neither source depth values nor camera motion choose the textured location.
    im=frame["rgb"];g=im.mean(-1);d=frame["dep"][1::2,1::2]>0
    y,x=np.mgrid[0:240,0:320]
    mask=d & (x>=15)&(x<305)&(y>=15)&(y<225)
    if query:
        gy,gx=np.gradient(g)
        def box(v):
            z=np.pad(v,3).cumsum(0,dtype=float).cumsum(1)
            return z[6:,6:]-z[6:,:-6]-z[:-6,6:]+z[:-6,:-6]
        a,b,c=box(gx*gx),box(gy*gy),box(gx*gy)
        corner=(a*b-c*c)/(1e-6+a+b)
        scores=np.where(mask,corner,-1).reshape(6,40,8,40).transpose(0,2,1,3).reshape(48,-1)
        cells=np.flatnonzero(scores.max(-1)>=0)
        pos=scores.argmax(-1)[cells]
        row=cells//8*40+pos//40
        col=cells%8*40+pos%40
    else:
        row,col=np.nonzero(mask & (x%3==0) & (y%3==0))
    return np.column_stack([col,row]).astype(int)*2+1

def describe(im,uv,step):
    x,y=(uv//2).T
    dy,dx=np.mgrid[-3:4,-3:4].reshape(2,-1)*step
    patch=im[y[:,None]+dy,x[:,None]+dx]
    gray=patch.mean(-1)
    z=(gray-gray.mean(1,keepdims=True))
    z=z/np.maximum(.03,np.linalg.norm(z,axis=1,keepdims=True))
    return z,patch.mean(1)

def match(q,cand):
    # RGB only. Maximize intensity correlation less a mean-color distance penalty.
    desc,rgb=q;u,bank=cand
    best=np.full(len(desc),-np.inf);iwin=np.zeros(len(desc),int)
    contrast=np.zeros(len(desc));mutual=np.zeros(len(desc));scale=np.zeros(len(desc))
    rows=np.arange(len(desc))
    for j,(k,t) in enumerate(bank):
        d2=(rgb**2).sum(1)[:,None]+(t**2).sum(1)-2*rgb@t.T
        sim=desc@k.T-1.5*np.maximum(d2,0)
        winner=sim.argmax(1); top=sim[rows,winner]
        changed=top>best
        back=sim.argmax(0)[winner]==rows
        delta=u[None,:,:]-u[winner][:,None,:]
        second=np.where((delta**2).sum(-1)>32**2,sim,-2).max(1)
        best[changed]=top[changed];iwin[changed]=winner[changed]
        contrast[changed]=(top-second)[changed];mutual[changed]=back[changed]
        scale[changed]=j
    return u[iwin],np.clip((best+1)/2,0,1),np.clip(contrast*4,0,1),mutual,scale/2

def geometric_check(frames):
    # Calibration sanity check only, never used to select the views or threshold.
    ans=[]
    for i,j in zip(frames,frames[1:]):
        p=xyz(i,points(i,False))
        cam=(p-j["T"][:3,3])@j["T"][:3,:3]
        pix=cam@j["K"].T
        z=pix[:,2]
        u,v=np.rint(pix[:,:2]/np.maximum(1e-6,z[:,None])).astype(int).T
        ok=(u>=0)&(u<640)&(v>=0)&(v<480)&(z>.1)
        obs=j["dep"][v[ok],u[ok]]
        e=np.abs(obs-z[ok])[obs>0]
        ans.append([len(e),round(float(np.median(e)),5) if len(e) else None])
    return ans

def build(root,out):
    out.mkdir(parents=True,exist_ok=True)
    meta={}; features=[];truth=[]; traces=[]
    for scene,name in enumerate(NAMES):
        frames=read(root,name)
        bank=[];thumbs=[]
        for f in frames:
            c=points(f,False)
            bank.append((c,[describe(f["rgb"],c,s) for s in (2,3,4)]))
            b=io.BytesIO()
            Image.fromarray(np.rint(f["rgb"]*255).astype("uint8")).save(b,"JPEG",quality=88)
            thumbs.append(base64.b64encode(b.getvalue()).decode())
        meta[name]={"thumbnails":thumbs,"adjacent":geometric_check(frames),
                    "centers":[f["T"][:3,3].tolist() for f in frames]}
        start=len(truth)
        for i,f in enumerate(frames):
            uv=points(f,True);q=describe(f["rgb"],uv,3)
            other=[j for j in range(5) if j!=i]
            pred=[];pix=[];stats=[]
            for j in other:
                pt,s,m,h,l=match(q,bank[j])
                pred.append(xyz(frames[j],pt))
                pix.append(pt)
                stats.append(np.column_stack([s,m,h,l]))
            pred=np.stack(pred,axis=1);pix=np.stack(pix,axis=1)
            s,m,h,l=np.stack(stats,axis=1).transpose(2,0,1)
            # Only agreement among the four proposals in the shared map.
            dist=np.linalg.norm(pred[:,:,None,:]-pred[:,None,:,:],axis=-1)
            geom=(np.exp(-dist/.10).sum(-1)-1)/3
            photo=.50*s+.25*m+.25*h
            X=np.stack([s,m,h,l,geom,photo,s*geom,h*geom],axis=-1)
            for idx in range(len(uv)):
                order=np.random.default_rng([930,scene,i,idx]).permutation(4)
                xx=X[idx,order]
                features.append(np.column_stack([np.eye(4)[:,0],xx]))
                traces.append([scene,i,*uv[idx].tolist(),np.array(other)[order].tolist(),
                               pix[idx,order].tolist(),pred[idx,order].round(7).tolist()])
            # Reference is used for scoring only, not sampled with the candidate bank.
            truth.extend(xyz(f,uv))
        print(name,len(truth)-start,meta[name]["adjacent"],flush=True)
    np.save(out/"x.npy",np.array(features).round(6),allow_pickle=False)
    np.save(out/"test_xyz.npy",np.array(truth).round(7),allow_pickle=False)
    (out/"matches.json").write_text(json.dumps(traces,separators=(",",":")),encoding="utf-8")
    (out/"scenes.json").write_text(json.dumps(meta),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=RAW)
    p.add_argument("--download",action="store_true")
    a=p.parse_args()
    acquire(a.root,a.download);build(a.root,OBS)
