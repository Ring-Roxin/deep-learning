"""Fit two rankers without task labels. Only detached/ is an input, policy.py defines the MLP."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from pathlib import Path
from itertools import permutations
import argparse,json,csv,gzip,hashlib
import numpy as np
from policy import init,choose,update

HERE=Path(__file__).resolve().parent
MODES=("fixed","dynamic","random","memfixed","memory","appearance","agreement",
       "flip_refresh","flip_lock","clean_lock","persistent")
SEEDS=(11,22,33,44,55)+tuple(range(201,221))
EPS=1e-6
def proxy(task,x,arm):
    if task=="L":
        # Candidate-specific features in policy.features, columns numbered from zero.
        a=x[...,10]*(.50*(x[...,11]+1)/2+.25*(x[...,12]+1)/2+.25*x[...,15])
        g=x[...,10]*(.75*x[...,13]+.25*x[...,16])
    else:
        a,g=x[...,6],x[...,5]
    if arm=="appearance":return a
    if arm=="agreement":return g
    return .60*a+.40*g

def tensor(p):
    return [a.tolist() for a in p]

def train(task,x,xv,seed,mode,verbose=False):
    # No test feature, query metadata, IoU, source location or true label here.
    r,rv=proxy(task,x,mode),proxy(task,xv,mode)
    p0=init(seed,x.shape[-1]);p=p0
    def judge(z):return float(rv[np.arange(len(rv)),choose(xv,z)].mean())
    val=judge(p)
    rows=np.arange(len(x));past=np.full(r.shape,-1.)
    memory=mode in ("memory","memfixed","flip_refresh","flip_lock","clean_lock","persistent")
    locked=mode in ("flip_lock","clean_lock")
    noisy=mode in ("flip_refresh","flip_lock","persistent")
    records=[];details=[]
    for t in range(1,11):
        rng=np.random.default_rng([seed,2501,t])
        v=choose(x,p0 if mode in ("fixed","memfixed") else p)
        u=(v+rng.integers(1,x.shape[1],len(v)))%x.shape[1]
        raw=u.copy()
        if memory:
            vs=past[rows,v];best=past.argmax(1)
            used=(vs>=0)&(past[rows,best]>vs+EPS)
            u[used]=best[used]
        assert np.all(u!=v)
        a=r[rows,v].copy();b=r[rows,u].copy()
        if t==1:
            idx=np.random.default_rng([seed,999]).permutation(len(x))[:len(x)//4]
            contam=idx[np.abs(a[idx]-b[idx])>EPS] if noisy else np.array([],int)
            aa=v[contam];bb=u[contam];sign=np.sign(a[contam]-b[contam])
            if noisy:a[idx],b[idx]=b[idx].copy(),a[idx].copy()
            if mode=="persistent":
                # Follow-up intervention: the same two views always report swapped scores.
                r=r.copy()
                r[idx,v[idx]]=a[idx]
                r[idx,u[idx]]=b[idx]
        if memory:
            for views,scores in ((v,a),(u,b)):
                loc=past[rows,views]<0 if locked else np.ones(len(rows),bool)
                past[rows[loc],views[loc]]=scores[loc]
        error=(past[contam,aa]-past[contam,bb])*sign
        wrong=int((error < -EPS).sum())
        tied=int((np.abs(error)<=EPS).sum())
        good=np.abs(a-b)>EPS
        first=a>b if mode!="random" else (rng.random(len(a))<.5)
        pos,neg=np.where(first,v,u),np.where(first,u,v)
        prev=p
        trial,l0,l1=update(x[good,pos[good]],x[good,neg[good]],p)
        estimate=judge(trial)
        old=val
        accept=estimate>val+1e-10
        if accept:p,val=trial,estimate
        rec=dict(round=t,reads=2*len(x),useful=int(good.sum()),changed=int((u!=raw).sum()),
                 contaminated=len(contam),wrong=wrong,tied=tied,correct=len(contam)-wrong-tied,
                 loss0=l0,loss1=l1,old=old,trial=estimate,kept=val,accept=int(accept))
        records.append(rec)
        if verbose:
            details.append(dict(**rec,before=tensor(prev),proposed=tensor(trial),after=tensor(p),
              pairs=np.column_stack([v,raw,u,a,b,good,first]).tolist(),corrupt=contam.tolist()))
    return p,records,details

def read(path):
    return json.loads(path.read_text(encoding="utf8"))
def tasks(d):
    x,xx=np.load(d/"train.npy"),np.load(d/"inputs.npy")
    fi=np.array([p[0] for p in read(d/"train.json")])
    fj=np.array([p[0] for p in read(d/"requests.json")])
    for k,split in enumerate("ABC"):
        z=(fi-k)%6; w=(fj-k)%6
        tr,va,te=np.flatnonzero(np.isin(z,[1,4,5])),np.flatnonzero(z==2),np.flatnonzero(np.isin(w,[0,3]))
        assert not (set(fi[tr])&set(fi[va]) or set(fi[tr])&set(fj[te]) or set(fi[va])&set(fj[te]))
        yield "L",split,SEEDS,x,tr,va,xx,te
    x=np.load(d/"patch.npy");grp=np.array(read(d/"groups.json"))
    for order in permutations(range(3)):
        tr,va,te=[np.flatnonzero(grp==i) for i in order]
        assert len(set(order))==3 and np.array_equal(np.sort(np.r_[tr,va,te]),np.arange(len(x)))
        yield "P","".join(map(str,order)),SEEDS[:10],x,tr,va,x,te

def run(d,out):
    out.mkdir(exist_ok=True,parents=True)
    trace={};metrics=[];config=[]
    with (out/"predictions.csv.gz").open("wb") as fh,gzip.GzipFile(filename="",mode="wb",fileobj=fh,mtime=0) as gz:
        gz.write(b"task,split,seed,arm,row,view\n")
        for task,split,seeds,x,tr,va,xx,te in tasks(d):
            config.append([task,split,len(tr),len(va),len(te),len(seeds)])
            vt=xx[te]
            baseline={"first":np.zeros(len(te),int),
               "direct":proxy(task,vt,"memory").argmax(1),
               "rawphoto":proxy(task,vt,"appearance").argmax(1),
               "rawgeom":proxy(task,vt,"agreement").argmax(1)}
            for seed in seeds:
                pred=dict(baseline)
                for mode in MODES:
                    keep=seed==11 and split in ("A","012") and mode in ("memory","flip_refresh","flip_lock","dynamic","memfixed","persistent")
                    p,records,details=train(task,x[tr],x[va],seed,mode,keep)
                    pred[mode]=choose(vt,p)
                    metrics.extend(dict(task=task,split=split,seed=seed,arm=mode,**rec) for rec in records)
                    if keep:
                        trace[task+mode]=dict(train=tr.tolist(),valid=va.tolist(),test=te.tolist(),
                                               rounds=details,views=pred[mode].tolist())
                for m,v in pred.items():
                    gz.write("".join(f"{task},{split},{seed},{m},{i},{j}\n" for i,j in zip(te,v)).encode())
            print("trained",*config[-1],flush=True)
    with (out/"rounds.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=metrics[0].keys());w.writeheader();w.writerows(metrics)
    z=json.dumps(trace,separators=(",",":"),allow_nan=False).encode()
    (out/"trace.json.gz").write_bytes(gzip.compress(z,mtime=0))
    (out/"config.json").write_text(json.dumps(config),encoding="utf8")
    files=[out/f for f in ("predictions.csv.gz","rounds.csv","trace.json.gz","config.json")]
    (out/"predictions.sha256").write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n" for p in files),encoding="utf8")
if __name__=="__main__":
    if not __debug__:raise RuntimeError("Do not use -O")
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=HERE/"detached")
    p.add_argument("--out",type=Path,default=HERE/"results"/"blind")
    a=p.parse_args();run(a.data,a.out)
