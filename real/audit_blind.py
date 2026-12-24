"""Check traces by replaying MLP steps and memory writes; compare held-out decisions in pairs."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import gzip, json, csv, collections
import numpy as np
from score_blind import load,ROOT,OUT,eval_arrays
from policy import init,update,choose
from blind import proxy,EPS

def same(a,b):
    assert len(a)==len(b)
    for v,w in zip(a,b):np.testing.assert_allclose(v,w,rtol=1e-9,atol=1e-10)

def replay(task,arm,block):
    x=np.load(ROOT/"detached"/("train.npy" if task=="L" else "patch.npy"))
    xx=np.load(ROOT/"detached"/"inputs.npy") if task=="L" else x
    tx=x[block["train"]];vx=x[block["valid"]]
    n,d,b=tx.shape;ii=np.arange(n)
    p0=p=init(11,b);past=np.full((n,d),-1.)
    clean=proxy(task,tx,arm)
    measurements=clean.copy()
    val=proxy(task,vx,arm)
    def judge(z):return val[np.arange(len(vx)),choose(vx,z)].mean()
    totals=[]
    for t,r in enumerate(block["rounds"],1):
        same(p,r["before"])
        v=choose(tx,p0 if arm=="memfixed" else p)
        u=(v+np.random.default_rng([11,2501,t]).integers(1,d,n))%d
        logged=np.asarray(r["pairs"])
        assert np.array_equal(logged[:,0],v) and np.array_equal(logged[:,1],u)
        if arm!="dynamic":
            for i in range(n):
                best=np.argmax(past[i])
                if past[i,v[i]]>=0 and past[i,best]>past[i,v[i]]+EPS:u[i]=best
        assert np.array_equal(logged[:,2],u)
        if t==1 and arm in ("flip_lock","flip_refresh","persistent"):
            ids=np.random.default_rng([11,999]).permutation(n)[:n//4]
            measurements[ids,v[ids]]=clean[ids,u[ids]]
            measurements[ids,u[ids]]=clean[ids,v[ids]]
        if t==1:
            dirty=np.flatnonzero(np.abs(measurements[ii,v]-clean[ii,v])>EPS)
            pair=(v[dirty],u[dirty])
        assert set(dirty)==set(r["corrupt"])
        a,b=measurements[ii,v],measurements[ii,u]
        np.testing.assert_allclose(np.column_stack([a,b]),logged[:,3:5],atol=1e-10)
        for i in ii:
            for j in (v[i],u[i]):
                if arm!="flip_lock" or past[i,j]<0:past[i,j]=measurements[i,j]
        if arm!="persistent":measurements=clean
        better=(clean[dirty,pair[0]]>clean[dirty,pair[1]])
        gap=past[dirty,pair[0]]-past[dirty,pair[1]]
        corr=int(((np.abs(gap)>EPS)&((gap>0)==better)).sum())
        assert corr==r["correct"] and int((np.abs(gap)<=EPS).sum())==r["tied"]
        keep=np.abs(a-b)>EPS
        assert int(keep.sum())==r["useful"] and r["reads"]==2*n
        assert np.array_equal(keep,logged[:,5]) and np.array_equal(a>b,logged[:,6])
        win=np.where(a>b,v,u);lose=np.where(a>b,u,v)
        child,lo,hi=update(tx[ii[keep],win[keep]],tx[ii[keep],lose[keep]],p)
        same(child,r["proposed"])
        np.testing.assert_allclose([lo,hi,judge(p),judge(child)],[r["loss0"],r["loss1"],r["old"],r["trial"]],atol=1e-10)
        take=judge(child)>judge(p)+1e-10
        assert take==r["accept"]
        if take:p=child
        same(p,r["after"])
        totals.append(int(take))
    assert np.array_equal(choose(xx[block["test"]],p),block["views"])
    return sum(totals)

def main():
    if not __debug__:raise RuntimeError("Do not use -O")
    with gzip.open(OUT/"trace.json.gz","rt") as f:data=json.load(f)
    for k,b in data.items():replay(k[0],k[1:],b)
    assert len(data)==12
    print("PASS replay: 120 rounds (seed 11; L:A / P:012).")
    for k,field in (("Lmemory","reward"),("Pflip_refresh","gate")):
        import copy
        z=copy.deepcopy(data[k])
        r=z["rounds"][0]
        if field=="gate":r["accept"]=1-r["accept"]
        else:r["pairs"][0][3]+=.01
        try:replay(k[0],k[1:],z)
        except AssertionError:print("PASS detected tampered",field)
        else:raise RuntimeError("Trace fault not detected.")
    # Group the 25 seed effects by frame. For P, separate all six orders; three scenes
    # are too few for population inference.
    yy=eval_arrays(); pred=collections.defaultdict(dict)
    with gzip.open(OUT/"predictions.csv.gz","rt") as f:
        for t,s,k,m,i,j in list(csv.reader(f))[1:]:
            v=yy[t][int(i),int(j)]
            pred[t,m][s,int(k),int(i)]=int(v>=.25 if t=="L" else v<=.1)
    frames=np.array([r[0] for r in load(ROOT/"detached"/"requests.json")])
    ref=load(OUT/"scored.json")
    resp={}
    for task in ("L","P"):
        keys=sorted(pred[task,"memory"]);resp[task]={}
        diff=lambda m:np.array([pred[task,m][k] for k in keys])
        for arm in ref[task]["overall"]:
            assert int(diff(arm).sum())==ref[task]["overall"][arm][0]
        if task=="L":
            rng=np.random.default_rng(302)
            sw=rng.multinomial(25,np.ones(25)/25,5000)
            uid=sorted(set(f for _,f,_ in keys))
            unique=np.unique(frames)
            by_frame=np.zeros((5000,len(unique)),int)
            for g in "ABC":
                ix=np.flatnonzero(np.isin((unique-"ABC".index(g))%6,[0,3]))
                by_frame[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),5000)
            fmat=(unique[:,None]==frames).astype(float)
            denom=(by_frame@fmat.sum(1))*25
        for term in ("memory-memfixed","memory-dynamic","memory-direct","flip_refresh-flip_lock",
                     "persistent-flip_refresh","appearance-rawphoto"):
            a,b=term.split("-")
            dz=diff(a)-diff(b)
            if task=="L":
                arr=np.zeros((25,len(frames)))
                for (_,k,i),v in zip(keys,dz):arr[uid.index(k),i]=v
                draws=((sw@(arr@fmat.T))*by_frame).sum(1)*100/denom
                response=[float(dz.mean()*100),*np.percentile(draws,[2.5,97.5]).tolist()]
            else:
                grp=np.array([k[0] for k in keys])
                response={s:float(dz[grp==s].mean()*100) for s in sorted(set(grp))}
            resp[task][term]=response
    (OUT/"paired.json").write_text(json.dumps(resp,indent=1))
    print("PASS raw counts; all task-specific contrasts in paired.json")
if __name__=="__main__": main()
