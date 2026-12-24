"""Only this stage accesses held-out answers. Recount decisions, not training metrics."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import csv,hashlib,json,gzip
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"blind"
def load(p):
    return json.loads(p.read_text(encoding="utf8"))

def eval_arrays():
    a=load(ROOT/"patches"/"matches.json")
    estimates=np.asarray([i[6] for i in a])
    distances=np.linalg.norm(estimates-np.load(ROOT/"patches"/"test_xyz.npy")[:,None,:],axis=-1)
    return {"P":distances,"L":np.load(ROOT/"lang_eval.npy")}

def summarize(t,z):
    if t=='L':
        return [int((z>=.25).sum()),100*(z>=.25).mean(),100*(z>=.50).mean(),100*z.mean()]
    return [int((z<=.10).sum()),100*(z<=.10).mean(),100*(z<=.05).mean(),100*(z<=.02).mean()]

def main():
    if not __debug__:raise RuntimeError("Do not disable checks")
    for line in (OUT/"predictions.sha256").read_text().splitlines():
        sig,file=line.split()
        assert hashlib.sha256((OUT/file).read_bytes()).hexdigest()==sig
    pred=defaultdict(dict);scores=eval_arrays()
    groups=load(ROOT/"detached"/"groups.json")
    lang=load(ROOT/"detached"/"requests.json")
    with gzip.open(OUT/"predictions.csv.gz","rt",encoding="utf8") as f:
        for t,s,seed,arm,k,v in list(csv.reader(f))[1:]:
            i=int(k);v=int(v);seed=int(seed)
            if t=="L":assert (lang[i][0]-"ABC".index(s))%6 in (0,3)
            else:assert int(s[-1])==groups[i] and sorted(s)==list("012")
            key=(s,seed,i);a=pred[t,arm]
            assert key not in a and 0<=v<scores[t].shape[1]
            a[key]=v
    with (OUT/"rounds.csv").open(encoding="utf8") as f: logs=list(csv.DictReader(f))
    assert len(logs)==14850
    out={}
    for t in ("L","P"):
        keys=sorted(pred[t,"memory"])
        assert len(keys)==(11925 if t=="L" else 14360)
        scene,sd,idx=map(np.array,zip(*keys))
        group=scene if t=="L" else np.array(groups)[idx]
        assert np.all(np.bincount(idx)==(25 if t=="L" else 20))
        out[t]=dict(n=len(keys),groups={},overall={},diff={},memory={},oracle=summarize(t,
             (scores[t].max(1) if t=="L" else scores[t].min(1))))
        src=out[t];hit={}
        print(t,len(keys),"oracle",src["oracle"])
        for (target,arm),d in pred.items():
            if target!=t:continue
            assert sorted(d)==keys
            v=np.array([d[k] for k in keys]);q=scores[t][idx,v]
            hit[arm]=(q>=.25 if t=="L" else q<=.1).astype(int)
            src["overall"][arm]=summarize(t,q)
            split=[summarize(t,q[group==g])[1] for g in sorted(set(group))]
            src["groups"][arm]=split
            print(f"{arm:14s}",np.round(src["overall"][arm],3),np.round(split,2))
        for a,b in (("memory","memfixed"),("memory","dynamic"),("persistent","flip_refresh"),("memory","first"),
                    ("memory","direct"),("memory","random"),("flip_refresh","flip_lock"),
                    ("flip_refresh","memory"),("flip_lock","clean_lock"),("clean_lock","memory")):
            diff=hit[a]-hit[b]
            src["diff"][a+"-"+b]=dict(rescued=int((diff>0).sum()),lost=int((diff<0).sum()),
                delta=100*diff.mean(),per_seed=[float(100*diff[sd==s].mean()) for s in sorted(set(sd))])
        for arm in ("flip_refresh","flip_lock","persistent"):
            table=[]
            for i in range(1,11):
                filt=[r for r in logs if r["task"]==t and r["arm"]==arm and int(r["round"])==i]
                z={k:sum(int(r[k]) for r in filt) for k in ("contaminated","correct","tied","wrong")}
                assert z["correct"]+z["tied"]+z["wrong"]==z["contaminated"]
                z["rate"]=100*z["correct"]/z["contaminated"];table.append(z)
            assert table[0]["rate"]==0
            if arm in ("flip_lock","persistent"): assert table[-1]["rate"]==0
            src["memory"][arm]=table
            print(t,arm,table[-1])
        assert src["memory"]["flip_lock"][0]==src["memory"]["flip_refresh"][0]
        noisydelta=hit["flip_refresh"]-hit["memory"]-hit["flip_lock"]+hit["clean_lock"]
        src["did"]=float(100*noisydelta.mean())
        print("noise x refresh",src["did"])
    (OUT/"scored.json").write_text(json.dumps(out,indent=1,allow_nan=False),encoding="utf8")

if __name__=="__main__":main()
