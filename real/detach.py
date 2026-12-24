"""Build a training directory with no instance masks, IoU, or query reference coordinates."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from pathlib import Path
import numpy as np
import json, gzip
from language import LEX
from policy import features,select_object

HERE=Path(__file__).resolve().parent
OUT=HERE/"detached"
KEYS=("hints","conf","centers","geom","clip")

def unpack(records):
    # Whitelist observable fields. Completely ignores targets, including their texts.
    return [(r["name"],{k:r["scene"][k] for k in KEYS}) for r in sorted(records,key=lambda z:z["name"])]

def synth(obs):
    tags=[];x=[]
    for i,(frame,sc) in enumerate(obs):
        used=set()
        for _,cn,_,h in LEX:
            if not h or h not in sc["hints"] or h in used:continue
            used.add(h)
            # One category prompt, plus disambiguation prompts for duplicate predictions.
            variants=["画面中的"]+(["最左边的","最右边的"] if sc["hints"].count(h)>1 else [])
            for prefix in variants:
                q=f"请找到{prefix}{cn}。"
                tags.append([i,frame,q]);x.append(features(sc,q))
    return np.array(x),tags

def write(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,separators=(",",":")),encoding="utf-8")

def main():
    OUT.mkdir(exist_ok=True)
    with gzip.open(HERE/"frozen.json.gz","rt",encoding="utf8") as f:
        records=sorted(json.load(f),key=lambda z:z["name"])
    obs=unpack(records)
    train,tags=synth(obs)
    assert len(obs)==154
    # Removing every annotation including all task text leaves the training inputs intact.
    erased=[{"name":r["name"],"scene":{k:r["scene"][k] for k in KEYS}} for r in records]
    xe,te=synth(unpack(erased))
    assert te==tags and np.array_equal(xe,train)
    case=[];inputs=[];truth=[]
    for i,(label,sc) in enumerate(obs):
        for j,t in enumerate(records[i]["targets"]):
            q=t["text"]
            inputs.append(features(sc,q))
            case.append([i,label,j,q])
            ids=[select_object(sc,q,v) for v in range(6)]
            truth.append([t["iou"][a] if a>=0 else 0 for a in ids])
    assert len(case)==477
    np.save(OUT/"train.npy",train,allow_pickle=False)
    np.save(OUT/"inputs.npy",inputs,allow_pickle=False)
    np.save(HERE/"lang_eval.npy",truth,allow_pickle=False)
    write(OUT/"train.json",tags);write(OUT/"requests.json",case)
    patch=HERE/"patches"
    np.save(OUT/"patch.npy",np.load(patch/"x.npy"),allow_pickle=False)
    write(OUT/"groups.json",[x[0] for x in json.loads((patch/"matches.json").read_text())])
    # Shuffling every target list is a second check on training isolation.
    permuted=[dict(r,targets=records[-i-1]["targets"]) for i,r in enumerate(records)]
    xp,tp=synth(unpack(permuted))
    assert tp==tags and np.array_equal(xp,train)
    print("PASS TUM: annotation erasure and target permutation leave training arrays unchanged.",train.shape,len(set(t[0] for t in tags)))
    print("Scoring only:",len(case),"language cases.")
if __name__=="__main__":main()
