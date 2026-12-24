"""Verify the entire A/seed 11 trace without invoking the study trainer.
Uses the recorded states, original observations and an independent NumPy
backpropagation path. Deliberately corrupts two in-memory copies to test rejection.
"""
from pathlib import Path
import csv
import gzip
import json
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from experiment import read_records, prepare

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "study"


def top(x, p):
    return (.04*x[:,:,0]+np.tanh(x @ p[0]+p[1]) @ p[2]).argmax(1)


def refit(x, a, b, ra, rb, state):
    """Gradient of binary log loss over the concatenation of both input sets."""
    valid = np.where(np.abs(ra-rb)>1e-6)[0]
    if not len(valid):
        return state
    data = np.vstack((x[valid,a[valid]], x[valid,b[valid]]))
    target = (ra[valid] > rb[valid]).astype(float)
    W, h, c = state
    for _ in range(5):
        z = np.tanh(data @ W + h)
        scores = z @ c + .04*data[:,0]
        left, right = np.split(scores,2)
        error = (1/(1+np.exp(right-left))-target)/len(valid)
        grad = np.r_[error,-error]
        hidden = (1-z*z)*np.outer(grad,c)
        W,h,c = W-.25*data.T@hidden, h-.25*hidden.sum(0), c-.25*z.T@grad
    return [W,h,c]


def compare(p, stored, label):
    assert len(stored) == len(p) == 3, label
    for x,y in zip(p,stored):
        assert np.shape(y) == x.shape and np.allclose(x,y,rtol=0,atol=1e-11), label


def audit(trace, inputs):
    meta, x, pred, y = inputs
    fold=np.array([r["fold"] for r in meta])
    tr,va,te=[np.where(np.isin(fold,k))[0] for k in ((1,4,5),(2,),(0,3))]
    count=0
    initial = [np.random.default_rng(11).normal(0,.35,(20,16)),np.zeros(16),np.zeros(16)]
    assert set(trace)=={"U0","U1","D0","D1","M0","M1","reset","disable"}
    for key, part in trace.items():
        assert part["train"]==tr.tolist() and part["validation"]==va.tolist()
        branch = key in ("disable","reset")
        mode = {"disable":"D1","reset":"M1"}.get(key,key)
        state = ([np.array(a) for a in trace["M1"]["rounds"][4]["kept"]]
                 if branch else initial)
        memory=np.full((len(tr),6),-1.)
        i=np.arange(len(tr))
        assert len(part["rounds"])==(5 if branch else 10)
        for t,r in enumerate(part["rounds"],6 if branch else 1):
            assert r["round"]==t and r["reward_reads"]==2*len(tr)
            compare(state,r["before"],"wrong checkpoint")
            v,raw,alt,u,a,b=np.asarray(r["pairs"]).T
            for view in (v,raw,alt,u):
                assert np.array_equal(view,view.astype(int)) and np.all((view>=0)&(view<6))
            v,raw,alt,u=(arr.astype(int) for arr in (v,raw,alt,u))
            assert np.array_equal(v,top(x[tr],state if mode.endswith("1") else initial)), "leader"
            test=(v+np.random.default_rng([11,0,t,117]).integers(1,6,len(i)))%6
            assert np.array_equal(raw,test), "uniform"
            draw=np.random.default_rng([11,0,t,118]).random((len(i),6))
            for j,idx in enumerate(tr):
                allowed=[k for k in range(6) if pred[idx,k]!=pred[idx,v[j]]]
                expect = raw[j]
                if mode[0]!="U" and allowed and expect not in allowed:
                    expect=max(allowed,key=lambda k:draw[j,k])
                assert alt[j]==expect, "distinct"
                if mode[0]=="M" and memory[j,v[j]]>=0:
                    best=int(memory[j].argmax())
                    if memory[j,best] > memory[j,v[j]] + 1e-6:
                        expect=best
                assert u[j]==expect, "history"
            assert np.array_equal(a,y[tr,v]) and np.array_equal(b,y[tr,u]), "reward"
            memory[i,v], memory[i,u] = a,b
            assert r["useful"] == int((abs(a-b)>1e-6).sum())
            assert r["overrides"] == int((u!=alt).sum())
            new=refit(x[tr],v,u,a,b,state)
            compare(new,r["proposed"],"proposed weights")
            old_score=y[va,top(x[va],state)].mean()
            new_score=y[va,top(x[va],new)].mean()
            assert abs(r["val_old"]-old_score)<1e-11
            assert abs(r["val_trial"]-new_score)<1e-11
            keep=new_score>old_score+1e-10
            assert int(keep)==r["accepted"], "gate"
            if keep:
                state=new
            compare(state,r["kept"],"retained weights")
            assert abs(r["val_retained"]-max(old_score,new_score))<1e-10
            count+=1
        assert np.array_equal(top(x[te],state),part["test_views"]), "test actions"
    assert count==70


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    inputs=prepare(read_records(HERE/"frozen.json.gz"))[:4]
    path=OUT/"trace.json"
    trace=json.loads(path.read_text(encoding="utf8"))
    audit(trace,inputs)
    print("PASS independent replay: A, seed 11, six policies and two forks, 70 rounds.")
    for what in ("reward","gate"):
        # The file on disk is never modified.
        copy=json.loads(path.read_text(encoding="utf8"))
        first=copy["U0"]["rounds"][0]
        if what=="reward":
            first["pairs"][0][4]+=.01
        else:
            first["accepted"]=1-first["accepted"]
        try:
            audit(copy,inputs)
        except AssertionError as error:
            assert str(error)==what
            print("PASS detected deliberately altered",what)
        else:
            raise AssertionError("Fault not detected")
    with (OUT/"tests.csv").open(encoding="utf-8-sig",newline="") as f:
        tests=list(csv.DictReader(f))
    with (OUT/"iterations.csv").open(encoding="utf-8-sig",newline="") as f:
        it=list(csv.DictReader(f))
    assert len(tests)==720 and len(it)==6450
    report=json.loads((OUT/"report.json").read_text(encoding="utf8"))
    for mode,s in report["summary"].items():
        rows=[r for r in tests if r["group"] in ("A","B","C") and r["mode"]==mode]
        assert len(rows)==75
        assert sum(int(r["n"]) for r in rows)==477*25
        assert abs(sum(float(r["miou"])*int(r["n"]) for r in rows)/(477*25)-s["miou"])<1e-8
        assert abs(100*sum(int(r["hits"]) for r in rows)/(477*25)-s["acc25"])<1e-8
        rr=[r for r in it if r["group"] in ("A","B","C") and r["mode"]==mode]
        assert sum(int(r["reward_reads"]) for r in rr)==s["reads"]
        assert s["reads"]==(182250 if mode in ("reset","disable") else 364500)
        assert sum(int(r["useful"]) for r in rr)==s["useful"]
    with gzip.open(OUT/"heldout.csv.gz","rt",encoding="utf8",newline="") as f:
        point = {}
        for row in csv.DictReader(f):
            if row["group"] not in ("A","B","C"):
                continue
            key = (int(row["seed"]),int(row["row"]))
            method = point.setdefault(row["mode"],{})
            assert key not in method
            view, idx=int(row["view"]),key[1]
            assert int(row["prediction"])==inputs[2][idx,view]
            assert float(row["point_iou"])==inputs[3][idx,view]
            method[key]=float(row["point_iou"])
    for mode, values in point.items():
        assert len(values)==477*25
        for cutoff in (25,50):
            rate=100*sum(v>=cutoff/100 for v in values.values())/len(values)
            assert abs(report["acc%d"%cutoff]["rates"][mode]-rate)<1e-9
    display=json.loads((OUT/"display.json").read_text(encoding="utf8"))
    with (OUT/"display.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==860
    assert sum(float(r["loc_iou"])>=.25 and float(r["shown_coverage"])>=.8 for r in rows)==display["show80"]["joint80"]
    assert sum(int(r["extra"]) for r in rows)==display["show80"]["extra"]
    assert display["loop"]["success"]==display["show80"]["success"]
    print("PASS output counts, paired budgets and display metrics.")


if __name__=="__main__":
    main()
