"""Post-training localization and display diagnostics for split A."""
from pathlib import Path
import csv
import json
import numpy as np
from experiment import read_records, prepare, SEEDS
from policy import choose

BASE = Path(__file__).resolve().parent
RES = BASE / "results"
OUT = RES / "study"


def display(views, ids, features, threshold):
    # All decision inputs are predicted before the target annotation is read.
    i = np.arange(len(ids))
    chosen = ids[i, views]
    # Project that same proposal on V0 if its current projection looks incomplete.
    request = (chosen >= 0) & (views != 0) & (features[i,views,16] < threshold)
    return np.where(request, 0, views), request, chosen


def run(gate_data):
    if not __debug__:
        raise RuntimeError("Run without -O")
    OUT.mkdir(exist_ok=True, parents=True)
    m,x,pred,gt,_,_ = prepare(read_records(BASE/"frozen.json.gz"))
    q = read_records(RES/"queries.json.gz")
    hist = read_records(RES/"training.json.gz")
    te = np.array(q["test_ids"])
    can_hit = gt[te].max(1) >= .25
    assert len(te) == 172 and [m[t] for t in te] == q["info"]
    retention = np.array(json.loads((RES/"visibility.json").read_text())["per_view"])
    assert np.allclose(retention[:,0], 1.)
    i = np.arange(len(te))
    X, ids = x[te], pred[te]
    variants = {"V0":[], "fixed":[], "loop":[], "gate80":[], "show80":[], "always":[]}
    logs = []
    for seed in SEEDS:
        def policy(mode):
            weights = hist[f"{seed}-0-{mode}"]["weights"][10]
            return choose(X,list(map(np.asarray,weights)))
        main = policy("loop")
        fixed = policy("fixed")
        show, req, chosen = display(main, ids, X, .80)
        assert np.array_equal(main,q["decisions"][str(seed)]["loop"])
        # "always" duplicates V0 only when the localization view is non-original.
        zero = np.zeros(len(i),int)
        gate = np.array([int(r["view"]) for r in gate_data[seed]])
        for label, loc, view in (("V0",zero,zero),("fixed",fixed,fixed),("loop",main,main),
                                 ("gate80",gate,gate),("show80",main,show),("always",main,zero)):
            r, cov = gt[te,loc], retention[i,view]
            hit = r >= .25
            extra = loc != view
            same = (ids[i,loc] == ids[i,view]) & (ids[i,loc]>=0)
            # For an extra image also count how often independent matching agrees.
            j80 = hit & (cov>=.80)
            variants[label].append(dict(n=len(i),eligible=int(can_hit.sum()),success=int(hit.sum()),
                miou=float(100*r.mean()),joint60=int((hit & (cov>=.6)).sum()),joint80=int(j80.sum()),
                extra=int(extra.sum()),agree_extra=int((same & extra).sum()),
                confirmed80=int((j80 & (~extra | same)).sum())))
        for j,t in enumerate(te):
            logs.append(dict(seed=seed,frame=m[t]["frame"],qid=m[t]["qid"],
                loc=int(main[j]),show=int(show[j]),id=int(chosen[j]),
                show_independent_id=int(ids[j,show[j]]),pred_retention=float(X[j,main[j],16]),
                original_coverage=retention[j,main[j]],shown_coverage=retention[j,show[j]],
                loc_iou=gt[t,main[j]],extra=int(req[j])))
    result = {}
    for key,rows in variants.items():
        r={k:sum(a[k] for a in rows) for k in rows[0]}
        r["miou"]/=len(rows)
        for s in ("success","joint60","joint80","extra","confirmed80"):
            r[s+"_pct"]=100*r[s]/r["n"]
        r["conditional"]=100*r["success"]/r["eligible"]
        result[key]=r
    assert result["loop"]["success"] == result["show80"]["success"] == result["always"]["success"]
    with (OUT/"display.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=logs[0])
        wr.writeheader()
        wr.writerows(logs)
    (OUT/"display.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    for k,r in result.items():
        print(k, "hits",r["success"],"J60",r["joint60"],"J80",r["joint80"],"extra",r["extra"],
              "extra agreement",r["agree_extra"],"confirmed J80",r["confirmed80"])


if __name__=="__main__":
    with (RES/"posthoc_predictions.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["method"]=="loop80"]
    gate_data={s:[r for r in rows if int(r["seed"])==s] for s in SEEDS}
    for s,items in gate_data.items():
        assert [(int(r["test_id"]),int(r["seed"])) for r in items]==[(i,s) for i in range(172)]
    run(gate_data)
