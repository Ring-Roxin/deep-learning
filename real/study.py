"""Matched sampling and memory ablations. Run after verify_all.py or run.cmd.

All view choices (including alternative proposals) precede both reward calls.
Only the training callback has access to training labels. Validation returns
one score per proposed checkpoint. The outer evaluator alone scores test data.
"""
from pathlib import Path
import csv
import gzip
import json
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from experiment import prepare, read_records, SEEDS
from policy import init, choose, update

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "study"
EPS = 1e-6
ALL = tuple(SEEDS) + tuple(range(201, 221))
MODES = ("U0", "U1", "D0", "D1", "M0", "M1")
BRANCHES = ("reset", "disable")


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                       allow_nan=False), encoding="utf8")


def splits(metadata):
    fold = np.array([p["fold"] for p in metadata])
    cat = np.array([p["frame"].rsplit("_", 1)[0] for p in metadata])
    tested = np.zeros(len(fold), int)
    for k, group in enumerate("ABC"):
        z = (fold - k) % 6
        tr, va, te = (np.flatnonzero(np.isin(z, a))
                      for a in ((1, 4, 5), (2,), (0, 3)))
        tested[te] += 1
        yield group, tr, va, te, ALL
    assert (tested == 1).all()
    for group in sorted(set(cat)):
        test = cat == group
        yield group, np.flatnonzero(~test & (fold != 2)), np.flatnonzero(
            ~test & (fold == 2)), np.flatnonzero(test), SEEDS


def challenger(seed, t, arm, lead, pred, past):
    """Same uniform draw as experiment.fit_loop, plus a separate tie-break stream."""
    rows = np.arange(len(lead))
    rng = np.random.default_rng([seed, 0, t, 117])
    u = (lead + rng.integers(1, 6, len(lead))) % 6
    raw = u.copy()
    if arm != "U":
        different = pred != pred[rows, lead, None]
        replace = ~different[rows, u] & different.any(1)
        draw = np.random.default_rng([seed, 0, t, 118]).random(pred.shape)
        u[replace] = np.where(different, draw, -1).argmax(1)[replace]
    before_memory = u.copy()
    if arm == "M":
        # -1 means not yet observed. The same instance always has the same IoU.
        a = past[rows, lead]
        best = past.argmax(1)
        fix = (a >= 0) & (past[rows, best] > a + EPS)
        u[fix] = best[fix]
    assert (lead != u).all()
    return u, raw, before_memory


def pack(p):
    return [v.tolist() for v in p]


def train(x, ids, reward, xv, judge, seed, mode, start=None, details=False):
    # state = (weights, retained validation score, memory of queried views)
    first = init(seed, x.shape[-1])
    if start is None:
        p, val = first, judge(choose(xv, first))
        past = np.full(ids.shape, -1.0)
        begin = 1
    else:
        p, val, memory = start
        past = memory.copy()
        if mode in BRANCHES:
            past.fill(-1.0)
        begin = 6
    rules = {"reset": "M1", "disable": "D1"}
    arm, dynamic = rules.get(mode, mode)
    rows = np.arange(len(x))
    records, audit = [], []
    fork = None
    seen = np.zeros(len(x), bool)
    for t in range(begin, 11):
        v = choose(x, p if dynamic == "1" else first)
        u, raw, alt = challenger(seed, t, arm, v, ids, past)
        # Exactly two indexed lookups per question, including repeated actions.
        a, b = reward(v), reward(u)
        assert not np.any((u != alt) & (b <= a + EPS))
        if arm == "M":
            past[rows, v] = a
            past[rows, u] = b
        good = np.abs(a-b) > EPS
        seen |= good
        pos = np.where(a > b, v, u)
        neg = np.where(a > b, u, v)
        child, loss0, loss1 = update(x[good, pos[good]], x[good, neg[good]], p)
        trial = judge(choose(xv, child))
        accept = bool(trial > val + 1e-10)
        before = val
        norm = float(np.sqrt(sum(((o-n)**2).sum() for o, n in zip(p, child))))
        old = p
        if accept:
            p, val = child, trial
        if t == 5:
            fork = (p, val, past.copy())
        record = dict(round=t, queries=len(x), reward_reads=2*len(x),
                      useful=int(good.sum()), unique_queries_so_far=int(seen.sum()),
                      raw_same=int((ids[rows, v] == ids[rows, raw]).sum()),
                      resampled=int((alt != raw).sum()), overrides=int((u != alt).sum()),
                      loss_before=loss0, loss_after=loss1, grad_step_norm=norm,
                      val_old=before, val_trial=trial, val_retained=val, accepted=int(accept))
        records.append(record)
        if details:
            audit.append(dict(**record, before=pack(old), proposed=pack(child), kept=pack(p),
                              # Columns: lead, uniform, distinct, final, reward lead, reward final.
                              pairs=np.column_stack([v, raw, alt, u, a, b]).tolist()))
    return p, records, fork, audit


def evaluate(metadata, x, ids, y):
    rounds, tests, aggregate, splits_log, trace = [], [], {}, [], {}
    heldout = []
    for group, tr, va, te, seeds in splits(metadata):
        sets = [set(metadata[i]["frame"] for i in subset) for subset in (tr, va, te)]
        assert not (sets[0] & sets[1] or sets[1] & sets[2] or sets[0] & sets[2])
        assert len(tr)+len(va)+len(te) == len(metadata) and min(map(len, sets))
        splits_log.append(dict(group=group, ntrain=len(tr), nvalid=len(va), ntest=len(te),
                               nframes=len(sets[2]), nseeds=len(seeds)))
        ytr, yva = y[tr], y[va]
        def reward(v):
            return ytr[np.arange(len(tr)), v]
        def judge(v):
            return float(yva[np.arange(len(va)), v].mean())
        aggregate[group] = dict(te=te, predictions={})
        for seed in seeds:
            details = group == "A" and seed == SEEDS[0]
            states = {}
            def execute(mode, start=None):
                p, log, mid, audit = train(x[tr], ids[tr], reward, x[va], judge,
                                           seed, mode, start, details)
                prefix = dict(group=group, seed=seed, mode=mode)
                rounds.extend(dict(**prefix, **r) for r in log)
                if details:
                    trace[mode] = dict(train=tr.tolist(), validation=va.tolist(), rounds=audit)
                states[mode] = p
                return mid, log
            for mode in MODES:
                mid, log = execute(mode)
                if mode == "M1":
                    p, replay, _, _ = train(x[tr], ids[tr], reward, x[va], judge,
                                              seed, mode, mid)
                    assert all(np.array_equal(a, b) for a, b in zip(p, states[mode]))
                    for r, s in zip(replay, log[5:]):
                        assert all(r[k] == s[k] for k in r if k != "unique_queries_so_far")
                    if group in ("A", "B", "C"):
                        for arm in BRANCHES:
                            execute(arm, mid)
            # No test evaluation until all models for the seed have been fixed.
            for mode, p in states.items():
                view = choose(x[te], p)
                score = y[te, view]
                aggregate[group]["predictions"].setdefault(mode, []).append(score)
                tests.append(dict(group=group, seed=seed, mode=mode, n=len(te),
                                  miou=100*score.mean(), hits=int((score >= .25).sum()),
                                  acc25=100*(score >= .25).mean()))
                heldout.extend((group,seed,mode,int(j),metadata[j]["frame"],metadata[j]["qid"],
                                int(k),int(ids[j,k]),float(r)) for j,k,r in zip(te,view,score))
                if details:
                    trace[mode]["test_views"] = view.tolist()
    with gzip.open(OUT/"heldout.csv.gz", "wt", encoding="utf8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group","seed","mode","row","frame","qid","view","prediction","point_iou"])
        w.writerows(heldout)
    write_csv("iterations.csv", rounds)
    write_csv("tests.csv", tests)
    write_csv("splits.csv", splits_log)
    write_json("trace.json", trace)
    return aggregate, rounds

def summarize(data, records, metadata, y):
    # Keep the within-frame questions and same-seed method pairs together.
    # This resamples the observed test scores; it does not fit on bootstrap data.
    rng = np.random.default_rng(251225)
    n = 10000
    seed_weights = rng.multinomial(len(ALL), np.full(len(ALL), 1/len(ALL)), size=n)
    denom = np.zeros(n)
    estimates = {k: np.zeros(n) for k in MODES+BRANCHES}
    group_scores, totals = {}, {k: [] for k in MODES+BRANCHES}
    for group, d in data.items():
        te = d["te"]
        group_scores[group] = {"V0": float(100*y[te, 0].mean())}
        if group in "ABC":
            frames = np.array([metadata[i]["frame"] for i in te])
            within = (np.unique(frames)[:, None] == frames)
            w = rng.multinomial(len(within), np.full(len(within), 1/len(within)), size=n)
            denom += w @ within.sum(1)
        for mode, scores in d["predictions"].items():
            s = np.asarray(scores)*100
            group_scores[group][mode] = float(s.mean())
            if group in "ABC":
                totals[mode].append(s)
                estimates[mode] += ((seed_weights @ (s @ within.T))*w).sum(1)
    stats, deltas = {}, {}
    for mode, blocks in totals.items():
        s = np.concatenate(blocks, axis=1)
        rr = [r for r in records if r["mode"]==mode and r["group"] in "ABC"]
        stats[mode] = dict(miou=float(s.mean()), old5=float(s[:5].mean()),
                           new20=float(s[5:].mean()), acc25=float(100*(s>=25).mean()),
                           useful=sum(r["useful"] for r in rr),
                           reads=sum(r["reward_reads"] for r in rr),
                           overrides=sum(r["overrides"] for r in rr),
                           accepted=sum(r["accepted"] for r in rr))
        totals[mode] = s
    for a,b in [("M1","D1"), ("D1","U1"), ("M1","M0"), ("D1","D0"),
                ("U1","U0"), ("M1","U1"), ("M1","reset"), ("M1","disable")]:
        gap = totals[a]-totals[b]
        z = (estimates[a]-estimates[b])/(denom*len(ALL))
        per_seed = gap.mean(1)
        deltas[a+"-"+b] = dict(diff=float(gap.mean()), ci=np.percentile(z,[2.5,97.5]).tolist(),
                               wins=int((per_seed>1e-10).sum()), losses=int((per_seed< -1e-10).sum()),
                               nchanged=int((abs(gap)>1e-10).sum()))
    return dict(by_split=group_scores, summary=stats, paired=deltas)


def main():
    if not __debug__:
        raise SystemExit("Use Python without -O, checks are mandatory.")
    OUT.mkdir(exist_ok=True, parents=True)
    m, x, ids, y, _, _ = prepare(read_records(ROOT/"frozen.json.gz"))
    assert x.shape == (477,6,20)
    data, records = evaluate(m,x,ids,y)
    report = summarize(data,records,m,y)
    # Apply hit thresholds to exactly the same predictions and bootstrap draws.
    # Neither phase calls the trainer or selects models again.
    for cutoff in (.25,.50):
        binary={k:dict(te=v["te"], predictions={
            mode: np.asarray(scores)>=cutoff for mode,scores in v["predictions"].items()
        }) for k,v in data.items()}
        temp=summarize(binary,records,m,y>=cutoff)
        rates={mode:v["miou"] for mode,v in temp["summary"].items()}
        hits={mode:np.concatenate([binary[k]["predictions"][mode] for k in "ABC"],axis=1)
              for mode in MODES+BRANCHES}
        for label, gap in temp["paired"].items():
            u,v=label.split("-")
            gap["rescued"]=int((hits[u]&~hits[v]).sum())
            gap["lost"]=int((~hits[u]&hits[v]).sum())
        report["acc%d"%round(cutoff*100)]=dict(rates=rates,paired=temp["paired"])
    write_json("report.json",report)
    print("Completed",len(records),"training rounds across models and branches.")
    for key,item in report["paired"].items():
        print(key,round(item["diff"],3), np.round(item["ci"],3))


if __name__ == "__main__":
    main()
