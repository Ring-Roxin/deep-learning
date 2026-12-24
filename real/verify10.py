"""Post-training checks, paired controls and diagnostic exports. Requires only NumPy."""
from pathlib import Path
import json
import csv
import numpy as np
from experiment import read_records, prepare, NROUND, SEEDS, fit_loop
from policy import choose


def main():
    if not __debug__:
        raise RuntimeError('Do not pass -O, audits rely on assertions.')
    assert NROUND == 10
    root = Path('results')
    q = read_records(root / 'queries.json.gz')
    h = read_records(root / 'training.json.gz')
    per = np.array(json.loads((root / 'visibility.json').read_text())['per_view'])
    m, x, ids, gt, _, _ = prepare(read_records('frozen.json.gz'))
    tr, va, te = (np.asarray(q[k+'_ids']) for k in ['train', 'valid', 'test'])
    assert [len(tr), len(va), len(te)] == [223, 82, 172]
    assert q['all_rows'] == m and np.array_equal(gt[te], q['iou'])
    assert per.shape == gt[te].shape and np.allclose(per[:, 0], 1.)
    assert np.all((per >= 0) & (per <= 1))
    decisions = q['decisions']
    def get(key):
        return np.array([decisions[str(seed)][key] for seed in SEEDS])
    def use(table, actions):
        return table[np.arange(len(te)), actions]
    def pct(mask):
        return float(100 * mask.mean())
    def score(v):
        return use(gt[te], v)
    def paired(a, b):
        frames, rev = np.unique([t['frame'] for t in q['info']], return_inverse=True)
        pick = np.random.default_rng(71).integers(len(frames), size=(10000, len(frames)))
        delta = 100 * (a.astype(float)-b.astype(float)).mean(axis=0)
        values = np.bincount(rev, weights=delta)[pick].sum(1) / np.bincount(rev)[pick].sum(1)
        return [float(delta.mean()), *np.percentile(values, [2.5, 97.5]).tolist()]
    report = {}
    rounds = []
    for i in range(NROUND+1):
        logs = [h[f'{s}-0-loop'] for s in SEEDS]
        assert all(len(t['weights']) == 11 and len(t['feedback']) == 10 for t in logs)
        for j, t in enumerate(logs):
            p = [np.asarray(a) for a in t['weights'][i]]
            assert np.array_equal(get(f'R{i}')[j], choose(x[te], p))
            if i:
                prev = [np.array(a) for a in t['weights'][i-1]]
                fb = np.asarray(t['feedback'][i-1])
                assert fb.shape == (len(tr),5)
                assert np.array_equal(fb[:,0], choose(x[tr], prev))
                assert t['log'][i-1]['accepted'] == (t['weights'][i] != t['weights'][i-1])
        steps = [t['log'][i-1] for t in logs] if i else []
        rounds.append(dict(round=i, pairs=sum(a['pairs'] for a in steps),
            changes=sum(a['changed'] for a in steps), accepted=sum(a['accepted'] for a in steps),
            val=100*float(np.mean([t['val_kept'] for t in steps])) if i else 100*float(gt[va,0].mean()),
            miou=pct(score(get(f'R{i}')))))
    report['rounds'] = rounds
    with (root / 'timeline.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rounds[0]))
        writer.writeheader()
        writer.writerows(rounds)
    a, b, z = [get(k) for k in ('loop', 'fixed', 'original')]
    assert np.array_equal(a,get('R10'))
    ar, br, zr = map(score, (a,b,z))
    report['difference_pp_95CI'] = {k: paired(ar, score(get(k))) for k in ('original','fixed','R6','ungated')}
    report['different_view_score_wins_losses'] = [int(mask.sum()) for mask in (a!=b, ar!=br, ar>br, ar<br)]
    report['location_corrected_damaged'] = [int(((ar>=.25)&(zr<.25)).sum()),int(((ar<.25)&(zr>=.25)).sum())]
    for t in (.60, .80):
        joint = (ar >= .25) & (use(per, a) >= t)
        report[str(t)] = dict(count=joint.sum(1).tolist(), delta=paired(joint, zr >= .25),
          vs_fixed=paired(joint, (br>=.25) & (use(per,b)>=t)))
    flip = (ar >= .25) & (use(per,a) >= .60) & (use(per,a) < .80)
    report['lost_total_new_distinct_frames'] = [int(flip.sum()),int((flip & (zr<.25)).sum()),
        int(flip.any(0).sum()),len({q['info'][i]['frame'] for i in np.flatnonzero(flip.any(0))})]
    change = []
    for s in SEEDS:
        book = h[f'{s}-0-loop']
        for t in range(1,11):
            for split, idx in [('validation',va),('test',te)]:
                old, new = [choose(x[idx], [np.array(w) for w in book['weights'][i]]) for i in (t-1,t)]
                for ii in np.flatnonzero(old != new):
                    j = idx[ii]
                    change.append([s,t,split,m[j]['frame'],m[j]['qid'],m[j]['text'],old[ii],new[ii],
                                   gt[j,old[ii]],gt[j,new[ii]]])
    with (root / 'switches.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed','round','split','frame','qid','text','old','new','old_iou','new_iou'])
        w.writerows(change)
    report['example'] = [book['feedback'][r][88] for book in [h['11-0-loop']] for r in (0,1)]
    report['threshold_check'] = [float(ar[0,15]),float(use(per,a)[0,15])]
    report['r9_changes'] = [t for t in change if t[0]==11 and t[1]==9 and t[8]!=t[9]]
    text = json.dumps(report,indent=2,ensure_ascii=False,default=lambda v:v.item())
    (root / 'audit10.json').write_text(text,encoding='utf-8')
    print('PASS 11 states x 5 seeds, 10 feedback rounds. See timeline.csv, switches.csv, audit10.json.')
    print('Paired changes (pp, 95% frame interval)', report['difference_pp_95CI'])
    print('Total preferences:',sum(s['pairs'] for s in rounds),'Accepted:',sum(s['accepted'] for s in rounds))


if __name__ == '__main__':
    main()
