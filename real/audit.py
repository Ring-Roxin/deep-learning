"""Paired frame resampling on the test split. No retraining or threshold selection."""
from pathlib import Path
import numpy as np
from experiment import read_records
import json

def main():
    q=read_records('results/queries.json.gz')
    h=read_records('results/training.json.gz')
    cover=np.array(json.loads(Path('results/visibility.json').read_text())['per_view'])
    iou=np.array(q['iou'])
    frames,group=np.unique([r['frame'] for r in q['info']],return_inverse=True)
    ix=np.arange(len(group))
    pick=np.random.default_rng(71).integers(len(frames),size=(10000,len(frames)))
    total=np.bincount(group)[pick].sum(1)
    def score(method,threshold):
        v=np.array([d[method] for d in q['decisions'].values()])
        return ((cover[ix,v]>=threshold)&(iou[ix,v]>=.25)).astype(float)
    for cut in (.60,.80):
        delta=100*(score('loop',cut)-score('original',cut)).mean(0)
        sample=np.bincount(group,weights=delta)[pick].sum(1)/total
        print('Threshold',cut,'difference in pp',round(delta.mean(),3),
              '95% paired frame interval',np.percentile(sample,[2.5,97.5]).round(3))
    for mode in ('loop','fixed'):
        print(mode,'round, pairs, alternative wins, updates accepted, first view not V0')
        for rd in range(len(h['11-0-loop']['log'])):
            lines=[h[f'{s}-0-{mode}']['log'][rd] for s in q['decisions']]
            print(rd+1, *[sum(r[k] for r in lines) for k in ('pairs','probe_better','accepted','changed')])
    print('No proposal reaches .25:',sum(t['best_proposal']<.25 for t in q['info']))
    print('At least one view passes .25:',int((iou>=.25).any(1).sum()))
    print('No view reaches .25 despite a matching proposal:',
          sum(t['best_proposal']>=.25 for t in q['info'])-int((iou>=.25).any(1).sum()))

if __name__=='__main__':main()
