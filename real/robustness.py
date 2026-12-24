"""Exploratory sensitivity to new seeds. Same frames, no parameter tuning."""
import json
from pathlib import Path
import numpy as np
from experiment import read_records, prepare, fit_loop, NROUND
from policy import choose

def main():
    assert NROUND == 10
    m,x,ids,y,_,_=prepare(read_records('frozen.json.gz'))
    folds=np.array([r['fold'] for r in m])
    tr,va,te=[np.flatnonzero(np.isin(folds,z)) for z in ((1,4,5),(2,),(0,3))]
    rows=[]
    for seed in range(101,151):
        row={'seed':seed}
        for mode in ('loop','fixed'):
            states,log,_=fit_loop(x[tr], lambda v:y[tr,v], x[va],
                                  lambda v:float(y[va,v].mean()),seed,0,mode,.25)
            row[mode]=[float(100*y[te,choose(x[te],states[r])].mean()) for r in (6,10)]
        rows.append(row)
    for j in (0,1):
        a,b=[np.array([row[k][j] for row in rows]) for k in ('loop','fixed')]
        d=a-b
        print('Round', (6,10)[j], 'loop/fixed/difference', a.mean(),b.mean(),d.mean(),
              'seed sd',d.std(ddof=1),'wins/ties/losses', (d>0).sum(),(d==0).sum(),(d<0).sum())
    Path('results').mkdir(exist_ok=True)
    Path('results/extra_seeds.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
if __name__=='__main__':
    main()
