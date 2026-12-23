"""Post-hoc 2 x 2 check of preference direction and validation selection.
Keeps the same non-tie filter in all cells. Does not use the test split to choose weights.
"""
import json
from pathlib import Path
import numpy as np
from experiment import read_records, prepare, SEEDS, NROUND
from policy import init, choose, update

def trajectory(x,y,xv,yv,seed,random_labels,gate):
    weights=init(seed,x.shape[-1])
    rows=np.arange(len(x))
    for step in range(1,NROUND+1):
        rng=np.random.default_rng([seed,0,step,117])
        v=choose(x,weights)
        u=(v+rng.integers(1,x.shape[1],len(x)))%x.shape[1]
        a,b=y[rows,v],y[rows,u]
        keep=rows[np.abs(a-b)>1e-6]
        preferred=(rng.random(len(x))<.5) if random_labels else (a>b)
        win,lose=np.where(preferred,v,u),np.where(preferred,u,v)
        new,_,_=update(x[keep,win[keep]],x[keep,lose[keep]],weights,lr=.25)
        if not gate:
            weights=new
        else:
            ix=np.arange(len(xv))
            if yv[ix,choose(xv,new)].mean()>yv[ix,choose(xv,weights)].mean()+1e-10:
                weights=new
    return weights

def main():
    q=read_records('results/queries.json.gz')
    m,x,ids,y,boxes,folds=prepare(read_records('frozen.json.gz'),'fusion')
    assert q['all_rows']==m
    tr,va,te=[np.array(q[k]) for k in ('train_ids','valid_ids','test_ids')]
    results={}
    for random_labels,gate,mode in [(False,True,'loop'),(False,False,'ungated'),
                                    (True,True,'noise'),(True,False,'noise_ungated')]:
        values=[]
        for seed in SEEDS:
            w=trajectory(x[tr],y[tr],x[va],y[va],seed,random_labels,gate)
            selected=choose(x[te],w)
            if mode!='noise_ungated':
                assert np.array_equal(selected,q['decisions'][str(seed)][mode])
            values.append(float(100*y[te,selected].mean()))
        print(mode,'mIoU mean',round(np.mean(values),4),'sd',round(np.std(values,ddof=1),4),'individual',np.round(values,3))
        results[mode]=values
    Path('results/signal.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
