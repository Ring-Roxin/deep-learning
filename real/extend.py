"""Reproduce the supplementary analyses after the full experiment or offline.py. Python 3.12 + NumPy.
Place beside experiment.py and run python extend.py. No network access."""
from pathlib import Path
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import csv,json
import numpy as np
from experiment import prepare,read_records,fit_loop,SEEDS,NROUND
from policy import choose,forward
os.chdir(Path(__file__).resolve().parent)
if not __debug__: raise RuntimeError('Run without -O')
res=Path('results')
m,x,pred,y,_,_=prepare(read_records('frozen.json.gz'))
f=np.array([i['fold'] for i in m])
q=read_records(res/'queries.json.gz')
ret=np.array(json.loads((res/'visibility.json').read_text())['per_view'])
assert x.shape==(477,6,20) and NROUND==10 and ret.shape==(172,6)
index=np.arange(172)
def evaluate(scores,observations,minimum):
    # No true masks or rewards in inference. Column 16 = projected fraction
    # of the proposal matched at that view. Column 10 = valid match.
    eligible=(observations[:,:,10]>0)&(observations[:,:,16]>=minimum)
    return np.where(eligible,scores,-np.inf).argmax(1) # no eligible -> V0
report={}
outer=[]
tested=np.zeros(len(m),dtype=int)
def pc(v):return float(100*np.mean(v))
def wr(name,rows):
    with (res/name).open('w',encoding='utf-8-sig',newline='') as out:
        c=csv.DictWriter(out,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
rounds=[]
for k in (0,1,2):
    z=(f-k)%6
    tr,va,te=[np.flatnonzero(np.isin(z,folds)) for folds in ((1,4,5),(2,),(0,3))]
    assert len(set(tr)|set(va)|set(te))==len(m)==len(tr)+len(va)+len(te)
    tested[te]+=1
    if k==0:
        assert list(te)==q['test_ids']
        assert np.allclose(x[te],q['features'])
        test_y=y[te]
    for seed in SEEDS:
        row=dict(rotation=k,seed=seed,ntrain=len(tr),nvalid=len(va),ntest=len(te),
                 frames=len(set(m[i]['frame'] for i in te)),v0=pc(y[te,0]))
        for mode in ['loop','fixed']:
            states,logs,_=fit_loop(x[tr],lambda v:y[tr,v],x[va],lambda v:float(y[va,v].mean()),seed,0,mode,.25)
            v=choose(x[te],states[-1])
            row[mode]=pc(y[te,v])
            for j,params in enumerate(states):
                inds=choose(x[te],params)
                rounds.append(dict(rotation=k,seed=seed,mode=mode,round=j,miou=pc(y[te,inds]),
                   accepted=int(logs[j-1]['accepted']) if j else '',pairs=logs[j-1]['pairs'] if j else ''))
            if not k:
                assert list(v)==q['decisions'][str(seed)][mode]
        row['delta']=row['loop']-row['fixed']
        outer.append(row)
assert np.all(tested==1), 'Each query must be held out exactly once.'
wr('rotations.csv',outer)
wr('rotations_by_round.csv',rounds)
rot=[]
for k in (0,1,2,'pooled'):
    rows=[d for d in outer if k=='pooled' or d['rotation']==k]
    ns=[d['ntest'] for d in rows]
    rot.append(dict(k=k,n=int(sum(ns)/5),**{key:float(np.average([d[key] for d in rows],weights=ns)) for key in ['v0','loop','fixed','delta']}))
assert sum(i['n'] for i in rot[:3])==477
report['rotation']=rot
# On the original split only, keep the weights unchanged and filter by the
# retained fraction of the predicted proposal. Ground truth used only below.
observations=np.array(q['features'])
s=read_records(res/'training.json.gz')
hat={'v0':np.zeros((5,172),int)}
for mode in ('loop','fixed'):
    raw=[forward(observations,list(map(np.array,s[f'{seed}-0-{mode}']['weights'][10])))[0] for seed in SEEDS]
    hat[mode]=np.array([v.argmax(1) for v in raw])
    for threshold in (60,80):
        hat[mode+str(threshold)]=np.array([evaluate(v,observations,threshold/100) for v in raw])
    assert np.array_equal(hat[mode],[q['decisions'][str(seed)][mode] for seed in SEEDS])
curves=[]; results={}; cases=[]
for key,views in hat.items():
    loc=test_y[index,views]; cov=ret[index,views]; ok=loc>=.25
    d=dict(miou=pc(loc),acc25=pc(ok),switch=int((views!=hat['fixed' if key.startswith('fixed') else 'loop']).sum()))
    for a in range(0,101):
        joint=ok & (cov>=a/100)
        curves.append(dict(method=key,threshold=a,count=int(joint.sum()),joint=pc(joint)))
        if a not in (60,80):continue
        v0=np.broadcast_to(test_y[:,0]>=.25,joint.shape)
        orig=(test_y[index,hat['loop']]>=.25)&(ret[index,hat['loop']]>=a/100)
        fx=(test_y[index,hat['fixed']]>=.25)&(ret[index,hat['fixed']]>=a/100)
        def diff(other):return [int((joint&~other).sum()),int((other&~joint).sum())]
        d[str(a)]=dict(joint=pc(joint),count=int(joint.sum()),vsV0=diff(v0),vsLoop=diff(orig),vsFixed=diff(fx))
    results[key]=d
    for row,seed in enumerate(SEEDS):
        for i,info in enumerate(q['info']):
            j=views[row,i]
            cases.append(dict(method=key,seed=seed,test_id=i,frame=info['frame'],qid=info['qid'],view=j,
                pred_retention=observations[i,j,16],true_retention=cov[row,i],point_iou=loc[row,i]))
report['gating']=results
wr('threshold_curve.csv',curves);wr('posthoc_predictions.csv',cases)
# Find the queries that never contributed a pair, vs those for which
# all six view rewards coincide.
rewards=y
train=q['train_ids']; raw=rewards[train]
constant=np.ptp(raw,axis=1)<=1e-6
report['training_constant']={'n':int(constant.sum()),'zero':int((raw.max(axis=1)==0).sum())}
for md in ('loop','fixed'):
    A=np.array([s[f'{seed}-0-{md}']['feedback'] for seed in SEEDS])
    used=A[:,:,:,4]>=0
    assert not used[:,:,constant].any()
    report['training_constant'][md]=dict(nunique=int(used.any(axis=(0,1)).sum()),
        only_inactive=int((~used.any(axis=(0,1))&~constant).sum()),usable=int(used.sum()),
        displaced=int((A[:,:,:,0]!=0).sum()))
# 95 percent paired frame bootstrap. Keep all seeds together. Fixed seed.
frames=np.array([u['frame'] for u in q['info']])
members=(np.unique(frames)[:,None]==frames)
rng=np.random.default_rng(71)
sample=rng.integers(0,len(members),size=(10000,len(members)))
weights=members.sum(1)[sample].sum(1)
def vals(key,t):
    v=hat[key]; r=test_y[index,v]
    return 100*(r if not t else (r>=.25)&(ret[index,v]>=t/100)).mean(0)
def boot(key,base,t):
    d=vals(key,t)-vals(base,t)
    a=(members@d)[sample].sum(1)/weights
    return [float(d.mean()),*np.percentile(a,[2.5,97.5]).tolist()]
report['bootstrap']={u+'-'+v:{str(t):boot(u,v,t) for t in (0,60,80)} for u,v in
   [('loop','fixed'),('loop','v0'),('loop60','loop'),('loop80','loop'),('fixed80','fixed')]}
report['examples']={q['info'][i]['frame']:dict(query=q['info'][i]['text'],iou=test_y[i].tolist(),
    retention=ret[i].tolist(),proxy=observations[i,:,16].tolist(),r10=int(hat['loop'][0,i])) for i in (87,91,19,15,120,134)}
(res/'supplement.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print('Weighted mIoU across three splits (%)', report['rotation'][-1])
for name in ('v0', 'loop', 'fixed', 'loop60', 'loop80', 'fixed60', 'fixed80'):
    result = results[name]
    print(name, 'mIoU %.2f%%, joint@60 %.2f%%, joint@80 %.2f%%' %
          (result['miou'], result['60']['joint'], result['80']['joint']))
print('Preference coverage', report['training_constant'])
print('Wrote results/supplement.json and supplementary CSVs.')
