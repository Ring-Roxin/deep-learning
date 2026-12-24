"""Run python check_figures.py <real/results>. Python 3.12, NumPy 2.3.5."""
import gzip,json,sys,csv
from pathlib import Path
import numpy as np
if not __debug__: raise RuntimeError('Please omit -O')
root=Path(sys.argv[1])
def read(n):
    with gzip.open(root/n,'rt',encoding='utf8') as f:return json.load(f)
h=read('training.json.gz')
q=read('queries.json.gz')
seeds=(11,22,33,44,55)
data={}
# Fig. 9. Training feedback and tie handling.
a=np.vstack([np.vstack(h[f'{s}-0-loop']['feedback']) for s in seeds])
assert a.shape==(11150,5)
tied=a[:,4]==-1
assert np.array_equal(tied,np.abs(a[:,2]-a[:,3])<=1.e-6)
data['fig9']=counts=dict(both_zero=int(((a[:,2]==0)&(a[:,3]==0)).sum()),
    tie_positive=int((tied&(a[:,2]>0)&(a[:,3]>0)).sum()),first_wins=int((a[:,0]==a[:,4]).sum()),
    probe_wins=int((a[:,1]==a[:,4]).sum()))
assert list(counts.values())==[4262,2618,3011,1259]
# Fig. 11. Reapply saved parameters to the 172 held-out feature arrays.
X=np.asarray(q['features']);Y=np.asarray(q['iou'])
assert X.shape==(172,6,20) and Y.shape==(172,6)
rounds={}
for mode in ('loop','fixed'):
    rows=[]
    for r in range(11):
        seed_scores=[]
        for s in seeds:
            w,b,o=[np.array(v) for v in h[f'{s}-0-{mode}']['weights'][r]]
            ids=(.04*X[...,0]+np.tanh(X@w+b)@o).argmax(-1)
            seed_scores.append(100*Y[np.arange(172),ids].mean())
        rows.append(float(np.mean(seed_scores)))
    rounds[mode]=rows
assert np.allclose(rounds['loop'],[23.6869,26.0518,26.0122,27.2173,27.9072,28.001,28.1727,28.1727,28.1727,27.9162,27.9162],atol=.0001,rtol=0)
assert np.allclose(rounds['fixed'],[23.6869,26.0518,25.7464,27.2176,27.7467,27.8048,27.7034,27.7034,27.7034,27.7754,27.7754],atol=.0001,rtol=0)
data['fig11A_mIoU_percent_R0_to_R10']=rounds
signal=json.loads((root/'signal.json').read_text())
data['fig11B_mean_sd_percent']=rows={k:[float(np.mean(signal[k])),float(np.std(signal[k],ddof=1))] for k in ('loop','ungated','noise','noise_ungated')}
assert np.allclose(list(rows.values()),[[27.9162,.4719],[28.0991,.6872],[27.6509,.8744],[20.859,6.0597]],atol=.0001,rtol=0)
# Fig. 15. Exhaustive partition at point-set IoU >= 0.25.
possible=np.asarray([r['best_proposal']>=.25 for r in q['info']])
hit=Y.max(1)>=.25
assert (possible|~hit).all()
data['fig15']=parts=dict(no_qualified_proposal=int((~possible).sum()),match_missed=int((possible&~hit).sum()),qualified_view=int(hit.sum()))
assert list(parts.values())==[60,29,83]
# Fig. 10. Same query, opposite outcomes.
with (root/'switches.csv').open(encoding='utf-8-sig',newline='') as f:
    switches=[r for r in csv.DictReader(f) if r['round']=='9' and r['seed']=='11']
cases=[r for r in switches if r['frame'] in ('kitchen_17','livingroom_68') and r['qid']=='2']
assert len(cases)==2 and cases[0]['text']==cases[1]['text']
for a in cases:
    expected={'kitchen_17':[4,0,.927473,0],'livingroom_68':[2,0,0,.715884]}[a['frame']]
    assert np.allclose([float(a[k]) for k in ('old','new','old_iou','new_iou')],expected)
delta=sum(float(r['new_iou'])-float(r['old_iou']) for r in switches if r['split']=='validation' and r not in cases)
assert abs(delta+.31214)<.00001
data['fig10']=dict(cases=cases,other_validation_delta=delta)
# Figs. 1, 10 and 15. Recompute test-time selections without reading the image overlays.
view_trace={}
for ix,frame,qid,seq,views in [
    (87,'livingroom_14',1,[0]*6+[5]*3+[0]*2,{0:0,5:.787482}),
    (91,'livingroom_17',0,[0]*6+[5]*5,{0:.969851,5:0}),
    (19,'kitchen_17',2,[0]*6+[4]*3+[0]*2,{0:0,4:.927473})]:
    item=q['info'][ix]
    assert (item['frame'],item['qid'])==(frame,qid)
    xx=np.asarray(q['features'][ix])
    ids=[]
    for r,ww in enumerate(h['11-0-loop']['weights']):
        w,b,o=map(np.asarray,ww)
        ids.append(int((.04*xx[...,0]+np.tanh(xx@w+b)@o).argmax()))
        assert ids[-1]==q['decisions']['11'][f'R{r}'][ix]
    assert ids==seq
    for v,expected in views.items():assert abs(q['iou'][ix][v]-expected)<1e-6
    view_trace[frame]=dict(test_index=ix,query=item['text'],views=ids,point_iou=q['iou'][ix])
data['view_trace_seed11']=view_trace
# Fig. 8. Follow one training query across the R1 -> R2 decision.
a=h['11-0-loop']
ind=a['train_ids'][88]
item=q['all_rows'][ind]
assert (ind,item['frame'],item['qid'])==(204,'livingroom_11',2)
trace=[a['feedback'][i][88] for i in (0,1)]
assert np.allclose(trace,[[0,5,0,.853382,5],[5,2,.853382,0,5]])
assert len(a['train_ids'])==223
assert [v['accepted'] for v in a['log'][:2]]==[True,False]
assert [v['pairs'] for v in a['log'][:2]]==[77,92]
for i in (0,1):
    r=a['log'][i]
    assert r['accepted']==(r['val_candidate']>r['val_before'])
    assert np.isclose(r['val_kept'],max(r['val_before'],r['val_candidate']))
assert np.allclose([[r['val_before'],r['val_candidate']] for r in a['log'][:2]],[[.23805362,.33596655],[.33596655,.33596655]])
data['fig8']=dict(query=item['text'],train_index=88,feedback=trace,rounds=a['log'][:2])
(root/'figure_data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
print('Verified figures 1, 8, 9, 10, 11 and 15.')
