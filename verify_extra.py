from pathlib import Path
import csv,json,sys
from functools import lru_cache
import numpy as np
if not __debug__: raise RuntimeError('Run without -O')
root=Path(sys.argv[1])
with (root/'posthoc_predictions.csv').open(encoding='utf-8-sig',newline='') as inp:
    rows=list(csv.DictReader(inp))
@lru_cache(None)
def values(m):
    g=[r for r in rows if r['method']==m]
    assert len(g)==860
    assert [(int(r['seed']),int(r['test_id'])) for r in g]==[(seed,i) for seed in (11,22,33,44,55) for i in range(172)]
    return np.array([[float(i[k]) for k in ('view','point_iou','true_retention','pred_retention')] for i in g])
def table(m,l):
    g=values(m)
    return ((g[:,1]>=.25)&(g[:,2]>=l/100))
A=values('loop')
G=values('loop80')
diff=A[:,0]!=G[:,0]
print('Switched, to V0, high->low IoU, low->high IoU, ties',sum(diff),sum(diff&(G[:,0]==0)),sum(A[:,1]>G[:,1]),sum(A[:,1]<G[:,1]),sum(diff&(A[:,1]==G[:,1])))
print('Gained joint, lost joint, corrected, broken, mismatch',sum(table('loop80',80)&~table('loop',80)),sum(table('loop',80)&~table('loop80',80)),sum(table('loop80',0)&~table('loop',0)),sum(table('loop',0)&~table('loop80',0)),sum((G[:,1]>=.25)&(G[:,2]<.8)))
print('Newly visible with correct id before & after',sum(table('loop80',80)&~table('loop',80)&table('loop',0)))
print('Old IoU correct, old joint below, no improvement',sum(~table('loop80',80)&~table('loop',80)&table('loop',0)&diff))
assert len(set(i['qid']+' '+i['frame'] for i,k in zip([r for r in rows if r['method']=='loop'],table('loop',60)&~table('loop',80)) if k))==11
with (root/'rotations.csv').open(encoding='utf-8-sig',newline='') as inp:
    rows2=list(csv.DictReader(inp))
assert len(rows2)==15
assert all(sum(int(r['ntest']) for r in rows2 if int(r['seed'])==s)==477 for s in (11,22,33,44,55))
info=json.loads((root/'supplement.json').read_text(encoding='utf8'))
assert [info['gating']['loop'][k]['count'] for k in ('60','80')]==[308,277]
for m in ('loop','fixed','v0'):
    mu=np.average([float(i[m]) for i in rows2],weights=[float(i['ntest']) for i in rows2])
    assert abs(mu-info['rotation'][-1][m])<1e-8
assert np.isclose(info['rotation'][-1]['delta'], -0.1110040671, atol=1e-5)
assert (info['training_constant']['loop']['usable'],info['training_constant']['fixed']['usable'])==(4270,4133)
with (root/'threshold_curve.csv').open(encoding='utf-8-sig',newline='') as inp:
    curves=list(csv.DictReader(inp))
assert len(curves)==707
assert {(r['method'],int(r['threshold'])) for r in curves}=={
    (method,t) for method in info['gating'] for t in range(101)
}
for r in curves:
    assert int(r['count'])==int(table(r['method'],int(r['threshold'])).sum())
assert info['training_constant']['n']==88 and info['training_constant']['zero']==67
assert info['training_constant']['fixed']['nunique']==info['training_constant']['loop']['nunique']==135
for name in ('kitchen_14','livingroom_66'):
    print(name,info['examples'][name]['query'],info['examples'][name]['r10'])
assert (sum(diff),sum(diff&(G[:,0]==0)))==(82,70)
assert (sum(table('loop80',0)&~table('loop',0)),sum(table('loop',0)&~table('loop80',0)))==(4,37)
assert (sum(table('loop80',80)&~table('loop',80)),sum(table('loop',80)&~table('loop80',80)))==(14,0)
example=info['examples']
assert abs(example['kitchen_14']['retention'][3]-.6087)<.00005
assert abs(example['kitchen_14']['iou'][3]-.9666)<.00005
assert abs(example['livingroom_66']['retention'][4]-.9872)<.00005
assert abs(example['livingroom_66']['iou'][4]-.1728)<.00005
print('Supplement verified, figures 7, 12, 13, 14 and Table XII.')
