"""Train and audit the view selector on 154 locally extracted TUM frames."""
import json,os
from pathlib import Path
import numpy as np
from experiment import cache,run,write,read_records,SEEDS
from policy import init,loss_grad,features,choose,select_object,update
from language import parse

def unpack():
    expected=json.loads(Path('frames.json').read_text())
    records=sorted(read_records('inference'),key=lambda r:r['name'])
    if len(records)!=154 or [r['name'] for r in records]!=expected:
        raise ValueError('Run python extract.py to obtain all 154 frames in real/inference.')
    assert all(r['model']=='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268' for r in records)
    assert all(len(r['scene']['geom'])==6 for r in records)
    cache(records,'frozen.json.gz')
    print('INPUT',len(records),sum(t['scene']['npoints'] for t in records),'points')
    return records

def gradient_check():
    p=init(43);rng=np.random.default_rng(43)
    p[-1]=rng.normal(size=16)
    a,b=rng.normal(size=(2,9,20))
    _,grads=loss_grad(a,b,p)
    for w,g in zip(p,grads):
        for idx in np.ndindex(w.shape):
            old=w[idx];w[idx]=old+1e-6
            l1=loss_grad(a,b,p)[0]
            w[idx]=old-1e-6
            l2=loss_grad(a,b,p)[0]
            w[idx]=old
            assert abs((l1-l2)*5e5-g[idx])<1e-6
    print('PASS gradient check on all 352 parameters')

def audit(records,result,q,h):
    from experiment import prepare
    m,x,ids,gt,biou,_=prepare(records,result['kind'])
    train=np.array(q['train_ids']);valid=np.array(q['valid_ids']);test=np.array(q['test_ids'])
    split=[set(m[i]['frame'] for i in idx) for idx in [train,valid,test]]
    assert not split[0]&split[1] and not split[0]&split[2] and not split[1]&split[2]
    for key,book in h.items():
        seed,fold,mode=key.split('-')
        for i,l in enumerate(book['log']):
            w=[np.array(a) for a in book['weights'][i]]
            z=[np.array(a) for a in book['weights'][i+1]]
            fb=np.array(book['feedback'][i])
            v,u=fb[:,:2].astype(int).T
            assert (v!=u).all()
            assert np.array_equal(v,choose(x[train],w) if mode!='fixed' else np.zeros(len(v)))
            assert np.array_equal(fb[:,2],gt[train,v])
            assert np.array_equal(fb[:,3],gt[train,u])
            assert (fb[:,4]>=0).sum()==l['pairs']
            valid_pairs=np.flatnonzero(abs(fb[:,2]-fb[:,3])>1e-6)
            assert np.array_equal(np.flatnonzero(fb[:,4]>=0),valid_pairs)
            win=fb[valid_pairs,4].astype(int)
            lose=(v+u)[valid_pairs]-win
            if mode!='noise':
                assert np.all(gt[train[valid_pairs],win]>gt[train[valid_pairs],lose])
            child,before,after=update(x[train[valid_pairs],win],x[train[valid_pairs],lose],w,lr=result['lr'])
            assert np.isclose(before,l['loss_before']) and np.isclose(after,l['loss_after'])
            assert np.isclose(gt[valid,choose(x[valid],child)].mean(),l['val_candidate'])
            if l['accepted']:
                assert all(np.allclose(u1,u2) for u1,u2 in zip(z,child))
            if mode!='ungated':
                assert l['accepted']==(l['val_candidate']>l['val_before']+1e-10)
            if not l['accepted']: assert book['weights'][i+1]==book['weights'][i]
            assert abs(gt[valid,choose(x[valid],z)].mean()-l['val_kept'])<1e-8
        if mode=='loop':
            assert q['decisions'][seed]['loop']==choose(x[test],z).tolist()
    print('PASS',result['kind'],'disjoint frame IDs and all actions, rewards, gates, held-out views')

def intervals(q):
    frames=np.array([r['frame'] for r in q['info']])
    unique,rev=np.unique(frames,return_inverse=True)
    ids=np.arange(len(frames));a=np.array(q['iou'])
    def scores(method):
        return np.array([a[ids,s[method]] for s in q['decisions'].values()])
    g=scores('loop')
    pick=np.random.default_rng(71).integers(len(unique),size=(10000,len(unique)))
    denom=np.bincount(rev)[pick].sum(1)
    for key in ('original','fixed','vote','ungated'):
        d=(g-scores(key)).mean(0)*100
        numer=np.bincount(rev,weights=d)[pick].sum(1)
        print('DELTA mIoU vs',key,round(d.mean(),3),'95% frame CI',np.percentile(numer/denom,[2.5,97.5]).round(3))
    for key in ('original','loop','fixed','noise','ungated','vote','max_clip'):
        print('ACC60/80 point',key,*(round(100*float((scores(key)>=cut).mean()),3) for cut in (.60,.80)))
    for spatial in (True,False):
        m=np.array([t['spatial']==spatial for t in q['info']])
        print('SPATIAL',spatial,m.sum(),'original/loop mIoU',np.round([100*scores(k)[:,m].mean() for k in ('original','loop')],3))
    print('MISS No proposal with IoU >= .25:',sum(t['best_proposal']<.25 for t in q['info']))

def main():
    if not __debug__: raise RuntimeError('Please run without -O')
    os.chdir(Path(__file__).resolve().parent)
    records=unpack()
    assert parse('请找到台灯左侧的椅子。')==parse('chair left of lamp')
    assert parse('请找到最右边的玻璃杯。')==(6,1,None)
    gradient_check()
    m,q,h=run(records)
    write('results',(m,q,h));audit(records,m,q,h)
    intervals(q)
    for seed in SEEDS:
        print('SEED', seed, 'mIoU', *(round(m['runs'][str(seed)][k]['miou'],4) for k in ('original','loop','fixed','ungated')))
    for line in h['11-0-loop']['log']:
        print('STEP',line)
    print('GATES',[sum(l['accepted'] for l in h[str(s)+'-0-loop']['log']) for s in SEEDS])
    weights=h['11-0-loop']['weights'][-1]
    Path('weights.json').write_text(json.dumps(weights))
    for i,t in enumerate(q['info']):
        scene=next(r['scene'] for r in records if r['name']==t['frame'])
        assert not set(scene)&{'targets','component','iou','biou','ids','label'}
        v=int(choose(features(scene,t['text']),[np.array(w) for w in weights]))
        assert v==q['decisions']['11']['loop'][i]
        assert select_object(scene,t['text'],v)==q['pred_id'][i][v]
    ab=run(records,kind='geometry')
    write('geom',ab)
    audit(records,*ab)
    print('TESTS PASSED. 40 training runs, 10 rounds each.')
if __name__=='__main__': main()
