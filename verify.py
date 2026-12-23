"""从参数、原始奖励和动作重建闭环。运行 python verify.py [结果目录]。"""
import csv, sys
from pathlib import Path
import numpy as np
from learner import initialize, choose, fit
from scene import generate, TAU
from replay import read


def check(out):
    if not __debug__:
        raise RuntimeError("不要带 -O 启动核验")
    d = read(out/'summary.json')
    assert d['tau'] in (.4,.6,.8) and d['seeds']==[r['seed'] for r in d['rows']]
    for r in d['rows']:
        seed=r['seed']
        folder=out/str(seed)
        valid=generate(d['valid'],[seed,2],tau=d['tau'])
        batches=[generate(d['train'],[seed,1,i],tau=d['tau']) for i in range(1,d['rounds']+1)]
        bank = {}
        for mode in ('loop','fixed','noise','ungated'):
            book=read(folder/(mode+'.json'))
            fb=np.loadtxt(folder/(mode+'_feedback.csv'),delimiter=',',skiprows=1,dtype=int)
            n=d['train']
            assert len(fb)==n*d['rounds'] and len(book['log'])==d['rounds']
            states=[[np.array(w) for w in st] for st in book['states']]
            assert len(states)==d['rounds']+1
            net=initialize(seed)
            for a,b in zip(net,states[0],strict=True):
                np.testing.assert_allclose(a,b,atol=1e-10)
            for t,(l,batch) in enumerate(zip(book['log'],batches),1):
                rr,ids,v,p,rv,rp,winner=fb[(t-1)*n:t*n].T
                assert l['round']==t and np.all(rr==t) and np.array_equal(ids,np.arange(n))
                assert np.array_equal(v,choose(batch.x,states[0] if mode=='fixed' else net))
                rng=np.random.default_rng([seed,t,171])
                assert np.array_equal(p,(v+rng.integers(1,8,n))%8)
                assert np.array_equal(rv,batch.observe(v)) and np.array_equal(rp,batch.observe(p))
                good=rv!=rp
                pref=(rng.random(n)<.5) if mode=='noise' else (rv>rp)
                assert np.array_equal(winner,np.where(good,np.where(pref,v,p),-1))
                assert l['pairs']==good.sum() and l['rescued']==(rv<rp).sum()
                assert l['protected']==(rv>rp).sum() and l['current_hits']==rv.sum()
                assert l['changed_from_front']==(v!=0).sum()
                child,lo,hi=fit(net,batch.x[good,winner[good]],
                    batch.x[good,(v+p-winner)[good]],d['lr'])
                if lo is not None:
                    np.testing.assert_allclose([lo,hi],[l['loss_before'],l['loss_after']],atol=1e-10)
                a,b=[valid.observe(choose(valid.x,z)).sum() for z in (net,child)]
                assert (a,b)==(l['val_before'],l['val_proposal'])
                assert l['accepted']==(b>a or mode=='ungated')
                assert l['val_kept']==(b if l['accepted'] else a)
                if l['accepted']:
                    net=child
                for x,y in zip(net,states[t],strict=True):
                    np.testing.assert_allclose(x,y,atol=1e-10)
            bank[mode]=states
        for split in ('test','hard'):
            u=r[split]
            n=u['n']
            batch=generate(n,[seed,3 if split=='test' else 4],split=='hard',d['tau'])
            with (folder/(split+'.csv')).open(encoding='utf-8') as f:
                rows=list(csv.DictReader(f))
            assert len(rows)==n
            vis=np.array([[float(e['vis'+str(i)]) for i in range(8)] for e in rows])
            np.testing.assert_array_equal(vis,batch.vis)
            for i,e in enumerate(rows):
                assert (int(e['id']),int(e['target']),int(e['side']))==(i,batch.target[i],batch.side[i])
            preds={mode:choose(batch.x,states[-1]) for mode,states in bank.items()}
            preds.update({'t'+str(t):choose(batch.x,w) for t,w in enumerate(bank['loop'])})
            preds.update(front=np.zeros(n,int),oracle=vis.argmax(1),geometry=batch.x[:,:,0].argmax(1),
                         random=np.random.default_rng([seed,9]).integers(8,size=n))
            assert u['hits'].keys()==preds.keys()
            for k,v in preds.items():
                assert np.array_equal(v,[int(e[k]) for e in rows])
                assert int((vis[np.arange(n),v]>=d['tau']).sum())==u['hits'][k]
            old,new=vis[:,0]>=d['tau'], batch.observe(preds['loop'])
            assert (u['rescued'],u['broken'])==((~old & new).sum(),(old & ~new).sum())
            if split=='test':
                for item in read(folder/'examples.json'):
                    i=item['id']
                    assert item['picks']==[int(e) for e in [preds['t'+str(t)][i] for t in range(d['rounds']+1)]]
                    np.testing.assert_allclose(item['vis'],vis[i])
                    np.testing.assert_allclose(item['boxes'],batch.boxes[i])
        print('PASS',seed,'feedback -> weights -> validation -> held-out results')
    print('Verified all',len(d['rows']),'runs.')


if __name__=='__main__':
    check(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))
