"""Frame-held-out evaluation of a learned view policy. NumPy only."""
import argparse,json,gzip,csv
from pathlib import Path
import numpy as np
from language import parse
from policy import features, select_object, init, forward, choose, update

SEEDS=(11,22,33,44,55)
MODES=('loop','fixed','noise','ungated')
NROUND=10

def read_records(p):
    p=Path(p)
    if p.is_file():
        with gzip.open(p,'rt',encoding='utf-8') as f:
            return json.load(f)
    return [json.loads(x.read_text(encoding='utf-8')) for x in sorted(p.glob('*.json'))]

def cache(records,path):
    raw=json.dumps(records,ensure_ascii=False,separators=(',',':')).encode()
    Path(path).write_bytes(gzip.compress(raw,compresslevel=9,mtime=0))

def prepare(records,kind="fusion"):
    if not records: raise ValueError("No measurements. Unpack frozen.json.gz or run extract.py first.")
    names=sorted(r['name'] for r in records)
    assert len(set(names))==len(names) and len(names)>=5
    # Freeze the split before assessing the held-out shards. 1 and 5 were used for pilot checks.
    folds={name:i%6 for i,name in enumerate(names)}
    metadata=[];xs=[]; pred=[];iou=[];biou=[]
    for r in sorted(records,key=lambda r:r['name']):
        sc=r['scene']
        for j,t in enumerate(r['targets']):
            q=t['text']
            # Predictions receive only detached scene observations and the query string.
            x=features(sc,q,kind)
            ids=[select_object(sc,q,v) for v in range(len(x))]
            xs.append(x);pred.append(ids)
            def metric(k):
                return [t[k][i] if i>=0 else 0.0 for i in ids]
            iou.append(metric('iou'));biou.append(metric('biou'))
            metadata.append(dict(frame=r['name'],fold=folds[r['name']],qid=j,text=q,
                target=t['label'],nprops=len(sc['hints']),spatial=bool(parse(q)[1]),
                best_proposal=max(t['iou'],default=0.)))
    return metadata,np.array(xs),np.array(pred),np.array(iou),np.array(biou),folds

def fit_loop(x_train,reward,x_valid,judge,seed,fold,mode,lr):
    # The two callables only return the values of the chosen actions.
    p=init(seed,x_train.shape[2])
    val=judge(choose(x_valid,p))
    history=[p];trace=[];pairs=[]
    for t in range(1,NROUND+1):
        rng=np.random.default_rng([seed,fold,t,117])
        v=choose(x_train,history[0] if mode=='fixed' else p)
        u=(v+rng.integers(1,x_train.shape[1],len(v)))%x_train.shape[1]
        a,b=reward(v),reward(u)
        ii=np.flatnonzero(np.abs(a-b)>1e-6)
        favor=a>b if mode!='noise' else rng.random(len(v))<.5
        pos=np.where(favor,v,u)
        neg=np.where(favor,u,v)
        child,loss0,loss1=update(x_train[ii,pos[ii]],x_train[ii,neg[ii]],p,lr=lr)
        new=judge(choose(x_valid,child))
        accept=bool(new>val+1e-10 or mode=='ungated')
        delta=float(np.linalg.norm(np.concatenate([(c-o).ravel() for c,o in zip(child,p)])))
        trace.append(dict(round=t,pairs=len(ii),first_better=int((a>b+1e-6).sum()),
                     probe_better=int((b>a+1e-6).sum()),changed=int((v!=0).sum()),
                     val_before=val,val_candidate=new,val_kept=new if accept else val,
                     loss_before=loss0,loss_after=loss1,accepted=accept,update_norm=delta))
        pairs.append(np.column_stack([v,u,a,b,np.where(np.abs(a-b)>1e-6,pos,-1)]))
        if accept: p,val=child,new
        history.append(p)
    return history,trace,pairs

def describe(x,b):
    return dict(n=len(x),miou=100*float(np.mean(x)),acc25=100*float(np.mean(x>=.25)),
                acc50=100*float(np.mean(x>=.5)),
                acc60=100*float(np.mean(x>=.60)),acc80=100*float(np.mean(x>=.80)),box25=100*float(np.mean(b>=.25)),
                box50=100*float(np.mean(b>=.50)))

def run(records,seeds=SEEDS,lr=.25,kind="fusion"):
    m,x,ids,gt,boxes,folds=prepare(records,kind)
    groups=np.array([p['fold'] for p in m])
    targets=np.arange(len(x))
    train=targets[np.isin(groups,[1,4,5])]
    valid=targets[groups==2]
    test=targets[np.isin(groups,[0,3])]
    assert min(len(train),len(valid),len(test))>0
    assert not set(train)&set(test)
    assert not set(train)&set(valid)
    assert not set(valid)&set(test)
    all_runs={}; detail={}; hist={}
    for seed in seeds:
        selections={'original':np.zeros(len(x),int),
                    'random':np.random.default_rng([seed,990]).integers(0,x.shape[1],len(x)),
                    'geometry':x[:,:,1].argmax(1),
                    'oracle':gt.argmax(1)}
        for k in list(MODES)+['R'+str(i) for i in range(NROUND+1)]:
            selections[k]=np.full(len(x),-1,int)
        if kind=='fusion':
            selections['max_clip']=x[:,:,11].argmax(1)
            selections['vote']=x[:,:,13].argmax(1)
        fold=0  # fixed split identifier in seed derivation and log keys
        for mode in MODES:
            state,log,pairs=fit_loop(x[train],lambda v:gt[train,v],
                  x[valid],lambda v:float(gt[valid,v].mean()),seed,fold,mode,lr)
            selections[mode][test]=choose(x[test],state[-1])
            ref=f'{seed}-{fold}-{mode}'
            hist[ref]=dict(log=log,weights=[[v.tolist() for v in p] for p in state],
                           train_ids=train.tolist(),feedback=[r.tolist() for r in pairs])
            if mode=='loop':
                for j,p in enumerate(state):selections['R'+str(j)][test]=choose(x[test],p)
        assert all((s[test]>=0).all() for s in selections.values())
        selections={k:v[test] for k,v in selections.items()}
        vals={k:gt[test,v] for k,v in selections.items()}
        assert np.array_equal(selections['loop'],selections['R'+str(NROUND)])
        all_runs[str(seed)]={k:describe(vals[k],boxes[test,v]) for k,v in selections.items()}
        detail[str(seed)]={k:v.tolist() for k,v in selections.items()}
    summary={}
    for k in all_runs[str(seeds[0])]:
        ms=[all_runs[str(s)][k] for s in seeds]
        summary[k]={key:round(float(np.mean([r[key] for r in ms])),5) for key in ms[0]}
        summary[k]['sd_miou']=round(float(np.std([r['miou'] for r in ms],ddof=int(len(ms)>1))),5)
    heldout=[m[i] for i in test]
    return dict(seeds=list(seeds),lr=lr,kind=kind,rounds=NROUND,frames=len(records),queries=len(x),
        train=len(train),validation=len(valid),test=len(test),test_active_frames=len(set(d['frame'] for d in heldout)),
        no_proposal=sum(d['nprops']==0 for d in heldout),spatial=sum(d['spatial'] for d in heldout),
        eligible_frames=len({d['frame'] for d in m}),folds=folds,summary=summary,
        runs=all_runs),dict(info=heldout,all_rows=m,train_ids=train.tolist(),valid_ids=valid.tolist(),test_ids=test.tolist(),decisions=detail,pred_id=ids[test].tolist(),iou=gt[test].tolist(),
                          box_iou=boxes[test].tolist(),features=x[test].tolist()),hist

def write(out,outputs):
    summary,details,logs=outputs
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    cache(details,out/'queries.json.gz');cache(logs,out/'training.json.gz')
    with (out/'rounds.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['seed-fold-mode',*next(iter(logs.values()))['log'][0].keys()])
        for key,entry in logs.items():
            for r in entry['log']: w.writerow([key,*r.values()])
    with (out/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['seed','fold','frame','query_id','query','method','view','instance','point_iou','box_iou'])
        for seed,d in details['decisions'].items():
            for method,views in d.items():
                for q,v in enumerate(views):
                    a=details['info'][q]
                    w.writerow([seed,a['fold'],a['frame'],a['qid'],a['text'],method,v,
                       details['pred_id'][q][v],details['iou'][q][v],details['box_iou'][q][v]])
    print('frames',summary['frames'],'active',summary['eligible_frames'],'queries',summary['queries'],
          'spatial',summary['spatial'],'no proposals',summary['no_proposal'])
    for k,m in summary['summary'].items():
        print('%10s  point mIoU %6.2f  Acc25 %6.2f  Acc50 %6.2f  box25 %6.2f'%(k,m['miou'],m['acc25'],m['acc50'],m['box25']))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=Path('frozen.json.gz'))
    ap.add_argument('--out',type=Path,default=Path('rerun'))
    ap.add_argument('--kind',choices=['geometry','fusion'],default='fusion')
    ap.add_argument('--lr',type=float,default=.25)
    ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    args=ap.parse_args()
    write(args.out,run(read_records(args.input),args.seeds,args.lr,args.kind))
