"""从零训练、冻结、评测、写出证据，最后生成离线演示。"""
from pathlib import Path
import argparse, json, csv
import numpy as np
from scene import generate, TAU
from learner import improve, choose, forward

MODES = ('loop','fixed','noise','ungated')
SEEDS = [11,22,33,44,55]
ROUNDS, TRAIN, VALID, TEST, HARD = 6,256,600,1200,600


def save_csv(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def dump(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,
        default=lambda x:x.tolist()),encoding='utf-8')


def train_seed(seed, out, lr, tau=TAU):
    train = [generate(TRAIN,[seed,1,t],tau=tau) for t in range(1,ROUNDS+1)]
    valid = generate(VALID,[seed,2],tau=tau)
    fitted = {}
    for mode in MODES:
        states, logs, fb = improve(train,valid,seed,mode,lr)
        fitted[mode] = states
        dump(out/(mode+'.json'),dict(log=logs,states=states))
        save_csv(out/(mode+'_feedback.csv'),['round','id','policy','probe','r_policy',
            'r_probe','preferred_or_minus1'],([t,i,*line] for t,m in enumerate(fb,1)
                                              for i,line in enumerate(m)))
    return fitted


def evaluate(seed, fitted, out, hard=False, tau=TAU):
    b = generate(HARD if hard else TEST,[seed,4 if hard else 3],hard,tau)
    n = len(b.x)
    # 测试集从未参与权重更新和版本选择。oracle 仅是事后能见性上界。
    views = dict(front=np.zeros(n,int), random=np.random.default_rng([seed,9]).integers(8,size=n),
                 geometry=b.x[:,:,0].argmax(1),oracle=b.vis.argmax(1))
    for mode,states in fitted.items():
        views[mode] = choose(b.x,states[-1])
    for t,net in enumerate(fitted['loop']):
        views['t'+str(t)] = choose(b.x,net)
    R = {k:b.observe(v) for k,v in views.items()}
    gain = ~R['front'] & R['loop']
    loss = R['front'] & ~R['loop']
    split = 'hard' if hard else 'test'
    save_csv(out/(split+'.csv'), ['id','side','target']+['vis'+str(i) for i in range(8)]
             +list(views), ([i,b.side[i],b.target[i],*b.vis[i],*(v[i] for v in views.values())]
                            for i in range(n)))
    report = dict(hits={k:int(v.sum()) for k,v in R.items()}, rescued=int(gain.sum()),
                  broken=int(loss.sum()),n=n)
    if not hard:
        # 只用于事后解释。优先选能体现遮挡变化的样本，绝不送回学习器。
        masks = {'改对':gain, '改错':loss, '始终成功':R['front'] & R['loop'] &
                 np.logical_and.reduce([R['t'+str(t)] for t in range(1,ROUNDS)]),
                 '有解但漏检':~R['front'] & ~R['loop'] & R['oracle'],
                 '八个视角都失败':~R['oracle']}
        examples = []
        for kind, mask in masks.items():
            ids = np.flatnonzero(mask)
            if kind in ('改对','改错'):
                diff = np.abs(b.vis[ids,0]-b.vis[ids,views['loop'][ids]])
                ids=ids[np.argsort(-diff,kind='stable')]
            for i in ids[:5]:
                examples.append(dict(kind=kind,id=i,side=b.side[i],target=b.target[i],
                   boxes=b.boxes[i],vis=b.vis[i],features=b.x[i],
                   scores=[forward(b.x[i],net)[0] for net in fitted['loop']],
                   picks=[views['t'+str(t)][i] for t in range(ROUNDS+1)]))
        dump(out/'examples.json',examples)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    ap.add_argument('--lr',type=float,default=.30)
    ap.add_argument('--tau',type=float,choices=[.4,.6,.8],default=TAU,
                    help='同步修改训练、验证、测试的成功阈值')
    args = ap.parse_args()
    if args.lr<0 or args.lr>2 or len(set(args.seeds))!=len(args.seeds) or min(args.seeds)<0:
        ap.error('请使用非重复非负整数种子，学习率范围 0 至 2。')
    data = dict(seeds=args.seeds,lr=args.lr,tau=args.tau,train=TRAIN,valid=VALID,
                rounds=ROUNDS,rows=[])
    for seed in args.seeds:
        out=args.out/str(seed)
        out.mkdir(parents=True,exist_ok=True)
        fitted=train_seed(seed,out,args.lr,args.tau)
        row=dict(seed=seed,test=evaluate(seed,fitted,out,tau=args.tau),
                 hard=evaluate(seed,fitted,out,True,args.tau))
        data['rows'].append(row)
        print(seed,'test hits:',row['test']['hits'],flush=True)
    dump(args.out/'summary.json',data)
    for split in ['test','hard']:
        for name in data['rows'][0][split]['hits']:
            a=np.array([row[split]['hits'][name]/row[split]['n']*100 for row in data['rows']])
            print(f'{split:5} {name:10} {a.mean():6.2f}  SD={a.std(ddof=int(len(a)>1)):5.2f}')
    from replay import build
    build(args.out)

if __name__=='__main__':
    main()
