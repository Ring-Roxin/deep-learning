"""Run the two frozen models on TUM RGB-D frames. Ground truth is read only afterwards."""
import os, json, zlib, base64, argparse, time, urllib.request, re
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from vision import Models, extract, box_iou, robust_box, save_ply
from language import LEX, WORDS, parse
REV='466a42d4ec2df23cd9e4feb2824fa31e1eec6a7f'
REPO='tum-vision/rgbd_scribble_benchmark'
ROOT=f'https://raw.githubusercontent.com/{REPO}/{REV}/'

def fetch(url):
    for i in range(5):
        try:
            with urllib.request.urlopen(url,timeout=40) as f:
                return f.read()
        except OSError:
            if i==4: raise
            time.sleep(2**i)

def get_file(name,folder):
    path=folder/Path(name).name
    if not path.exists():
        folder.mkdir(parents=True,exist_ok=True)
        path.write_bytes(fetch(ROOT+name))
    return path

def manifest():
    p=Path(__file__).with_name('frames.json')
    if p.is_file():
        return json.loads(p.read_text())
    tree=json.loads(fetch(f'https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1'))
    paths={r['path'] for r in tree['tree']}
    return sorted([Path(r).name[:-10] for r in paths if r.startswith('LabeledImages/')
                   and r.endswith('_image.png') and r[:-10]+'_gt.png' in paths
                   and r[:-10]+'_depth.png' in paths])

def frame(name,folder,kind):
    p=get_file('LabeledImages/'+name+'_'+kind+'.png',folder)
    image=Image.open(p)
    return np.array(image.convert('RGB') if kind=='image' else image)

def targets(gt,labels,xyz,props):
    """Refer to connected visible components, not physical amodal instance masks."""
    good=xyz[:,:,2]>0
    groups={}
    for i,(key,cn,_,_) in enumerate(LEX):
        ids=[k for k in np.unique(gt) if labels[int(k)]==key]
        if not ids: continue
        connected,n=ndimage.label(np.isin(gt,ids),structure=np.ones((3,3)))
        counts=np.bincount(connected[good])
        hits=[]
        for comp in np.where(counts>=600)[0]:
            if comp==0: continue
            mask=(connected==comp)&good
            pts=xyz[mask]
            center=np.median(pts,axis=0)
            box=robust_box(pts)
            ious=[round(float(np.sum(p['mask']&mask)/np.sum(p['mask']|mask)),6) for p in props]
            hits.append(dict(label=i,component=int(comp),ids=list(map(int,ids)),n=int(mask.sum()),
                             center=center.astype(float).round(5).tolist(),box=box.round(5).tolist(),
                             iou=ious,biou=[round(box_iou(box,p['box']),6) for p in props]))
        if hits: groups[i]=sorted(hits,key=lambda t:t['center'][0])
    tasks=[]
    for i,objs in groups.items():
        cn=LEX[i][1]
        if len(objs)==1:
            obj=objs[0]
            simple='请找到画面中的'+cn+'。'
            # One query per component. When another unambiguous class exists,
            # alternate plain and relational queries without using model outputs.
            anchors=[(abs(obj['center'][0]-v[0]['center'][0]),k) for k,v in groups.items()
                     if k!=i and len(v)==1 and abs(obj['center'][0]-v[0]['center'][0])>.14]
            if anchors and len(tasks)%2==1:
                a=max(anchors)[1]
                side='左侧' if obj['center'][0]<groups[a][0]['center'][0] else '右侧'
                simple='帮我找'+LEX[a][1]+side+'的'+cn+'。'
            tasks.append(dict(text=simple,**obj))
        else:
            for side,obj in [('最左边',objs[0]),('最右边',objs[-1])]:
                tasks.append(dict(text='请找到'+side+'的'+cn+'。',**obj))
    for t in tasks:
        assert parse(t['text'])[0]==t['label'], t['text']
    return tasks

def pack_mask(p):
    return base64.b64encode(zlib.compress(np.packbits(p['mask']).tobytes(),9)).decode()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--parts',type=int,default=1)
    ap.add_argument('--cache',type=Path,default=Path('data'))
    ap.add_argument('--out',type=Path,default=Path('inference'))
    ap.add_argument('--limit',type=int)
    ap.add_argument('--only',nargs='+')
    ap.add_argument('--resume',action='store_true',help='Reuse matching local frame outputs for this configuration')
    ap.add_argument('--ply',action='store_true')
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    labels=[s.split(';')[0] for s in get_file('ColorPalette/LabelColorMapping.csv',args.cache).read_text().splitlines()[1:]]
    keys=args.only or manifest()[args.shard::args.parts][:args.limit]
    print('INPUT',len(keys),'frames',flush=True)
    assert keys
    models=Models()
    print('CLIP_REVISION',models.version,flush=True)
    text=models.encode_text(WORDS)
    for index,name in enumerate(keys,1):
        if not re.fullmatch('[A-Za-z0-9_-]+',name): raise ValueError(name)
        dest=args.out/(name+'.json')
        if args.resume and dest.is_file() and not args.ply:
            try:
                old=json.loads(dest.read_text(encoding='utf-8'))
                if old['name']==name and old['model']==models.version and len(old['scene']['poses'])==6:
                    continue
            except (KeyError,ValueError):
                pass
        rgb=frame(name,args.cache,'image')
        depth=frame(name,args.cache,'depth')
        pack,props,xyz=extract(models,rgb,depth,WORDS,text)
        gt=frame(name,args.cache,'gt')
        tasks=targets(gt,labels,xyz,props)
        masks=[pack_mask(p) for p in props]
        record=dict(name=name,model=models.version,scene=pack,targets=tasks,masks=masks)
        blob=json.dumps(record,ensure_ascii=False,separators=(',',':')).encode()
        tmp=dest.with_suffix('.tmp')
        tmp.write_bytes(blob)
        tmp.replace(dest)
        if args.ply:
            save_ply(args.out/(name+'.ply'),xyz,rgb)
        print('Processed',index,'of',len(keys),flush=True)
    print('FINISHED',len(keys))

if __name__=='__main__':
    main()
