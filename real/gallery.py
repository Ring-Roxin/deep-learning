"""Generate replay.html from local inference, supervision and accepted weights, with no web runtime."""
import base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
from experiment import read_records
from visibility import load_images,truth
from vision import unproject,raster
from locate import mask_array
from policy import forward
from scipy.ndimage import binary_dilation,binary_erosion

def jpeg(arr):
    buf=io.BytesIO()
    Image.fromarray(arr).save(buf,'JPEG',quality=88,optimize=True)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()

def mark(rgb,pred,region):
    out=rgb.copy()
    for mask,color in [(pred,[255,106,32]),(region,[0,240,198])]:
        color=np.array(color)
        out[mask]=out[mask]*.6+.4*color
        outline=binary_dilation(mask,iterations=2)^binary_erosion(mask)
        out[outline]=color
    return jpeg(out)

def build():
    frames={r['name']:r for r in read_records('frozen.json.gz')}
    q=read_records('results/queries.json.gz')
    stats=json.loads(Path('results/metrics.json').read_text(encoding='utf-8'))
    vis=json.loads(Path('results/visibility.json').read_text())
    log=read_records('results/training.json.gz')['11-0-loop']
    decisions=q['decisions']['11']
    cases=[]
    # Illustrations picked after evaluation. Reported statistics include every test query.
    for i in (87,91,19,15,120,134):
        item=q['info'][i]
        name=item['frame']
        rgb,depth,gt=load_images(name)
        xyz=unproject(depth)
        record=frames[name]
        target=truth(gt,depth,record['targets'][item['qid']])
        scene=record['scene']
        views=[]
        for v,pose in enumerate(scene['poses']):
            image,ids=raster(xyz,rgb,tuple(np.array(k) for k in pose))
            index=q['pred_id'][i][v]
            pred=mask_array(record['masks'][index]) if index>=0 else np.zeros_like(target)
            iou=float((target&pred).sum()/(target|pred).sum())
            assert abs(iou-q['iou'][i][v])<1e-6
            def project(mask):return (ids>=0)&mask.ravel()[ids]
            views.append(dict(iou=iou,ret=vis['per_view'][i][v],inst=index,
                 raw=jpeg(image),proj=mark(image,project(pred),project(target)),
                 ref=mark(rgb,pred,target),center=pose[0]))
        scores=[]
        chosen=[]
        for j,weights in enumerate(log['weights']):
            s=forward(np.array(q['features'][i]),[np.array(z) for z in weights])[0]
            chosen.append(decisions['R'+str(j)][i])
            assert int(s.argmax())==chosen[-1]
            scores.append(s.tolist())
        cases.append(dict(name=name,text=item['text'],chosen=chosen,views=views,scores=scores))
    payload=dict(cases=cases,log=log['log'],stats=stats['summary'],rates=vis['rates'])
    html=Path('viewer.html').read_text(encoding='utf-8')
    Path('replay.html').write_text(html.replace('__DATA__',json.dumps(payload,ensure_ascii=False)),encoding='utf-8')
    print('PASS replay of',len(cases),'test queries with scores from all eleven checkpoints and six views')

if __name__=='__main__':build()
