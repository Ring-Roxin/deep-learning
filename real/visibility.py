"""Post-training visibility audit. Never import these target masks into the selector."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy import ndimage
from experiment import read_records
from extract import frame
from vision import unproject,raster
from locate import mask_array

def truth(gt,depth,target):
    labels,n=ndimage.label(np.isin(gt,target['ids']),structure=np.ones((3,3)))
    region=(labels==target['component'])&(depth>0)
    assert region.sum()==target['n']
    return region

def load_images(name):
    folder=Path('data')
    return [frame(name,folder,kind) for kind in ('image','depth','gt')]

def main():
    q=read_records('results/queries.json.gz')
    lookup={r['name']:r for r in read_records('frozen.json.gz')}
    by_frame={}
    for i,t in enumerate(q['info']):
        by_frame.setdefault(t['frame'],[]).append(i)
    cover=np.zeros_like(q['iou'],dtype=float)
    with ThreadPoolExecutor(4) as pool:
        for name,(rgb,depth,gt) in zip(by_frame,pool.map(load_images,by_frame)):
            r=lookup[name]
            xyz=unproject(depth)
            ids=by_frame[name]
            labels=[truth(gt,depth,r['targets'][q['info'][i]['qid']]) for i in ids]
            props=[mask_array(enc) for enc in r['masks']]
            for v,pose in enumerate(r['scene']['poses']):
                _,buf=raster(xyz,rgb,tuple(np.array(k) for k in pose))
                visible=np.zeros(depth.size,dtype=bool)
                visible[buf[buf>=0]]=True
                for i,region in zip(ids,labels):
                    cover[i,v]=visible[region.ravel()].mean()
                    j=q['pred_id'][i][v]
                    overlap=((props[j]&region).sum()/(props[j]|region).sum()) if j>=0 else 0.
                    assert abs(overlap-q['iou'][i][v])<1e-6
    assert np.allclose(cover[:,0],1)
    assert np.all((cover>=0)&(cover<=1))
    print('PASS independent re-scoring of all test queries for six views')
    table={}
    for key in ('original','loop','fixed','noise','vote','ungated','max_clip','random'):
        actions=np.array([d[key] for d in q['decisions'].values()])
        idx=np.arange(len(cover))
        vis=cover[idx,actions]
        iou=np.array(q['iou'])[idx,actions]
        stats=dict(mean_retention=float(vis.mean()*100))
        for p in (60,80):
            stats['retained_'+str(p)]=float((vis>=p/100).mean()*100)
            stats['joint_'+str(p)]=float(((vis>=p/100)&(iou>=.25)).mean()*100)
        if key in ('loop','original','fixed'):
            print('JOINT-BY-SEED',key,*(np.round(100*((vis>=p)&(iou>=.25)).mean(1),3) for p in (.6,.8)))
        table[key]=stats
        print('VIS',key,*(round(x,3) for x in stats.values()))
    Path('results/visibility.json').write_text(json.dumps(dict(rates=table,per_view=cover.tolist()),indent=2))

if __name__=='__main__': main()
