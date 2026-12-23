"""Run a new Chinese/English query. Cached mode needs NumPy. Fresh mode reads RGB + depth."""
import argparse, json, base64, zlib
from pathlib import Path
import numpy as np
from experiment import read_records
from language import parse,phrase,WORDS
from policy import features,choose,forward,select_object

def mask_array(enc):
    return np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(enc)),dtype='u1')).reshape(480,640).astype(bool)

def answer(sc,query,weights):
    xx=features(sc,query)
    view=int(choose(xx,weights))
    j=select_object(sc,query,view)
    report=dict(query=query,camera=view,instance=j,pose_C_R_K=sc['poses'][view],
                view_scores=forward(xx,weights)[0].round(6).tolist())
    if j>=0:
        label=parse(query)[0]
        if isinstance(label,str):label=sc['words'].index(label)
        report.update(center_m=sc['centers'][j],box_minmax_m=sc['boxes'][j],
                      maskrcnn_hint=sc['hints'][j],clip_cosine=sc['clip'][view][j][label]/10000.)
    else:
        report['status']='No visible proposal'
    return report

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--frame')
    ap.add_argument('--query',required=True)
    ap.add_argument('--rgb',type=Path)
    ap.add_argument('--depth',type=Path,help='registered, single-channel depth in millimetres')
    ap.add_argument('--intrinsics',nargs=4,type=float,metavar=('FX','FY','CX','CY'))
    ap.add_argument('--weights',type=Path,default=Path('weights.json'))
    ap.add_argument('--cache',type=Path,default=Path('frozen.json.gz'))
    ap.add_argument('--out',type=Path,default=Path('grounded'))
    a=ap.parse_args()
    params=[np.array(k) for k in json.loads(a.weights.read_text())]
    lab,_,ref=parse(a.query)
    if a.rgb and a.depth:
        from PIL import Image
        from vision import Models,extract,save_ply,raster,K
        rgb=np.array(Image.open(a.rgb).convert('RGB'))
        depth=np.array(Image.open(a.depth))
        if depth.shape!=rgb.shape[:2]:ap.error('Aligned images required')
        if a.intrinsics:
            fx,fy,cx,cy=a.intrinsics
            k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        else:
            if depth.shape!=(480,640): ap.error('Specify --intrinsics fx fy cx cy')
            k=K
        words=WORDS.copy()
        for word in (lab,ref):
            if isinstance(word,str) and word not in words: words.append(word)
        sc,props,xyz=extract(Models(),rgb,depth,words,intrinsics=k)
        sc['words']=words
        result=answer(sc,a.query,params)
        a.out.mkdir(parents=True,exist_ok=True)
        idx=result['instance']
        mask=props[idx]['mask'] if idx>=0 else None
        pose=tuple(np.array(z) for z in sc['poses'][result['camera']])
        image,ids=raster(xyz,rgb,pose)
        Image.fromarray(image).save(a.out/'view.png')
        if mask is not None:
            selected=(ids>=0)&mask.ravel()[ids]
            image[selected]=image[selected]*.4+np.array([255,77,12])*.6
            Image.fromarray(mask.astype('u1')*255).save(a.out/'mask.png')
        Image.fromarray(image).save(a.out/'prediction.png')
        save_ply(a.out/'prediction.ply',xyz,rgb,mask)
    elif a.frame and not (a.depth or a.rgb):
        if any(isinstance(v,str) for v in (lab,ref)):ap.error('Use fresh RGB-D for uncached English prompts.')
        matches=[r['scene'] for r in read_records(a.cache) if r['name']==a.frame]
        if not matches: ap.error('Frame not cached. See frames.json.')
        result=answer(matches[0],a.query,params)
        a.out.mkdir(parents=True,exist_ok=True)
    else:ap.error('Provide --frame NAME or --rgb IMAGE --depth DEPTH.')
    line=json.dumps(result,ensure_ascii=False,indent=2)
    (a.out/'prediction.json').write_text(line,encoding='utf-8')
    print(line)

if __name__=='__main__':main()
