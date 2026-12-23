"""Calibrated RGB-D backprojection, Mask R-CNN proposals, virtual views and CLIP."""
import numpy as np
from PIL import Image

# TUM scribble benchmark, Calibration/RegisterDepth/calib_results.yml
F = 574.0527954101562
K = np.array([[F,0,319.5],[0,F,239.5],[0,0,1.]],float)

def unproject(depth_mm, intrinsics=K):
    z = np.asarray(depth_mm, np.float32) / 1000.
    v,u = np.indices(z.shape, dtype=np.float32)
    fx,fy,cx,cy = intrinsics[0,0],intrinsics[1,1],intrinsics[0,2],intrinsics[1,2]
    return np.stack([(u-cx)*z/fx,(v-cy)*z/fy,z],-1).astype('f')

def save_ply(path, xyz, rgb, selected=None):
    good=xyz[...,2]>0
    pixels=np.asarray(rgb).copy()
    if selected is not None:
        pixels[selected]=[255,65,26]
    pts=np.empty(int(good.sum()),dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
    pts['xyz']=xyz[good]
    pts['rgb']=pixels[good]
    with open(path,'wb') as out:
        out.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'
            'property float x\nproperty float y\nproperty float z\nproperty uchar red\n'
            'property uchar green\nproperty uchar blue\nend_header\n'%len(pts)).encode())
        pts.tofile(out)

def robust_box(points):
    # axis-aligned in camera coordinates, metres
    return np.percentile(points,[2,98],axis=0)

def box_iou(a,b):
    vol=lambda v: np.prod(np.maximum(0,v))
    inter=vol(np.minimum(a[1],b[1])-np.maximum(a[0],b[0]))
    return float(inter/max(1e-10,vol(a[1]-a[0])+vol(b[1]-b[0])-inter))

def detect(rgb, xyz, detector, names, torch):
    img=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255.
    with torch.inference_mode():
        r=detector([img])[0]
    out=[]
    for i,score in enumerate(r["scores"]):
        if float(score)<.12 or len(out)>=9:
            break
        mask=(r['masks'][i,0].cpu().numpy()>.5)&(xyz[:,:,2]>0)
        if mask.sum()<160:
            continue
        if any((mask&b['mask']).sum() > .75*(mask|b['mask']).sum() for b in out):
            continue
        points=xyz[mask]
        out.append(dict(mask=mask, hint=names[int(r['labels'][i])], conf=float(score),
                        center=np.median(points,axis=0),box=robust_box(points)))
    return out

def cameras(xyz, props, intrinsics=K):
    """Optical coordinates x right, y down, z forward. No target labels."""
    p=np.array([d['center'] for d in props])
    if not len(p):
        p=np.median(xyz[xyz[...,2]>0],axis=0)[None,:]
    target=np.median(p,axis=0)
    distance=float(np.clip(target[2],.4,5.))
    radius=float(np.clip(np.ptp(p[:,0])*.26+.07*distance,.06,.22*distance))
    # Re-aim at the median proposal, or one of the two side clusters.
    left=p[p[:,0]<=target[0]].mean(0)
    right=p[p[:,0]>=target[0]].mean(0)
    views=[(np.zeros(3),np.eye(3),intrinsics.copy())]
    for ctr,aim,zoom in [
        ([-radius,0,0],target,1.),([radius,0,0],target,1.),
        ([0,-radius,.05*distance],target,.92),
        ([-.25*radius,0,.12*distance],left,1.18),
        ([.25*radius,0,.12*distance],right,1.18)]:
        ctr=np.array(ctr)
        forward=aim-ctr
        forward=forward/np.linalg.norm(forward)
        side=np.cross([0.,1.,0.],forward)
        side/=np.linalg.norm(side)
        rot=np.stack([side,np.cross(forward,side),forward])
        k=intrinsics.copy()
        k[0,0]*=zoom
        k[1,1]*=zoom
        views.append((ctr,rot,k))
    return views

def raster(xyz,rgb,pose):
    """Perspective point renderer. ID buffer preserves original point indices."""
    c,r,k=pose
    h,w=xyz.shape[:2]
    pts=xyz.reshape(-1,3)
    uvw=(pts-c)@(k@r).T
    z=uvw[:,2]
    u,v=np.rint(uvw[:,:2]/np.maximum(z[:,None],1e-4)).T.astype(np.int32)
    sel=np.flatnonzero((pts[:,2]>0)&(z>.05)&(u>=0)&(u<w)&(v>=0)&(v<h))
    pix=v[sel]*w+u[sel]
    depth=np.full(h*w,np.inf)
    np.minimum.at(depth,pix,z[sel])
    near=(z[sel]==depth[pix])
    ids=np.full(h*w,-1,np.int32)
    ids[pix[near]]=sel[near]
    image=np.full((h*w,3),128,np.uint8)
    valid=ids>=0
    image[valid]=rgb.reshape(-1,3)[ids[valid]]
    return image.reshape(h,w,3),ids.reshape(h,w)

def project_candidates(xyz,rgb,props,pose):
    image,ids=raster(xyz,rgb,pose)
    h,w=ids.shape
    crops,geometry=[],[]
    for obj in props:
        mask=obj['mask'].ravel()[ids] & (ids>=0)
        yy,xx=np.where(mask)
        if len(xx)<55:
            crops.append(None)
            geometry.append([0.,0.,0.,0.])
            continue
        x,y,X,Y=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
        occ=len(xx)/obj['mask'].sum()
        area=len(xx)/(w*h)
        central=1-np.hypot((xx.mean()-w/2)/w,(yy.mean()-h/2)/h)
        fill=len(xx)/((X-x)*(Y-y))
        geometry.append([min(occ,1.),area,central,fill])
        pad=max(5,int(.12*max(X-x,Y-y)))
        roi=np.s_[max(y-pad,0):Y+pad,max(x-pad,0):X+pad]
        cut=image[roi].copy()
        other=~mask[roi]
        cut[other]=(cut[other].astype(float)*.35+128*.65).astype('u1')
        tile=Image.fromarray(cut)
        sz=max(tile.size)
        canvas=Image.new('RGB',(sz,sz),(128,128,128))
        canvas.paste(tile,((sz-tile.width)//2,(sz-tile.height)//2))
        crops.append(canvas)
    return crops,geometry

class Models:
    def __init__(self):
        import torch
        from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
        from transformers import CLIPModel,CLIPProcessor
        self.torch=torch
        torch.manual_seed(0)
        torch.set_num_threads(3)
        weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1
        self.names=weights.meta['categories']
        self.segment=maskrcnn_resnet50_fpn(weights=weights,min_size=600,max_size=800).eval()
        model='openai/clip-vit-base-patch32'
        revision='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
        self.clip=CLIPModel.from_pretrained(model,revision=revision).eval()
        self.processor=CLIPProcessor.from_pretrained(model,revision=revision)
        self.version=self.clip.config._commit_hash

    def encode_text(self, words):
        phrases=['a photo of a '+w+' in a room' for w in words]
        t=self.processor(text=phrases,return_tensors='pt',padding=True,truncation=True)
        with self.torch.inference_mode():
            v=self.clip.get_text_features(**t)
            return self.torch.nn.functional.normalize(v).cpu().numpy()

    def similarities(self, crops, text):
        valid=[i for i,v in enumerate(crops) if v is not None]
        scores=np.full((len(crops),len(text)),-1.,dtype='f')
        with self.torch.inference_mode():
            for start in range(0,len(valid),24):
                ids=valid[start:start+24]
                t=self.processor(images=[crops[i] for i in ids],return_tensors='pt')
                v=self.clip.get_image_features(pixel_values=t.pixel_values)
                scores[ids]=self.torch.nn.functional.normalize(v).numpy()@text.T
        return scores

def extract(models,rgb,depth,words,text=None,intrinsics=K):
    xyz=unproject(depth,intrinsics)
    if not (xyz[:,:,2]>0).any():
        raise ValueError('No measured depth.')
    props=detect(rgb,xyz,models.segment,models.names,models.torch)
    poses=cameras(xyz,props,intrinsics)
    image_crops,geo=[],[]
    for pose in poses:
        crops,g=project_candidates(xyz,rgb,props,pose)
        image_crops.extend(crops)
        geo.append(g)
    if text is None:
        text=models.encode_text(words)
    scores=models.similarities(image_crops,text).reshape(len(poses),len(props),len(words))
    pack=dict(npoints=int((xyz[:,:,2]>0).sum()),
              boxes=[p['box'].round(5).tolist() for p in props],
              centers=[p['center'].astype(float).round(5).tolist() for p in props],
              hints=[p['hint'] for p in props],conf=[round(p['conf'],5) for p in props],
              poses=[[part.round(8).tolist() for part in pose] for pose in poses],
              geom=np.round(np.asarray(geo,float),5).tolist(),
              clip=np.rint(scores*10000).astype(int).tolist())
    return pack,props,xyz
