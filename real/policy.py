"""The selector gets predicted geometry and the parsed instruction only."""
import numpy as np
from language import LEX,parse

def prior(scene, label):
    confidence=np.array(scene['conf'],float)
    hint=LEX[label][3] if isinstance(label,int) else ''
    return (confidence+.05)*np.array([6. if x==hint else 1. for x in scene['hints']])

def features(scene,query):
    label,side,anchor=parse(query)
    g=np.array(scene['geom'],float)
    n=len(scene['hints'])
    front=(np.arange(len(g))==0).astype(float)
    if not n:
        return np.column_stack([front,np.zeros((len(g),9))])
    w=prior(scene,label)
    x=np.asarray(scene['centers'])[:,0]
    if side:
        mid=np.median(x) if anchor is None else np.average(x,weights=prior(scene,anchor))
        w=w*np.where((x-mid)*side>0,2.,.65)
    w/=w.sum()
    group=g.transpose(0,2,1)@w
    group[:,1]=np.sqrt(group[:,1])
    sizes=np.sqrt(g[:,:,1])
    seen=(g[:,:,0]>0)
    return np.column_stack([front,group,seen.mean(1),sizes.max(1),
            g[:,:,0].mean(1),g[:,:,2].mean(1),sizes.std(1)])

def select_object(scene,query,view):
    """Returns zero-based proposal ID. This function never receives an annotation."""
    label,side,anchor=parse(query)
    if not scene['hints']: return -1
    logits=np.asarray(scene['clip'][view],float)/10000.
    raw=logits[:,label]
    valid=raw>-.9
    if not valid.any(): return -1
    score=raw.copy()
    x=np.array(scene['centers'])[:,0]
    if anchor is not None:
        ref=int(logits[:,anchor].argmax())
        if logits[ref,anchor]>-.9:
            score-=.085*((x-x[ref])*side<=0)
    elif side:
        score+=.06*side*(x-x.mean())/max(.15,float(np.ptp(x)))
    return int(np.where(valid,score,-np.inf).argmax())

def init(seed):
    rng=np.random.default_rng(seed)
    return [rng.normal(0,.35,(10,16)),np.zeros(16),np.zeros(16)]

def forward(x,params):
    w,b,out=params
    h=np.tanh(x@w+b)
    return .04*x[...,0]+h@out,h

def choose(x,params):
    return forward(x,params)[0].argmax(-1)

def loss_grad(win,lose,p):
    a,ha=forward(win,p)
    b,hb=forward(lose,p)
    d=np.exp(-np.logaddexp(0,a-b))[:,None]/len(win)
    ga=-d*p[2]*(1-ha**2)
    gb=d*p[2]*(1-hb**2)
    return float(np.logaddexp(0,b-a).mean()),[
        win.T@ga+lose.T@gb,(ga+gb).sum(0),((hb-ha)*d).sum(0)]

def update(x,y,p,steps=5,lr=.25):
    if not len(x): return p,None,None
    start=loss_grad(x,y,p)[0]
    for _ in range(steps):
        _,grad=loss_grad(x,y,p)
        p=[a-lr*b for a,b in zip(p,grad)]
    return p,start,loss_grad(x,y,p)[0]
