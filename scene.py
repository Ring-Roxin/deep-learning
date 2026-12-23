"""可控的三维遮挡实验。世界坐标 x 向右、y 向后、z 向上。只依赖 NumPy。"""
from dataclasses import dataclass
import numpy as np

# 方位从南侧门口开始，相邻相机间隔 45°，仰角 18°。向量由物体指向相机。
DIR = np.array([(0,-1),(1,-1),(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1)],float)
DIR /= np.linalg.norm(DIR,axis=1,keepdims=True)
ELEV = np.deg2rad(18)
TAU = .60
WIDTH = .84
GRID = np.array([(x,y) for x in range(-2,3) for y in range(-2,3) if x or y])

@dataclass
class Batch:
    boxes: np.ndarray  # [场景, 物体, (中心 x, 中心 y, 高度)]，底面在 z=0
    side: np.ndarray   # 门口坐标系的左(-1)或右(+1)
    target: np.ndarray # 仅供环境和事后分析，禁止传给选视网络
    x: np.ndarray      # [场景, 相机, 特征]
    vis: np.ndarray    # 环境缓存的目标颜色侧面可见率，每次动作只查询一项

    tau: float = TAU

    def observe(self, views):
        return self.vis[np.arange(len(views)), views] >= self.tau


def layout(n, rng, hard=False):
    # 前三个箱子在指令指定侧（随机一个为蓝色），另一侧也有一个蓝箱。
    side = rng.choice([-1,1], n)
    target = rng.integers(0,3,n)
    m = 8 if hard else 5
    boxes = np.zeros((n,5+m,3))
    boxes[:,:4,2] = 1
    boxes[:,4,2] = 1.55  # 中央白柱
    boxes[:,5:,2] = rng.uniform(1.6,2.5,(n,m)) if hard else rng.uniform(.7,2.1,(n,m))
    for i in range(n):
        order = rng.permutation(GRID)
        a = order[:,0]*side[i]
        used = [*np.flatnonzero(a>0)[:3], np.flatnonzero(a<0)[0]]
        boxes[i,:4,:2] = order[used]
        boxes[i,5:,:2] = np.delete(order,used,axis=0)[:m]
    return boxes, side, target


def features(boxes, side):
    """只用无色几何。用投影中心距估计遮挡，不做精确光线求交。"""
    xy, height = boxes[:,:,:2], boxes[:,:,2]
    mask = (xy[:,:4,0]*side[:,None] > 0)
    centers = xy[:,:4][mask].reshape(-1,3,2)
    delta = xy[:,None] - centers[:,:,None]
    out = []
    for dx,dy in DIR:
        depth = delta @ [dx,dy]
        gap = np.abs(delta @ [-dy,dx])
        # 每个候选只保留最大的一块遮挡，忽略多遮挡物的并集。
        overlap = np.maximum(0, 1-gap/(WIDTH*(abs(dx)+abs(dy))))
        h = np.clip(height[:,None,:]-depth*np.tan(ELEV),0,1)
        clear = 1 - np.max((depth>1e-6)*overlap*h, axis=2)
        front = np.mean(centers @ [dx,dy],axis=1)/3
        out.append(np.stack([clear.mean(1),clear.min(1),front,np.full(len(boxes),-dy)],1))
    return np.stack(out,1)


def visibility(boxes, target, k, resolution=4):
    """每个朝向相机的竖直面采样 4×4 点。平行光线与其他轴对齐盒做区间求交。"""
    d = DIR[k]
    center = boxes[np.arange(len(boxes)),target,:2]
    grid = (np.arange(resolution)+.5)/resolution
    z = grid[None,:,None]
    counts = np.zeros(len(boxes))
    faces = np.flatnonzero(d)
    for a in faces:
        for s in grid:
            p = center.copy()
            p[:,a] += np.sign(d[a])*WIDTH/2
            p[:,1-a] += (s-.5)*WIDTH
            diff = boxes[:,:,:2] - p[:,None,:]
            lo, hi = 0., np.inf
            for j in (0,1):
                if d[j] == 0:
                    hi = np.where(abs(diff[:,:,j])<=WIDTH/2,hi,-np.inf)
                else:
                    mid, half = diff[:,:,j]/d[j], WIDTH/2/abs(d[j])
                    lo, hi = np.maximum(lo,mid-half), np.minimum(hi,mid+half)
            # 在水平射线进入盒子处比较高度。排除自身和恰好相切的面。
            hit = (hi>lo+1e-8) & (np.arange(boxes.shape[1])!=target[:,None])
            top = np.where(hit,boxes[:,:,2]-lo*np.tan(ELEV),-np.inf)
            counts += (z[:,:,0] > top.max(1)[:,None]).sum(1)
    return counts/(len(faces)*resolution**2)


def generate(n, seed, hard=False, tau=TAU):
    boxes, side, target = layout(n,np.random.default_rng(seed),hard)
    x = features(boxes,side)
    vis = np.column_stack([visibility(boxes,target,k) for k in range(8)])
    return Batch(boxes,side,target,x,vis,tau)
