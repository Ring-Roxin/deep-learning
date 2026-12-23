"""闭环核心。只学习一个小型视角打分网络，识别器和评分规则固定。"""
import numpy as np


def initialize(seed):
    rng = np.random.default_rng(seed)
    # 4→8→1，共 48 个参数。输出层为零时，残差分支不改变门口偏好。
    return [rng.normal(0,.45,(4,8)), np.zeros(8), np.zeros(8)]


def forward(x, net):
    w,b,u = net
    # 前两维输入范围 [0,1]，后两维约 [-1,1]。
    z = x * [2,2,1,1] - [1,1,0,0]
    h = np.tanh(z@w+b)
    return .70*x[...,3] + h@u, (z,h)


def choose(x, net):
    return forward(x,net)[0].argmax(1)


def gradient(win, lose, net):
    """L = mean(log(1+exp(s_lose-s_win)))，显式反传供核验。"""
    a,(za,ha) = forward(win,net)
    b,(zb,hb) = forward(lose,net)
    loss = np.logaddexp(0,b-a).mean()
    g = (1/(1+np.exp(a-b))/len(a))[:,None]
    da, db = -g*net[2]*(1-ha**2), g*net[2]*(1-hb**2)
    return loss, [za.T@da+zb.T@db,(da+db).sum(0),((hb-ha)*g).sum(0)]


def fit(net, win, lose, lr=.30, steps=3):
    if not len(win):
        return net, None, None
    start = gradient(win,lose,net)[0]
    for _ in range(steps):
        _, grad = gradient(win,lose,net)
        net = [w-lr*d for w,d in zip(net,grad)]
    return net, start, gradient(win,lose,net)[0]


def improve(train, valid, seed, mode='loop', lr=.30):
    """只接收训练批次和验证集。测试集在所有模式训练结束后生成。"""
    parent = initialize(seed)
    states, log, feedback = [parent], [], []
    old = int(valid.observe(choose(valid.x,parent)).sum())
    for t,batch in enumerate(train,1):
        n = len(batch.x)
        # 对照 fixed 每次仍从门口采集，loop 使用上一轮通过验证的策略。
        current = choose(batch.x,states[0] if mode=='fixed' else parent)
        rng = np.random.default_rng([seed,t,171])
        other = (current+rng.integers(1,8,n))%8
        r1, r2 = batch.observe(current), batch.observe(other)
        idx = np.flatnonzero(r1!=r2)
        # 噪声对照保留有效对数量，随机指定偏好方向。
        prefer = r1.copy()
        if mode=='noise':
            prefer = rng.random(n)<.5
        winner = np.where(prefer,current,other)
        loser = np.where(prefer,other,current)
        child, before, after = fit(parent, batch.x[idx,winner[idx]],
                                  batch.x[idx,loser[idx]], lr)
        score = int(valid.observe(choose(valid.x,child)).sum())
        accept = score > old or mode=='ungated'
        log.append(dict(round=t, pairs=len(idx), rescued=int((~r1 & r2).sum()),
                        protected=int((r1 & ~r2).sum()), current_hits=int(r1.sum()),
                        changed_from_front=int((current!=0).sum()),
                        loss_before=before, loss_after=after, val_before=old,
                        val_proposal=score, accepted=accept, val_kept=score if accept else old,
                        norm_delta=float(np.linalg.norm(np.concatenate([(c-p).ravel()
                                                        for c,p in zip(child,parent)])))))
        feedback.append(np.column_stack([current,other,r1,r2,np.where(r1==r2,-1,winner)]))
        if accept:
            parent, old = child, score
        states.append(parent)
    return states, log, feedback
