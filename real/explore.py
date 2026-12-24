"""Build a standalone Chinese trace explorer from this run. No web dependencies."""
from pathlib import Path
import csv
import gzip
import json

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "study"


def build():
    runs = json.loads((OUT / "trace.json").read_text(encoding="utf8"))
    with gzip.open(ROOT/"queries.json.gz","rt",encoding="utf8") as f:
        q=json.load(f)
    tasks=[q["all_rows"][i] for i in runs["M1"]["train"]]
    compact={}
    for key, part in runs.items():
        compact[key]=[{k:r[k] for k in ("round","pairs","accepted","val_old","val_trial","val_retained",
                                       "useful","overrides","loss_before","loss_after")}
                      for r in part["rounds"]]
    with (ROOT/"threshold_curve.csv").open(encoding="utf-8-sig") as f:
        curves=list(csv.DictReader(f))
    series={k:[int(r["count"]) for r in curves if r["method"]==k] for k in ("loop","v0","fixed","loop80")}
    assert all(len(rows)==101 for rows in series.values())
    with (OUT/"display.csv").open(encoding="utf-8-sig") as f:
        d=list(csv.DictReader(f))
    for k in ("shown","confirmed"):
        series[k]=[sum(float(r["loc_iou"])>=.25 and float(r["shown_coverage"])>=t/100 and
                       (k=="shown" or r["id"]==r["show_independent_id"]) for r in d) for t in range(101)]
    data = dict(tasks=[[x["frame"],x["text"]] for x in tasks],runs=compact,series=series,
                report=json.loads((OUT/"report.json").read_text()))
    markup=PAGE.replace("DATA_HERE",json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c"))
    (OUT/"trace.html").write_text(markup,encoding="utf8")
    print("Wrote real/results/study/trace.html")


PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>一次反馈如何改变下一轮选角</title>
<style>
*{box-sizing:border-box}body{color:#1d303d;background:#f6f5f1;margin:0;font:15px/1.7 'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}main{max-width:1030px;margin:auto;padding:34px 28px}header{border-bottom:2px solid #254855;padding-bottom:17px}small{color:#44646c;letter-spacing:.06em}h1,h2{font-family:'SimSun',serif;line-height:1.3;margin:9px 0 12px}h1{font-size:clamp(24px,4vw,36px)}h2{font-size:22px}p{margin:7px 0;color:#415866}section{background:white;padding:22px 24px;margin:18px 0;border:1px solid #dadeda}label{display:block;font-size:13px;color:#405662}select,button{color:#163e4a;background:#fff;border:1px solid #94a9b0;padding:8px;font:inherit;max-width:100%;cursor:pointer}button:hover,button.on{color:#fff;background:#17575e}button:disabled{opacity:.35}aside{display:flex;gap:13px;align-items:flex-end;flex-wrap:wrap;margin:13px 0}aside>label:first-child{flex:1;min-width:min(280px,100%)}aside select{width:100%;font-size:15px}#rounds{display:flex;flex-wrap:wrap;gap:5px;margin:14px 0}#rounds button{min-width:54px;flex:1;font-size:14px}.accent{color:#00655e;font-weight:700}.warn{color:#9e4823;font-weight:700}.strip{padding:10px 16px;border-left:3px solid #126559;background:#f1f6f4;margin-top:10px}.table{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}th,td{text-align:right;border-bottom:1px solid #e0e6e6;padding:7px 10px}th{text-align:right;font-weight:500;color:#4f626d;font-size:13px}td:first-child,th:first-child{text-align:left;padding-left:3px}tr.chosen{background:#edf5f2}td.bar{padding-left:8px;width:38%}.bar i{display:block;height:12px;background:#39728b}.bar i.good{background:#147769}input{accent-color:#00655e;width:100%;margin:12px 0}output{font-size:22px;color:#00655e}details{margin:14px 0}summary{cursor:pointer;font-weight:bold}footer{font-size:13px;color:#48606c}@media(max-width:650px){main{padding:20px 10px}section{padding:17px 12px}th,td{padding:6px 8px}aside{gap:6px}.bar{display:none}}
</style>
<main>
<header><small>深度学习　/　单帧 RGB-D 三维视觉定位　/　实验回放</small><h1>一次反馈如何改变下一轮选角</h1>
<p>记录来自本地训练日志。先看第 6 轮，再改成“清空后重学”，检查同一条查询的偏好方向和整轮验证结果。</p></header>
<section><h2>01　从同一份第 5 轮权重出发</h2><small>划分 A　·　随机种子 11　·　223 条训练查询　·　每轮对比两种视角</small>
<aside><label>训练帧与指令<select id="task"></select></label><label>采样策略<select id="mode"></select></label><button id="example">回到锅的例子</button></aside>
<div id="rounds"></div><div id="record" class="strip" aria-live="polite"></div>
<div class="table"><table><thead><tr><th>策略或记忆处理</th><th>首选 / 备选</th><th>首选 IoU</th><th>备选 IoU</th><th>历史替换数</th><th>验证前 → 提议</th><th>决定</th></tr></thead><tbody id="branches"></tbody></table></div>
<p>前两项 IoU 对应当前查询。历史替换数和验证结果对应整轮。验证使用独立的 82 条查询，只有验证均值严格提高才保留新权重。回退权重时仍保留本轮读到的历史反馈。</p>
</section>
<section><h2>02　比较相同预算下的六组实验</h2><p>每个策略均轮换三个测试集，使用相同的 25 个种子。点击下方选项，比较有效偏好增加后定位是否变好。</p>
<aside id="metric"></aside><div class="table"><table><thead><tr><th>备选方式</th><th>首选</th><th class="bar">从零起算</th><th id="col"></th><th>奖励读取</th></tr></thead><tbody id="summary"></tbody></table></div>
<p id="delta"></p></section>
<section><h2>03　提高“看清”要求，结论会变吗？</h2><p>主划分 A，原始五个种子，共 860 条预测。固定各策略的输出，只调整判分门槛。联合成功还要求点集 IoU ≥ 0.25。</p>
<aside><label>最少保留多少目标点　<output id="tau"></output></label><button id="lo">60%</button><button id="hi">80%</button></aside><input type="range" min="0" max="100" value="80" aria-label="判分门槛" id="slider">
<div class="table"><table><thead><tr><th>输出方式</th><th class="bar">比例（横轴 0 至 100%）</th><th>成功次数</th><th>联合成功率</th></tr></thead><tbody id="joint"></tbody></table></div>
<p>补图只把选中的候选投回原相机。最后一行还要求补图时运行原视角匹配器能独立选中相同编号。两种判定回答的问题不同。</p></section>
<footer>模型与数据来自本次复现。完整记录见 trace.json、iterations.csv 和 display.csv。页面不会上传数据，也不会根据测试表现更新模型。</footer>
</main><script>
const data=DATA_HERE;
const el=id=>document.getElementById(id),pct=v=>(100*v).toFixed(2)+'%',labels={M1:'保留记忆',reset:'清空后重学',disable:'后五轮禁用',D1:'异实例 · 动态首选',D0:'异实例 · 固定首选',M0:'记忆 · 固定首选',U0:'均匀 · 固定首选',U1:'均匀 · 动态首选'};
let t=6;
const add=(id,label,v)=>el(id).add(new Option(label,v));
data.tasks.forEach(([f,q],i)=>add('task',i+'　'+f+'　'+q,i));
Object.keys(labels).forEach(k=>add('mode',labels[k],k));
const row=(k,r)=>data.runs[k].find(x=>x.round===r);
function render(){
 const k=el('mode').value,j=+el('task').value;
 if(!row(k,t))t=6;
 el('rounds').innerHTML='';
 for(let i=1;i<=10;i++){const b=document.createElement('button');b.textContent='R'+i;b.disabled=!row(k,i);if(i===t)b.className='on';b.onclick=()=>{t=i;render()};el('rounds').appendChild(b)}
 const r=row(k,t),[v,u,d,f,a,b]=r.pairs[j],c=Math.abs(a-b)<=1e-6?'平局，不形成偏好':'偏好 V'+(a>b?v:f);
 el('record').innerHTML='<b>R'+t+'　首选 V'+v+'　·　随机备选 V'+u+'　·　备选筛选后 V'+d+'　·　最终备选 V'+f+'</b><br>当前查询　'+a.toFixed(4)+' 对 '+b.toFixed(4)+'，'+c+'。'+(d!==f?'历史记录改变了备选。':'历史记录没有改变备选。')+'<br>整轮　'+r.useful+' 对偏好，损失 '+r.loss_before.toFixed(4)+' → '+r.loss_after.toFixed(4)+'，保留的验证分数 '+pct(r.val_retained)+'。';
 el('branches').innerHTML=(t<6?[...new Set(['U1','D1','M1',k])]:[...new Set(['M1','reset','disable',k])]).map(n=>{let p=row(n,t),[v,,,u,a,b]=p.pairs[j];return '<tr class="'+(n===k?'chosen':'')+'"><td>'+labels[n]+'</td><td>V'+v+' / V'+u+'</td><td>'+a.toFixed(4)+'</td><td>'+b.toFixed(4)+'</td><td>'+p.overrides+'</td><td>'+pct(p.val_old)+' → '+pct(p.val_trial)+'</td><td class="'+(p.accepted?'accent':'warn')+'">'+(p.accepted?'保留':'回退')+'</td></tr>'}).join('');
}
function example(){el('task').value='27';el('mode').value='M1';t=6;render()}
el('example').onclick=example;el('task').onchange=el('mode').onchange=render;example();
function bar(w,c){return '<td class="bar"><i class="'+(c?'good':'')+'" style="width:'+w+'%"></i></td>'}
function metric(k){
 const names={miou:'点集 mIoU',acc25:'定位成功率',useful:'有效偏好对数'};
 el('col').textContent=names[k];el('metric').innerHTML='';
 for(let n in names){let b=document.createElement('button');b.textContent=names[n];if(n===k)b.className='on';b.onclick=()=>metric(n);el('metric').appendChild(b)}
 let s=data.report.summary;
 el('summary').innerHTML=['U0','U1','D0','D1','M0','M1'].map(m=>{let a=s[m][k],num=k==='useful';return '<tr><td>'+({U:'均匀抽样',D:'优先异实例',M:'异实例加记忆'})[m[0]]+'</td><td>'+(m[1]==='1'?'动态':'固定')+'</td>'+bar(num?a/(s[m].reads/2)*100:a,m[0]==='M')+'<td>'+(num?a.toLocaleString():a.toFixed(2)+'%')+'</td><td>'+s[m].reads.toLocaleString()+'</td></tr>'}).join('');
 el('delta').textContent='动态首选下，记忆组减异实例组为 '+(s.M1[k]-s.D1[k]).toFixed(k==='useful'?0:2)+(k==='useful'?' 对。柱长按全部比较次数计算。':' 个百分点。');
}
metric('miou');
function slider(){
 let n=+el('slider').value;el('tau').textContent=n+'%';
 el('joint').innerHTML=Object.entries({v0:'原相机',fixed:'固定采样',loop:'动态采样',loop80:'选角前限制 80%',shown:'定位后按需补图',confirmed:'补图还须独立匹配'}).map(([k,label])=>{let a=data.series[k][n];return '<tr><td>'+label+'</td>'+bar(a/8.6,k==='shown')+'<td>'+a+' / 860</td><td>'+pct(a/860)+'</td></tr>'}).join('')
}
el('slider').oninput=slider;el('lo').onclick=()=>{el('slider').value=60;slider()};el('hi').onclick=()=>{el('slider').value=80;slider()};slider();
</script></html>'''

if __name__=="__main__":
    build()
