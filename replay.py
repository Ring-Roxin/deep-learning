"""把实验档案封装进独立 HTML。仅重新读取日志，不训练，不写入任何策略。"""
import json, csv
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def build(out):
    data = read(out/'summary.json')
    for row in data['rows']:
        folder = out/str(row['seed'])
        row['examples'] = read(folder/'examples.json')
        row['logs'] = read(folder/'loop.json')['log']
        # 每个视角的可见率均为 1/32 的整数倍。保存直方图便于离线更改判据。
        row['hist']={}
        for split in ('test','hard'):
            hist={k:[0]*33 for k in ['front','geometry','fixed','loop']}
            with (folder/(split+'.csv')).open(encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    for k,h in hist.items():
                        h[round(32*float(r['vis'+r[k]]))]+=1
            row['hist'][split]=hist
        with (folder/'loop_feedback.csv').open(encoding='utf-8') as f:
            # 每轮取一个有偏好的真实训练样本，供人逐行核查。
            pairs = [r for r in csv.DictReader(f) if r['preferred_or_minus1']!='-1']
            row['pairs'] = [next((r for r in pairs if int(r['round'])==t),None)
                            for t in range(1,data['rounds']+1)]
    template = Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
    (out/'replay.html').write_text(template.replace('/*DATA*/null',json.dumps(
        data,ensure_ascii=False,separators=(',',':'))),encoding='utf-8')


if __name__=='__main__':
    build(Path('results'))
