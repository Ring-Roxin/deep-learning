"""复算报告里的对照和判据敏感性。只用标准库，不更新参数。"""
import argparse, csv, json
from pathlib import Path
from statistics import mean, stdev


def analyze(out):
    d = json.loads((out/'summary.json').read_text(encoding='utf-8'))
    for split in ('test','hard'):
        print('\n',split,'(%, sample SD across seeds)')
        for k in d['rows'][0][split]['hits']:
            values=[100*r[split]['hits'][k]/r[split]['n'] for r in d['rows']]
            print(f'{k:10s} {mean(values):6.2f}  {stdev(values) if len(values)>1 else 0:.2f}')
        rows=[]
        for s in d['seeds']:
            with (out/str(s)/(split+'.csv')).open(encoding='utf-8') as f:
                rows.extend(csv.DictReader(f))
        print('Frozen predictions, %: front geometry fixed loop')
        for tau in (.40,.60,.80):
            print(tau, *(round(100*mean(float(r['vis'+r[k]])>=tau for r in rows),2)
                         for k in ('front','geometry','fixed','loop')))
        for k in ('front','fixed'):
            diff=[int(float(r['vis'+r['loop']])>=d['tau'])-int(float(r['vis'+r[k]])>=d['tau']) for r in rows]
            print('loop vs',k,'won',diff.count(1),'lost',diff.count(-1),'tied',diff.count(0))
    for mode in ('loop','fixed'):
        logs=[json.loads((out/str(s)/(mode+'.json')).read_text(encoding='utf-8'))['log']
              for s in d['seeds']]
        print(mode,'round, rescued, protected, pairs, non-front actions, accepted')
        for i,group in enumerate(zip(*logs),1):
            print(i,*(sum(l[key] for l in group)
                      for key in ('rescued','protected','pairs','changed_from_front','accepted')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',nargs='?',type=Path,default=Path('results'))
    analyze(p.parse_args().out)
