"""Run from numeric RGB-D records. Full visual extraction is in extract.py."""
import os, json
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from experiment import read_records, run, write, SEEDS, NROUND
from reproduce import audit, intervals, gradient_check
from audit import main as sensitivity
from control import main as controls
from verify10 import main as verify
from robustness import main as stress

def main():
    if not __debug__: raise RuntimeError('Run without -O')
    os.chdir(Path(__file__).resolve().parent)
    if not Path('frozen.json.gz').exists() or not Path('reference_visibility.json').exists() or not Path('reference_metrics.json').exists():
        raise SystemExit('The offline package supplies the cache and two reference files. For a fresh checkout use run.cmd or the full pipeline in README.md.')
    rec=read_records('frozen.json.gz')
    assert len(rec)==154 and [s['name'] for s in rec]==json.loads(Path('frames.json').read_text())
    gradient_check()
    m,q,h=run(rec)
    write('results',(m,q,h))
    audit(rec,m,q,h)
    intervals(q)
    Path('weights.json').write_text(json.dumps(h['11-0-loop']['weights'][-1]))
    ab=run(rec,kind='geometry')
    write('geom',ab)
    audit(rec,*ab)
    # Retention is used only to evaluate completed runs.
    ref=json.loads(Path('reference_visibility.json').read_text())
    assert ref['order']==[[x['frame'],x['qid']] for x in q['info']]
    table=np.array(ref['per_view'])
    rates={}
    for key in ('original','loop','fixed','noise','vote','ungated','max_clip','random'):
        vv=np.array([v[key] for v in q['decisions'].values()])
        ix=np.arange(len(table))
        observed=table[ix,vv]
        localized=np.array(q['iou'])[ix,vv]>=.25
        rates[key]={'mean_retention':float(100*observed.mean())}
        for t in (60,80):
            visible=observed>=t/100
            rates[key]['retained_'+str(t)]=float(100*visible.mean())
            rates[key]['joint_'+str(t)]=float(100*(visible & localized).mean())
    Path('results/visibility.json').write_text(json.dumps(dict(per_view=ref['per_view'],rates=rates)))
    sensitivity()
    controls()
    verify()
    stress()
    ref=json.loads(Path('reference_metrics.json').read_text())
    for key,stats in ref.items():
        for field,val in stats.items():
            if abs(m['summary'][key][field]-val)>1e-4:
                raise RuntimeError(f'{key} {field} mismatch. Inspect local versions and outputs.')
    print('PASS all reference metrics,',len(SEEDS),'seeds,',NROUND,'rounds. Read results/audit10.json.')

if __name__=='__main__':
    main()
