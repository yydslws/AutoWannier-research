import ast,csv,json,sys
from pathlib import Path
import numpy as np
from tools.evaluation import AO
from tools.external_baselines import energy_zero
from workflow.selection import load,dump

r=Path(__file__).resolve().parent
base=r.parents[2]
two=base/'l7-dual-36mat-20261201'
bulk=base/'bulk-literature-20261201/wannier-sample'
def scorer(path):
    tree=ast.parse(path.read_text())
    tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.Import,ast.ImportFrom))]
    scope={'__file__':str(path)}
    exec(compile(tree,str(path),'exec'),scope)
    return scope
score=scorer(bulk/'score.py')['score']
eta={x['material']:x['all_target'] for x in load(base/'l7-dual-36mat-20261201-eta/eta.json')['materials']}
old2={x['material']:x for x in csv.DictReader((two/'comparison.csv').open())}
old3={x['material']:x['ours'] for x in load(bulk/'holdout.json')['materials']}
sample=set('W InP AsB InPd CaO bulk-PtS2 BP MgCl2 GaS GaSe GaTe MoS2 hBN graphene Nb2CO2 Sb2S3'.split())
rows=[]
for b,reg in [(two,'materials.json'),(bulk,'registry.json')]:
    registry=load(b/reg)
    points=scorer(b/'score.py')['points']
    for i,(m,e) in enumerate(registry['materials'].items()):
        out=r/('bulk-PtS2' if b==bulk and m=='PtS2' else m)
        if out.name not in sample:
            continue
        row={'material':m,'set':'bulk' if b==bulk else '2D'}
        rows.append(row)
        try:
            result=load(out/'result.json')
            rec=result['selected']['all_target']['receipt']
            cfg=load(Path(rec['output'])/'config.json')
            dev=np.asarray(load(e['dev_kpoints']))
            args=(registry['holdout_seed_base']+i,dev)
            q=points(*args,(e['kmesh'],e['coarse_kmesh'])) if b==bulk else points(*args)
            ao=AO(Path(e['inputs']))
            full=ao.bands(q)
            info=load(out/'run.json')
            n,o=info['target_count'],info['target_offset']
            new=score(out/'all_target',cfg['kmesh'],q,full[:,o:o+n],n,ao,energy_zero(full,ao.ef)[0])
            if b==bulk:
                old=old3[m].copy()
                old['seconds']=load(b/'ours'/m/'complete.json')['seconds']
            else:
                x=old2[m]
                old=dict(RMS_meV=float(x['l7_all']),Ef_pm2_RMS_meV=float(x['l7_ef']) if x['l7_ef'] else None,
                         eta2_meV=eta[m]['eta2'],eta2max_meV=eta[m]['eta2max'],num_wann=int(x['l7_nw']),
                         seconds=load(b/'complete'/f'{m}.json')['seconds'])
            new.update(num_wann=cfg['num_wann'],seconds=result['total_seconds'])
            row.update(rule=rec['rule'],start=rec['source'])
            for k in ('RMS_meV','Ef_pm2_RMS_meV','eta2_meV','eta2max_meV','num_wann','seconds'):
                v,w=new[k],old[k]
                row.update({k:v,'old_'+k:w,'delta_'+k:v-w if v is not None and w is not None else None,
                            'ratio_'+k:v/w if v is not None and w else None})
            dump(out/'holdout-r16.json',row)
        except Exception as exc:
            row['error']=repr(exc)
with (r/'comparison.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows(rows)
sys.exit(int(any('error' in x for x in rows)))
