import sys,json,hashlib
from pathlib import Path
import numpy as np,scipy.linalg as la
D=Path(__file__).resolve().parent;ROOT=D/'code';sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
reg=json.loads((D/'registration.json').read_text());qfile=ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json';q=np.array(json.loads(qfile.read_text()));rows=[];details={};manifest={}
# Explicit numerical-basis classification: first radial in valence s/p/d is primary;
# transition-metal s radial 2 is physical 5s, radial 1 is semicore 4s.
def classify(key):
 z,l,r=[int(x[1:]) for x in key.split('-')]
 if z in [40,42]:return (r>1 and not(l==0 and r==2)) or (l==1 and r>=2)
 return r>1 or (z in [16,34] and l==2)
for m,meta in reg['materials'].items():
 ao=AO(meta['inputs']);cfg=meta['grids']['12']['A'];o,n=cfg['common_target_offset'],cfg['common_target_count'];ref=ao.bands(q)[:,o:o+n];shells=meta['shells'];chosen=[key for key in shells if classify(key)];ids=np.array(sorted({i-1 for key in chosen for i in shells[key]}));weights=[];by_shell={s:[] for s in shells}
 for k in q:
  ph=np.exp(2j*np.pi*ao.r@k);h=np.einsum('r,rij->ij',ph,ao.h);s=np.einsum('r,rij->ij',ph,ao.s);s=(s+s.conj().T)/2;_,c=la.eigh((h+h.conj().T)/2,s);sv,su=la.eigh(s);low=(su*np.sqrt(sv))@su.conj().T@c;w=abs(low[:,o+n-3:o+n])**2;weights.append(w[ids].sum(axis=0))
  for sh,ii in shells.items():by_shell[sh].append(w[np.array(ii)-1].sum(axis=0))
 projection=float(np.mean(weights));per_band=np.mean(weights,axis=0).tolist();details[m]=dict(classified_shells=chosen,classification_all={s:classify(s) for s in shells},top3_reference_raw_bands=[o+n-2,o+n-1,o+n],projection_fraction=projection,projection_per_band=per_band,reference_shell_projection={s:np.mean(w,axis=0).tolist() for s,w in by_shell.items()},source='reference AO states on 224 development points; equal average over k and highest 3 fixed target bands; Lowdin weights')
 for mesh in [12,16]:
  for seed in reg['seeds']:
   out=D.parent/'auto-rule-dev-20261120/runs'/m/str(mesh)/'A'/str(seed)
   for f in ['config.json','H_k_wann.h5','disentangle-report.json','receipt.json']:manifest[str(out/f)]=hashlib.sha256((out/f).read_bytes()).hexdigest()
   receipt=json.loads((out/'receipt.json').read_text());assert not receipt['failed'];pred=Model(out,mesh=mesh).bands(q)[:,:n];delta=pred-ref;sse=(delta**2).sum(axis=0);ratio=float(sse[-3:].sum()/sse.sum());old=np.array(receipt['metrics']['per_band_RMS_meV']);assert np.allclose(np.sqrt(np.mean(delta**2,axis=0))*1000,old,atol=1e-8)
   rows.append(dict(material=m,mesh=mesh,seed=seed,converged=receipt['converged'],gradient=receipt['gradient'],top3_SSE_fraction=ratio,top3_reference_polarization_added_fraction=projection,top3_per_band_RMS_meV=old[-3:].tolist()))
for p,h in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
dump(D/'A-metrics.json',dict(rows=rows,projection=details,source_endpoint_sha256=manifest,no_reoptimization=True,error_fraction_definition='sum squared errors in highest 3 fixed target bands / sum squared errors in all targets over all 224 points; no sum of RMS',classification_definition='Additional radial r>1, except transition metal physical 5s r2; chalcogen S/Se d r1 polarization; Te d r1 and Ga/Sn d r1 semicore excluded from polarization. Exact selected shell list provided. Classification is numerical basis function category, not unique atomic principal quantum number.'))
print('A metrics',len(rows),flush=True)
