from pathlib import Path
import os,sys,json,hashlib,time,subprocess,select,itertools
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
BASE=Path(os.environ['AW_DATA'])/'final-validation-20261123'
OLD=['ZrS2','MoTe2','MoS2','SnSe2','GaS','hBN','HfS2','SnS2','WSe2','ZrSe2','InSe','GaSe']
NEW=['MoSe2','HfSe2','GaTe','PtSe2'];MATERIALS=OLD+NEW
SEARCH_SEED=2026111921
SEEDS=[2026112211,2026112212,2026112213,2026112314]
SWITCH='scdm_frozen_allow_rank_deficient_alignment'
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model

def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def object_sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def metrics(ref,pred,ef):
 if ref.shape!=pred.shape or not np.isfinite(pred).all():raise ValueError('Invalid prediction')
 d=1000*(pred-ref);near=abs(ref-ef)<=2
 def stat(x):return None if not x.size else dict(RMS_meV=float(np.sqrt(np.mean(x*x))),max_meV=float(np.max(abs(x))))
 return dict(all_target=stat(d),Ef_pm2=stat(d[near]),outside_Ef_pm2=stat(d[~near]),per_band_RMS_meV=np.sqrt(np.mean(d*d,axis=0)).tolist())
def valid(r):return not r.get('failed',True) and np.isfinite(r.get('Omega',float('nan')))
def choose_error(rows,metric):
 eligible=[(i,r) for i,r in enumerate(rows) if valid(r) and r['development'][metric] is not None]
 return None if not eligible else min(eligible,key=lambda x:(x[1]['development'][metric]['RMS_meV'],x[0]))[0]
def choose_omega(rows):
 ids=[i for i,r in enumerate(rows) if valid(r)]
 return None if not ids else min(ids,key=lambda i:(rows[i]['Omega'],i))
