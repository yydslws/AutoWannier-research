from pathlib import Path
import os,sys,json,hashlib,time,subprocess,select
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
BASE=Path(os.environ['AW_DATA'])/'frozen-alignment-repair-20261123'
MATERIALS=['hBN','HfS2','SnS2','GaS','WSe2']
SEEDS=[2026112211,2026112212,2026112213,2026112314,2026112315,2026112316,2026112317,2026112318]
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import Model
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics

def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def config_sha(c):return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
