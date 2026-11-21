from pathlib import Path
import numpy as np,json,hashlib
D=Path(__file__).resolve().parent;ROOT=D.parents[1];rng=np.random.default_rng(2026112201)
p=D/'holdout-kpoints.json'
if p.exists():raise RuntimeError('Refuse replacing preregistered holdout points')
q=np.c_[rng.random((1000,2)),np.zeros(1000)];training=np.array([[i/16,j/16,0.] for i in range(16) for j in range(16)]);dev=np.array(json.loads((ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json').read_text()))
assert min(np.linalg.norm(q[:,None,:]-r[None,:,:],axis=2).min() for r in [training,dev])>1e-10
p.write_text(json.dumps(q.tolist(),indent=2)+'\n');(D/'holdout-registration.json').write_text(json.dumps(dict(seed=2026112201,number=1000,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),not_training_or_development=True,reference_bands_evaluated=False),indent=2)+'\n')
print('Registered1000 points; no reference evaluation')
