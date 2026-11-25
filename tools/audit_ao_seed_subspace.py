"""Independently reconstruct an AO seed's polar projection from the final fixed subspace."""
from pathlib import Path
import numpy as np
import h5py
from tools.evaluation import AO,read_complex
from tools.ao_bloch_seed import grid

def audit(pre,folder):
    folder=Path(folder)
    import json
    cfg=json.loads((folder/'config.json').read_text());n=cfg['kmesh'][0]
    with h5py.File(folder/'model/W_AO.h5') as f:w=read_complex(f['W_AO']).transpose(0,2,1)
    with h5py.File(cfg['mlwf_initial_ao_file']) as f:seed=read_complex(f['W_AO_initial']).transpose(0,2,1)
    ao=AO(pre);q=grid(n);s=np.einsum('kr,rij->kij',np.exp(2j*np.pi*q@ao.r.T),ao.s)
    sig=[];res=[];orth=[]
    for a,b,sk in zip(w,seed,s):
        sk=(sk+sk.conj().T)/2
        ov=a.conj().T@sk@b;left,sv,right=np.linalg.svd(ov,full_matrices=False);init=a@left@right
        sig.append(float(min(sv)));res.append(float(np.linalg.norm(init-b)/np.linalg.norm(b)));orth.append(float(np.linalg.norm(init.conj().T@sk@init-np.eye(init.shape[1]))))
    assert min(sig)>1e-10 and max(orth)<1e-8
    return dict(minimum_projected_singular=min(sig),max_relative_AO_residual=max(res),max_S_orthonormality_error=max(orth),reconstructed_from_final_fixed_subspace=True)
