import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.evaluation import AO
d=Path(sys.argv[1])
ao=AO(d/'preprocessed')
labels,verts=(('ΓMKΓ',[[0,0,0],[.5,0,0],[1/3,1/3,0],[0,0,0]]) if d.name=='MoS74' else ('ΓXMRΓ',[[0,0,0],[.5,0,0],[.5,.5,0],[.5,.5,.5],[0,0,0]]))
q=np.concatenate([np.linspace(a,b,20,endpoint=False) for a,b in zip(verts,verts[1:])]+[np.array(verts[-1:])])
e=np.concatenate([ao.bands(x) for x in np.array_split(q,16)])-ao.ef
x=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0)@ao.B.T,axis=1))]
plt.plot(x,e,color='#245b82',lw=.5)
plt.xticks(x[::20],list(labels))
plt.ylim(-3,5)
plt.ylabel('Energy relative to Fermi level (eV)')
plt.tight_layout()
plt.savefig(d/'bands.png',dpi=200)
np.savez(d/'band-path.npz',k=q,energy_relative_Ef_eV=e)
