"""Fourier-transform AO Wannier coefficients, then form Bloch sums on a new mesh."""
import itertools
from pathlib import Path
import h5py
import numpy as np
from tools.evaluation import read_complex, normalize_mesh

def grid(n):
    nx,ny,nz=normalize_mesh(n)
    return np.array(list(itertools.product(np.arange(nx)/nx,np.arange(ny)/ny,np.arange(nz)/nz)))

def real_space(w,n):
    nx,ny,nz=normalize_mesh(n);nk=nx*ny*nz;dims=(nx,ny,nz)
    assert w.ndim==3 and w.shape[0]==nk
    q=grid(dims);r=np.array(list(itertools.product(np.arange(nx)-nx//2,np.arange(ny)-ny//2,np.arange(nz)-nz//2)))
    wr=np.einsum('rk,kaj->raj',np.exp(-2j*np.pi*r@q.T)/nk,w)
    images=[];coeff=[]
    for rv,v in zip(r,wr):
        # Split even-mesh Nyquist boundaries symmetrically, as in spectral evaluation.
        rr=list(itertools.product(*[[-x,x] if dims[d]>1 and dims[d]%2==0 and x==-dims[d]//2 else [x] for d,x in enumerate(rv)]))
        images.extend(rr);coeff.extend([v/len(rr)]*len(rr))
    return np.array(images),np.array(coeff)

def bloch(r,wr,q):
    return np.einsum('kr,raj->kaj',np.exp(2j*np.pi*np.array(q)@r.T),wr)

def prepare(source,out,n,source_mesh=16):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    src_dims=normalize_mesh(source_mesh);tgt_dims=normalize_mesh(n)
    with h5py.File(Path(source)/'W_AO.h5') as f:w=read_complex(f['W_AO']).transpose(0,2,1)
    r,wr=real_space(w,src_dims);delta=float(np.max(abs(bloch(r,wr,grid(src_dims))-w)));assert delta<1e-10
    np.savez_compressed(out/'wannier-AO-real-space.npz',R=r,W_R=wr)
    q=grid(tgt_dims);seed=bloch(r,wr,q)
    # h5py axes are reversed by HDF5.jl: write (k, wannier, AO).
    dest=out/'initial-AO.h5'
    with h5py.File(dest,'w') as f:f['W_AO_initial']=seed.transpose(0,2,1)
    return dest,dict(source_training_reconstruction_max=delta,source_mesh=list(src_dims) if not isinstance(source_mesh,(int,np.integer)) else int(source_mesh),target_mesh=list(tgt_dims) if not isinstance(n,(int,np.integer)) else int(n),real_space_terms=len(r),convention='W(k)=sum_R exp(+2pi i k.R) W(R); AO coefficient cell convention; symmetric Nyquist splitting')
