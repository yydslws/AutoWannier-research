"""In-plane band geometry in the point-orbital Lowdin embedding."""
import csv
import json
import os
from pathlib import Path
import h5py
import numpy as np
from scipy.linalg import eigh
from r2_core import AO, Model, capacity, val_kpoints
from tools.evaluation import read_complex

root = Path(os.environ["AW_DATA"])
old = root / "restart-e3"
step = 1e-4
def fourier(r, blocks, k):
    return (np.exp(2j*np.pi*k@r.T) @ blocks.reshape(len(r),-1)).reshape(len(k),*blocks.shape[1:])
def power(s, p):
    d,u = np.linalg.eigh(s)
    assert d.min()>0
    return (u * (d**p)[...,None,:]) @ u.conj().swapaxes(-1,-2)
def adj(u):
    return u.conj().swapaxes(-1,-2)
def geometry(e,u,n,iv):
    # Five consecutive evaluations per point, ordered center,+x,-x,+y,-y.
    u=u.reshape(-1,5,*u.shape[1:])[:,:,:,:n]
    e=e.reshape(-1,5,e.shape[-1])[:,0,:n]
    center=u[:,0]
    neighbor=u[:,1:]
    ov=(center[:,None].conj()*neighbor).sum(axis=2)
    neighbor=neighbor*np.exp(-1j*np.angle(ov))[:,:,None,:]
    dx=(neighbor[:,0]-neighbor[:,1])/(2*step)
    dy=(neighbor[:,2]-neighbor[:,3])/(2*step)
    deriv=[]
    for delta in (dx,dy):
        deriv.append(delta-center*(center.conj()*delta).sum(axis=1)[:,None,:])
    dx,dy=deriv
    berry=-2*(dx.conj()*dy).sum(axis=1).imag
    metric=(abs(dx)**2+abs(dy)**2).sum(axis=1)
    strength=sum(abs((center[:,:,iv].conj()*d[:,:,iv+1]).sum(axis=1))**2 for d in deriv)*(e[:,iv+1]-e[:,iv])**2
    return [e,berry,metric,strength]
def native_connection(ao):
    from e5_read_olppo import blocks
    raw=ao.pre.parent/"raw/openmx.scfout"
    if not raw.exists():
        return None
    pos, moments=blocks(raw)
    offsets=np.r_[0,np.cumsum(ao.counts)]
    result=np.zeros((2,*ao.s.shape),complex)
    for t,r in enumerate(ao.r):
        for a in range(len(pos)):
            for b in range(len(pos)):
                vals=moments.get((tuple(r),a,b))
                if vals is None:
                    continue
                i,j=slice(offsets[a],offsets[a+1]),slice(offsets[b],offsets[b+1])
                assert np.allclose(vals[0],ao.s[t,i,j])
                for axis in range(2):
                    result[axis,t,i,j]=1j*((ao.lat@r)[axis]*vals[0]-.529177210903*(pos[a,axis]*vals[0]+vals[axis+1]))
    return result

def main(material,shell):
    n,off,nw=capacity(material)
    src=root/"l7-dual-36mat-20261201/runs"/material
    base=src/"all_target"
    ao=AO(json.loads((src/"run.json").read_text())["inputs"])
    mesh=json.loads((base/"scdm_config.json").read_text())["kmesh"]
    model=Model(base,mesh=mesh)
    pos=np.repeat(np.loadtxt(ao.pre/"site_positions.dat").T,ao.counts,axis=0)
    row=next(x for x in csv.DictReader((old/"dev8_summary.csv").open()) if x["material"]==material and int(x["shell"])==shell)
    folder=next((old/"fits").glob(f"{material}-r2-{nw-n}-{shell}-4-{row['picked_seed']}-mu{float(row['picked_mu']):g}-sc1-K1000-active"))
    radius=json.loads((folder/"result.json").read_text())["radius_A"]
    keep=np.linalg.norm(model.r@ao.lat.T,axis=1)<=radius+1e-8
    with np.load(folder/"model.npz") as d:
        cr,c=d["r"],d["c"]
    with h5py.File(base/"W_AO.h5") as f:
        w=read_complex(f["W_AO"]).transpose(0,2,1)
    # Periodic trigonometric interpolation of stored AO coefficients.
    wr=np.array(np.meshgrid(*[np.fft.fftfreq(v)*v for v in mesh],indexing="ij")).reshape(3,-1).T
    wc=np.fft.fftn(w.reshape(*mesh,*w.shape[1:]),axes=(0,1,2)).reshape(w.shape)/len(w)
    # Assign each Wannier orbital to its dominant atom in the Lowdin basis.
    grid=np.array(np.meshgrid(*[np.arange(v)/v for v in mesh],indexing="ij")).reshape(3,-1).T
    pop=0
    for idx in np.array_split(np.arange(len(w)),24):
        pop=pop+(abs(power(fourier(ao.r,ao.s,grid[idx]),.5)@w[idx])**2).sum(axis=0)
    atom=np.add.reduceat(pop,np.r_[0,np.cumsum(ao.counts)[:-1]],axis=0).argmax(axis=0)
    tau=np.loadtxt(ao.pre/"site_positions.dat").T[atom]
    arms={}
    for arm in ("C1o","C1n"):
        path=root/"restart-e4/fits"/material/str(shell)/arm
        seed=json.loads((path/"comparison.json").read_text())["selected"]["seed"]
        with np.load(path/f"{seed}.npz") as f:
            arms[arm]=[f[t] for t in ("r","h","s")]
    points=val_kpoints()
    if material in ("MoS2","WS2"):
        nearby=np.random.default_rng(1206).normal(0,.015,(32,2))
        valleys=np.vstack([nearby+[1/3,2/3],-nearby-[1/3,2/3],nearby+1/3,-nearby-1/3])
        points=np.vstack([points,np.c_[valleys,np.zeros(len(valleys))]])
    shifts=np.linalg.solve(ao.B,(step*np.array([[0,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]])).T).T
    conn=native_connection(ao)
    sums={}
    iv=int((ao.bands([[.12,.25,0]])[0]<ao.ef).sum())-off-1
    for batch in np.array_split(points,int(np.ceil(len(points)/12))):
        k=(batch[:,None]+shifts).reshape(-1,3)
        h=fourier(ao.r,ao.h,k)
        s=fourier(ao.r,ao.s,k)
        sqrt=power(s,.5)
        inv=power(s,-.5)
        embed=np.exp(-1j*k@ao.B.T@pos.T)[:,:,None]
        rotations=[]
        if conn is not None:
            for axis in range(2):
                i=1+axis*2
                dl=(inv[i::5]-inv[i+1::5])/(2*step)
                z=inv[::5]@fourier(ao.r,conn[axis],batch)@inv[::5]+sqrt[::5]@dl
                rotations.append((z-adj(z))/2)
        def embed_frame(frame):
            if conn is None:
                return embed*frame
            frame=frame.copy()
            for axis in range(2):
                i=1+axis*2
                z=rotations[axis]
                frame[i::5]+=step*z@frame[i::5]
                frame[i+1::5]-=step*z@frame[i+1::5]
            return frame
        e,u=np.linalg.eigh(inv@h@inv)
        center_e=e[::5]
        gaps=np.diff(center_e,axis=1)
        edge=np.full((len(batch),1),np.inf)
        sep=np.minimum(np.c_[edge,gaps],np.c_[gaps,edge])[:,off:off+n]
        window=3.5 if material=="hBN" else 2.
        bandmask=(abs(center_e[:,off:off+n]-ao.ef)<=window)&(sep>=.05)
        ref=geometry(e[:,off:],embed_frame(u[:,:,off:]),n,iv)
        results={}
        v=fourier(cr,c,k)
        norm=power(adj(v)@s@v,-.5)
        frame=v@norm
        e,u=np.linalg.eigh(adj(frame)@h@frame)
        results["D1"]=geometry(e,embed_frame(sqrt@frame@u),n,iv)
        v=sqrt@fourier(wr,wc,k)
        v=v@power(adj(v)@v,-.5)
        e,u=np.linalg.eigh(fourier(model.r[keep],model.h[keep],k))
        results["B0"]=geometry(e,embed_frame(v@u),n,iv)
        for arm,(r,hr,sr) in arms.items():
            si=power(fourier(r,sr,k),-.5)
            e,u=np.linalg.eigh(si@fourier(r,hr,k)@si)
            results[arm]=geometry(e,np.exp(-1j*k@ao.B.T@tau.T)[:,:,None]*u,n,iv)
        for arm,obs in results.items():
            vals=[]
            for idx,(a,b) in enumerate(zip(obs,ref)):
                if idx in (1,2):
                    a,b=a[bandmask],b[bandmask]
                vals.extend([np.sum((a-b)**2),b.size if idx==0 else np.sum(b*b)])
            mask=abs(ref[0]-ao.ef)<=2
            vals.extend([np.sum((obs[0][mask]-ref[0][mask])**2),mask.sum()])
            sums[arm]=sums.get(arm,0)+np.array(vals)
    for arm,vals in sums.items():
        with np.errstate(divide="ignore",invalid="ignore"):
            ratios=np.sqrt(vals[::2]/vals[1::2])
        print(material,shell,arm,*ratios,flush=True)
if __name__=="__main__":
    for m in "MoS2 WS2 GaN InSe GaS hBN BP graphene".split():
        for shell in (1,2):
            main(m,shell)
