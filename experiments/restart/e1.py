"""Small-cell E1. Freeze all development fits before opening the fresh holdout."""
import itertools
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from tools.evaluation import AO, Model, read_complex, truncation_cost
from workflow.selection import metrics, dump
from iwf import iwf, lowdin


def matrices(ao, k):
    phase = np.exp(2j*np.pi*k@ao.r.T)
    def transform(blocks):
        a = (phase @ blocks.reshape(len(blocks), -1)).reshape((-1, *blocks.shape[1:]))
        return (a + a.conj().transpose(0, 2, 1))/2
    return transform(ao.h), transform(ao.s)


def ritz(h, s, c):
    adj = c.conj().T
    return eigh(adj@h@c, adj@s@c)


def support(ao, centers, shell):
    pos = np.loadtxt(ao.pre/'site_positions.dat').T
    sites = np.repeat(pos, ao.counts, axis=0)
    translations = np.array(list(itertools.product(range(-3,4), range(-3,4), [0])))
    distance = np.linalg.norm((-translations@ao.lat.T)[:,None,None,:] + sites[None,:,None,:]
                              - sites[centers][None,None,:,:], axis=-1).round(6)
    cutoff = [np.unique(d)[shell] for d in distance.transpose(2,0,1)]
    mask = distance <= np.asarray(cutoff)
    used = mask.any(axis=(1,2))
    return translations[used], mask[used], distance[used]


class Fit:
    def __init__(self, ao, centers, shell, k, h, s, target):
        self.r, self.mask, self.d = support(ao, centers, shell)
        self.h, self.s, self.target = h, s, target
        self.phase = np.exp(2j*np.pi*k@self.r.T)
        self.grams = []
        overlap = {tuple(r): v for r,v in zip(ao.r,ao.s)}
        for mask in self.mask.transpose(2,0,1):
            r, a = np.where(mask)
            gram = np.zeros((len(r),len(r)))
            for i in range(len(r)):
                for j in range(len(r)):
                    block = overlap.get(tuple(self.r[r[i]]-self.r[r[j]]))
                    if block is not None:
                        gram[i,j] = block[a[i],a[j]].real
            # For real coefficients the symmetric part defines the norm.
            self.grams.append((gram+gram.T)/2)

    def normalized(self,x):
        raw = np.zeros(self.mask.shape)
        raw[self.mask] = x
        out = raw.copy()
        norms = []
        for j,g in enumerate(self.grams):
            mask = self.mask[:,:,j]
            vec = raw[:,:,j][mask]
            norm = np.sqrt(vec@g@vec)
            if not norm > 1e-12:
                raise ValueError("Zero initial orbital")
            out[:,:,j][mask] = vec/norm
            norms.append(norm)
        return out,norms

    def solve(self,initial,steps,spread=0.,group=0.):
        def loss(x):
            c,norms = self.normalized(x)
            ck = np.einsum('kr,raj->kaj',self.phase,c)
            gradients = []
            total = 0.
            minimum = np.inf
            worst = None
            for i,(h,s,w,ref) in enumerate(zip(self.h,self.s,ck,self.target)):
                e,v = ritz(h,s,w)
                n = len(ref)
                diff = e[:n]-ref
                total += np.mean(diff**2)/len(ck)
                q = w@v[:,:n]
                gradients.append(((h@q-(s@q)*e[:n])*diff)@v[:,:n].conj().T*(2/n/len(ck)))
                eig, u = eigh(w.conj().T@s@w,subset_by_index=[0,0])
                if eig[0]<minimum:
                    minimum,worst = eig[0],(i,s@w@u@u.conj().T)
            total -= 1e-5*np.log(minimum)
            i,b = worst
            gradients[i] -= 1e-5*b/minimum
            grad = 2*np.einsum('kr,kaj->raj',self.phase.conj(),gradients).real
            total += spread*np.sum((self.d*c)**2)
            grad += 2*spread*self.d**2*c
            for j,g in enumerate(self.grams):
                mask = self.mask[:,:,j]
                vec = c[:,:,j][mask]
                if group:
                    for radius in np.unique(self.d[:,:,j][mask]):
                        active = mask & (self.d[:,:,j]==radius)
                        size = np.linalg.norm(c[:,:,j][active])
                        total += group*size
                        if size:
                            grad[:,:,j][active] += group*c[:,:,j][active]/size
                local = grad[:,:,j][mask]
                grad[:,:,j][mask] = (local-(g@vec)*(local@vec))/norms[j]
            return total,grad[self.mask]
        result = minimize(loss,initial[self.mask],jac=True,method='L-BFGS-B',
                          options=dict(maxiter=steps,maxls=15))
        return self.normalized(result.x)[0],float(result.fun),result.message


def run(name,arm):
    start = time.monotonic()
    data = Path(os.environ['AW_DATA'])
    src = data/'l7-dual-36mat-20261201/runs'/name
    ext = data/'external-baselines-20261201/runs'/name/'vitale/model'
    meta = json.loads((src/'run.json').read_text())
    ao = AO(meta['inputs'])
    offset,n = meta['target_offset'],meta['target_count']
    indices = []
    atoms = []
    for atom,ls in enumerate(ao.types):
        base = sum(ao.counts[:atom])
        seen = set()
        for l in ls:
            if l in (0,1) and l not in seen:
                indices.extend(range(base,base+2*l+1))
                atoms.extend([atom]*(2*l+1))
            seen.add(l)
            base += 2*l+1
    assert n==len(indices) and not ao.spinful
    out = Path(os.environ['PBS_JOBID'])/name/arm
    out.mkdir(parents=True)
    mesh = tuple(json.loads((ext/'scdm_config.json').read_text())['kmesh'])
    grid = np.array(list(itertools.product(*(np.arange(i)/i for i in mesh))))
    dev = np.random.default_rng(60411).random((24,3))
    dev[:,2]=0
    hd,sd = matrices(ao,dev)
    truth = np.array([eigh(h,s,eigvals_only=True)[offset:offset+n] for h,s in zip(hd,sd)])
    # Test coordinates are generated only after this arm freezes its fits.
    configs = []
    if arm in ('B0','B2'):
        folder = src/'all_target' if arm=='B0' else ext
        cfg = json.loads((folder/'scdm_config.json').read_text())
        baseline = Model(folder,mesh=cfg['kmesh'])
    else:
        hg,sg = matrices(ao,grid)
        if arm=='V4':
            with h5py.File(ext/'W_AO.h5') as f:
                initial = read_complex(f['W_AO']).transpose(0,2,1)
            centers = np.argmax(abs(initial.mean(axis=0)),axis=0)
        else:
            initial = np.array([iwf(h,s,indices)[0] for h,s in zip(hg,sg)])
            centers = np.array(indices)
        if arm=='B1':
            hk = initial.conj().transpose(0,2,1)@hg@initial
            with h5py.File(out/'H_k_wann.h5','w') as f:
                f['H_k_wann']=hk.transpose(0,2,1)
            baseline = Model(out,mesh=mesh)
        else:
            if arm=='V3b':
                extra = [i for i in range(initial.shape[1]) if i not in centers][:2]
                extra_basis = np.eye(initial.shape[1])[:,extra]
                initial = np.concatenate([initial,np.broadcast_to(extra_basis,(len(grid),*extra_basis.shape))],axis=2)
                centers = np.r_[centers,extra]
            shells = [0,1,2] if arm=='V1' else [1]
            for shell in shells:
                fit = Fit(ao,centers,shell,dev,hd,sd,truth)
                seed = np.einsum('kr,kaj->raj',np.exp(-2j*np.pi*grid@fit.r.T),initial).real/len(grid)
                if arm=='V3b':
                    keep = centers.copy()
                    c,value,msg = fit.solve(seed,12)
                    curve = []
                    while True:
                        curve.append((fit.r,c,value,keep.tolist()))
                        if len(keep)==n:
                            break
                        candidates = []
                        for drop in range(len(keep)):
                            retained = np.arange(len(keep))!=drop
                            sub = Fit(ao,keep[retained],shell,dev,hd,sd,truth)
                            lookup = {tuple(r):x for r,x in zip(fit.r,c[:,:,retained])}
                            warm = np.array([lookup[tuple(r)] for r in sub.r])
                            cc,v,_ = sub.solve(warm,5)
                            candidates.append((v,sub,cc,keep[retained]))
                        value,fit,c,keep = min(candidates,key=lambda item:item[0])
                    a = np.array([v for _,_,v,_ in curve])
                    # Distance below endpoint chord on normalized loss and count axes.
                    y = (a-a[0])/max(abs(a[-1]-a[0]),1e-15)
                    knee = int(np.argmax(np.linspace(0,1,len(y))-y))
                    for j,(r,c,v,ids) in enumerate(curve):
                        configs.append((r,c,dict(loss=v,retained=ids,knee=j==knee)))
                else:
                    penalties = [0.,1e-4,1e-3] if arm=='V2' else [0.]
                    for p in penalties:
                        c,v,msg = fit.solve(seed,35,spread=p,group=1e-3 if arm=='V3a' else 0.)
                        info = dict(shell=shell,spread=p,loss=v,termination=str(msg))
                        if arm=='V3a':
                            # Evaluate exact group deletions against the same penalized objective.
                            for col in range(c.shape[-1]):
                                for radius in sorted(np.unique(fit.d[:,:,col][fit.mask[:,:,col]]), reverse=True):
                                    if radius==0:
                                        continue
                                    trial = c.copy()
                                    trial[:,:,col][fit.d[:,:,col]==radius] = 0
                                    trial,_ = fit.normalized(trial[fit.mask])
                                    cw = np.einsum('kr,raj->kaj',fit.phase,trial)
                                    spectrum = np.array([ritz(h,s,w)[0][:n] for h,s,w in zip(hd,sd,cw)])
                                    minimum = min(np.linalg.eigvalsh(w.conj().T@s@w)[0] for w,s in zip(cw,sd))
                                    groups = sum(np.linalg.norm(trial[:,:,q][fit.d[:,:,q]==d])
                                                 for q in range(n) for d in np.unique(fit.d[:,:,q][fit.mask[:,:,q]]))
                                    v_trial = np.mean((spectrum-truth)**2)-1e-5*np.log(minimum)+1e-3*groups
                                    if v_trial<=v:
                                        c,v = trial,float(v_trial)
                            info.update(loss=v,radii_A=[float(fit.d[:,:,q][c[:,:,q]!=0].max()) for q in range(n)])
                        configs.append((fit.r,c,info))
    test = np.random.default_rng(6041201).random((256,3))
    test[:,2]=0
    ht,st = matrices(ao,test)
    reference = np.array([eigh(h,s,eigvals_only=True)[offset:offset+n] for h,s in zip(ht,st)])
    rows = []
    if arm in ('B0','B1','B2'):
        rows.append(dict(metrics=metrics(reference,baseline.bands(test)[:,:n],ao.ef),
                         N_w=baseline.h.shape[-1],max_R_A=float(np.max(np.linalg.norm(baseline.r@ao.lat.T,axis=1)))))
    for j,(r,c,row) in enumerate(configs):
        def frame(k):
            return np.einsum('kr,raj->kaj',np.exp(2j*np.pi*k@r.T),c)
        wt = frame(test)
        pred = np.array([ritz(h,s,w)[0][:n] for h,s,w in zip(ht,st,wt)])
        row.update(metrics=metrics(reference,pred,ao.ef),N_w=c.shape[-1])
        np.savez(out/f'frame-{j}.npz',r=r,c=c)
        # Accumulate exact projected hopping blocks in the cell-translation convention.
        hr = {}
        for i,ci in zip(r,c):
            for l,cl in zip(r,c):
                for t,block in zip(ao.r,ci.T@ao.h@cl):
                    key = tuple(t+l-i)
                    hr[key] = hr.get(key,0)+block
        row['max_R_A'] = max(float(np.linalg.norm(ao.lat@t)) for t,b in hr.items() if abs(b).max()>1e-10)
        if arm=='V5':
            def orth_h(h,s,w):
                z = w@lowdin(w.conj().T@s@w)
                return z.conj().T@h@z
            exact = np.array([np.linalg.eigvalsh(orth_h(h,s,w)) for h,s,w in zip(ht,st,wt)])
            row['same_k_max_eV'] = float(np.max(abs(exact[:,:n]-pred)))
            if row['same_k_max_eV']>1e-7:
                raise ArithmeticError(row['same_k_max_eV'])
            hk = np.array([orth_h(h,s,w) for h,s,w in zip(hg,sg,frame(grid))])
            with h5py.File(out/'H_k_wann.h5','w') as f:
                f['H_k_wann']=hk.transpose(0,2,1)
            model = Model(out,mesh=mesh)
            row['orthogonal_truncation']=truncation_cost(model.r,model.h,test,reference,lattice=ao.lat.T)
        rows.append(row)
    dump(out/'result.json',dict(material=name,arm=arm,rows=rows,seconds=time.monotonic()-start))


if __name__=='__main__':
    run(*sys.argv[1:])
