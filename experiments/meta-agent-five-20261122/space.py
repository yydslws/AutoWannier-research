"""Exactly five tunable fields, identical E/R joint legal space."""
import math
from common import np,proposal

def validate(p,r):
 if not isinstance(p,dict) or set(p)!={'extra','removed_shells','mu','sigma','frozen_bounds'}:raise ValueError('Return exactly extra, removed_shells, mu, sigma, frozen_bounds')
 s=r['space'];n=r['config']['common_target_count']
 if type(p['extra']) is not int or not 0<=p['extra']<=s['max_extra']:raise ValueError('Illegal extra capacity')
 removed=p['removed_shells']
 if not isinstance(removed,list) or any(type(k) is not str or k not in r['shells'] for k in removed) or len(removed)!=len(set(removed)):raise ValueError('Remove unique registered complete shells only')
 pool=sorted(i for k,ids in r['shells'].items() if k not in removed for i in ids)
 if len(pool)<n+p['extra']:raise ValueError('AO pool smaller than num_wann')
 def number(x,b,name):
  if type(x) not in (int,float) or not math.isfinite(x) or not b[0]<=x<=b[1]:raise ValueError(name+' outside registered range')
 number(p['mu'],s['mu'],'mu');number(p['sigma'],s['sigma'],'sigma')
 if not isinstance(p['frozen_bounds'],list) or len(p['frozen_bounds'])!=2:raise ValueError('Two frozen bounds required')
 number(p['frozen_bounds'][0],s['frozen_lower'],'frozen lower');number(p['frozen_bounds'][1],s['frozen_upper'],'frozen upper')
 return dict(r['config'],num_wann=n+p['extra'],scdm_column_pool=pool,target_orbitals=pool,scdm_mu=p['mu'],scdm_sigma=p['sigma'],scdm_frozen_bounds=p['frozen_bounds'],scdm_entanglement='erfc',spread_form='log')

def sample(r,rng):
 s=r['space'];n=r['config']['common_target_count'];extra=int(rng.integers(0,s['max_extra']+1));keys=list(r['shells']);draws=0
 while True:
  draws+=1
  removed=[k for k,keep in zip(keys,rng.integers(0,2,len(keys))) if not keep]
  if sum(len(ids) for k,ids in r['shells'].items() if k not in removed)>=n+extra:break
  if draws>100000:raise RuntimeError('Structural random sampling failed')
 p=dict(extra=extra,removed_shells=removed,mu=float(rng.uniform(*s['mu'])),sigma=float(np.exp(rng.uniform(*np.log(s['sigma'])))),frozen_bounds=[float(rng.uniform(*s['frozen_lower'])),float(rng.uniform(*s['frozen_upper']))])
 validate(p,r)
 return p,draws
