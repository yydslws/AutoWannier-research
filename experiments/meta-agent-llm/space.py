"""Shared E/B physical space. Validation rejects proposals, never repairs them."""
import json,math
from common import *
def limits(m,ready):
 r=registration(m);b=r['config'];n=b['common_target_count'];ef=b['fermi_level'];L=ready['L'];U=ready['U'];W=U-L
 return dict(shells=r['shells'],full_band_count=ready['full_band_count'],common_target_offset=b['common_target_offset'],common_target_count=n,exclude_options=[0,4] if m=='ZrS2' else [0,2,12],extra_capacity=[0,12],mu=[min(ef-40,L-W),max(ef+20,U+W)],sigma=[.05,max(20.,2*W)],frozen_lower=[-12.,-.1],frozen_upper=[.1,12.],weight_functions=['erfc','gaussian','mixture'],weight_mix=[0.,1.])
def proposal_from_config(c,space):
 pool=set(c['scdm_column_pool'])
 return dict(num_wann=c['num_wann'],shells=[k for k,v in space['shells'].items() if set(v)<=pool],exclude_bands=c['scdm_exclude_bands'],mu=c['scdm_mu'],sigma=c['scdm_sigma'],frozen_bounds=c['scdm_frozen_bounds'],weight_function=c['scdm_entanglement'],weight_mix=c.get('scdm_weight_mix',.5))
def validate(proposal,base,space,steps,seconds):
 expected={'num_wann','shells','exclude_bands','mu','sigma','frozen_bounds','weight_function','weight_mix'}
 if set(proposal)!=expected:raise ValueError('Config fields must be exactly '+','.join(sorted(expected)))
 if type(proposal['num_wann']) is not int or type(proposal['exclude_bands']) is not int:raise ValueError('Dimensions and exclusion count must be integers')
 ex=proposal['exclude_bands'];nw=proposal['num_wann'];p=space['common_target_offset']-ex;n0=space['common_target_count']
 if ex not in space['exclude_options']:raise ValueError('Exclude only registered complete semicore blocks')
 shells=proposal['shells']
 if not isinstance(shells,list) or not shells or any(not isinstance(k,str) or k not in space['shells'] for k in shells) or len(shells)!=len(set(shells)):raise ValueError('Select unique complete existing AO shells')
 pool=sorted(i for k in shells for i in space['shells'][k])
 if not n0+p<=nw<=min(n0+p+12,space['full_band_count']-ex,len(pool)):raise ValueError('num_wann must cover common target + all included semicore bands and fit manifold/pool; at most 12 extra')
 def number(v,lo,hi,name):
  if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError(name+' outside registered finite bounds')
 number(proposal['mu'],*space['mu'],'mu');number(proposal['sigma'],*space['sigma'],'sigma')
 number(proposal['weight_mix'],0,1,'weight_mix')
 bounds=proposal['frozen_bounds']
 if not isinstance(bounds,list) or len(bounds)!=2:raise ValueError('Two relative frozen bounds required')
 number(bounds[0],*space['frozen_lower'],'frozen lower');number(bounds[1],*space['frozen_upper'],'frozen upper')
 if proposal['weight_function'] not in space['weight_functions']:raise ValueError('Unsupported weight function')
 cfg=dict(base,num_wann=nw,scdm_exclude_bands=ex,semicore_min_bands=ex,target_orbitals=pool,scdm_column_pool=pool,scdm_frozen_bounds=bounds,scdm_mu=proposal['mu'],scdm_sigma=proposal['sigma'],scdm_entanglement=proposal['weight_function'],scdm_weight_mix=proposal['weight_mix'])
 return short_config(cfg,steps,seconds)
def decode(vector,base,space,steps,seconds):
 """Mixed-variable DE: rounding categorical/integer, shell bits at 0.5."""
 x=np.clip(vector,0,1);keys=list(space['shells']);shells=[k for k,v in zip(keys,x[8:]) if v>=.5]
 ex=space['exclude_options'][min(int(x[1]*len(space['exclude_options'])),len(space['exclude_options'])-1)]
 n0=space['common_target_count'];p=space['common_target_offset']-ex
 interp=lambda i,b:float(b[0]+x[i]*(b[1]-b[0]))
 proposal=dict(num_wann=n0+p+min(12,int(x[0]*13)),shells=shells,exclude_bands=ex,mu=interp(2,space['mu']),sigma=interp(3,space['sigma']),frozen_bounds=[interp(4,space['frozen_lower']),interp(5,space['frozen_upper'])],weight_function=space['weight_functions'][min(2,int(x[6]*3))],weight_mix=float(x[7]))
 return validate(proposal,base,space,steps,seconds)
def encode(c,space):
 p=proposal_from_config(c,space);keys=list(space['shells']);n0=space['common_target_count'];prefix=space['common_target_offset']-p['exclude_bands']
 inv=lambda v,b:(v-b[0])/(b[1]-b[0])
 return np.array([(p['num_wann']-n0-prefix+.5)/13,(space['exclude_options'].index(p['exclude_bands'])+.5)/len(space['exclude_options']),inv(p['mu'],space['mu']),inv(p['sigma'],space['sigma']),inv(p['frozen_bounds'][0],space['frozen_lower']),inv(p['frozen_bounds'][1],space['frozen_upper']),(space['weight_functions'].index(p['weight_function'])+.5)/3,p['weight_mix']]+[1. if k in p['shells'] else 0. for k in keys])

def within_legacy_D(c,reg,ready):
 """Descriptive domain membership, never used to select or modify candidates."""
 b=reg['config'];W=ready['U']-ready['L'];default=np.array([b['scdm_mu'],b['scdm_sigma'],-2.,2.])
 lo=np.minimum([ready['U']-.1*W,.05*W,-4.,.5],default);hi=np.maximum([ready['U']+.1*W,.2*W,-.5,4.],default)
 theta=np.array([c['scdm_mu'],c['scdm_sigma'],*c['scdm_frozen_bounds']])
 return bool(c['scdm_exclude_bands']==b['scdm_exclude_bands'] and c['scdm_entanglement']=='erfc' and np.all(theta>=lo) and np.all(theta<=hi) and any(c['num_wann']==a['num_wann'] and c['scdm_column_pool']==a['pool'] for a in reg['actions']))
