"""Explicit opt-in method configuration. No scientific formulas live here.

Every method is off unless `methods` sets it to JSON `true`. With all methods
off the CLI runs the pinned baseline (see baselines/). Old switch names are
still accepted and mapped to the new ones with a deprecation warning.
"""
import sys

NAMES=('auto_window','column_select_by_spread','multi_start','soc_init_from_nonsoc',
       'align_to_reference_gauge','project_to_reference','reuse_window','scdm_entanglement','scdm_seed_smv')
# old name -> new name (None: accepted and ignored)
LEGACY={'smv_window_search':'auto_window','c2':'column_select_by_spread','multistart':'multi_start',
        'spin_double':'soc_init_from_nonsoc','gauge_transport':'align_to_reference_gauge',
        'reference_subspace':'project_to_reference','window_transfer':'reuse_window',
        'formal_grid':None,'target_energy':None}
FIELDS={
 'scdm_seed_smv':('scdm_seed_ao_path','scdm_seed_ao_sha256'),
 'scdm_entanglement':('scdm_entanglement','scdm_mu','scdm_sigma','scdm_basis','scdm_anchor','scdm_exclude_bands','scdm_last_band','scdm_frozen','scdm_frozen_halfwidth','scdm_frozen_gauge','scdm_frozen_allow_rank_deficient_alignment','scdm_frozen_bounds','scdm_column_pool'),
 'column_select_by_spread':('selection_rule',),
 'multi_start':('init_gauge','init_gauge_seeds'),
 'auto_window':('window_search','window_parameters'),
 'soc_init_from_nonsoc':('mlwf_initial_ao_path',),
 'align_to_reference_gauge':('reference_ao_path','cross_overlap_path'),
 'project_to_reference':('reference_ao_path','cross_overlap_path'),
 'reuse_window':('transferred_window_path',)}
REFERENCE_INPUTS=('reference_ao_path','cross_overlap_path')

def _warn(message):
 print('warning: '+message,file=sys.stderr)

def _methods(raw):
 """Map old switch names to new ones; reject unknown names and non-booleans."""
 if any(type(v) is not bool for v in raw.values()):raise ValueError('Method switches must be JSON booleans')
 unknown=set(raw)-set(NAMES)-set(LEGACY)
 if unknown:raise ValueError('Unknown methods: '+', '.join(sorted(unknown)))
 out={}
 for key,value in raw.items():
  if key in LEGACY:
   new=LEGACY[key]
   if new is None:
    _warn(f'method "{key}" is deprecated and ignored'+(' (the search always runs on kmesh)' if key=='formal_grid' else '; use the top-level "target_energy_range" setting'));continue
   _warn(f'method "{key}" is deprecated; use "{new}"');key=new
  out[key]=out.get(key,False) or value
 return out

def _target_energy(c,original):
 """target_energy_range=[lower,upper] relative to physical Ef sets Emin/Emax (not a method)."""
 bounds=c.pop('target_energy_range',None)
 legacy=c.pop('target_energy_range_eV',None)
 if bounds is None and original.get('methods',{}).get('target_energy'):
  bounds=legacy
  if bounds is None:raise ValueError('target_energy requires target_energy_range=[lower,upper], relative to physical Ef')
 if bounds is None:return
 if not isinstance(bounds,list) or len(bounds)!=2 or not bounds[0]<bounds[1]:raise ValueError('target_energy_range must be [lower,upper], relative to physical Ef')
 c['Emin'],c['Emax']=bounds
 c['target_energy_range']=bounds

def normalize(original):
 c=dict(original)
 if 'window_search_mesh' in c:raise ValueError('window_search_mesh (coarse-grid window search) was removed; the search always runs on kmesh. See experiments/window-search.')
 m=_methods(c.get('methods',{}))
 enabled={k:bool(m.get(k,False)) for k in NAMES};c['methods']=enabled
 for flag,fields in FIELDS.items():
  if not enabled[flag]:
   for key in fields:
    # Shared reference inputs remain if either reference method is enabled.
    if key in REFERENCE_INPUTS and (enabled['align_to_reference_gauge'] or enabled['project_to_reference']):continue
    c.pop(key,None)
 # Internal values read by the Julia code ("c2", "multistart") are unchanged.
 c['selection_rule']='c2' if enabled['column_select_by_spread'] else 'min_eig'
 c['init_gauge']='multistart' if enabled['multi_start'] else 'single'
 # Backend selection is independent of multi_start. Explicit values must
 # survive normalization when any method is enabled.
 if not enabled['multi_start']:c.setdefault('mlwf_backend','native')
 if enabled['scdm_seed_smv']:
  if not enabled['auto_window'] or any(enabled[k] for k in NAMES if k not in ('scdm_seed_smv','auto_window')):
   raise ValueError('scdm_seed_smv requires auto_window and no other method')
  if not c.get('scdm_seed_ao_path') or not c.get('scdm_seed_ao_sha256'):
   raise ValueError('scdm_seed_smv requires AO seed path and SHA256')
 if enabled['scdm_entanglement']:
  incompatible=[k for k in NAMES if k!='scdm_entanglement' and enabled[k]]
  if incompatible:raise ValueError('scdm_entanglement cannot combine with '+', '.join(incompatible))
  import math
  for name in ('scdm_mu','scdm_sigma'):
   v=c.get(name)
   if type(v) not in (int,float) or not math.isfinite(v):raise ValueError(name+' must be finite (eV)')
  if c['scdm_sigma']<=0:raise ValueError('scdm_sigma must be positive')
  if c.get('scdm_entanglement','erfc') not in ('isolated','erfc','gaussian','mixture'):raise ValueError('Invalid SCDM kernel')
  if c.get('scdm_entanglement')=='mixture':
   mix=c.get('scdm_weight_mix',.5)
   if type(mix) not in (int,float) or not math.isfinite(mix) or not 0<=mix<=1:raise ValueError('Invalid SCDM mixture coefficient')
  if c.get('scdm_basis','pao') not in ('pao','lowdin'):raise ValueError('Invalid SCDM basis')
  if c.get('scdm_anchor','optimal') not in ('optimal','gamma'):raise ValueError('Invalid SCDM anchor')
  if type(c.get('scdm_frozen',False)) is not bool:raise ValueError('scdm_frozen must be a JSON boolean')
  if type(c.get('scdm_frozen_allow_rank_deficient_alignment',False)) is not bool:raise ValueError('scdm_frozen_allow_rank_deficient_alignment must be a JSON boolean')
  if c.get('scdm_frozen_gauge','legacy') not in ('legacy','reselect'):raise ValueError('Invalid frozen gauge')
  if c.get('scdm_frozen_gauge')=='reselect' and not c.get('scdm_frozen',False):raise ValueError('Gauge reselection requires frozen SCDM')
  half=c.get('scdm_frozen_halfwidth',2.)
  if type(half) not in (int,float) or not math.isfinite(half) or half<=0:raise ValueError('Invalid frozen halfwidth')
  bounds=c.get('scdm_frozen_bounds')
  if bounds is not None and (not isinstance(bounds,list) or len(bounds)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in bounds) or bounds[0]>=bounds[1]):raise ValueError('Invalid relative frozen bounds')
  pool=c.get('scdm_column_pool')
  if pool is not None and (not isinstance(pool,list) or len(set(pool))!=len(pool) or any(type(v) is not int or v<1 for v in pool) or len(pool)<c.get('num_wann',1)):raise ValueError('Invalid AO column pool')
  c['calc_job']='scdm_entanglement';c.setdefault('use_MLWF',False)
 if enabled['auto_window']:
  c['calc_job']='disentangle';c['window_search']=original.get('window_search','random')
 elif c.get('calc_job')=='disentangle':
  if not enabled['project_to_reference'] and not enabled['reuse_window']:raise ValueError('disentangle requires an explicit method switch')
  c['window_search']='default'
 if enabled['soc_init_from_nonsoc'] and not c.get('mlwf_initial_ao_path'):raise ValueError('soc_init_from_nonsoc requires mlwf_initial_ao_path from a converged non-SOC model')
 if enabled['align_to_reference_gauge'] or enabled['project_to_reference']:
  if not c.get('reference_ao_path') or not c.get('cross_overlap_path'):raise ValueError('reference methods require reference_ao_path and physical cross_overlap_path')
 if enabled['project_to_reference']:c['calc_job']='disentangle';c['window_search']='default';c['use_MLWF']=False
 if enabled['reuse_window']:
  if not c.get('transferred_window_path'):raise ValueError('reuse_window requires transferred_window_path')
  c['calc_job']='disentangle';c['window_search']='default'
 _target_energy(c,original)
 return c,any(enabled.values())
