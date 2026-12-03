from pathlib import Path
import re
r=Path('r3')
for v in ['work','base']:
 d=r/('probe-'+v)
 for f in ['subspace_opt','maximally_localized','jobs/job_scdm_entanglement']:
  p=d/(f+'.jl')
  s=p.read_text() if v!='work' or '/' in f else (r/'probe-before'/(f+'.jl')).read_text()
  if v=='before' and f=='maximally_localized':
   s=re.sub(r'show_every = stall_window[^\n]+','show_every = 1,',s).replace('callback = spread_functional.stall_callback(stall_window, stall_rtol)','callback = step_probe()')
   s=s.replace('    result = Optim.optimize','    profile_mem("maximally_localized_start")\n    result = Optim.optimize').replace('    optimized_array =','    profile_mem("maximally_localized_end")\n    optimized_array =')
  if v=='before' and f=='subspace_opt':
   s=s.replace('        return F !== nothing ? val : nothing\n    end\n\n    t0','        return F !== nothing ? val : nothing\n        finally\n            perf_times[b]+=(time_ns()-t)*1e-9\n            perf_calls[b]+=1\n        end\n    end\n\n    t0').replace('callback=stall)','callback=step_probe(), show_every=1)')
  if v!='work' or '/' in f:
   s=s.replace('    GC.gc(true)','    get(ENV,"AW_FORCE_GC","1")=="1" && GC.gc(true)')
   if '/' not in f:
    s=s.replace('" iter=",state.iteration','" omega=", '+('omega_by_value[state.value]' if f=='subspace_opt' else 'state.value')+', " iter=",state.iteration')
    if f=='subspace_opt':
     s=s.replace('function step_probe()','const omega_by_value=Dict{Float64,Float64}()\nfunction step_probe()')
     idx=s.rindex('        return F !== nothing ? val : nothing');s=s[:idx]+'        F !== nothing && (omega_by_value[val]=omega_val)\n'+s[idx:]
  if v=='work' and '/' not in f:
   orig=(r/'before'/(f+'.jl')).read_text();new=(Path('work')/(f+'.jl')).read_text()
   import difflib
   for tag,a,b,c,e in reversed(difflib.SequenceMatcher(None,orig.splitlines(True),new.splitlines(True),autojunk=False).get_opcodes()):
    if tag=='equal':continue
    old=''.join(orig.splitlines(True)[a:b]);repl=''.join(new.splitlines(True)[c:e])
    if not old:old=orig.splitlines(True)[b];repl+=old
    if not s.count(old):raise ValueError((f,old))
    idx=s.rfind(old); s=s[:idx]+repl+s[idx+len(old):]
   if f=='subspace_opt':
    s=s.replace('    init_obj = fg!', '    @assert Core.Box ∉ fieldtypes(typeof(fg!))\n    println(stderr,"fg! capture types ", fieldtypes(typeof(fg!)))\n    init_obj = fg!')
  p.write_text(s)
