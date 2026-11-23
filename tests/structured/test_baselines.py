"""Pinned baselines: `original` and `fixed` are commits; historical certification exports remain reproducible."""
from pathlib import Path
import io,sys,json,subprocess,tempfile,unittest,filecmp
from contextlib import redirect_stderr
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'baselines'));sys.path.insert(0,str(ROOT/'methods'))
from materialize import materialize,COMMITS,LAYERS
import resolve

FIVE_FIXES='decf7dc14b09f2d3ff888c30bae6e287930fe1fb'

def files(root):
 return sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and not p.name.endswith('.patch') and p.name!='source-manifest.json')

def git(*args):
 return subprocess.check_output(['git','-C',str(ROOT),*args],text=True)

class Baselines(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();t=Path(cls.tmp.name)
  cls.original=materialize('original',t/'original');cls.fixed=materialize('fixed',t/'fixed');cls.before=materialize('fixed-pre-eigpair',t/'before');cls.eigpair=materialize('fixed-eigpair',t/'eigpair')
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()

 def test_layers(self):
  self.assertEqual(LAYERS,('original','fixed','fixed-pre-eigpair','fixed-eigpair'))
  for sha in COMMITS.values():self.assertRegex(sha,r'^[0-9a-f]{40}$')

 def test_historical_gram_commit_and_promotion_scope(self):
  self.assertEqual(git('rev-parse',COMMITS['fixed-pre-eigpair']+'^').strip(),FIVE_FIXES)
  self.assertEqual(git('diff','--name-only',FIVE_FIXES,COMMITS['fixed-pre-eigpair']).split(),['spread_functional.jl'])
  self.assertEqual(git('diff','--name-only','beb41ac263c744538d9f3012f0a3595f8dc5509e',COMMITS['fixed']).split(),['BASELINE.md','jobs/job_anchor.jl','jobs/job_diag_all_k.jl'])
  subprocess.run(['git','-C',str(ROOT),'merge-base','--is-ancestor',COMMITS['original'],COMMITS['fixed']],check=True)

 def test_gram_fix_content(self):
  text=(self.fixed/'spread_functional.jl').read_text()
  self.assertIn('min_eig >= -1e-12 * maximum(abs, eigs_KsiKsi)',text)
  # Gram spectra above 1e-10 keep the original Löwdin expression verbatim.
  self.assertIn('U[ik] = min_eig < 1e-10 ? (F_polar = svd(Ksi); F_polar.U * F_polar.Vt) : Ksi / sqrt(KsiKsi)',text)
  self.assertNotIn('F_polar',(self.original/'spread_functional.jl').read_text())

 def test_certified_pairing_only_changes_the_arpack_jobs(self):
  self.assertEqual(files(self.before),files(self.eigpair))
  changed=[f for f in files(self.before) if not filecmp.cmp(self.before/f,self.eigpair/f,shallow=False)]
  self.assertEqual(changed,['jobs/job_anchor.jl','jobs/job_diag_all_k.jl'])
  for name in changed:
   text=(self.eigpair/name).read_text()
   self.assertIn('order = sortperm(egval)',text);self.assertIn("D_inv_sqrt * V_valid'",text)
  self.assertNotIn('egval[valid_idx]',(self.eigpair/'jobs/job_anchor.jl').read_text())
  m=json.loads((self.eigpair/'source-manifest.json').read_text())
  self.assertEqual((m['layer'],m['base']),('fixed-eigpair','fixed-pre-eigpair'))

 def test_promoted_fixed_equals_certified_candidate(self):
  self.assertEqual(files(self.fixed),files(self.eigpair))
  for name in files(self.fixed):
   self.assertEqual((self.fixed/name).read_bytes(),(self.eigpair/name).read_bytes(),name)

 def test_stale_fixed_cache_is_replaced_on_pin_change(self):
  with tempfile.TemporaryDirectory() as t:
   out=Path(t);src=materialize('fixed-pre-eigpair',out/'.baseline-source')
   manifest=src/'source-manifest.json';m=json.loads(manifest.read_text());m['layer']='fixed';manifest.write_text(json.dumps(m))
   resolve.baseline_source(out,'fixed')
   self.assertEqual(json.loads(manifest.read_text())['commit'],COMMITS['fixed'])
   self.assertEqual((src/'jobs/job_anchor.jl').read_bytes(),(self.eigpair/'jobs/job_anchor.jl').read_bytes())

 def test_harness(self):
  with tempfile.TemporaryDirectory() as t:
   h=materialize('fixed',Path(t)/'h',True)
   self.assertIn('LAST_RESULT[]',(h/'maximally_localized.jl').read_text())

 def test_resolver_names(self):
  self.assertEqual(resolve.DEFAULT_BASELINE,'fixed')
  for name in ('original','fixed'):self.assertEqual(resolve.baseline_name(name),name)
  for old,new in [('B0','original'),('B1','fixed'),('B1.1','fixed'),('B1.2','fixed')]:
   with redirect_stderr(io.StringIO()) as err:self.assertEqual(resolve.baseline_name(old),new)
   self.assertIn('deprecated',err.getvalue())
  for bad in ('B1.3','fixed-eigpair','B2'):
   with self.assertRaises(ValueError):resolve.baseline_name(bad)

 def test_resolver_reexports_when_layer_changes(self):
  with tempfile.TemporaryDirectory() as t:
   out=Path(t)
   src=resolve.baseline_source(out,'original')
   self.assertNotIn('F_polar',(src/'spread_functional.jl').read_text())
   src=resolve.baseline_source(out,'fixed')
   self.assertIn('F_polar',(src/'spread_functional.jl').read_text())
   self.assertEqual(json.loads((src/'source-manifest.json').read_text())['layer'],'fixed')

 def test_missing_baseline_uses_current_log_defaults(self):
  with tempfile.TemporaryDirectory() as t:
   out=Path(t);cfg=out/'input.json';cfg.write_text(json.dumps(dict(calc_job='mlwf')))
   result=json.loads(subprocess.check_output([sys.executable,str(ROOT/'baselines/resolve.py'),str(cfg),str(out)],text=True))
   self.assertIsNone(result['entry'])
   self.assertFalse((out/'.baseline-source').exists())
   current=json.loads(Path(result['config']).read_text())
   self.assertEqual(current['spread_form'],'log')
   cfg.write_text(json.dumps(dict(baseline='original')))
   historical=json.loads(subprocess.check_output([sys.executable,str(ROOT/'baselines/resolve.py'),str(cfg),str(out)],text=True))
   self.assertIsNotNone(historical['entry'])
   self.assertNotIn('spread_form',json.loads(Path(historical['config']).read_text()))

 def test_explicit_cli_budgets_use_harness_and_cached_defaults_are_restored(self):
  with tempfile.TemporaryDirectory() as t:
   out=Path(t);cfg=out/'input.json'
   cfg.write_text(json.dumps(dict(baseline='fixed',mlwf_f_tol=0,mlwf_iterations=2000)))
   result=json.loads(subprocess.check_output([sys.executable,str(ROOT/'baselines/resolve.py'),str(cfg),str(out)],text=True))
   self.assertEqual(result['environment'],{'AW_ITERATIONS':'2000','AW_F_TOL':'0'})
   manifest=out/'.baseline-source/source-manifest.json'
   self.assertTrue(json.loads(manifest.read_text())['harness'])
   cfg.write_text(json.dumps(dict(baseline='fixed')))
   result=json.loads(subprocess.check_output([sys.executable,str(ROOT/'baselines/resolve.py'),str(cfg),str(out)],text=True))
   self.assertEqual(result['environment'],{})
   self.assertFalse(json.loads(manifest.read_text())['harness'])

 def test_missing_commit_message(self):
  import materialize as m
  with tempfile.TemporaryDirectory() as t:
   saved=m.COMMITS['fixed'];m.COMMITS['fixed']='0'*40
   try:
    with self.assertRaisesRegex(RuntimeError,'fetch --depth=1'):m.materialize('fixed',Path(t)/'x')
   finally:m.COMMITS['fixed']=saved
if __name__=='__main__':unittest.main()
