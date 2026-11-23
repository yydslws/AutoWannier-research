"""Stage chaining of autowannier.py, with a stub in place of Julia."""
from pathlib import Path
import sys,json,tempfile,unittest,stat
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import autowannier

STUB='''#!/usr/bin/env python3
import sys,json
from pathlib import Path
a=sys.argv;cfg=json.loads(Path(a[a.index('--config')+1]).read_text());out=Path(a[a.index('--scdm_dir')+1])
with (out/'calls.jsonl').open('a') as f:f.write(json.dumps(cfg)+'\\n')
if cfg['calc_job']=='find_valid_anchors':(out/'best_anchor.dat').write_text('# best\\n7  0.25  0.5  0.0  0.3\\n')
sys.exit(3 if cfg.get('fail_at')==cfg['calc_job'] else 0)
'''

class Run(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.d=Path(self.tmp.name)
  self.julia=self.d/'julia';self.julia.write_text(STUB);self.julia.chmod(self.julia.stat().st_mode|stat.S_IEXEC)
 def tearDown(self):self.tmp.cleanup()
 def go(self,cfg,*extra):
  p=self.d/'cfg.json';p.write_text(json.dumps(cfg));out=self.d/'out'
  rc=autowannier.main(['run','--config',str(p),'--deeph_dir',str(self.d),'--scdm_dir',str(out),'--julia',str(self.julia),*extra])
  calls=[json.loads(l) for l in (out/'calls.jsonl').read_text().splitlines()] if (out/'calls.jsonl').exists() else []
  return rc,calls,out

 def test_isolated_chain_uses_searched_anchor(self):
  rc,calls,out=self.go(dict(calc_job='mlwf',kmesh=[2,2,1]))
  self.assertEqual(rc,0);self.assertEqual([c['calc_job'] for c in calls],autowannier.ISOLATED)
  self.assertEqual(calls[2]['anchor_point'],[.25,.5,0.]);self.assertNotIn('anchor_point',calls[3])
  self.assertTrue((out/'scdm_config.json').exists())
  m=json.loads((out/'stages/run-manifest.json').read_text());self.assertEqual([s['returncode'] for s in m['stages']],[0]*4)

 def test_frozen_columns_skip_selection_and_preserve_order(self):
  rc,calls,out=self.go(dict(calc_job='mlwf',num_wann=3,chosen_orbitals=[18,17,13]))
  self.assertEqual(rc,0)
  self.assertEqual([c['calc_job'] for c in calls],['diag_all_k','mlwf'])
  self.assertEqual((out/'chosen_orbitals.dat').read_text(),'18\n17\n13\n')

 def test_invalid_frozen_columns_are_rejected(self):
  for cols in ([1,1,2], [0,1,2], [1,2], [1,2,3.5]):
   with self.assertRaises(ValueError):self.go(dict(num_wann=3,chosen_orbitals=cols))

 def test_gamma_and_explicit_anchor_are_left_alone(self):
  _,calls,_=self.go(dict(calc_job='mlwf'),'--anchor','gamma');self.assertNotIn('anchor_point',calls[2])
  _,calls,_=self.go(dict(calc_job='mlwf',anchor_point=[0,0,0]))
  self.assertEqual(calls[-2]['anchor_point'],[0,0,0])

 def test_c2_reads_its_own_selection(self):
  _,calls,_=self.go(dict(calc_job='mlwf',methods=dict(c2=True)));self.assertNotIn('anchor_point',calls[2])

 def test_entangled_switch_runs_scdm_only_with_final_defaults(self):
  rc,calls,_=self.go(dict(methods=dict(scdm_entanglement=True),scdm_mu=0.,scdm_sigma=1.))
  self.assertEqual(rc,0);self.assertEqual([c['calc_job'] for c in calls],['scdm_entanglement'])
  self.assertEqual(calls[0]['spread_form'],'log')
  self.assertTrue(calls[0]['scdm_frozen_allow_rank_deficient_alignment'])
  self.assertTrue(calls[0]['scdm_frozen'])

 def test_failure_stops_chain_and_keeps_user_config(self):
  cfg=dict(calc_job='mlwf',fail_at='find_valid_anchors');rc,calls,out=self.go(cfg)
  self.assertEqual(rc,1);self.assertEqual(len(calls),2);self.assertFalse((out/'scdm_config.json').exists())
  self.assertEqual(json.loads((self.d/'cfg.json').read_text()),cfg)

if __name__=='__main__':unittest.main()
