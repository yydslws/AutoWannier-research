from common import *
import unittest
class Protocol(unittest.TestCase):
 def test_selection_keeps_unconverged_and_exact_tie_order(self):
  def row(v,e,conv=False):return dict(failed=False,Omega=v,converged=conv,development=dict(all_target=dict(RMS_meV=e),Ef_pm2=None))
  a=[row(3.,1.,True),row(2.,2.),row(2.,0.5)]
  self.assertEqual(choose_omega(a),1);self.assertEqual(choose_error(a,'all_target'),2);self.assertIsNone(choose_error(a,'Ef_pm2'))
  self.assertIsNone(choose_omega([dict(failed=True)]))
 def test_fixed_registration(self):
  r=load(BASE/'registration.json');self.assertEqual(r['material_order'],MATERIALS)
  self.assertEqual(r['protocol_sha256'],sha(HERE/'README.md'))
  for m,meta in r['materials'].items():
   if not meta['eligible']:continue
   self.assertEqual(len(meta['candidates']),14)
   self.assertEqual([c['config']['num_wann']-meta['target_count'] for c in meta['candidates'][2:]],[e for e in [0,1,2,4,6,9] for _ in range(2)])
   for c in meta['candidates']:
    cfg=c['config'];self.assertEqual(cfg['spread_form'],'log');self.assertEqual(cfg['mlwf_seconds'],600);self.assertTrue(cfg[SWITCH]);self.assertEqual(cfg['common_target_offset'],meta['target_offset']);self.assertEqual(cfg['common_target_count'],meta['target_count'])
   for c in meta['controls'].values():self.assertEqual(c['mlwf_seconds'],3600);self.assertEqual(c['spread_form'],'standard')
 def test_development_only(self):
  reg=load(BASE/'registration.json')
  for m,r in reg['materials'].items():
   if not r['eligible']:continue
   with np.load(BASE/'development'/m/'spectra.npz') as d:self.assertEqual(d['k'].shape,(224,3))
if __name__=='__main__':unittest.main()
