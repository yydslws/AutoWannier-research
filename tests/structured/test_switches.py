import io,sys,unittest
from contextlib import redirect_stderr
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'methods'))
from switches import normalize,NAMES,LEGACY

def quiet(cfg):
 with redirect_stderr(io.StringIO()) as err:result=normalize(cfg)
 return result,err.getvalue()

class Switches(unittest.TestCase):
 def test_disabled_removes_implicit_methods(self):
  c,on=normalize(dict(calc_job='mlwf',selection_rule='c2',init_gauge='multistart',mlwf_initial_ao_path='old'))
  self.assertFalse(on);self.assertEqual(c['selection_rule'],'min_eig');self.assertEqual(c['init_gauge'],'single');self.assertNotIn('mlwf_initial_ao_path',c)
 def test_column_selection_is_independent(self):
  c,on=normalize(dict(calc_job='mlwf',methods=dict(column_select_by_spread=True)))
  self.assertTrue(on);self.assertEqual(c['selection_rule'],'c2');self.assertEqual(c['init_gauge'],'single')
  self.assertEqual(sorted(c['methods']),sorted(NAMES))
 def test_explicit_backend_survives_single_start(self):
  for backend in ['native','wannierjl','auto']:
   c,on=normalize(dict(calc_job='mlwf',methods=dict(column_select_by_spread=True),mlwf_backend=backend))
   self.assertTrue(on);self.assertEqual(c['mlwf_backend'],backend)
  c,on=normalize(dict(calc_job='mlwf',methods=dict(column_select_by_spread=True)))
  self.assertEqual(c['mlwf_backend'],'native')
 def test_coarse_grid_is_rejected(self):
  for m in [dict(auto_window=True),{}]:
   with self.assertRaises(ValueError):normalize(dict(calc_job='mlwf',methods=m,window_search_mesh=[4,4,1]))
 def test_requires_physical_reference(self):
  for key in ['soc_init_from_nonsoc','align_to_reference_gauge','project_to_reference','reuse_window']:
   with self.assertRaises(ValueError):normalize(dict(methods={key:True}))
 def test_typo_fails(self):
  with self.assertRaises(ValueError):normalize(dict(methods={'typo':True}))
  with self.assertRaises(ValueError):normalize(dict(methods={'auto_window':'false'}))
 def test_legacy_names_map_to_new_names(self):
  for old,new in LEGACY.items():
   if new is None:continue
   cfg=dict(calc_job='mlwf',methods={old:True},mlwf_initial_ao_path='a',reference_ao_path='r',cross_overlap_path='x',transferred_window_path='w')
   (c,on),err=quiet(cfg)
   self.assertTrue(on);self.assertTrue(c['methods'][new]);self.assertIn('deprecated',err)
   (c2,_),_=quiet(dict(cfg,methods={new:True}))
   self.assertEqual(c,c2)
 def test_formal_grid_is_ignored(self):
  (c,on),err=quiet(dict(calc_job='mlwf',methods=dict(formal_grid=True)))
  self.assertFalse(on);self.assertIn('ignored',err)
 def test_target_energy_range(self):
  c,on=normalize(dict(calc_job='mlwf',target_energy_range=[-7,0]))
  self.assertFalse(on);self.assertEqual((c['Emin'],c['Emax']),(-7,0))
  (c2,on2),err=quiet(dict(calc_job='mlwf',methods=dict(target_energy=True),target_energy_range_eV=[-7,0]))
  self.assertFalse(on2);self.assertEqual((c2['Emin'],c2['Emax']),(-7,0));self.assertIn('target_energy_range',err)
  with self.assertRaises(ValueError):quiet(dict(methods=dict(target_energy=True)))
  with self.assertRaises(ValueError):normalize(dict(target_energy_range=[0,-7]))
  c3,_=normalize(dict(calc_job='mlwf',target_energy_range_eV=[-7,0]))
  self.assertNotIn('Emin',c3)
if __name__=='__main__':unittest.main()
