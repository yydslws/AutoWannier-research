"""autowannier.py evaluate on an exact two-band model: errors must vanish."""
from pathlib import Path
import sys,json,tempfile,unittest,itertools
import numpy as np,h5py
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import autowannier

ONSITE=np.diag([-1.,1.5]);T=np.array([[-.3,.1],[.1,.25]])  # nearest-neighbour hopping, square lattice
def hk(k):
 return ONSITE+sum(T*np.exp(2j*np.pi*(k[0]*r[0]+k[1]*r[1])) for r in [(1,0),(-1,0),(0,1),(0,-1)])

def write_case(d,mesh=8,shift=0.):
 pre=d/'pre';out=d/'scdm';pre.mkdir();out.mkdir()
 (pre/'orbital_types.dat').write_text('0 0\n');(pre/'info.json').write_text(json.dumps(dict(isspinful=False,fermi_level=0.)))
 np.savetxt(pre/'lat.dat',np.diag([3.,3.,20.]));np.savetxt(pre/'rlat.dat',2*np.pi*np.diag([1/3,1/3,1/20]))
 with h5py.File(pre/'hamiltonians_pred.h5','w') as h,h5py.File(pre/'overlaps.h5','w') as s:
  for r,m in [((0,0,0),ONSITE)]+[((a,b,0),T) for a,b in [(1,0),(-1,0),(0,1),(0,-1)]]:
   h[json.dumps([*r,1,1])]=m.astype(complex);s[json.dumps([*r,1,1])]=(np.eye(2) if r==(0,0,0) else np.zeros((2,2))).astype(complex)
 ks=list(itertools.product(np.arange(mesh)/mesh,np.arange(mesh)/mesh))
 with h5py.File(out/'H_k_wann.h5','w') as f:f['H_k_wann']=np.array([(hk(k)+shift*np.eye(2)).T for k in ks])
 (out/'scdm_config.json').write_text(json.dumps(dict(kmesh=[mesh,mesh,1])))
 return pre,out

class Evaluate(unittest.TestCase):
 def test_exact_model_has_zero_error_and_offgrid_points(self):
  with tempfile.TemporaryDirectory() as t:
   pre,out=write_case(Path(t))
   rc=autowannier.main(['evaluate','--deeph_dir',str(pre),'--scdm_dir',str(out),'--offset','0','--occupied','1','--points','40'])
   self.assertEqual(rc,0);r=json.loads((out/'evaluation.json').read_text())
   self.assertLess(r['all_target']['max_meV'],1e-6);self.assertEqual(r['all_target']['count'],80)
   ks=np.array(r['configuration']['ks']);self.assertTrue(np.all(np.abs((ks[:,:2]*8+.5)%1-.5)>1e-3))
 def test_constant_shift_is_reported(self):
  with tempfile.TemporaryDirectory() as t:
   pre,out=write_case(Path(t),shift=.01)
   autowannier.main(['evaluate','--deeph_dir',str(pre),'--scdm_dir',str(out),'--offset','0','--occupied','1','--points','20'])
   r=json.loads((out/'evaluation.json').read_text());self.assertAlmostEqual(r['all_target']['RMS_meV'],10.,places=6)
 def test_frozen_evaluation_points_are_preserved(self):
  with tempfile.TemporaryDirectory() as t:
   d=Path(t);pre,out=write_case(d);points=[[.13,.27,0.],[.31,.43,0.]]
   frozen=d/'points.json';frozen.write_text(json.dumps(points))
   autowannier.main(['evaluate','--deeph_dir',str(pre),'--scdm_dir',str(out),'--offset','0','--occupied','1','--kpoints',str(frozen)])
   r=json.loads((out/'evaluation.json').read_text())
   self.assertEqual(r['configuration']['ks'],points)
   self.assertEqual(r['all_target']['count'],4)

 def test_fixed_target_excludes_extra_model_bands(self):
  with tempfile.TemporaryDirectory() as t:
   pre,out=write_case(Path(t),shift=.01)
   (out/'scdm_config.json').write_text(json.dumps(dict(kmesh=[8,8,1],common_target_count=1,common_target_offset=0)))
   autowannier.main(['evaluate','--deeph_dir',str(pre),'--scdm_dir',str(out),'--offset','0','--occupied','1','--points','20'])
   r=json.loads((out/'evaluation.json').read_text())
   self.assertEqual((r['nw'],r['model_nw']),(1,2))
   self.assertEqual(r['all_target']['count'],20)
   self.assertAlmostEqual(r['all_target']['RMS_meV'],10.,places=6)
   self.assertEqual(r['Ef_pm2']['count']+r['outside_Ef_pm2']['count'],20)

 def test_rejects_non_square_mesh(self):
  with tempfile.TemporaryDirectory() as t:
   pre,out=write_case(Path(t));(out/'scdm_config.json').write_text(json.dumps(dict(kmesh=[8,6,1])))
   with self.assertRaises(SystemExit):autowannier.main(['evaluate','--deeph_dir',str(pre),'--scdm_dir',str(out),'--offset','0','--occupied','1'])

if __name__=='__main__':unittest.main()
