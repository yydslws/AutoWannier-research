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

 def test_fewband_score_boundary_vs_ghost_and_valence_only(self):
  import subprocess
  score_py = ROOT / 'workflow' / 'fewband_score.py'
  def write_diag_hr(path, diag_vals):
   nw = len(diag_vals)
   lines = ['test', str(nw), '1', '1']
   for n in range(1, nw + 1):
    for m in range(1, nw + 1):
     re = diag_vals[m - 1] if m == n else 0.0
     lines.append(f'0 0 0 {m} {n} {re:.8f} 0.0')
   path.write_text('\n'.join(lines) + '\n')
  with tempfile.TemporaryDirectory() as t:
   d1 = Path(t) / 'boundary'; d1.mkdir()
   # Real DFT band at -4.001 eV crosses -4.000 window edge to -3.995 eV -> NOT a ghost
   write_diag_hr(d1 / 'wannier90_hr.dat', [-3.995, -2.0, 1.0])
   (d1 / 'reference.json').write_text(json.dumps(dict(
    points=[[0.1, 0.2, 0.3]], ef=0.0, true_ef=0.0, hw=None, window=[-4.0, 2.0],
    ref=[[-2.0, 1.0]], ref_ef2=[[-2.0, 1.0]], ref_full=[[-4.001, -2.0, 1.0, 3.0]]
   )))
   subprocess.check_call([sys.executable, str(score_py), str(d1)])
   m1 = json.loads((d1 / 'metrics.json').read_text())
   self.assertEqual(m1['ghosts_total'], 0)
   self.assertEqual(m1['boundary_crossing_states'], 1)
   # Genuine in-gap ghost at -1.2 eV (no DFT band near it) -> MUST be counted as ghost
   d2 = Path(t) / 'ghost'; d2.mkdir()
   write_diag_hr(d2 / 'wannier90_hr.dat', [-1.2, 1.5])
   (d2 / 'reference.json').write_text(json.dumps(dict(
    points=[[0.1, 0.2, 0.3]], ef=0.0, true_ef=0.0, hw=None, window=[-2.0, 2.0],
    ref=[[1.5]], ref_ef2=[[1.5]], ref_full=[[-2.3, 1.5, 3.0]]
   )))
   subprocess.check_call([sys.executable, str(score_py), str(d2)])
   m2 = json.loads((d2 / 'metrics.json').read_text())
   self.assertEqual(m2['ghosts_total'], 1)
   self.assertEqual(m2['boundary_crossing_states'], 0)
   # Valence-only target with an extra auxiliary Wannier band above Ef -> valence_only_model
   d3 = Path(t) / 'valonly'; d3.mkdir()
   write_diag_hr(d3 / 'wannier90_hr.dat', [-2.0, -1.0, 2.5])
   (d3 / 'reference.json').write_text(json.dumps(dict(
    points=[[0.1, 0.2, 0.3]], ef=0.0, true_ef=0.0, hw=None, window=None,
    ref=[[-2.0, -1.0]], ref_ef2=[[-2.0, -1.0, 1.8]], ref_full=[[-2.0, -1.0, 1.8]]
   )))
   subprocess.check_call([sys.executable, str(score_py), str(d3)])
   m3 = json.loads((d3 / 'metrics.json').read_text())
   self.assertEqual(m3['band_gap_note'], 'valence_only_model')
   self.assertIsNone(m3['band_gap_error_meV'])
   self.assertEqual(m3['ef2_note'], 'valence_only_model')
   self.assertIsNone(m3['ef2_rms_meV'])

if __name__=='__main__':unittest.main()
