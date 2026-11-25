"""Once-only holdout and historical training-cost accounting."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.final24_validation import baseline_attempts,freeze,score
from workflow.selection import dump,load


class Final24ValidationTest(unittest.TestCase):
    def test_baseline_cost_excludes_controls_deduplicates_shared_attempts(self):
        a=dict(output='screen',total_seconds=2);b=dict(output='confirm',total_seconds=3)
        r=dict(search=[a],confirmations={'first':[b],'same':[b]},controls=[dict(output='control',total_seconds=100)])
        self.assertEqual(sum(t['total_seconds'] for t in baseline_attempts(r)),5)

    def test_incomplete_freeze_does_not_create_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);dump(out/'registration.json',dict(materials={'missing':{}}));dump(out/'source-sha256.json',{})
            with self.assertRaises(FileNotFoundError):freeze(out)
            self.assertFalse((out/'freeze.json').exists());self.assertFalse((out/'holdout').exists())

    def test_one_open_and_same_reference_common_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);old=out/'old';new=out/'new'
            for p,o,n in [(old,1,2),(new,0,3)]:dump(p/'config.json',dict(common_target_offset=o,common_target_count=n,num_wann=n))
            def selection(p):return dict(selected={k:dict(failed=False,receipt=dict(output=str(p),seed=1,converged=True)) for k in ['all_target','Ef_pm2']})
            reg=dict(holdout_seed=2026112507241000,materials={'X':dict(inputs='fake',target_offset=0,target_count=3,
                development_points=[[0.,0.,0.]],baseline=selection(old))})
            dump(out/'registration.json',reg);dump(out/'freeze.json',dict(files={},materials={'X':dict(new=dict(selection(new),total_attempt_seconds=5,wall_seconds=4),baseline_total_attempt_seconds=10)}))
            class FakeAO:
                ef=0.
                def __init__(self,*a):pass
                def bands(self,q):return np.tile([-3.,0.,3.],(len(q),1))
            calls=[]
            class FakeModel:
                def __init__(self,p,mesh):self.mesh=mesh;calls.append((p,mesh))
                def bands(self,q):return np.tile(([0.,3.] if self.mesh==16 else [-3.,0.,3.]),(len(q),1))+.001
            with patch('tools.final24_validation.AO',FakeAO),patch('tools.final24_validation.Model',FakeModel):score(out)
            self.assertEqual(len(calls),2)  # shared all/Ef models interpolated once
            result=load(out/'holdout/results.json')['materials']['X']
            for metric in ['all_target','Ef_pm2']:
                c=result['common'][metric];self.assertEqual((c['offset'],c['count']),(1,2))
                self.assertAlmostEqual(c['new']['all_target']['RMS_meV'],1.)
                self.assertAlmostEqual(c['baseline']['Ef_pm2']['RMS_meV'],1.)
            with self.assertRaises(FileExistsError):score(out)
            self.assertEqual(np.array(load(out/'holdout/points.json')).shape,(1000,3))


if __name__=='__main__':unittest.main()
