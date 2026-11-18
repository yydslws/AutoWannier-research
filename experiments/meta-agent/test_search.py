import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from search import Ledger
from catalog import gap_scores

class BudgetAndDiagnosticsTests(unittest.TestCase):
    def test_failure_is_charged_and_budget_cannot_reset(self):
        with tempfile.TemporaryDirectory() as d, patch('search.time.monotonic',side_effect=[100.,110.,110.,140.]):
            ledger=Ledger(Path(d)/'ledger.json',30,2)
            ledger.record(dict(phase='failed_candidate'),evaluations=1)
            self.assertEqual(ledger.remaining(),dict(seconds=0.,evaluations=1))
            receipt=json.loads((Path(d)/'ledger.json').read_text())
            self.assertEqual(receipt['evaluations'],1)
            self.assertEqual(receipt['events'][0]['phase'],'failed_candidate')
    def test_error_weighted_projection_changes_proposal_information(self):
        catalog=dict(mean_lowdin_projection=[[1.,0.],[0.,1.]],
                     actions=[dict(id='a',target_orbitals=[1]),dict(id='b',target_orbitals=[2])])
        a=gap_scores(catalog,[100.,1.]);b=gap_scores(catalog,[1.,100.])
        self.assertGreater(a['a'],a['b']);self.assertGreater(b['b'],b['a'])
        with self.assertRaises(ValueError):gap_scores(catalog,[-1.,1.])

if __name__=='__main__':unittest.main()

class InterruptedSolverTests(unittest.TestCase):
    def test_inflight_candidate_and_guard_rejections_are_charged(self):
        import os
        import subprocess
        from search import invoke
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'solve'
            def interrupt(*args,**kwargs):
                (out/'window-search-progress.json').write_text(json.dumps(dict(
                    history=[dict(valid=True),dict(valid=True),dict(valid=False)],
                    numerical_diagnostics=[dict(valid=True,near_guard_satisfied=False),dict(valid=True),dict(valid=False,reason='infeasible_windows')])))
                raise subprocess.TimeoutExpired('julia',1)
            with patch.dict(os.environ,AW_JULIA='/fake/julia'),patch('search.subprocess.run',side_effect=interrupt):
                result=invoke(dict(window_search_evaluations=4),Path(d),out,1)
            self.assertEqual(result['returncode'],124)
            self.assertEqual(result['evaluations'],4)
            self.assertEqual(result['invalid_candidates'],3)
