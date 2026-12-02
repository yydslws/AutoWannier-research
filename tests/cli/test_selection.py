"""Selection contract: failures, NA masks, ties, fresh seeds and time budgets."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import autowannier
from workflow.selection import candidates,choose_error,choose_omega,metrics,SEEDS
from workflow.prepare import capacity_decision,prepare_training


def row(omega,error,converged=False):
    return dict(failed=False,Omega=omega,converged=converged,
                development=dict(all_target=dict(RMS_meV=error),Ef_pm2=None))


class Selection(unittest.TestCase):
    def test_capacity_rule_is_strict_and_forced_arms_preserve_prediction(self):
        self.assertEqual(capacity_decision(.299999)['effective_policy'],'scan')
        self.assertEqual(capacity_decision(.3)['effective_policy'],'none')
        self.assertEqual(capacity_decision(0.)['effective_policy'],'scan')
        self.assertEqual(capacity_decision(float('inf'))['effective_policy'],'none')
        self.assertEqual(capacity_decision(.7,'scan')['predicted_policy'],'none')
        self.assertEqual(capacity_decision(.7,'scan')['effective_policy'],'scan')
        for bad in [float('nan'),-.1]:
            with self.assertRaises(ValueError):capacity_decision(bad)

    def test_training_policy_filters_mu_and_does_not_read_development(self):
        from workflow import prepare as prep
        class FakeAO:
            spinful=False
            ef=0.
            types=[[0,1]]
            def bands(self,q):raise AssertionError('Prediction must not load development spectra')
        cfg={'target':{'orbitals':'S:s,S:p'}}
        for outside,expected in [(3.2,6),(3.5,1),(7.,1)]:
            en=np.tile([-5.,-1.,1.,3.,outside],(256,1))
            weight=np.zeros((4,5));weight[:,:4]=np.eye(4)
            with patch.object(prep,'AO',return_value=FakeAO()),patch.object(prep,'training',return_value=(en,weight)),patch.object(prep.np,'loadtxt',return_value=np.array([16])),patch.object(prep,'column_pool',return_value=list(range(1,6))):
                cs,_,info=prepare_training(cfg,Path('/unused'),'auto')
            self.assertEqual(len(cs),expected)
            self.assertAlmostEqual(info['capacity_rule']['isolation_gap_eV'],outside-3.)
            self.assertIsNone(info['capacity_rule']['gap_below_eV'])
            self.assertTrue(all(c['id'].endswith('-mu0') for c in cs))
            self.assertTrue(all(c['config']['scdm_mu']==2.2 for c in cs))
            self.assertTrue(all(c['config']['scdm_sigma']==1.6 for c in cs))

    def test_omega_does_not_prefilter_by_error_or_convergence(self):
        rows=[dict(failed=True,Omega=-100),row(5,1,True),row(2,9),row(2,0)]
        self.assertEqual(choose_omega(rows),2)
        self.assertEqual(choose_error(rows,'all_target'),3)
        self.assertIsNone(choose_error(rows,'Ef_pm2'))
        self.assertIsNone(choose_omega([dict(failed=True)]))

    def test_error_choice_prefers_converged_endpoint_on_tie(self):
        # ZrNCl prospective case: unconverged 1.0760 vs converged 1.0761 meV.
        rows=[row(1,1.0766,True),row(1,1.0761,True),row(1,1.0760),row(1,1.0764),row(1,1.1553,True)]
        self.assertEqual(choose_error(rows,'all_target'),1)
        # A clearly better unconverged endpoint still wins.
        self.assertEqual(choose_error([row(1,1.2,True),row(1,1.0)],'all_target'),1)
        # No converged endpoint in the tie: plain error order.
        self.assertEqual(choose_error([row(1,1.0001),row(1,1.0)],'all_target'),1)

    def test_candidates_keep_order_budget_and_capacity_failures(self):
        a=dict(num_wann=2,scdm_column_pool=[1,2,3,4,5],scdm_mu=2.,scdm_sigma=.2)
        b=dict(a,num_wann=4)
        en=np.tile([-5.,-1.,1.,3.,7.],(256,1))
        cs=candidates(a,b,en,-1,1,0,2,1)
        self.assertEqual(len(cs),14)
        self.assertEqual([c['id'] for c in cs[:4]],['new-A','B','grid-extra0-mu0','grid-extra0-mu1'])
        self.assertEqual(cs[0]['config']['scdm_frozen_bounds'],[-1.1,2.])
        self.assertAlmostEqual(cs[2]['config']['scdm_mu'],.8)
        self.assertEqual(cs[2]['config']['scdm_frozen_bounds'],[-1.1,2.8])
        self.assertEqual(cs[-1]['error'],'Wannier dimension exceeds input manifold')
        self.assertEqual(a['num_wann'],2)
        self.assertNotIn('spread_form',a)
        self.assertTrue(all(c['config']['mlwf_seconds']==600 for c in cs))

    def test_mask_uses_reference_energies_and_empty_near_is_na(self):
        m=metrics(np.array([[-3.,0.]]),np.array([[-2.,3.]]),0.)
        self.assertEqual(m['Ef_pm2']['RMS_meV'],3000)
        self.assertEqual(m['outside_Ef_pm2']['RMS_meV'],1000)
        self.assertIsNone(metrics(np.array([[-3.]]),np.array([[-2.]]),0.)['Ef_pm2'])

    def test_cli_runs_all_screens_freezes_choice_then_four_fresh_seeds(self):
        from workflow import run as driver
        calls=[];directory=None
        cs=[dict(id=str(i),error=None,config=dict(mlwf_seconds=600.,common_target_count=1)) for i in range(14)]
        class FakeServer:
            def __init__(self,*args): self.log=io.StringIO()
            def close(self):self.log.close()
            def invoke(self,cfg,out):
                if cfg['mlwf_seconds']==3600:
                    self_choice=json.loads((directory/'choices.json').read_text())
                    assert self_choice['candidate_ids']['all_target']=='0'
                out.mkdir(parents=True)
                for name in ('H_k_wann.h5','U_optimized.h5','W_AO.h5','disentangle-report.json'):
                    (out/name).write_text('fixture')
                calls.append(cfg)
                return dict(success=True,report=dict(orthonormality_error=0.,final_frozen_projector_error=0.,
                    subspace_change_after_MLWF=0.,Omega=float(-cfg['mlwf_initial_global_seed']),
                    MLWF_projected_gradient_inf=1e-4,MLWF_converged=False,MLWF_seconds=1.,
                    MLWF_iterations_actual=1,MLWF_stop_reason='time_limit'))
        class FakeModel:
            def __init__(self,*a,**k):pass
            def bands(self,q):return np.zeros((224,1))
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);directory=d/'out'
            (d/'cfg.json').write_text('{"target_count":1}')
            (d/'dev.json').write_text('[]')
            for name in ('hamiltonians_pred.h5','overlaps.h5','info.json','lat.dat','rlat.dat',
                         'site_positions.dat','orbital_types.dat','element.dat'):
                (d/name).write_text('fixture')
            with patch.object(driver,'prepare',return_value=(cs,np.zeros((224,3)),np.zeros((224,1)),dict(fermi_level=0.))),patch.object(driver,'Server',FakeServer),patch.object(driver,'Model',FakeModel),redirect_stdout(io.StringIO()):
                rc=autowannier.main(['select','--config',str(d/'cfg.json'),'--deeph_dir',str(d),
                    '--development-kpoints',str(d/'dev.json'),'--scdm_dir',str(directory),'--workers','1'])
            self.assertEqual(rc,0)
            self.assertEqual(len(calls),18) # shared all-target and Ef+-2 config
            self.assertEqual([c['mlwf_seconds'] for c in calls],[600]*14+[10800]*4)
            self.assertEqual([c['mlwf_initial_global_seed'] for c in calls[-4:]],SEEDS)
            result=json.loads((directory/'result.json').read_text())
            chosen=result['selected']['all_target']['receipt']
            self.assertEqual(chosen['seed'],SEEDS[-1])
            self.assertFalse(chosen['converged'])
            with self.assertRaises(FileExistsError):
                autowannier.main(['select','--config',str(d/'cfg.json'),'--deeph_dir',str(d),
                    '--development-kpoints',str(d/'dev.json'),'--scdm_dir',str(directory)])

    def test_no_scan_runs_four_confirmations_without_screen(self):
        from workflow import run as driver
        calls=[]
        class FakeServer:
            def __init__(self,*args):self.log=io.StringIO()
            def close(self):self.log.close()
            def invoke(self,cfg,out):
                self_choices=json.loads((out.parents[3]/'choices.json').read_text())
                assert self_choices['candidate_ids']['all_target']=='grid-extra0-mu0'
                calls.append(cfg);out.mkdir(parents=True)
                for name in ('H_k_wann.h5','U_optimized.h5','W_AO.h5','disentangle-report.json'):
                    (out/name).write_text('fixture')
                return dict(success=True,report=dict(orthonormality_error=0.,final_frozen_projector_error=0.,
                    subspace_change_after_MLWF=0.,Omega=float(-cfg['mlwf_initial_global_seed']),
                    MLWF_projected_gradient_inf=0.,MLWF_converged=True,MLWF_seconds=1.,
                    MLWF_iterations_actual=1,MLWF_stop_reason='optimizer_criterion'))
        class FakeModel:
            def __init__(self,*a,**k):pass
            def bands(self,q):return np.zeros((224,1))
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);out=d/'out';(d/'cfg.json').write_text('{}');(d/'dev.json').write_text('[]')
            for name in ('hamiltonians_pred.h5','overlaps.h5','info.json','lat.dat','rlat.dat','site_positions.dat','orbital_types.dat','element.dat'):
                (d/name).write_text('fixture')
            cs=[dict(id='grid-extra0-mu0',error=None,config=dict(mlwf_seconds=600.,num_wann=1))]
            info=dict(fermi_level=0.,target_count=1,capacity_rule=dict(effective_policy='none'))
            with patch.object(driver,'prepare',return_value=(cs,np.zeros((224,3)),np.zeros((224,1)),info)),patch.object(driver,'Server',FakeServer),patch.object(driver,'Model',FakeModel),redirect_stdout(io.StringIO()):
                rc=autowannier.main(['select','--config',str(d/'cfg.json'),'--deeph_dir',str(d),'--development-kpoints',str(d/'dev.json'),'--scdm_dir',str(out),'--capacity-policy','auto','--workers','1'])
            self.assertEqual(rc,0)
            self.assertEqual([c['mlwf_seconds'] for c in calls],[10800]*4)
            result=json.loads((out/'result.json').read_text())
            self.assertEqual(result['screen'],[])
            self.assertFalse(result['screen_performed'])
            self.assertEqual(result['selected']['all_target']['receipt']['seed'],SEEDS[-1])

if __name__=='__main__':unittest.main()
