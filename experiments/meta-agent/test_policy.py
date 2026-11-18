import unittest
from policy import Proposal, RuleAgent, RandomAgent, validate_proposal

class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.actions=[dict(id='baseline',kind='baseline',num_wann=11),
            dict(id='add-d',kind='add',num_wann=16),
            dict(id='swap-p',kind='swap',num_wann=11)]
        self.budget=dict(evaluations=24,seconds=3600)
    def test_baseline_and_projection_evidence(self):
        agent=RuleAgent()
        self.assertEqual(agent.propose({},self.actions,[],self.budget).action_id,'baseline')
        self.assertEqual(agent.propose({'projection_gap_scores':{'add-d':2,'swap-p':1}},
            self.actions,[dict(action_id='baseline')],self.budget).action_id,'add-d')
    def test_blind_information_and_budget_rejected(self):
        for obs in ({'test_RMS':1},{'holdout_points':[]},{'blind_loss':0}):
            with self.assertRaises(ValueError):RuleAgent().propose(obs,self.actions,[],self.budget)
        with self.assertRaises(ValueError):RuleAgent().propose({},self.actions,[],dict(evaluations=0,seconds=4))
    def test_illegal_action_rejected(self):
        with self.assertRaises(ValueError):validate_proposal(Proposal('not-registered','x'),self.actions)
    def test_random_policy_reproducible_and_no_repeats(self):
        history=[dict(action_id='baseline')]
        self.assertEqual(RandomAgent(10).propose({},self.actions,history,self.budget),
                         RandomAgent(10).propose({},self.actions,history,self.budget))
        with self.assertRaises(ValueError):RuleAgent().propose({},self.actions,
            [dict(action_id=a['id']) for a in self.actions],self.budget)

if __name__=='__main__':unittest.main()
