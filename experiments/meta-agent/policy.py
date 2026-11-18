"""Policy adapter boundary: diagnostics in, an allowed action ID out; no solver access."""
from dataclasses import dataclass
from typing import Protocol
import random

@dataclass(frozen=True)
class Proposal:
    action_id: str
    reason: str

class Agent(Protocol):
    def propose(self, observation: dict, allowed_actions: list, history: list,
                remaining_budget: dict) -> Proposal: ...

class RuleAgent:
    """Deterministic, auditable ordering of physically grouped actions.

    observation contains DEVELOPMENT diagnostics only; no test energies or scores.
    projection_gap_scores is keyed by allowed action ID and is computed from
    missing AO projection in the fixed target set (weighted by development errors).
    """
    def propose(self, observation, allowed_actions, history, remaining_budget):
        if any(k.startswith(('test_', 'holdout_', 'blind_')) for k in observation):
            raise ValueError('Blind diagnostics cannot be supplied to a search policy')
        if remaining_budget['evaluations'] <= 0 or remaining_budget['seconds'] <= 0:
            raise ValueError('Budget exhausted')
        used = {h['action_id'] for h in history}
        actions = [a for a in allowed_actions if a['id'] not in used]
        if not actions:
            raise ValueError('No untried legal action')
        if not history:
            for a in actions:
                if a['kind'] == 'baseline':
                    return Proposal(a['id'], 'Start with the registered baseline')
        gaps = observation.get('projection_gap_scores', {})
        best = min(actions, key=lambda a: (-gaps.get(a['id'], 0.),
                   a['num_wann'], a['id']))
        return Proposal(best['id'], 'Missing target projection score %.8g; ties prefer smaller models then stable action ID' % gaps.get(best['id'], 0.))

class RandomAgent:
    def __init__(self, seed):
        self.rng = random.Random(seed)
    def propose(self, observation, allowed_actions, history, remaining_budget):
        if remaining_budget['evaluations'] <= 0 or remaining_budget['seconds'] <= 0:
            raise ValueError('Budget exhausted')
        used = {h['action_id'] for h in history}
        actions = [a for a in allowed_actions if a['id'] not in used]
        if not history:
            actions = [a for a in actions if a['kind'] == 'baseline']
        if not actions:
            raise ValueError('No untried legal action')
        a = self.rng.choice(actions)
        return Proposal(a['id'], 'Seeded random legal discrete action')

def validate_proposal(proposal, allowed_actions):
    if proposal.action_id not in {a['id'] for a in allowed_actions}:
        raise ValueError('Agent proposed an unregistered action')
    if not isinstance(proposal.reason, str) or not proposal.reason.strip():
        raise ValueError('Agent must explain its decision')
    return proposal
