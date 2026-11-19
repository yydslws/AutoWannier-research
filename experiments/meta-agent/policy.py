"""Restricted diagnostics-only policy seam for future model-backed adapters."""
from dataclasses import dataclass
from typing import Protocol
@dataclass(frozen=True)
class Proposal:
    action_id:str
    reason:str
class Agent(Protocol):
    def propose(self,observation,allowed_actions,history,remaining_budget)->Proposal:...
class RuleAgent:
    def propose(self,observation,allowed_actions,history,remaining_budget):
        if set(observation)-{'split','projection','per_band_error2','capacity_failure','rank_failure','gauge_min'}:raise ValueError('Non-development observation')
        if observation.get('split')!='development':raise ValueError('Development only')
        if remaining_budget['evaluations']<=0 or remaining_budget['seconds']<=0:raise ValueError('Budget exhausted')
        used={r['action_id'] for r in history};actions=[a for a in allowed_actions if a['id'] not in used]
        if not history:return Proposal('baseline','Registered common baseline')
        projection=observation['projection'];weights=observation['per_band_error2'];n0=len(weights)
        # Retained error-weighted target projection minus a small capacity cost.
        # Expanding capacity gets a reward proportional to high-target-band error.
        denom=max(sum(weights),1e-30)
        def score(a):
            kept=sum(weights[b]*sum(projection[b][i-1] for i in a['pool']) for b in range(n0))/denom
            high=sum(weights[n0*2//3:])/denom
            capacity=(a['num_wann']-n0)/6
            bonus=.25*capacity*(1 if observation.get('capacity_failure') else high)
            return kept+bonus-.01*capacity
        best=min(actions,key=lambda a:(-score(a),a['num_wann'],a['id']))
        return Proposal(best['id'],f'Error-weighted retained AO projection/capacity score={score(best):.9g}; ties smaller nw then ID')
