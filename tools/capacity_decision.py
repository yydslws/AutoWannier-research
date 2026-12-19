#!/usr/bin/env python3
"""Task 06: decide whether the next candidate needs more outer bands (NB), more Wannier
functions (NW), a denser k-mesh, or a different optimisation strategy.

Only internal diagnostics are used (never the independent off-grid set):
  * outer coverage: does the solved outer spectrum bracket the window with a buffer
    (WindowBracket / inertia counts / energies of the outermost solved states),
  * nf_max / nfz_max: max states inside the target / frozen window over build points,
  * build-point completeness and the parent's selection k-path errors (report.json),
  * the effect of the previous change (history).

Rules (in order), mirroring the task table:
  R1 outer spectrum does not bracket the window, or the outer cut is closer than the
     buffer to the frozen window              -> raise NB (keep NW, reuse solved states)
  R2 NW below the necessary floor (frozen states need NW >= nfz_max + 1 and the target
     needs NW >= nf_max)                        -> raise NW to the floor plus headroom
  R5 missing went down but spurious went up a lot -> change strategy / frozen range
  R3 build points complete, selection points miss states, and the last NW increase
     helped                                     -> raise NW again (atomic-subspace ladder)
  R4 build points complete, selection points miss states, NW increase did not help
                                                -> compare smoothness / denser k-mesh, not NB
  accept / back-probe: errors within tolerance -> accept, after one smaller-NW probe
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class Trial:
    nb: int
    nw: int
    kmesh: Sequence[int]
    strategy: str              # e.g. "split", "joint", "staged"
    sel_rms_mev: float         # selection k-path (internal) RMS
    sel_sp: int
    sel_ms: int
    build_ms: int = 0          # missing at build points (0 when frozen states are complete)
    max_err_mev: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def next_nb(cur_nb: int, n_ao: int, cap: int = 384) -> Optional[int]:
    """Same growth law as AOWindowBudget.next_bracket_num_band (x1.6 or +32, capped)."""
    hard = min(n_ao - 2, max(cap, cur_nb))
    if cur_nb >= hard:
        return None
    prop = min(hard, max(math.ceil(1.6 * cur_nb), cur_nb + 32))
    return prop if prop > cur_nb else None


def _helped(prev: Trial, cur: Trial, rel: float = 0.1) -> bool:
    """A change helped if RMS fell by >= rel, or sp+ms fell by >= max(2, 30%)."""
    bad_prev, bad_cur = prev.sel_ms + prev.sel_sp, cur.sel_ms + cur.sel_sp
    if bad_prev - bad_cur >= max(2, math.ceil(0.3 * bad_prev)):
        return True
    return cur.sel_rms_mev < (1.0 - rel) * prev.sel_rms_mev


def decide(
    history: List[Trial],
    *,
    n_ao: int,
    nf_max: int,
    nfz_max: int,
    outer_brackets: bool = True,
    outer_margin_eV: Optional[float] = None,
    buffer_eV: float = 0.3,
    tol_meV: float = 5.0,
    headroom: float = 0.25,
    nw_step: float = 1.25,
    probed_back: bool = False,
) -> Dict[str, Any]:
    cur = history[-1]
    prev = history[-2] if len(history) >= 2 else None
    out = {"nb": cur.nb, "nw": cur.nw, "kmesh": list(cur.kmesh), "strategy": cur.strategy}
    # R1 outer coverage
    if not outer_brackets or (outer_margin_eV is not None and outer_margin_eV < buffer_eV):
        nb = next_nb(cur.nb, n_ao)
        if nb is None:
            return {**out, "action": "stop", "rule": "R1", "reason": "outer NB at RAM/dimension cap"}
        return {**out, "nb": nb, "action": "raise_nb", "rule": "R1",
                "reason": f"outer spectrum not bracketed with {buffer_eV} eV buffer (margin={outer_margin_eV})"}
    # R2 necessary NW floor
    floor = max(nf_max, nfz_max + 1)
    if cur.nw < floor:
        nw = int(math.ceil(floor * (1.0 + headroom)))
        return {**out, "nw": min(nw, cur.nb), "action": "raise_nw_floor", "rule": "R2",
                "reason": f"NW={cur.nw} below floor max(nf_max={nf_max}, nfz_max+1={nfz_max + 1})"}
    ok = cur.sel_rms_mev <= tol_meV and cur.sel_sp == 0 and cur.sel_ms == 0
    if prev is not None:
        dms = cur.sel_ms - prev.sel_ms
        dsp = cur.sel_sp - prev.sel_sp
        # R5 trade-off: fewer missing but many more spurious -> strategy, not capacity
        if dms < 0 and dsp >= max(5, 2 * abs(dms)):
            return {**out, "action": "change_strategy", "rule": "R5",
                    "reason": f"missing {prev.sel_ms}->{cur.sel_ms} but spurious {prev.sel_sp}->{cur.sel_sp}"}
    if ok:
        if not probed_back and prev is not None and cur.nw > prev.nw:
            nw_b = (prev.nw + cur.nw) // 2
            if prev.nw < nw_b < cur.nw:
                return {**out, "nw": nw_b, "action": "probe_smaller_nw", "rule": "accept",
                        "reason": f"within tolerance at NW={cur.nw}; probe NW={nw_b} once"}
        return {**out, "action": "accept", "rule": "accept", "reason": "selection errors within tolerance"}
    if cur.build_ms > 0:
        return {**out, "nw": min(cur.nb, int(math.ceil(cur.nw * nw_step))), "action": "raise_nw", "rule": "R3",
                "reason": "target states lost already at build points"}
    nw_raised_last = prev is not None and cur.nw > prev.nw
    if prev is None or (nw_raised_last and _helped(prev, cur)):
        nw = min(cur.nb - 1, int(math.ceil(cur.nw * nw_step)))
        if nw > cur.nw:
            return {**out, "nw": nw, "action": "raise_nw", "rule": "R3",
                    "reason": "build points complete, selection points miss/err; NW increase helped (or first step)"}
    if nw_raised_last and not _helped(prev, cur):
        # back-probe between the last two NW once, then go to the mesh
        if not probed_back and prev.nw + 1 < cur.nw:
            return {**out, "nw": (prev.nw + cur.nw) // 2, "action": "probe_smaller_nw", "rule": "R4",
                    "reason": f"NW {prev.nw}->{cur.nw} gave no gain; probe between, then refine mesh"}
    km = [k + 1 if k > 1 else k for k in cur.kmesh]
    return {**out, "kmesh": km, "action": "refine_kmesh", "rule": "R4",
            "reason": "build points complete, extra NW no longer helps: compare smoothness / denser mesh, not NB"}
