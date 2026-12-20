"""Task 35: tell true missing / spurious levels apart from small shifts across a window edge.

Per k, AO and Wannier levels in the window extended by `edge` on both sides are matched
order-preservingly, with SKIPS allowed on both sides (dynamic programming):

  * skipping a level inside the strict window costs `skip_in` (a large constant), so covering
    the original in-window levels comes first; skipping a level in the edge buffer is free;
  * a pair is allowed only if
      - both levels are inside the window and |dE| <= max_in (50 meV; 30 meV as a check), or
      - one is inside and one is in the buffer ON THE SAME SIDE (a crossing) and |dE| <= edge, or
      - both are in the buffer (allowed so the order is not forced, never scored);
  * among equally covering matchings the summed |dE| is minimal.

Results per k: errors of the pairs that contain an in-window AO target (crossing pairs included);
`miss` = in-window AO levels left unmatched (true missing), `spur` = in-window Wannier levels left
unmatched (true spurious), `cross_lo/hi` = crossing pairs per side, `suspect` = min(miss, spur):
in-window levels that could only be paired beyond `max_in` (look at the spectrum), and the
strict-window counts of offgrid_metrics for reference. The local window around E_F reuses the
global pairing (no second truncation).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np


def match_with_edge(ao, wan, wlo, whi, edge=0.015, max_in=0.050, skip_in=10.0):
    """Return (pairs, ao_levels, w_levels, ao_in, w_in) for one k; pairs are index tuples."""
    a = np.sort(np.asarray(ao, float)); w = np.sort(np.asarray(wan, float))
    a = a[(a >= wlo - edge) & (a <= whi + edge)]
    w = w[(w >= wlo - edge) & (w <= whi + edge)]
    ain = (a >= wlo) & (a <= whi); win = (w >= wlo) & (w <= whi)
    side = lambda x: -1 if x < wlo else (1 if x > whi else 0)
    m, n = len(a), len(w)
    INF = 1e30
    dp = np.full((m + 1, n + 1), INF); dp[0, 0] = 0.0
    mv = np.zeros((m + 1, n + 1), np.int8)                     # 1 skip a, 2 skip w, 3 pair
    for i in range(m + 1):
        for j in range(n + 1):
            if i == 0 and j == 0:
                continue
            best, how = INF, 0
            if i > 0:
                c = dp[i - 1, j] + (skip_in if ain[i - 1] else 0.0)
                if c < best: best, how = c, 1
            if j > 0:
                c = dp[i, j - 1] + (skip_in if win[j - 1] else 0.0)
                if c < best: best, how = c, 2
            if i > 0 and j > 0:
                x, y = a[i - 1], w[j - 1]; d = abs(x - y)
                sx, sy = side(x), side(y)
                ok = (sx == 0 and sy == 0 and d <= max_in) or \
                     ((sx == 0) != (sy == 0) and (sx + sy) != 0 and d <= edge) or \
                     (sx != 0 and sy != 0)
                if ok:
                    c = dp[i - 1, j - 1] + d
                    if c < best: best, how = c, 3
            dp[i, j], mv[i, j] = best, how
    pairs = []
    i, j = m, n
    while i > 0 or j > 0:
        h = mv[i, j]
        if h == 3: pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif h == 1: i -= 1
        else: j -= 1
    pairs.reverse()
    return pairs, a, w, ain, win


def decompose_edge(ao, wan, wlo, whi, ef=None, edge=0.015, max_in=0.050, local_half=0.05,
                   ao_outside_known=True) -> Dict[str, object]:
    """Counts and pair errors for one k (see module doc). Energies in eV, errors in meV."""
    a_all = np.sort(np.asarray(ao, float))
    if not ao_outside_known:          # no AO outside the window: crossings cannot be confirmed
        a_all = a_all[(a_all >= wlo) & (a_all <= whi)]
    pairs, a, w, ain, win = match_with_edge(a_all, wan, wlo, whi, edge, max_in)
    pa = {i for i, _ in pairs}; pw = {j for _, j in pairs}
    errs, cross_lo, cross_hi = [], 0, 0
    for i, j in pairs:
        if ain[i] or win[j]:
            errs.append((w[j] - a[i]) * 1000.0)
        if ain[i] != win[j]:
            if min(a[i], w[j]) < wlo: cross_lo += 1
            else: cross_hi += 1
    miss = [i for i in range(len(a)) if ain[i] and i not in pa]
    spur = [j for j in range(len(w)) if win[j] and j not in pw]
    nA, nW = int(ain.sum()), int(win.sum())
    out = {"n_target": nA, "errs": np.asarray(errs), "miss": len(miss), "spur": len(spur),
           "cross_lo": cross_lo, "cross_hi": cross_hi, "suspect": min(len(miss), len(spur)),
           "strict_sp": max(0, nW - nA), "strict_ms": max(0, nA - nW),
           "miss_E": [float(a[i]) for i in miss], "spur_E": [float(w[j]) for j in spur]}
    if ef is not None:
        lo, hi = ef - local_half, ef + local_half
        out["loc_miss"] = sum(1 for i in miss if lo <= a[i] <= hi)
        out["loc_spur"] = sum(1 for j in spur if lo <= w[j] <= hi)
    return out


def score_edge(points, ao_full, wan, win, ef, edge=0.015, max_in=0.050, local_half=0.05,
               outside_known: Optional[Sequence[bool]] = None):
    wlo, whi = win
    keys = ("n_target", "miss", "spur", "cross_lo", "cross_hi", "suspect", "strict_sp", "strict_ms", "loc_miss", "loc_spur")
    tot = {k: 0 for k in keys}
    errs, worst, true_k = [], (0.0, None), []
    for i, k in enumerate(points):
        known = True if outside_known is None else bool(outside_known[i])
        d = decompose_edge(ao_full[i], wan[i], wlo, whi, ef, edge, max_in, local_half, known)
        for key in keys:
            tot[key] += d[key]
        errs.extend(d["errs"].tolist())
        if len(d["errs"]) and np.max(np.abs(d["errs"])) > worst[0]:
            worst = (float(np.max(np.abs(d["errs"]))), [round(float(x), 4) for x in k])
        if d["miss"] or d["spur"]:
            true_k.append({"k": [round(float(x), 4) for x in k], "miss_rel_ef": [round(x - ef, 4) for x in d["miss_E"]],
                           "spur_rel_ef": [round(x - ef, 4) for x in d["spur_E"]]})
    e = np.abs(np.asarray(errs)) if errs else np.zeros(1)
    return {**tot, "rms_meV": float(np.sqrt(np.mean(e ** 2))), "p95_meV": float(np.percentile(e, 95)),
            "max_meV": float(e.max()), "worst_k": worst[1], "true_defect_k": true_k}
