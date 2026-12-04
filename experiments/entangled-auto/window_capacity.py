import numpy as np


def window_margin(available, num_wann, *, spinor=False, input_spinful=False):
    """Count explicit Bloch eigenstates and Wannier functions in matching units.

    A spinor eigenspectrum already contains one column per spinor state.
    """
    if spinor != input_spinful:
        raise ValueError("Requested counting convention differs from the input spectrum")
    return int(np.min(available)) - num_wann


def select_tier(rows, min_margin=1):
    eligible = [r for r in rows if r["features"][1] >= min_margin]
    return min(eligible, key=lambda r: r["score"]) if eligible else None
