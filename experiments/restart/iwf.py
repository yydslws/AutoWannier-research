"""Character-smeared IWF in an embedded minimal AO basis (Li & Chan, Eqs. 2, 4–6)."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import expit


def lowdin(metric):
    values, vectors = eigh(metric)
    if values[0] <= 1e-12 * values[-1]:
        raise ValueError("Rank-deficient projected atomic basis")
    return (vectors * values**-0.5) @ vectors.conj().T


def iwf(h, s, indices, sigma=0.05):
    energies, states = eigh(h, s)
    cross = states.conj().T @ s[:, indices]
    reference = cross @ lowdin(s[np.ix_(indices, indices)])
    # Resolve the gauge within exactly degenerate energy blocks.
    blocks = np.split(np.arange(len(energies)), np.flatnonzero(np.diff(energies) > 1e-9) + 1)
    for block in blocks:
        if len(block) > 1:
            _, rotation = eigh(reference[block] @ reference[block].conj().T)
            states[:, block] = states[:, block] @ rotation
            reference[block] = rotation.conj().T @ reference[block]
            cross[block] = rotation.conj().T @ cross[block]
    character = np.clip(np.sum(abs(reference)**2, axis=1), 0, 1)
    # Shifted and scaled logistic, rearranged to avoid endpoint cancellation.
    def weights(center):
        ratio = -np.expm1(-character / sigma) / -np.expm1(-1 / sigma)
        return ratio * expit((character-center)/sigma) / expit((1-center)/sigma)

    center = brentq(lambda x: weights(x).sum() - len(indices), -2, 3)
    projected = weights(center)[:, None] * cross
    frame = states @ projected @ lowdin(projected.conj().T @ projected)
    return frame, character
