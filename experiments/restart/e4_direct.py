"""Direct Hermitian hopping fits for the E4 same-support controls."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from r2_core import GUARD_SCALE, LAMBDA0, adj


class Hoppings:
    """Independent complex entries, enforcing A(-R) = A(R)† exactly."""

    def __init__(self, translations, size):
        index = {tuple(r): i for i, r in enumerate(translations)}
        self.partner = np.array([index[tuple(-r)] for r in translations])
        self.shape = (len(translations), size, size)
        labels = np.arange(np.prod(self.shape)).reshape(self.shape)
        partners = labels[self.partner].swapaxes(1, 2)
        self.free = labels[labels <= partners]
        self.paired = labels[labels < partners]

    def pack(self, blocks):
        flat = blocks.ravel()
        return np.r_[flat[self.free].real, flat[self.paired].imag]

    def unpack(self, x):
        blocks = np.zeros(self.shape, dtype=complex)
        blocks.flat[self.free] = x[:len(self.free)]
        blocks.flat[self.paired] += 1j * x[len(self.free):]
        reflected = adj(blocks[self.partner])
        reflected.flat[self.free] = 0
        return blocks + reflected

    def gradient(self, blocks):
        full = blocks + adj(blocks[self.partner])
        result = self.pack(full)
        result[:len(self.free)][~np.isin(self.free, self.paired)] *= 0.5
        return result


def fourier(phase, blocks):
    return (phase @ blocks.reshape(len(blocks), -1)).reshape(len(phase), *blocks.shape[1:])


def fit_direct(r, h0, dev, check, target, ef, nonorthogonal, seed, maxiter=15000):
    basis = Hoppings(r, h0.shape[1])
    phase = np.exp(2j * np.pi * dev @ r.T)
    guard_phase = np.exp(2j * np.pi * np.vstack([dev, check]) @ r.T)
    weights = np.where(abs(target - ef) <= 2, 4., 1.)
    weights /= weights.sum()
    initial = basis.pack(h0)
    if seed:
        initial += np.random.default_rng(seed).normal(0, 1e-4, len(initial))
    block_size = len(initial)
    identity = np.zeros_like(h0)
    identity[(r == 0).all(axis=1)] = np.eye(h0.shape[1])
    if nonorthogonal:
        initial = np.r_[initial, basis.pack(identity)]

    def objective(x):
        hk = fourier(phase, basis.unpack(x[:block_size]))
        guard = 0.
        if nonorthogonal:
            sk = fourier(guard_phase, basis.unpack(x[block_size:]))
            lam, v = np.linalg.eigh(sk)
            if lam.min() <= 0:
                # Reject indefinite line-search trials with a finite descent direction.
                k, j = np.unravel_index(lam.argmin(), lam.shape)
                vk = v[k, :, j]
                grad = -np.outer(vk, vk.conj())[None] * guard_phase[k].conj()[:, None, None]
                return 1e10 - lam[k, j], np.r_[np.zeros(block_size), basis.gradient(grad)]
            violation = np.maximum(0., np.log(LAMBDA0 / lam))
            scale = GUARD_SCALE / len(sk)
            guard = scale * np.sum(violation**2)
            slope = -2 * scale * violation / lam
            gs = fourier(guard_phase.conj().T, (v * slope[:, None, :]) @ adj(v))
            eig = [eigh(h, s, check_finite=False) for h, s in zip(hk, sk)]
            levels, vectors = map(np.asarray, zip(*eig))
        else:
            levels, vectors = np.linalg.eigh(hk)
        levels = levels[:, :target.shape[1]]
        vectors = vectors[:, :, :target.shape[1]]
        diff = levels - target
        weighted = vectors * (2 * weights * diff)[:, None, :]
        gh = basis.gradient(fourier(phase.conj().T, weighted @ adj(vectors)))
        if nonorthogonal:
            gs -= fourier(phase.conj().T, (weighted * levels[:, None, :]) @ adj(vectors))
            gh = np.r_[gh, basis.gradient(gs)]
        return np.sum(weights * diff**2) + guard, gh

    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      options=dict(maxiter=maxiter, maxfun=100000, ftol=1e-14, gtol=1e-7))
    h = basis.unpack(result.x[:block_size])
    s = basis.unpack(result.x[block_size:]) if nonorthogonal else identity
    return h, s, result
