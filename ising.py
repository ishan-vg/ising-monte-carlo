"""
2D Ising model: Metropolis Monte Carlo simulation.

The model: an L x L grid of spins, each +1 (up) or -1 (down), with periodic
edges (the grid wraps around like a torus). Neighbouring spins that point the
same way lower the energy:

    E = -J * sum over neighbour pairs (s_i * s_j),   with J = 1, no field.

At low temperature the spins line up (the grid is magnetised). At high
temperature thermal noise wins and the magnetisation averages to zero. In the
infinite grid the switch happens at Onsager's exact critical temperature

    T_c = 2 / ln(1 + sqrt(2)) ~= 2.269   (units where k_B = J = 1).

Metropolis algorithm, one "sweep" = N = L*L attempted flips:
    1. pick a random spin
    2. compute the energy change dE if it flipped
    3. flip it if dE <= 0, otherwise flip with probability exp(-dE / T)
This produces configurations with the Boltzmann probability exp(-E/T)/Z, so
averages over many sweeps give thermal averages.
"""

import numpy as np
from numba import njit

TC_EXACT = 2.0 / np.log(1.0 + np.sqrt(2.0))


@njit(cache=True)
def total_energy(spins):
    """Energy of the whole grid. Each bond is counted once by only looking
    right and down from every site."""
    L = spins.shape[0]
    E = 0.0
    for i in range(L):
        for j in range(L):
            s = spins[i, j]
            E -= s * (spins[(i + 1) % L, j] + spins[i, (j + 1) % L])
    return E


@njit(cache=True)
def sweep(spins, T):
    """One Metropolis sweep. Returns (change in energy, change in total
    magnetisation) so we don't have to recompute them from scratch."""
    L = spins.shape[0]
    N = L * L
    # A flip can only change the energy by -8, -4, 0, +4 or +8. The two
    # positive values need an acceptance probability; precompute them.
    p4 = np.exp(-4.0 / T)
    p8 = np.exp(-8.0 / T)
    dE_total = 0.0
    dM_total = 0.0
    for _ in range(N):
        i = np.random.randint(L)
        j = np.random.randint(L)
        s = spins[i, j]
        nb = (spins[(i + 1) % L, j] + spins[(i - 1) % L, j]
              + spins[i, (j + 1) % L] + spins[i, (j - 1) % L])
        dE = 2.0 * s * nb  # energy change if s flips to -s
        if dE <= 0.0:
            accept = True
        elif dE == 4.0:
            accept = np.random.random() < p4
        else:
            accept = np.random.random() < p8
        if accept:
            spins[i, j] = -s
            dE_total += dE
            dM_total -= 2.0 * s
    return dE_total, dM_total


@njit(cache=True)
def run(spins, T, n_equil, n_measure):
    """Equilibrate for n_equil sweeps, then record energy and magnetisation
    (both per spin) after each of n_measure sweeps."""
    N = spins.size
    for _ in range(n_equil):
        sweep(spins, T)
    E = total_energy(spins)
    M = float(spins.sum())
    e_series = np.empty(n_measure)
    m_series = np.empty(n_measure)
    for k in range(n_measure):
        dE, dM = sweep(spins, T)
        E += dE
        M += dM
        e_series[k] = E / N
        m_series[k] = M / N
    return e_series, m_series


@njit(cache=True)
def seed(n):
    np.random.seed(n)


def observables(e, m, T, N):
    """Turn per-sweep time series into thermal averages.

    C   (specific heat per spin)      = N * var(e) / T^2
    chi (susceptibility per spin)     = N * var(|m|) / T
    U   (Binder cumulant)             = 1 - <m^4> / (3 <m^2>^2)

    |m| is used because on a finite grid the whole magnetisation can flip
    sign, so <m> would drift to zero even below T_c.
    """
    am = np.abs(m)
    m2 = np.mean(m ** 2)
    return {
        "e": np.mean(e),
        "m": np.mean(am),
        "C": N * np.var(e) / T ** 2,
        "chi": N * np.var(am) / T,
        "U": 1.0 - np.mean(m ** 4) / (3.0 * m2 ** 2),
    }


def with_errors(e, m, T, N, n_blocks=20):
    """Averages plus error bars by blocking: split the series into blocks
    long enough to be roughly independent, compute each observable per
    block, and use the spread between blocks. Consecutive sweeps are
    correlated, so the naive standard error would be too small."""
    full = observables(e, m, T, N)
    size = len(e) // n_blocks
    blocks = [observables(e[b * size:(b + 1) * size], m[b * size:(b + 1) * size], T, N)
              for b in range(n_blocks)]
    err = {k: np.std([b[k] for b in blocks], ddof=1) / np.sqrt(n_blocks) for k in full}
    return full, err


def onsager_magnetisation(T):
    """Exact spontaneous magnetisation of the infinite 2D grid (Onsager/Yang)."""
    T = np.asarray(T, dtype=float)
    out = np.zeros_like(T)
    below = T < TC_EXACT
    out[below] = (1.0 - np.sinh(2.0 / T[below]) ** -4) ** 0.125
    return out
