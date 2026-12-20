"""
Checks that the simulation is right, not just that it runs.
Run with:  python test_ising.py   (or python -m pytest -q)
"""

import numpy as np

from ising import TC_EXACT, onsager_magnetisation, run, seed, sweep, total_energy


def test_all_up_energy():
    # Every spin has 4 aligned neighbours; 2 bonds per site, each -1.
    spins = np.ones((10, 10), dtype=np.int64)
    assert total_energy(spins) == -2 * 100


def test_checkerboard_energy():
    # Every neighbour is opposite: the highest possible energy, +2 per site.
    L = 10
    spins = np.fromfunction(lambda i, j: 1 - 2 * ((i + j) % 2), (L, L)).astype(np.int64)
    assert total_energy(spins) == 2 * L * L


def test_incremental_energy_matches_recount():
    # sweep() tracks energy and magnetisation by adding up changes; they
    # must agree with recomputing from scratch.
    seed(1)
    spins = np.random.choice(np.array([-1, 1], dtype=np.int64), size=(12, 12))
    E, M = total_energy(spins), spins.sum()
    for T in (1.0, 2.27, 5.0):
        for _ in range(20):
            dE, dM = sweep(spins, T)
            E += dE
            M += dM
        assert E == total_energy(spins)
        assert M == spins.sum()


def test_exact_tc():
    assert abs(TC_EXACT - 2.269185) < 1e-6


def test_low_temperature_matches_onsager():
    # Well below T_c even a modest grid should match the exact
    # infinite-grid magnetisation closely.
    seed(2)
    T = 1.8
    spins = np.ones((32, 32), dtype=np.int64)
    _, m = run(spins, T, 1000, 5000)
    assert abs(np.mean(np.abs(m)) - onsager_magnetisation(np.array([T]))[0]) < 0.01


def test_high_temperature_disordered():
    seed(3)
    spins = np.ones((32, 32), dtype=np.int64)
    _, m = run(spins, 4.0, 1000, 5000)
    assert np.mean(np.abs(m)) < 0.1


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
