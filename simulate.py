"""
Run the simulation over a range of temperatures and grid sizes, save the
numbers to results/results.csv and draw the figures in results/.

    python simulate.py           # full run (a few minutes)
    python simulate.py --quick   # small run to check everything works
"""

import argparse
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ising import TC_EXACT, onsager_magnetisation, run, seed, with_errors

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def temperatures():
    # More points near T_c, where everything interesting happens.
    return np.round(np.concatenate([
        np.linspace(1.5, 2.0, 6),
        np.linspace(2.05, 2.55, 21),
        np.linspace(2.7, 3.5, 5),
    ]), 4)


def scan(L, Ts, n_equil, n_measure):
    """Heat a fully ordered grid step by step. Each temperature starts from
    the last configuration of the previous one, then re-equilibrates."""
    spins = np.ones((L, L), dtype=np.int64)
    rows = []
    for T in Ts:
        e, m = run(spins, T, n_equil, n_measure)
        val, err = with_errors(e, m, T, L * L)
        row = {"L": L, "T": T}
        for k in val:
            row[k] = val[k]
            row[k + "_err"] = err[k]
        rows.append(row)
    return rows


def binder_crossing(rows, L1, L2):
    """Temperature where the Binder cumulant curves of two sizes cross.
    U is size-independent at T_c, so the crossing estimates T_c without
    needing to extrapolate to an infinite grid."""
    a = [r for r in rows if r["L"] == L1]
    b = [r for r in rows if r["L"] == L2]
    T = np.array([r["T"] for r in a])
    d = np.array([ra["U"] - rb["U"] for ra, rb in zip(a, b)])
    # Look only near T_c, where the curves actually cross (far away they
    # both sit at 2/3 or 0 and the difference is just noise).
    mask = (T > 2.1) & (T < 2.45)
    T, d = T[mask], d[mask]
    for k in range(len(d) - 1):
        if d[k] > 0 >= d[k + 1] or d[k] < 0 <= d[k + 1]:
            return T[k] + (T[k + 1] - T[k]) * d[k] / (d[k] - d[k + 1])
    return float("nan")


def plot(rows, sizes):
    Ts_fine = np.linspace(1.5, 3.5, 400)
    panels = [
        ("m", "Magnetisation per spin  ⟨|m|⟩"),
        ("e", "Energy per spin  ⟨e⟩"),
        ("C", "Specific heat per spin  C"),
        ("chi", "Susceptibility per spin  χ"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(sizes)))
    for ax, (key, label) in zip(axes.flat, panels):
        for L, c in zip(sizes, colors):
            r = [x for x in rows if x["L"] == L]
            ax.errorbar([x["T"] for x in r], [x[key] for x in r],
                        yerr=[x[key + "_err"] for x in r],
                        fmt="o-", ms=3.5, lw=1, capsize=2, color=c, label=f"L = {L}")
        if key == "m":
            ax.plot(Ts_fine, onsager_magnetisation(Ts_fine), "k--", lw=1.2,
                    label="exact (infinite grid)")
        ax.axvline(TC_EXACT, color="crimson", ls=":", lw=1.2)
        ax.set_xlabel("Temperature  T  (units of J / k_B)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"2D Ising model, Metropolis Monte Carlo.  Dotted line: exact $T_c$ = {TC_EXACT:.4f}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "observables.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for L, c in zip(sizes, colors):
        r = [x for x in rows if x["L"] == L]
        ax.errorbar([x["T"] for x in r], [x["U"] for x in r],
                    yerr=[x["U_err"] for x in r], fmt="o-", ms=3.5, lw=1,
                    capsize=2, color=c, label=f"L = {L}")
    ax.axvline(TC_EXACT, color="crimson", ls=":", lw=1.2, label="exact $T_c$")
    ax.set_xlim(2.0, 2.6)
    ax.set_xlabel("Temperature  T")
    ax.set_ylabel("Binder cumulant  U")
    ax.set_title("Curves for different sizes cross at $T_c$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "binder.png"), dpi=150)
    plt.close(fig)


def snapshots(L=128, sweeps=3000):
    """Pictures of the grid below, near and above T_c, each started from a
    random (infinitely hot) configuration."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    for ax, (T, name) in zip(axes, [(1.8, "ordered"), (2.27, "critical"), (3.0, "disordered")]):
        spins = np.random.choice(np.array([-1, 1], dtype=np.int64), size=(L, L))
        run(spins, T, sweeps, 1)
        ax.imshow(spins, cmap="gray", interpolation="nearest")
        ax.set_title(f"T = {T}  ({name})")
        ax.axis("off")
    fig.suptitle(f"{L}×{L} grid after {sweeps} sweeps from a random start (white = up, black = down)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "snapshots.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small, fast run")
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    seed(args.seed)
    np.random.seed(args.seed)

    if args.quick:
        sizes, n_equil, n_measure = [8, 16], 500, 2000
    else:
        sizes, n_equil, n_measure = [8, 16, 32, 64], 5000, 40000

    Ts = temperatures()
    rows = []
    for L in sizes:
        t0 = time.time()
        rows += scan(L, Ts, n_equil, n_measure)
        print(f"L = {L:3d}: {len(Ts)} temperatures in {time.time() - t0:6.1f} s")

    with open(os.path.join(OUT, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plot(rows, sizes)
    snapshots(sweeps=300 if args.quick else 3000)

    print(f"\nExact T_c (Onsager): {TC_EXACT:.4f}")
    for L in sizes:
        r = [x for x in rows if x["L"] == L]
        tc = max(r, key=lambda x: x["C"])["T"]
        tx = max(r, key=lambda x: x["chi"])["T"]
        print(f"L = {L:3d}: specific heat peaks at T = {tc:.3f}, susceptibility at T = {tx:.3f}")
    for a, b in zip(sizes, sizes[1:]):
        print(f"Binder crossing L = {a} / {b}: T = {binder_crossing(rows, a, b):.4f}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
