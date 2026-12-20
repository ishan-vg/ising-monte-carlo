# 2D Ising model: Metropolis Monte Carlo

A simulation of the 2D Ising model, the standard model of a magnet. It finds the
temperature where the magnet loses its magnetisation and compares it with the
exact answer.

![Observables](results/observables.png)

## The model

An L × L grid of spins, each pointing up (+1) or down (−1). The edges wrap
around (periodic boundaries). Neighbouring spins that point the same way have
lower energy:

E = −J Σ⟨ij⟩ sᵢ sⱼ  (J = 1, no external field, k_B = 1)

When the grid is cold, the spins line up and the grid is magnetised. When it is
hot, thermal noise wins and the magnetisation averages to zero. For an
infinitely large grid, Onsager solved the model exactly in 1944. The switch
happens at **T_c = 2 / ln(1 + √2) ≈ 2.2692**.

## Method

**Metropolis algorithm.** Pick a random spin and work out the energy change ΔE
if it flipped. If ΔE ≤ 0, flip it. Otherwise flip it with probability
exp(−ΔE / T). Repeating this samples grids with the Boltzmann probability, so
averages over the run are thermal averages. A flip can only change the energy
by −8, −4, 0, +4 or +8, so the two acceptance probabilities are worked out once
per sweep. One sweep is L² attempted flips.

**Runs.** Sizes L = 8, 16, 32 and 64. There are 32 temperatures from 1.5 to
3.5, packed more closely near T_c. Each temperature gets 5,000 sweeps to settle
and then 40,000 measured sweeps. The scan starts from a fully aligned grid and
heats it step by step. The inner loop is compiled with Numba. The full run
takes about 6 minutes on a laptop.

**Measured quantities, per spin:**

| Quantity | Formula | What it shows |
|---|---|---|
| Magnetisation | ⟨\|m\|⟩ | How aligned the spins are |
| Energy | ⟨e⟩ | |
| Specific heat | C = N (⟨e²⟩ − ⟨e⟩²) / T² | Energy fluctuations; peaks at T_c |
| Susceptibility | χ = N (⟨m²⟩ − ⟨\|m\|⟩²) / T | Magnetisation fluctuations; peaks at T_c |
| Binder cumulant | U = 1 − ⟨m⁴⟩ / (3⟨m²⟩²) | Same for every size at T_c |

The magnetisation uses |m|. On a finite grid the whole grid can flip from up to
down over time, so plain ⟨m⟩ would drift to zero even below T_c.

**Error bars** come from blocking. Each run is split into 20 blocks, every
quantity is computed per block, and the error comes from the spread between
blocks. Neighbouring sweeps are correlated, so the usual standard error would
make the errors look smaller than they are.

## Results

| | Estimate of T_c |
|---|---|
| Exact (Onsager) | **2.2692** |
| Binder crossing, L = 8 / 16 | 2.2699 |
| Binder crossing, L = 16 / 32 | 2.2697 |
| Binder crossing, L = 32 / 64 | 2.2780 |
| Specific heat peak, L = 8 → 64 | 2.325, 2.350, 2.300, 2.300 |
| Susceptibility peak, L = 8 → 64 | 2.550, 2.425, 2.325, 2.300 |

![Binder cumulant](results/binder.png)

What the results show:

1. **Below T_c the simulation matches the exact result.** Away from T_c the
   magnetisation follows Onsager's curve, M = (1 − sinh⁻⁴(2/T))^(1/8), dashed
   in the plot. Near T_c it smears out because a finite grid cannot have a
   sharp transition.
2. **The peaks grow and move towards T_c as the grid gets bigger.** In an
   infinite grid the susceptibility diverges and the specific heat diverges
   slowly (logarithmically). In a finite grid they are capped. The peak
   temperature moves towards T_c roughly as 1/L, which is why the peaks sit
   above 2.27 here.
3. **The Binder crossing gives the most accurate T_c.** At T_c the Binder
   cumulant is the same for every grid size, so the curves for two sizes cross
   there with almost no finite-size correction. The two smaller pairs land
   within 0.0007 of the exact value.
4. **The largest pair is the least accurate, and the reason is the algorithm.**
   Near T_c, Metropolis slows down badly. Spins form large clusters, and
   flipping one spin at a time takes about L² sweeps (z ≈ 2.17) to make an
   independent new grid. So for L = 64 the 40,000 sweeps contain far fewer
   independent samples, which shows as larger error bars near T_c. The fix is
   a cluster algorithm (Swendsen–Wang or Wolff), which flips whole clusters at
   once and almost removes this slowdown. See "Next steps".

![Snapshots](results/snapshots.png)

**Snapshots.** These start from a random grid and run 3,000 sweeps. At
T = 3.0 there are only small, short-lived patches. At T = 2.27 there are
clusters of every size, which is what a critical point looks like. At T = 1.8
the grid did **not** become fully aligned. It got stuck as two stripes, one up
and one down, that wrap around the grid. This is a known effect when you cool
quickly from a random start. A stripe across the whole periodic grid has flat
walls, so there is almost no energy pushing it to shrink, and Metropolis takes
an extremely long time to remove it. This is why the temperature scan above
starts from an aligned grid instead.

## Checks

`test_ising.py` tests the physics, not only that the code runs:

- The energy of an all-up grid (−2N) and of a checkerboard grid (+2N).
- The energy and magnetisation that `sweep` tracks step by step match a full
  recount after many sweeps.
- The exact value of T_c.
- At T = 1.8, the simulated ⟨|m|⟩ agrees with Onsager's exact value to within
  0.01.
- At T = 4.0, the grid is disordered.

## Running it

```
pip install -r requirements.txt
python test_ising.py          # the checks
python simulate.py --quick    # about 10 seconds, small grids
python simulate.py            # full run, about 6 minutes
```

The output goes to `results/`: `results.csv` with every number and its error
bar, plus the three figures.

## Files

- `ising.py`: the model, the Metropolis sweep, the measurements and the error
  bars
- `simulate.py`: the temperature scan, the figures and the T_c estimates
- `test_ising.py`: the correctness checks

## Next steps

- **Wolff cluster algorithm.** Flips whole clusters, which removes most of the
  slowdown near T_c. Compare autocorrelation times against Metropolis for each
  L.
- **Critical exponents from finite-size scaling.** Peak χ should grow as
  L^(γ/ν), with γ/ν = 7/4, and ⟨|m|⟩ at T_c should shrink as L^(−β/ν), with
  β/ν = 1/8. Fit these from the data and compare with the exact values.
- **Autocorrelation time.** Measure it directly instead of relying on fixed
  blocks.
