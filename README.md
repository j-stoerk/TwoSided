# TwoSided

**Certified ion-transport surrogates for battery electrode microstructures.**

How fast a lithium-ion cell can charge depends largely on how easily ions move through the electrolyte-filled pores of its electrodes. This is summarised by the effective ionic conductivity κ_eff = κ·ε/τ (porosity ε, tortuosity factor τ). The Bruggeman relation is quick but known to be inaccurate for real electrodes. Solving the transport equation on a 3D image is accurate but slow.

TwoSided aims for something in between: a neural surrogate that predicts **two fields** for a 3D microstructure, a potential and a current. By two classical variational principles these give a **guaranteed upper and lower bound** on κ_eff, whatever the network weights. The width of that bracket is a built-in error estimate. If a specification lies outside the bracket, the decision is certified without a solver run.

> **Status: early.** The bound mathematics, a reference solver, a synthetic microstructure generator and baselines are implemented and tested. The surrogate, the dataset and the TauFactor cross-check are not built yet.

## The two bounds

For conduction in the pore phase of a voxel image (inlet plane at potential 1, outlet at 0, no-flux sides), the discretised problem is a resistor network with conductance *G*:

| Principle | Admissible field | Gives |
|---|---|---|
| Dirichlet (minimum potential energy) | **any** potential φ | E(φ) ≥ G, an **upper** bound |
| Thomson (minimum complementary energy) | flux *q* that is zero through closed faces and conserved in every voxel | I(q)² / W(q) ≤ G, a **lower** bound |

Relative conductivity is σ_rel = G·n_x/(n_y·n_z), and τ = ε/σ_rel. The bounds bracket the *discrete* solution; discretisation error is a separate question.

**The open question.** Any potential gives an upper bound for free. A lower bound needs an exactly conserved flux. `project_flux` makes any guess conserved, but that costs one linear solve, which defeats the purpose. The core research question is how a network can output a conserved, wall-respecting flux cheaply, for example through a discrete vector potential or a few warm-started solver iterations, and how much accuracy that costs.

## What solve-free fields give today

`scripts/demo.py` on 32³ synthetic volumes. The naive fields need no solve: a linear potential ramp (upper bound), and unit current through every straight lane that is open across the whole volume (lower bound).

```
case                      eps_el   exact Brugg1.5 naive lo naive hi    tau
open, eps 0.45             0.449  0.2240   0.3010   0.0156   0.3807   2.00
calendered, eps 0.30       0.298  0.0452   0.1630   0.0000   0.2056   6.60
eps 0.35 + 6 % CBD         0.348  0.1068   0.2056   0.0068   0.2676   3.26
same + 10 % dry pores      0.313  0.0722   0.1755   0.0010   0.2345   4.34
```

The brackets are correct but far too wide to be useful. Closing them cheaply is the surrogate's job. Two caveats: 32³ voxels with particle radius 3 is far below a representative volume, so these numbers illustrate the method and are not material properties; and carbon-binder is treated as insulating here.

## Plan

1. **Dataset.** Several thousand synthetic NMC and graphite volumes (porosity 0.25–0.50, particle size and shape, calendering-like flattening, carbon-binder amount and placement, 90–100 % electrolyte filling), labelled with TauFactor 2 in three directions, including the full fields.
2. **Surrogate.** A two-head 3D network (U-Net / neural-operator backbone) trained on 128³ crops; bounds evaluated on full 256³ volumes by inference.
3. **Real data.** Leave-one-sample-out test on the NREL Battery Microstructures Library.
4. **Downstream (exploratory).** κ_eff fed into a DFN cell model (PyBaMM), compared with the 18 calendering states of the open Warwick NMC622 dataset. With n = 18 and no 3D images, this counts as weak evidence.

**Success criteria, fixed in advance**

- (a) The bracket contains the solver value in 100 % of cases. Any violation is a bug.
- (b) On held-out real volumes, the midpoint error is below a Bruggeman baseline with a fitted exponent. If not, that result gets published.
- (c) The fraction of threshold decisions certified without a solver run, and the wall-clock speedup.

## Layout

```
src/twosided/bounds.py     face conductances, upper/lower bounds, reference solver, flux projection
src/twosided/generate.py   synthetic labelled microstructures (pore / active / CBD / dry pore)
src/twosided/baselines.py  Bruggeman and fitted-exponent baseline
src/twosided/label.py      TauFactor 2 wrapper (not yet cross-checked)
scripts/demo.py            bracket widths for naive fields vs. exact solve
tests/                     exactness on analytic cases, bracket validity on random volumes
data/SOURCES.md            external datasets (linked, not re-hosted)
```

## Quick start

```bash
pip install -e ".[dev]"
pytest
python scripts/demo.py
```

`solve_exact` uses a sparse direct solver and is meant for small volumes and tests. Dataset labels will come from TauFactor 2 on GPU (`pip install -e ".[label]"`).

## Data

No third-party data is stored in this repository. See [`data/SOURCES.md`](data/SOURCES.md). Volumes and labels generated by this project will be released under CC BY 4.0.

## Licence

Code: MIT (see `LICENSE`).
