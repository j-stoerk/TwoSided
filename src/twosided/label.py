"""Reference labels with TauFactor 2 (GPU).

NOT YET VALIDATED: this wrapper has not been run against the reference
solver in ``bounds.solve_exact``. Before generating a dataset, compare both
on small volumes (scripts/crosscheck_taufactor.py), including which axis
TauFactor treats as the transport direction and how it handles boundary
half-voxels.
"""

from __future__ import annotations

import numpy as np


def taufactor_label(phase: np.ndarray, device: str = "cuda") -> dict:
    import taufactor as tau  # optional dependency: pip install twosided[label]

    solver = tau.Solver(np.asarray(phase, dtype=np.float32), device=device)
    solver.solve()
    return {"tau": float(solver.tau), "D_eff": float(solver.D_eff)}
