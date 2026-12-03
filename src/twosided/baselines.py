"""Classical baselines the surrogate has to beat."""

from __future__ import annotations

import numpy as np

__all__ = ["bruggeman", "fit_bruggeman", "tortuosity"]


def bruggeman(eps, alpha: float = 1.5):
    """Relative conductivity sigma_rel = eps**alpha."""
    return np.asarray(eps, dtype=float) ** alpha


def fit_bruggeman(eps, sigma_rel) -> float:
    """Least-squares exponent in log space, through the origin: log s = a log eps."""
    x = np.log(np.asarray(eps, dtype=float))
    y = np.log(np.asarray(sigma_rel, dtype=float))
    m = np.isfinite(x) & np.isfinite(y)
    return float((x[m] * y[m]).sum() / (x[m] ** 2).sum())


def tortuosity(eps, sigma_rel):
    """Tortuosity factor tau = eps / sigma_rel."""
    return np.asarray(eps, dtype=float) / np.asarray(sigma_rel, dtype=float)
