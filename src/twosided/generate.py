"""Synthetic electrode microstructures on a voxel grid.

Labels: 0 electrolyte-filled pore, 1 active material, 2 carbon-binder
domain (CBD), 3 dry (unfilled) pore. Transport runs along axis 0, the
through-plane direction of the electrode.

This is a deliberately simple generator (overlapping ellipsoids, CBD as a
film placed where pore space is narrowest, dry pores as smooth random
blobs). Its job is to span the space of porosity, particle shape, CBD
amount and wetting that a process change produces; whether it is close
enough to real electrodes is tested against tomography, not assumed.
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi

PORE, ACTIVE, CBD, DRY = 0, 1, 2, 3

__all__ = ["PORE", "ACTIVE", "CBD", "DRY", "generate", "electrolyte", "volume_fractions"]


def _add_ellipsoid(solid, center, semi):
    lo = np.maximum(np.floor(center - semi).astype(int), 0)
    hi = np.minimum(np.ceil(center + semi).astype(int) + 1, solid.shape)
    if np.any(hi <= lo):
        return
    grids = np.ogrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    r2 = sum(((g + 0.5 - c) / s) ** 2 for g, c, s in zip(grids, center, semi))
    solid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= r2 <= 1.0


def generate(
    shape=(64, 64, 64),
    porosity: float = 0.35,
    radius_mean: float = 4.0,
    radius_cv: float = 0.25,
    flattening: float = 1.0,
    cbd_fraction: float = 0.05,
    dry_fraction: float = 0.0,
    dry_length: float = 3.0,
    seed=None,
) -> np.ndarray:
    """Generate a labelled microstructure.

    Parameters
    ----------
    porosity : target electrolyte + dry pore fraction (CBD counts as solid).
    radius_mean, radius_cv : equivalent-sphere radius in voxels, lognormal.
    flattening : >1 squashes particles along axis 0 at constant volume
        (a crude stand-in for calendering).
    cbd_fraction : CBD volume fraction of the whole box.
    dry_fraction : fraction of the pore volume left unfilled by electrolyte.
    dry_length : correlation length of the dry blobs, in voxels.
    """
    rng = np.random.default_rng(seed)
    shape = tuple(int(n) for n in shape)
    n_total = int(np.prod(shape))
    target_active = 1.0 - porosity - cbd_fraction
    if not 0.0 < target_active < 1.0:
        raise ValueError("porosity + cbd_fraction must be between 0 and 1")

    sigma = np.sqrt(np.log(1.0 + radius_cv**2))
    mu = np.log(radius_mean) - 0.5 * sigma**2
    axis_scale = np.array([flattening ** (-2 / 3), flattening ** (1 / 3), flattening ** (1 / 3)])

    solid = np.zeros(shape, dtype=bool)
    box = np.array(shape, dtype=float)
    while solid.mean() < target_active:
        missing = (target_active - solid.mean()) * n_total
        batch = max(1, int(missing / (4.19 * radius_mean**3) / 2))
        for _ in range(batch):
            r = rng.lognormal(mu, sigma)
            _add_ellipsoid(solid, rng.uniform(0, 1, 3) * box, r * axis_scale)

    labels = np.where(solid, ACTIVE, PORE).astype(np.uint8)

    n_cbd = int(round(cbd_fraction * n_total))
    if n_cbd:
        dist = ndi.distance_transform_edt(~solid)
        pore_idx = np.flatnonzero(~solid)
        key = dist.ravel()[pore_idx] + rng.uniform(0, 0.5, pore_idx.size)
        chosen = pore_idx[np.argsort(key)[:n_cbd]]
        labels.ravel()[chosen] = CBD

    if dry_fraction > 0:
        pore = labels == PORE
        field = ndi.gaussian_filter(rng.standard_normal(shape), dry_length)
        vals = field[pore]
        cut = np.quantile(vals, 1.0 - dry_fraction)
        labels[pore & (field > cut)] = DRY

    return labels


def electrolyte(labels: np.ndarray) -> np.ndarray:
    """Boolean transport phase (electrolyte-filled pore)."""
    return labels == PORE


def volume_fractions(labels: np.ndarray) -> dict[str, float]:
    return {name: float((labels == v).mean())
            for name, v in (("pore", PORE), ("active", ACTIVE), ("cbd", CBD), ("dry", DRY))}
