import numpy as np

from twosided.baselines import bruggeman, fit_bruggeman
from twosided.generate import ACTIVE, CBD, DRY, PORE, generate, volume_fractions


def test_fractions_hit_targets():
    lab = generate((48, 48, 48), porosity=0.35, cbd_fraction=0.06, dry_fraction=0.1, seed=0)
    f = volume_fractions(lab)
    assert abs(f["cbd"] - 0.06) < 0.005
    assert abs(f["active"] - 0.59) < 0.03  # overshoot from the last particle batch
    assert abs(f["dry"] / (f["pore"] + f["dry"]) - 0.1) < 0.01


def test_reproducible():
    a = generate((24, 24, 24), seed=3)
    b = generate((24, 24, 24), seed=3)
    assert np.array_equal(a, b)
    assert set(np.unique(a)) <= {PORE, ACTIVE, CBD, DRY}


def test_fit_bruggeman_recovers_exponent():
    eps = np.linspace(0.2, 0.5, 10)
    assert abs(fit_bruggeman(eps, bruggeman(eps, 1.8)) - 1.8) < 1e-12
