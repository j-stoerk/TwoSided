import numpy as np
import pytest

from twosided import (
    build_faces, conservation_residual, flux_from_potential,
    lower_bound, project_flux, solve_exact, upper_bound,
)
from twosided.generate import electrolyte, generate


def bracket(phase):
    faces = build_faces(phase)
    phi = solve_exact(phase, faces)
    q = flux_from_potential(faces, phi)
    return faces, phi, q


def test_open_block_has_unit_conductivity():
    phase = np.ones((7, 5, 4), dtype=bool)
    faces, phi, q = bracket(phase)
    assert upper_bound(faces, phi) == pytest.approx(1.0)
    assert lower_bound(faces, q, rtol=1e-8) == pytest.approx(1.0)


def test_straight_channels():
    phase = np.zeros((10, 6, 6), dtype=bool)
    phase[:, ::2, ::2] = True  # 9 isolated straight lanes
    faces, phi, q = bracket(phase)
    expected = 9 / 36
    assert upper_bound(faces, phi) == pytest.approx(expected)
    assert lower_bound(faces, q, rtol=1e-8) == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(5))
def test_exact_solution_closes_the_bracket(seed):
    phase = electrolyte(generate((24, 24, 24), porosity=0.4, radius_mean=3, seed=seed))
    faces, phi, q = bracket(phase)
    hi = upper_bound(faces, phi)
    lo = lower_bound(faces, q, rtol=1e-8)
    assert lo == pytest.approx(hi, rel=1e-8)
    assert 0 < hi < phase.mean()  # sigma_rel below porosity => tau > 1


@pytest.mark.parametrize("seed", range(5))
def test_perturbed_fields_still_bracket(seed):
    rng = np.random.default_rng(seed)
    phase = electrolyte(generate((24, 24, 24), porosity=0.4, radius_mean=3, seed=seed))
    faces, phi, q = bracket(phase)
    exact = upper_bound(faces, phi)
    # Any potential gives an upper bound.
    noisy_phi = phi + 0.05 * rng.standard_normal(phi.shape)
    assert upper_bound(faces, noisy_phi) >= exact
    # Any flux made admissible gives a lower bound.
    noisy_q = tuple(a + 0.05 * rng.standard_normal(a.shape) for a in q)
    q_adm = project_flux(phase, noisy_q, faces)
    assert np.abs(conservation_residual(faces, q_adm)).max() < 1e-9
    assert lower_bound(faces, q_adm, rtol=1e-8) <= exact * (1 + 1e-10)


def test_lower_bound_rejects_non_conserved_flux():
    phase = np.ones((6, 4, 4), dtype=bool)
    faces, phi, q = bracket(phase)
    qx, qy, qz = (a.copy() for a in q)
    qx[3, 1, 1] *= 1.5
    with pytest.raises(ValueError):
        lower_bound(faces, (qx, qy, qz))


def test_no_percolating_path_gives_zero():
    phase = np.ones((6, 4, 4), dtype=bool)
    phase[3] = False
    faces, phi, q = bracket(phase)
    assert upper_bound(faces, phi) == pytest.approx(0.0, abs=1e-12)
    assert lower_bound(faces, q) == 0.0
