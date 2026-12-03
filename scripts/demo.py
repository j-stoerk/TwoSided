"""Bracket widths for a naive guess versus the exact solve on synthetic volumes.

Both naive fields are admissible without any linear solve:
- potential: a linear ramp along the transport axis (upper bound);
- flux: unit current along every straight lane that is open through the
  whole volume, zero elsewhere (lower bound).
A trained surrogate replaces both guesses; the target is a bracket much
narrower than this one at a fraction of the cost of solve_exact.

Note: project_flux would turn any guess into an admissible flux, but it
costs a full solve, so it is not used here.

    python scripts/demo.py
"""

import numpy as np

from twosided import build_faces, lower_bound, solve_exact, upper_bound
from twosided.baselines import bruggeman, fit_bruggeman
from twosided.generate import electrolyte, generate, volume_fractions

N = 32
cases = [
    ("open, eps 0.45", dict(porosity=0.45, cbd_fraction=0.0)),
    ("calendered, eps 0.30", dict(porosity=0.30, cbd_fraction=0.0, flattening=2.0)),
    ("eps 0.35 + 6 % CBD", dict(porosity=0.35, cbd_fraction=0.06)),
    ("same + 10 % dry pores", dict(porosity=0.35, cbd_fraction=0.06, dry_fraction=0.10)),
]

print(f"{'case':24s} {'eps_el':>7s} {'exact':>7s} {'Brugg1.5':>8s} {'naive lo':>8s} {'naive hi':>8s} {'tau':>6s}")
rows = []
for name, kw in cases:
    lab = generate((N, N, N), radius_mean=3.0, seed=1, **kw)
    phase = electrolyte(lab)
    eps = volume_fractions(lab)["pore"]
    faces = build_faces(phase)
    phi = solve_exact(phase, faces)
    exact = upper_bound(faces, phi)

    ramp = np.broadcast_to(1.0 - (np.arange(N) + 0.5)[:, None, None] / N, phase.shape)
    hi = upper_bound(faces, ramp)
    lanes = phase.all(axis=0).astype(float)
    qx = np.broadcast_to(lanes, faces.gx.shape).copy()
    lo = lower_bound(faces, (qx, np.zeros_like(faces.gy), np.zeros_like(faces.gz)))

    rows.append((eps, exact))
    print(f"{name:24s} {eps:7.3f} {exact:7.4f} {bruggeman(eps):8.4f} {lo:8.4f} {hi:8.4f} {eps / exact:6.2f}")

eps, sig = map(np.array, zip(*rows))
print(f"\nFitted Bruggeman exponent on these {len(rows)} volumes: {fit_bruggeman(eps, sig):.2f}")
