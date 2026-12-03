"""Two-sided bounds on the effective conductivity of a voxel microstructure.

Problem
-------
Steady conduction (or diffusion) in the transport phase of a voxel image,
conductivity 1 in transport voxels and 0 elsewhere. Transport runs along
axis 0: the inlet plane before voxel layer 0 is held at potential 1, the
outlet plane after the last layer at potential 0, and all lateral faces are
no-flux. This is the usual finite-volume setup for tortuosity calculations,
with half-voxel conductance between a boundary plane and the first voxel
centre.

The discretised problem is a resistor network. Its conductance ``G`` obeys
two classical variational principles:

* Dirichlet (minimum potential energy): for ANY potential field ``phi``,
  ``E(phi) >= G``. Every potential field therefore gives an upper bound.
* Thomson (minimum complementary energy): for ANY flux field ``q`` that
  carries zero flux through closed faces and is conserved in every voxel,
  ``I(q)**2 / W(q) <= G``. Every admissible flux field therefore gives a
  lower bound.

The bounds bracket the solution of the *discrete* problem, not the continuum
problem; discretisation error is a separate question.

Relative effective conductivity: ``sigma_rel = G * nx / (ny * nz)``, so a
fully open block gives 1. Tortuosity factor: ``tau = eps / sigma_rel``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = [
    "Faces",
    "build_faces",
    "upper_bound",
    "lower_bound",
    "flux_from_potential",
    "conservation_residual",
    "solve_exact",
    "project_flux",
]


@dataclass(frozen=True)
class Faces:
    """Face conductances of a voxel image.

    ``gx`` has shape (nx+1, ny, nz): index 0 is the inlet plane, index nx the
    outlet plane (half-voxel conductance 2), the rest are interior faces.
    ``gy`` has shape (nx, ny-1, nz) and ``gz`` has shape (nx, ny, nz-1).
    """

    gx: np.ndarray
    gy: np.ndarray
    gz: np.ndarray
    shape: tuple[int, int, int]

    @property
    def scale(self) -> float:
        """Factor turning network conductance G into relative conductivity."""
        nx, ny, nz = self.shape
        return nx / (ny * nz)


def build_faces(phase: np.ndarray) -> Faces:
    """Build face conductances for a boolean transport-phase image."""
    p = np.asarray(phase, dtype=bool)
    if p.ndim != 3:
        raise ValueError("phase must be a 3D array")
    nx, ny, nz = p.shape
    f = p.astype(np.float64)
    gx = np.zeros((nx + 1, ny, nz))
    gx[0] = 2.0 * f[0]
    gx[-1] = 2.0 * f[-1]
    gx[1:-1] = f[:-1] * f[1:]
    gy = f[:, :-1, :] * f[:, 1:, :]
    gz = f[:, :, :-1] * f[:, :, 1:]
    return Faces(gx, gy, gz, (nx, ny, nz))


def _potential_drops(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Potential differences across every face, with the boundary values built in."""
    nx, ny, nz = phi.shape
    dx = np.empty((nx + 1, ny, nz))
    dx[0] = 1.0 - phi[0]          # inlet plane at potential 1
    dx[1:-1] = phi[:-1] - phi[1:]
    dx[-1] = phi[-1] - 0.0        # outlet plane at potential 0
    dy = phi[:, :-1, :] - phi[:, 1:, :]
    dz = phi[:, :, :-1] - phi[:, :, 1:]
    return dx, dy, dz


def upper_bound(faces: Faces, phi: np.ndarray) -> float:
    """Upper bound on relative conductivity from ANY potential field.

    The boundary values enter through the boundary faces, so every array of
    the right shape is admissible. Values in non-transport voxels have no
    effect.
    """
    phi = np.asarray(phi, dtype=np.float64)
    if phi.shape != faces.shape:
        raise ValueError("phi has the wrong shape")
    dx, dy, dz = _potential_drops(phi)
    energy = (faces.gx * dx**2).sum() + (faces.gy * dy**2).sum() + (faces.gz * dz**2).sum()
    return float(energy * faces.scale)


def flux_from_potential(faces: Faces, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Face fluxes q = g * (potential drop), positive in the +axis direction."""
    dx, dy, dz = _potential_drops(np.asarray(phi, dtype=np.float64))
    return faces.gx * dx, faces.gy * dy, faces.gz * dz


def conservation_residual(faces: Faces, q) -> np.ndarray:
    """Net outflow of every voxel (zero for an admissible flux)."""
    qx, qy, qz = q
    nx, ny, nz = faces.shape
    r = qx[1:] - qx[:-1]
    r = r.copy()
    r[:, :-1, :] += qy
    r[:, 1:, :] -= qy
    r[:, :, :-1] += qz
    r[:, :, 1:] -= qz
    return r


def lower_bound(faces: Faces, q, rtol: float = 1e-10, atol: float = 1e-12) -> float:
    """Lower bound on relative conductivity from an admissible flux field.

    Admissible means: zero flux through closed faces, and conservation in
    every voxel. Conservation is checked against ``rtol`` times the total
    current; a flux that fails the check raises ``ValueError`` instead of
    returning a number that is not a bound. A total current below ``atol``
    returns 0, which is always a valid lower bound.
    """
    qx, qy, qz = (np.asarray(a, dtype=np.float64) for a in q)
    for g, a, name in ((faces.gx, qx, "qx"), (faces.gy, qy, "qy"), (faces.gz, qz, "qz")):
        if a.shape != g.shape:
            raise ValueError(f"{name} has the wrong shape")
        if np.any(a[g == 0] != 0):
            raise ValueError(f"{name} carries flux through closed faces")
    current = float(qx[0].sum())
    if current <= atol:
        return 0.0  # always a valid lower bound
    res = np.abs(conservation_residual(faces, (qx, qy, qz))).max()
    if res > rtol * current:
        raise ValueError(
            f"flux is not conserved: max residual {res:.3e} > {rtol:.1e} x current"
        )
    w = 0.0
    for g, a in ((faces.gx, qx), (faces.gy, qy), (faces.gz, qz)):
        m = g > 0
        w += float((a[m] ** 2 / g[m]).sum())
    return float(current**2 / w * faces.scale)


def _laplacian(faces: Faces, active: np.ndarray):
    """Weighted graph Laplacian on active voxels plus the Dirichlet right-hand side."""
    nx, ny, nz = faces.shape
    idx = -np.ones(faces.shape, dtype=np.int64)
    idx[active] = np.arange(int(active.sum()))
    n = int(active.sum())
    rows, cols, vals = [], [], []
    diag = np.zeros(n)

    def add(g, a, b):
        m = (g > 0) & (a >= 0) & (b >= 0)
        ia, ib, w = a[m], b[m], g[m]
        rows.extend([ia, ib])
        cols.extend([ib, ia])
        vals.extend([-w, -w])
        np.add.at(diag, ia, w)
        np.add.at(diag, ib, w)

    add(faces.gx[1:-1], idx[:-1], idx[1:])
    add(faces.gy, idx[:, :-1], idx[:, 1:])
    add(faces.gz, idx[:, :, :-1], idx[:, :, 1:])

    b = np.zeros(n)
    for g, plane, value in ((faces.gx[0], idx[0], 1.0), (faces.gx[-1], idx[-1], 0.0)):
        m = (g > 0) & (plane >= 0)
        np.add.at(diag, plane[m], g[m])
        np.add.at(b, plane[m], g[m] * value)

    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(diag)
    A = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    return A, b, idx


def _anchored(phase: np.ndarray) -> np.ndarray:
    """Transport voxels in clusters that touch the inlet or the outlet plane."""
    lab, _ = ndi.label(phase)
    keep = np.union1d(np.unique(lab[0]), np.unique(lab[-1]))
    keep = keep[keep > 0]
    return np.isin(lab, keep)


def solve_exact(phase: np.ndarray, faces: Faces | None = None) -> np.ndarray:
    """Reference potential by a sparse direct solve (small volumes only).

    Isolated clusters carry no current; their potential is set to 0.
    """
    phase = np.asarray(phase, dtype=bool)
    faces = faces or build_faces(phase)
    active = _anchored(phase)
    phi = np.zeros(phase.shape)
    if not active.any():
        return phi
    A, b, _ = _laplacian(faces, active)
    phi[active] = spla.spsolve(A.tocsc(), b)
    return phi


def project_flux(phase: np.ndarray, q, faces: Faces | None = None):
    """Make an arbitrary flux guess admissible.

    Closed faces are zeroed, then the divergence is removed with a
    potential correction: q <- q + g * drop(psi) with psi = 0 on both
    planes, which needs one linear solve. This step costs as much as a
    solve, so it is the reference route, not the fast one. Finding a
    cheaper admissible construction is the open question of the project.
    """
    phase = np.asarray(phase, dtype=bool)
    faces = faces or build_faces(phase)
    qx, qy, qz = (np.where(g > 0, np.asarray(a, dtype=np.float64), 0.0)
                  for g, a in zip((faces.gx, faces.gy, faces.gz), q))
    active = _anchored(phase)
    # Flux inside isolated clusters cannot be balanced through the planes.
    iso = phase & ~active
    if iso.any():
        qx[1:-1][iso[:-1] | iso[1:]] = 0.0
        qy[iso[:, :-1] | iso[:, 1:]] = 0.0
        qz[iso[:, :, :-1] | iso[:, :, 1:]] = 0.0
    r = conservation_residual(faces, (qx, qy, qz))
    A, _, _ = _laplacian(faces, active)
    psi = np.zeros(phase.shape)
    # A psi = -r: with psi = 0 on both planes the correction flux cancels r.
    psi[active] = spla.spsolve(A.tocsc(), -r[active])
    # Correction uses drops with 0 boundary values, so subtract the unit inlet term.
    dx, dy, dz = _potential_drops(psi)
    dx[0] -= 1.0
    return qx + faces.gx * dx, qy + faces.gy * dy, qz + faces.gz * dz
