"""Gaussian orbitals <-> plane waves.

Everything is expressed through fractional k+G and CP2K's own cell, so the
result does not depend on how the VASP cell is oriented in space.
"""

from __future__ import annotations

import numpy as np

from .density import PairGeometry


def _groups(geom: PairGeometry):
    out: dict[int, list[int]] = {}
    for i, b in enumerate(geom.atom_basis):
        out.setdefault(id(b), []).append(i)
    return list(out.values())


def _setup(geom: PairGeometry, kpt, g):
    frac = g + np.asarray(kpt)
    q = frac @ (2 * np.pi * np.linalg.inv(geom.cell).T)
    scaled = geom.positions @ np.linalg.inv(geom.cell)
    return frac, q, scaled, 1 / np.sqrt(abs(np.linalg.det(geom.cell)))


def to_plane_waves(geom: PairGeometry, coef: np.ndarray, kpt, g) -> np.ndarray:
    """AO coefficients (nao, nband) at k -> plane-wave coefficients (npw, nband)."""
    frac, q, scaled, norm = _setup(geom, kpt, g)
    out = np.zeros((len(g), coef.shape[1]), complex)
    for atoms in _groups(geom):
        f = geom.atom_basis[atoms[0]].fourier(q) * norm
        for a in atoms:
            phase = np.exp(-2j * np.pi * (frac @ scaled[a]))
            out += phase[:, None] * (f @ coef[geom.offsets[a] : geom.offsets[a + 1]])
    return out


def project(geom: PairGeometry, c: np.ndarray, kpt, g) -> np.ndarray:
    """<AO | psi> for plane-wave orbitals c (npw, nband); (nao, nband)."""
    frac, q, scaled, norm = _setup(geom, kpt, g)
    out = np.zeros((geom.nao, c.shape[1]), complex)
    for atoms in _groups(geom):
        f = (geom.atom_basis[atoms[0]].fourier(q) * norm).conj().T
        for a in atoms:
            phase = np.exp(2j * np.pi * (frac @ scaled[a]))
            out[geom.offsets[a] : geom.offsets[a + 1]] = f @ (phase[:, None] * c)
    return out


def smooth_complement(c: np.ndarray, n: int, kpt, g, cell) -> np.ndarray:
    """n smooth plane-wave states orthogonal to the orbitals c.

    They stand in for empty bands that the source file does not have.
    """
    q = (g + np.asarray(kpt)) @ (2 * np.pi * np.linalg.inv(cell).T)
    kin = np.einsum("ij,ij->i", q, q)
    count = min(len(g), c.shape[1] + 2 * n + 8)
    pick = np.argsort(kin, kind="stable")[:count]
    x = np.zeros((len(g), count), complex)
    x[pick, np.arange(count)] = 1.0
    occ, _ = np.linalg.qr(c)
    x -= occ @ (occ.conj().T @ x)
    w, u = np.linalg.eigh(x.conj().T @ x)
    keep = w > 1e-3
    x = x @ (u[:, keep] / np.sqrt(w[keep]))
    _, v = np.linalg.eigh(x.conj().T @ (kin[:, None] * x))
    return x @ v[:, :n]
