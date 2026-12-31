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


def powers_of_i(l) -> np.ndarray:
    """(-i)^l"""
    return np.array([1, -1j, -1, 1j])[np.asarray(l) % 4]


def add_atoms(out: np.ndarray, frac, centers, shapes: np.ndarray, coef) -> None:
    """out += sum over atoms of exp(-i q.r_a) shapes @ coef[a].

    `shapes` (npw, m) holds real form factors that these atoms share, coef[a]
    is (m, n). The phases go onto the form factors, so that two large real
    matrix products do nearly all of the work.
    """
    kind = shapes.dtype
    # for real orbitals every row of coef is either real or imaginary
    re = np.any([np.any(np.real(x), axis=1) for x in coef], axis=0)
    im = np.any([np.any(np.imag(x), axis=1) for x in coef], axis=0)
    width = max(1, 4096 // max(1, int(re.sum() + im.sum())))
    for at in range(0, len(coef), width):
        some = slice(at, at + width)
        right = np.concatenate([np.real(x)[re] for x in coef[some]] + [np.imag(x)[im] for x in coef[some]]).astype(kind)
        for lo in range(0, len(out), 1024):
            part = slice(lo, lo + 1024)
            angle = -2 * np.pi * (frac[part] @ centers[some].T)
            c, s = (f(angle).astype(kind)[:, :, None] for f in (np.cos, np.sin))
            f_re, f_im = (shapes[part][:, None, r] for r in (re, im))
            n = len(angle)
            out.real[part] += np.concatenate([(c * f_re).reshape(n, -1), (-s * f_im).reshape(n, -1)], axis=1) @ right
            out.imag[part] += np.concatenate([(s * f_re).reshape(n, -1), (c * f_im).reshape(n, -1)], axis=1) @ right


def to_plane_waves(geom: PairGeometry, coef: np.ndarray, kpt, g, dtype=complex) -> np.ndarray:
    """AO coefficients (nao, nband) at k -> plane-wave coefficients (npw, nband)."""
    frac, q, scaled, norm = _setup(geom, kpt, g)
    out = np.zeros((len(g), coef.shape[1]), dtype)
    for atoms in _groups(geom):
        basis = geom.atom_basis[atoms[0]]
        turn = powers_of_i(basis.momenta)[:, None]
        add_atoms(out, frac, scaled[atoms], (basis.fourier(q) * norm).astype(out.real.dtype),
                  [turn * coef[geom.offsets[a] : geom.offsets[a + 1]] for a in atoms])
    return out


def project(geom: PairGeometry, c: np.ndarray, kpt, g) -> np.ndarray:
    """<AO | psi> for plane-wave orbitals c (npw, nband); (nao, nband)."""
    frac, q, scaled, norm = _setup(geom, kpt, g)
    out = np.zeros((geom.nao, c.shape[1]), complex)
    for atoms in _groups(geom):
        basis = geom.atom_basis[atoms[0]]
        f = (basis.fourier(q) * norm * powers_of_i(basis.momenta)).conj().T
        for a in atoms:
            phase = np.exp(2j * np.pi * (frac @ scaled[a]))
            out[geom.offsets[a] : geom.offsets[a + 1]] = f @ (phase[:, None] * c)
    return out


def half_sphere(g: np.ndarray) -> np.ndarray:
    """Rows of g with one of every pair G, -G; G = 0 comes first."""
    x, y, z = g.T
    up = (z > 0) | ((z == 0) & ((y > 0) | ((y == 0) & (x > 0))))
    return np.concatenate([np.flatnonzero(~np.any(g, axis=1)), np.flatnonzero(up)])


def gram(c: np.ndarray, g, real: bool, weight=None) -> np.ndarray:
    """c^+ w c; for orbitals that are real in space from half of the plane waves."""
    if not real:
        return c.conj().T @ (c if weight is None else weight.astype(c.real.dtype)[:, None] * c)
    out = np.zeros((c.shape[1],) * 2, c.real.dtype)
    rows = half_sphere(g)
    scale = np.sqrt(np.where(np.any(g[rows] != 0, axis=1), 2.0, 1.0) * (1.0 if weight is None else weight[rows]))
    for lo in range(0, len(rows), 8192):
        part = rows[lo : lo + 8192]
        x = c[part] * scale[lo : lo + 8192].astype(out.dtype)[:, None]
        for y in (x.real.copy(), x.imag.copy()):
            out += y.T @ y
    return out


def smooth_complement(c: np.ndarray, n: int, kpt, g, cell, real=False) -> np.ndarray:
    """n smooth plane-wave states orthogonal to the orbitals c.

    They stand in for empty bands that the source file does not have: the
    lowest plane waves, with the orbitals c projected out.
    """
    q = (g + np.asarray(kpt)) @ (2 * np.pi * np.linalg.inv(cell).T)
    kin = np.einsum("ij,ij->i", q, q)
    pick = np.argsort(kin, kind="stable")[: min(len(g), c.shape[1] + 2 * n + 8)]
    dag = c.conj().T
    m = np.linalg.solve(gram(c, g, real).astype(complex), dag[:, pick])  # states: unit vectors - c @ m
    overlap = np.eye(len(pick)) - c[pick] @ m
    cross = c[pick].conj().T * kin[pick]
    energy = np.diag(kin[pick]) - m.conj().T @ cross - (m.conj().T @ cross).conj().T
    energy += m.conj().T @ gram(c, g, real, kin) @ m
    w, u = np.linalg.eigh((overlap + overlap.conj().T) / 2)
    keep = w > 1e-3
    x = u[:, keep] / np.sqrt(w[keep])
    energy = x.conj().T @ energy @ x
    _, v = np.linalg.eigh((energy + energy.conj().T) / 2)
    x = x @ v[:, :n]
    out = -(c @ (m @ x).astype(c.dtype))
    out[pick] += x
    return out
