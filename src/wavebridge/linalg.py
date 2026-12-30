"""Orthonormalisation in a non-orthogonal basis."""

from __future__ import annotations

import numpy as np

from .errors import WaveBridgeError


def cholesky(s: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.cholesky(s)
    except np.linalg.LinAlgError as exc:
        raise WaveBridgeError(
            "the overlap matrix is not positive definite: the basis set does not belong to this "
            "structure, two atoms sit on top of each other, or the basis is linearly dependent"
        ) from exc


def lowdin(c: np.ndarray, s: np.ndarray | None = None) -> np.ndarray:
    """Nearest set of orbitals with C^+ S C = 1 (S = 1 if omitted)."""
    m = c.conj().T @ (c if s is None else s @ c)
    w, u = np.linalg.eigh((m + m.conj().T) / 2)
    if w[0] < 1e-8 * max(w[-1], 1e-300):
        raise WaveBridgeError("the orbitals are linearly dependent and cannot be orthonormalised")
    return c @ ((u / np.sqrt(w)) @ u.conj().T)


def orthonormalise(c: np.ndarray, occ: np.ndarray, s: np.ndarray | None = None) -> np.ndarray:
    """Loewdin for the occupied orbitals first, then for the empty ones.

    Doing it in two steps keeps empty states from mixing into the density.
    """
    sc = c if s is None else s @ c
    full = occ > 1e-3
    out = np.array(c, copy=True)
    out[:, full] = lowdin(c[:, full], s)
    if (~full).any():
        rest = c[:, ~full] - out[:, full] @ (out[:, full].conj().T @ sc[:, ~full])
        out[:, ~full] = lowdin(rest, s)
    return out


def orthonormaliser(m: np.ndarray, occ: np.ndarray) -> np.ndarray:
    """Matrix U for which C U is orthonormal, given the overlap matrix m of C."""
    m = (m + m.conj().T) / 2
    return orthonormalise(np.eye(len(m), dtype=complex), occ, m)


def natural_orbitals(p: np.ndarray, s: np.ndarray):
    """Orbitals and occupations (descending) of density matrix P with overlap S."""
    ell = cholesky(s)
    a = ell.conj().T @ p @ ell
    occ, u = np.linalg.eigh((a + a.conj().T) / 2)
    order = np.argsort(occ)[::-1]
    return np.linalg.solve(ell.conj().T, u[:, order]), occ[order]


def real_orbitals(c: np.ndarray, eig: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real orbitals with the same energies, for k-points where that is possible.

    The energies define an operator in the span of C; its real part is
    diagonalised again. Works for degenerate levels with arbitrary phases.
    """
    n = c.shape[1]
    both = np.concatenate([c.real, c.imag], axis=1)
    m = both.T @ s @ both
    w, u = np.linalg.eigh((m + m.T) / 2)
    q = both @ (u[:, -n:] / np.sqrt(w[-n:]))
    x = q.T @ s @ c
    h = ((x * eig) @ x.conj().T).real
    e, v = np.linalg.eigh((h + h.T) / 2)
    return q @ v, e
