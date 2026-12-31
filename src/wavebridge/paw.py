"""Turning GTH orbitals into the pseudo-orbitals of a PAW data set.

Outside the augmentation spheres nothing changes. Inside, the orbital is
written in the partial waves of the POTCAR: their coefficients follow from the
orbital around the sphere boundary, where GTH and all-electron orbitals agree.

The POTCAR is read on the user's machine only and nothing of it is stored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .atom import atomic_orbitals
from .basis import BasisSet
from .constants import CP2K_BOHR
from .core import evaluate
from .density import TWO_PI, PairGeometry
from .errors import WaveBridgeError
from .harmonics import solid_harmonics
from .planewaves import to_plane_waves


@dataclass
class PartialWaves:
    element: str
    title: str
    r: np.ndarray  # Bohr
    l: list[int]
    ae: np.ndarray  # radial functions, (n, nr)
    ps: np.ndarray

    def __post_init__(self):
        scale = np.abs(self.ae * self.r).max(axis=1)
        differ = np.abs((self.ae - self.ps) * self.r) > 1e-3 * scale[:, None]
        self.rcut = np.array([self.r[np.flatnonzero(d)[-1]] if d.any() else 0.0 for d in differ])
        if not self.rcut.all():
            raise WaveBridgeError(f"{self.title}: all-electron and pseudo partial waves are identical")

    def augmentation(self, l: int) -> np.ndarray:
        """<ae_i|ae_j> - <ps_i|ps_j> for one angular momentum."""
        j = [i for i, x in enumerate(self.l) if x == l]
        w = np.gradient(self.r) * self.r**2
        return (self.ae[j] * w) @ self.ae[j].T - (self.ps[j] * w) @ self.ps[j].T


def _numbers(text: str) -> np.ndarray:
    # the numbers of a block end where the next title starts
    m = re.search(r"[A-Za-z]{2,}", text)
    text = text[: m.start()] if m else text
    text = re.sub(r"(\d)-(\d)", r"\1 -\2", re.sub(r"[DE]([-+]\d+)", r"e\1", text))
    text = re.sub(r"(?<![eE\d.])\s*\(.*", "", text)
    return np.array(text.split(), float)


def read_partial_waves(path) -> list[PartialWaves]:
    """One entry per data set of a POTCAR; empty for non-PAW potentials."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return parse_partial_waves(f.read(), path)


def parse_partial_waves(content: str, path) -> list[PartialWaves]:
    sets = [s for s in content.split("End of Dataset") if s.strip()]
    out = []
    for text in sets:
        if "PAW radial sets" not in text:
            return []
        try:
            title = re.search(r"TITEL\s*=\s*(.+)", text).group(1).strip()
            element = re.search(r"VRHFIN\s*=\s*([A-Z][a-z]?)", text)
            element = element.group(1) if element else re.split(r"[_ ]", title.split()[1])[0]
            fixed, radial = text.split("PAW radial sets", 1)
            ls = []
            for part in fixed.split("Non local Part")[1:]:
                l, n = (int(x) for x in part.split()[:2])
                ls += [l] * n
            r = _numbers(re.split(r"\n\s*grid\s*\n", radial, maxsplit=1)[1])
            waves = radial.split("pseudo wavefunction")[1:]
            ps, ae = zip(*[(_numbers(a), _numbers(b)) for a, b in (w.split("ae wavefunction", 1) for w in waves)])
            ps, ae = np.array(ps), np.array(ae)
            if len(ps) != len(ls) or ps.shape != (len(ls), len(r)) or ae.shape != ps.shape or np.any(np.diff(r) <= 0):
                raise ValueError("inconsistent table sizes")
        except (AttributeError, IndexError, ValueError) as exc:
            raise WaveBridgeError(f"cannot read the partial waves in {path}: {exc}") from exc
        # stored as r * phi(r) on a grid in Angstrom
        r = r / CP2K_BOHR
        out.append(PartialWaves(element, title, r, ls, ae / r * CP2K_BOHR**0.5, ps / r * CP2K_BOHR**0.5))
    return out


def _shell(rc, start, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return start * rc + (x + 1) / 2 * (1 - start) * rc, w / 2 * (1 - start) * rc


def fit_starts(basis: BasisSet, pot, pw: PartialWaves, tolerance=0.005) -> dict[int, float]:
    """For each l, the radius (in units of the cutoff) from which GTH orbitals are trusted.

    Further out they equal all-electron orbitals. The fit should reach inwards
    as far as this holds, or semicore and valence waves cannot be told apart.
    The free atom shows how far that is.
    """
    out = {l: 0.8 for l in set(pw.l)}  # empty channels carry little weight
    atom = atomic_orbitals(basis, pot) if pot else []
    if not atom:
        return {l: 0.7 for l in out}
    for l in out:
        j = [i for i, x in enumerate(pw.l) if x == l]
        rc = pw.rcut[j].max()
        shells = [(st.exps, s.coefs) for st in basis.sets for s in st.shells if s.l == l]

        def misfit(c, start, j=j, rc=rc, l=l, shells=shells):
            r, w = _shell(rc, start, 12)
            f = sum(x * r**l * (np.exp(-np.outer(r**2, a)) @ d) for x, (a, d) in zip(c, shells))
            ae = np.array([np.interp(r, pw.r, pw.ae[i]) for i in j]) * r * np.sqrt(w)
            f = f * r * np.sqrt(w)
            fit = np.linalg.lstsq(ae.T, f, rcond=None)[0]
            return np.linalg.norm(ae.T @ fit - f) / np.linalg.norm(f)

        # orbitals that the POTCAR keeps in the core cannot be represented; ignore them
        orbitals = [c for ll, c in atom if ll == l and misfit(c, 0.9) < tolerance]
        if orbitals:
            out[l] = next((x for x in np.arange(0.4, 0.9, 0.05) if max(misfit(c, x) for c in orbitals) < tolerance), 0.9)
    return out


def _interpolation(nodes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Matrix that takes values at Gauss-Legendre nodes to values at x."""
    lo, hi = nodes[0], nodes[-1]
    scale = lambda t: (2 * t - lo - hi) / (hi - lo)
    n = len(nodes)
    return np.linalg.solve(np.polynomial.legendre.legvander(scale(nodes), n - 1).T,
                           np.polynomial.legendre.legvander(scale(x), n - 1).T).T


def spherical_bessel(l: int, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    small = x < 0.3 + 0.6 * l
    y = np.where(small, 1.0, x)
    s, c = np.sin(y), np.cos(y)
    j0, j1 = s / y, s / y**2 - c / y
    out = j0 if l == 0 else j1
    for n in range(1, l):
        j0, out = out, (2 * n + 1) / y * out - j0
    if small.any():
        z = np.where(small, x, 0.0)
        term = z**l / np.prod(np.arange(1, 2 * l + 2, 2, dtype=float))
        total = term.copy()
        for n in range(1, 14):
            term = term * (-(z**2) / 2) / (n * (2 * l + 2 * n + 1))
            total += term
        out = np.where(small, total, out)
    return out


class PawTransform:
    """AO coefficients -> plane-wave coefficients of PAW pseudo-orbitals."""

    N_SHELL, N_IN, N_GRID = 12, 20, 28
    N_THETA = 7

    def __init__(self, geom: PairGeometry, waves: list[PartialWaves], starts: list[dict[int, float]]):
        """One entry per atom in both lists; for `starts` see fit_starts."""
        self.geom, self.waves, self.starts = geom, waves, starts
        ct, wt = np.polynomial.legendre.leggauss(self.N_THETA)
        n = 2 * self.N_THETA
        phi, st = np.arange(n) * TWO_PI / n, np.sqrt(1 - ct**2)
        self._dirs = np.stack([np.outer(st, np.cos(phi)), np.outer(st, np.sin(phi)),
                               np.outer(ct, np.ones(n))], -1).reshape(-1, 3)
        self._wdir = np.repeat(wt, n) * TWO_PI / n
        self._reach = np.array([np.sqrt(15.0 / b.min_exp) for b in geom.atom_basis])
        self._cells = geom.cells_within(self._reach.max() + 4.0)
        self._tables, self._cache, self._room = {}, {}, 2**30

    def _radial(self, a: int):
        """(radial grid, tables per l), shared by all atoms of a kind.

        A table holds the matrices that take values on the grid to partial-wave
        coefficients and to the change of the orbital inside the sphere.
        """
        pw, start = self.waves[a], self.starts[a]
        key = (id(pw), id(start))
        if key in self._tables:
            return self._tables[key]
        out = []
        x, _ = np.polynomial.legendre.leggauss(self.N_GRID)
        grid = (x + 1) / 2 * pw.rcut.max()
        for l in sorted(set(pw.l)):
            js = [j for j, x in enumerate(pw.l) if x == l]
            rc = pw.rcut[js].max()
            rs, ws = _shell(rc, start[l], self.N_SHELL)
            x, w = np.polynomial.legendre.leggauss(self.N_IN)
            ri, wi = (x + 1) / 2 * rc, w / 2 * rc
            ae = np.array([np.interp(rs, pw.r, pw.ae[j]) for j in js])
            ps = np.array([np.interp(ri, pw.r, pw.ps[j]) for j in js])
            metric = ws * rs**2
            solve = np.linalg.pinv((ae * metric) @ ae.T, rcond=1e-9, hermitian=True) @ (ae * metric)
            coefficients = solve @ _interpolation(grid, rs)
            change = (ps.T @ coefficients - _interpolation(grid, ri)) * (wi * ri**2)[:, None]
            out.append((l, coefficients, ri, change, pw.augmentation(l)))
        self._tables[key] = grid, out
        return grid, out

    def _neighbours(self, a: int, radii: np.ndarray, lmax: int):
        """[(atom b, cells, radial functions around a)]; does not depend on k."""
        if a in self._cache:
            return self._cache[a]
        geom = self.geom
        pts = (radii[:, None, None] * self._dirs[None]).reshape(-1, 3)
        ylm = np.concatenate([solid_harmonics(l, self._dirs) for l in range(lmax + 1)], axis=1) * self._wdir[:, None]
        shifts = self._cells @ geom.cell
        out, size = [], 0
        for b in range(geom.natom):
            d = geom.delta[a, b] + shifts
            near = np.flatnonzero(np.linalg.norm(d, axis=1) < self._reach[b] + radii.max())
            if not len(near):
                continue
            f = evaluate(geom.atom_basis[b], (pts[None] - d[near][:, None]).reshape(-1, 3))
            f = f.reshape(len(near) * len(radii), len(self._dirs), -1)
            f = np.matmul(ylm.T, f).reshape(len(near), len(radii), ylm.shape[1], -1)
            out.append((b, self._cells[near], f))
            size += f.nbytes
        if self._room > size:  # worth keeping when there are several k-points
            self._room -= size
            self._cache[a] = out
        return out

    def _channel(self, a: int, radii: np.ndarray, lmax: int, k):
        """Radial functions around atom a: (nr, nlm, n) and the n AOs that reach it."""
        parts, index = [], []
        for b, cells, f in self._neighbours(a, radii, lmax):
            ph = np.exp(1j * TWO_PI * (cells @ k)) if np.any(k) else np.ones(len(cells))
            parts.append(np.tensordot(ph, f, axes=1))
            index.append(np.arange(self.geom.offsets[b], self.geom.offsets[b + 1]))
        return np.concatenate(parts, axis=2), np.concatenate(index)

    def _add_cores(self, out, kpt, g, coef=None, aug=None):
        """Add what changes inside the spheres to plane-wave coefficients `out`.

        With coef = None the columns of `out` are the AOs themselves.
        """
        geom, k = self.geom, np.asarray(kpt, float)
        frac = g + k
        q = frac @ (TWO_PI * np.linalg.inv(geom.cell).T)
        qn = np.linalg.norm(q, axis=1)
        unit = q / np.where(qn > 0, qn, 1.0)[:, None]
        scaled = geom.positions @ np.linalg.inv(geom.cell)
        pref = 4 * np.pi / np.sqrt(abs(np.linalg.det(geom.cell)))
        cut = 1e-6 if out.dtype == np.complex64 else 1e-8
        left, right = [], []
        bessel = {}
        for a in range(geom.natom):
            grid, tables = self._radial(a)
            val, index = self._channel(a, grid, max(t[0] for t in tables), k)
            if coef is not None:
                val = val @ coef[index]
            phase = np.exp(-1j * TWO_PI * (frac @ scaled[a]))
            for l, coefficients, ri, change, aug_l in tables:
                here = val[:, l * l : (l + 1) ** 2]
                if aug is not None:
                    c = np.einsum("jr,rmb->jmb", coefficients, here)
                    aug += np.einsum("imb,ij,jmc->bc", c.conj(), aug_l, c, optimize=True)
                diff = np.einsum("sr,rmb->smb", change, here)
                key = (id(self.waves[a]), l)
                if key not in bessel:
                    y = solid_harmonics(l, unit)
                    if l:
                        y[qn == 0] = 0
                    bessel[key] = (spherical_bessel(l, np.outer(qn, ri)), y)
                j, y = bessel[key]
                for m in range(2 * l + 1):
                    # few radial shapes matter; a truncated SVD saves most of the work
                    u, sv, vh = np.linalg.svd(diff[:, m], full_matrices=False)
                    n = max(1, int((sv > cut * max(sv[0], 1e-30)).sum()))
                    left.append(((pref * (-1j) ** l * phase * y[:, m])[:, None] * (j @ (u[:, :n] * sv[:n]))).astype(out.dtype))
                    if coef is None:
                        wide = np.zeros((n, geom.nao), out.dtype)
                        wide[:, index] = vh[:n]
                        right.append(wide)
                    else:
                        right.append(vh[:n].astype(out.dtype))
            if sum(x.shape[1] for x in left) > 300 or a == geom.natom - 1:
                many, few = np.concatenate(left, axis=1), np.concatenate(right)
                for lo in range(0, len(out), 4096):
                    out[lo : lo + 4096] += many[lo : lo + 4096] @ few
                left, right = [], []

    def __call__(self, coef: np.ndarray, kpt, g):
        """(plane-wave coefficients, PAW overlap matrix of the orbitals)."""
        out = to_plane_waves(self.geom, coef, kpt, g)
        aug = np.zeros((coef.shape[1],) * 2, complex)
        self._add_cores(out, kpt, g, coef, aug)
        return out, out.conj().T @ out + aug

    def matrix(self, kpt, g) -> np.ndarray:
        """The whole transformation as a matrix (npw, nao), single precision."""
        geom = self.geom
        out = np.zeros((len(g), geom.nao), np.complex64)
        for b in range(0, geom.nao, 256):
            unit = np.zeros((geom.nao, min(256, geom.nao - b)))
            unit[np.arange(b, b + unit.shape[1]), np.arange(unit.shape[1])] = 1.0
            out[:, b : b + 256] = to_plane_waves(geom, unit, kpt, g)
        self._add_cores(out, kpt, g)
        return out


class PawFit:
    """PAW pseudo-orbitals -> AO coefficients: least-squares inverse of PawTransform."""

    def __init__(self, paw: PawTransform, overlaps, prior: np.ndarray | None):
        self.paw, self.overlaps, self.prior = paw, overlaps, prior

    def __call__(self, ik: int, c: np.ndarray, kpt, g) -> tuple[np.ndarray, np.ndarray]:
        x = self.paw.matrix(kpt, g)
        n = (x.conj().T @ x).astype(complex)
        # shapes confined to a core leave no trace in the PAW orbital; the free atom decides about them
        n += 1e-3 * self.prior if self.prior is not None else 1e-4 * self.overlaps[ik]
        coef = np.linalg.solve(n, x.conj().T @ c.astype(np.complex64))
        rest = np.linalg.norm(c - x @ coef.astype(np.complex64), axis=0) ** 2
        return coef, 1 - rest / np.linalg.norm(c, axis=0) ** 2
