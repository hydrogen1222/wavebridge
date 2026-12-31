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
from .density import TWO_PI, PairGeometry
from .errors import WaveBridgeError
from .harmonics import solid_harmonics
from .planewaves import _groups, add_atoms, gram, half_sphere, powers_of_i
from .wavecar import reorder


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


def is_real(coef, kpt) -> bool:
    """Whether orbitals are real functions."""
    return not np.any(kpt) and not np.any(np.imag(coef))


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
        self._tables, self._waves, self._cache, self._room = {}, {}, {}, 2**30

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
            far = np.linalg.norm(d, axis=1)
            near = np.flatnonzero(far < self._reach[b] + radii.max())
            if not len(near):
                continue
            near = near[np.argsort(far[near])]
            f = _expand(geom.atom_basis[b], pts, d[near], far[near] - radii.max(), len(radii), ylm)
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
            angle = TWO_PI * (cells @ k)
            flat = f.reshape(len(f), -1)
            x = (np.cos(angle).astype(f.dtype) @ flat).astype(complex)
            if np.any(k):
                x.imag = np.sin(angle).astype(f.dtype) @ flat
            parts.append(x.reshape(f.shape[1:]))
            index.append(np.arange(self.geom.offsets[b], self.geom.offsets[b + 1]))
        return np.concatenate(parts, axis=2), np.concatenate(index)

    def _bessel(self, atom: int, l: int, points: np.ndarray, qmax: float):
        """j_l(q r) at the points r, tabulated on a fine grid of q."""
        key = (id(self.waves[atom]), l)
        if key not in self._waves or self._waves[key][0] < qmax:
            n = int(qmax / 0.01) + 4
            self._waves[key] = (n - 3) * 0.01, spherical_bessel(l, np.outer(np.arange(-1, n) * 0.01, points))
        return self._waves[key][1]

    def _transform(self, coef: np.ndarray, kpt, g, aug=None) -> np.ndarray:
        """Orbitals in plane waves, with the pseudo partial waves inside the spheres."""
        geom, k = self.geom, np.asarray(kpt, float)
        frac = g + k
        q = frac @ (TWO_PI * np.linalg.inv(geom.cell).T)
        qn = np.linalg.norm(q, axis=1)
        unit = q / np.where(qn > 0, qn, 1.0)[:, None]
        scaled = geom.positions @ np.linalg.inv(geom.cell)
        norm = 1 / np.sqrt(abs(np.linalg.det(geom.cell)))
        out = np.zeros((len(g), coef.shape[1]), np.complex64)
        # atoms with the same basis set and the same potential
        kinds: dict[tuple, list[int]] = {}
        for atoms in _groups(geom):
            for a in atoms:
                kinds.setdefault((atoms[0], id(self.waves[a]), id(self.starts[a])), []).append(a)
        at, step = qn / 0.01, np.arange(-1, 3)
        base = np.floor(at).astype(int)
        at = (at - base).astype(np.float32)[:, None]
        # cubic interpolation in q
        cubic = [-at * (at - 1) * (at - 2) / 6, (at + 1) * (at - 1) * (at - 2) / 2,
                 -(at + 1) * at * (at - 2) / 2, (at + 1) * at * (at - 1) / 6]
        for atoms in kinds.values():
            basis = geom.atom_basis[atoms[0]]
            grid, tables = self._radial(atoms[0])
            turn = powers_of_i(basis.momenta)[:, None]
            shapes = [(basis.fourier(q) * norm).astype(np.float32)]
            changes = {l: [] for l, *_ in tables}
            for a in atoms:
                val, index = self._channel(a, grid, max(changes), k)
                val = val @ coef[index]
                for l, coefficients, _, change, aug_l in tables:
                    here = val[:, l * l : (l + 1) ** 2].reshape(len(grid), -1)
                    if aug is not None:
                        c = (coefficients @ here).reshape(-1, coef.shape[1])
                        aug += c.conj().T @ (np.kron(aug_l, np.eye(2 * l + 1)) @ c)
                    changes[l].append(change @ here)
            blocks = [[turn * coef[geom.offsets[a] : geom.offsets[a + 1]]] for a in atoms]
            for l, _, ri, *_ in tables:
                # a few radial shapes describe the change in all atoms
                gram = sum((x @ x.conj().T).real for x in changes[l])
                w, u = np.linalg.eigh(gram)
                u = u[:, w > 1e-10 * max(w[-1], 1e-300)]
                table = (self._bessel(atoms[0], l, ri, qn.max()) @ u * 4 * np.pi * norm).astype(np.float32)
                radial = sum(c * table[base + 1 + s] for c, s in zip(cubic, step))
                y = solid_harmonics(l, unit)
                if l:
                    y[qn == 0] = 0
                shapes.append((radial[:, :, None] * y.astype(np.float32)[:, None, :]).reshape(len(g), -1))
                for block, x in zip(blocks, changes[l]):
                    block.append(powers_of_i(l) * (u.T @ x).reshape(-1, coef.shape[1]))
            add_atoms(out, frac, scaled[atoms], np.concatenate(shapes, axis=1), [np.concatenate(b) for b in blocks])
        return out

    def __call__(self, coef: np.ndarray, kpt, g):
        """(plane-wave coefficients, PAW overlap matrix of the orbitals)."""
        aug = np.zeros((coef.shape[1],) * 2, complex)
        real = is_real(coef, kpt)
        if real:  # c(-G) = c(G)*
            rows = half_sphere(g)
            half = self._transform(coef, kpt, g[rows], aug)
            out = reorder(-g[rows], half.conj(), g)
            out[rows] = half
        else:
            out = self._transform(coef, kpt, g, aug)
        return out, gram(out, g, real) + aug

    def matrix(self, kpt, g) -> np.ndarray:
        """The whole transformation as a matrix (npw, nao), single precision."""
        return self._transform(np.eye(self.geom.nao), kpt, g)


def _expand(basis: BasisSet, pts, centers, closest, nr, ylm) -> np.ndarray:
    """Functions of `basis` at several centers, in radial functions around the origin.

    pts = nr radii times all directions; ylm (directions, lm) includes the
    weights. Returns (center, nr, lm, function). `closest` (ascending) bounds the
    distance between a center and the points, so that tight Gaussians can be
    skipped for all but the nearest centers.
    """
    kind = np.float32
    ylm = ylm.T.astype(kind)
    out = np.empty((len(centers), nr, len(ylm), basis.nao), kind)
    step = max(1, 40000 // len(pts))
    lmax = max(s.l for st in basis.sets for s in st.shells)
    for lo in range(0, len(centers), step):
        part = slice(lo, lo + step)
        xyz = (pts[None] - centers[part][:, None]).reshape(-1, 3).astype(kind)
        r2 = np.einsum("ij,ij->i", xyz, xyz)
        low = max(float(closest[lo]), 0.0) ** 2
        angular = [solid_harmonics(l, xyz) for l in range(lmax + 1)]
        cols = np.zeros((len(xyz), basis.nao), kind)
        at = 0
        for st in basis.sets:
            use = st.exps * low < 20
            gauss = np.exp(-r2[:, None] * st.exps[use].astype(kind)) if use.any() else None
            for s in st.shells:
                n = 2 * s.l + 1
                if gauss is not None:
                    cols[:, at : at + n] = (gauss @ s.coefs[use].astype(kind))[:, None] * angular[s.l]
                at += n
        f = np.matmul(ylm, cols.reshape(-1, ylm.shape[1], basis.nao))
        out[part] = f.reshape(-1, nr, len(ylm), basis.nao)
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
