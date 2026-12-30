"""Translating orbitals across different pseudopotentials.

VASP's PAW pseudo-orbitals and CP2K's GTH orbitals agree outside the atomic
cores and differ inside. A plain projection copies the wrong inside, which
costs several Hartree. Here the Gaussians are fitted to the outside only; what
the outside leaves open is decided by the orbitals of the free GTH atom.
"""

from __future__ import annotations

import numpy as np

from .atom import find_gth, minimal_basis
from .basis import BasisSet, overlap_blocks
from .density import TWO_PI, PairGeometry
from .harmonics import solid_harmonics
from .planewaves import project

HALF_WIDTH = 0.4  # Bohr, half thickness of the shell where the mask falls to 0
INSIDE = 1e-3  # weight that the core region keeps
PRIOR = 0.02  # strength of the pull towards free-atom shapes
DEFAULT_RADIUS = 1.4  # Bohr, if RCORE of the PAW potential is unknown


def core_radii(geom: PairGeometry, elements, rcore: dict[str, float]) -> np.ndarray:
    """Mask radii; at 3/4 of VASP's outermost cutoff the orbitals already agree.

    Spheres must not overlap, so close neighbours shrink them.
    """
    want = np.array([max(0.9, 0.75 * rcore[e]) if e in rcore else DEFAULT_RADIUS for e in elements])
    closest = np.full(geom.natom, np.inf)
    for t in geom.cells_within(5.0) @ geom.cell:
        d = np.linalg.norm(geom.delta + t, axis=-1)
        d[d < 1e-6] = np.inf
        closest = np.minimum(closest, d.min(axis=1))
    return np.clip(want, 0.45, np.maximum(closest / 2 - HALF_WIDTH, 0.45))


def mask(r, rc):
    """1 inside the core, 0 outside, smooth in between."""
    t = np.clip((r - (rc - HALF_WIDTH)) / (2 * HALF_WIDTH), 0, 1)
    return 1 - t**3 * (10 - 15 * t + 6 * t**2)


def _sphere_grid(rc, n_theta=8, n_phi=16, n_rad=8):
    x, wx = np.polynomial.legendre.leggauss(n_rad)
    lo, hi = rc - HALF_WIDTH, rc + HALF_WIDTH
    r = np.concatenate([(x + 1) / 2 * lo, lo + (x + 1) / 2 * (hi - lo)])
    wr = np.concatenate([wx / 2 * lo, wx / 2 * (hi - lo)])
    ct, wt = np.polynomial.legendre.leggauss(n_theta)
    phi = np.arange(n_phi) * TWO_PI / n_phi
    st = np.sqrt(1 - ct**2)
    dirs = np.stack([np.outer(st, np.cos(phi)), np.outer(st, np.sin(phi)), np.outer(ct, np.ones(n_phi))], -1).reshape(-1, 3)
    wdir = np.repeat(wt, n_phi) * TWO_PI / n_phi
    pts = (r[:, None, None] * dirs[None]).reshape(-1, 3)
    weights = (wr * r**2 * mask(r, rc))[:, None] * wdir[None]
    return pts, weights.ravel()


def evaluate(basis: BasisSet, xyz: np.ndarray) -> np.ndarray:
    """Values of all functions of one atom at points relative to it."""
    r2 = np.einsum("ij,ij->i", xyz, xyz)
    cols = []
    for st in basis.sets:
        gauss = np.exp(-np.outer(r2, st.exps))
        for s in st.shells:
            cols.append((gauss @ s.coefs)[:, None] * solid_harmonics(s.l, xyz))
    return np.concatenate(cols, axis=1)


def core_overlap(geom: PairGeometry, kpts, radii) -> list[np.ndarray]:
    """Overlap matrices restricted to the (smoothly cut) core spheres."""
    kpts = np.asarray(kpts, float)
    out = [np.zeros((geom.nao, geom.nao), complex) for _ in kpts]
    reach = np.array([np.sqrt(20.0 / b.min_exp) for b in geom.atom_basis])
    cells = geom.cells_within(reach.max() + radii.max() + HALF_WIDTH)
    shifts = cells @ geom.cell
    for a in range(geom.natom):
        pts, w = _sphere_grid(radii[a])
        values = [np.zeros((len(pts), geom.nao), complex) for _ in kpts]
        touched = np.zeros(geom.natom, bool)
        for b in range(geom.natom):
            d = geom.delta[a, b] + shifts
            near = np.flatnonzero(np.linalg.norm(d, axis=1) < reach[b] + radii[a] + HALF_WIDTH)
            if not len(near):
                continue
            touched[b] = True
            x = (pts[None] - d[near][:, None]).reshape(-1, 3)
            f = evaluate(geom.atom_basis[b], x).reshape(len(near), len(pts), -1)
            sl = slice(geom.offsets[b], geom.offsets[b + 1])
            for v, k in zip(values, kpts):
                v[:, sl] = np.tensordot(np.exp(1j * TWO_PI * (cells[near] @ k)), f, axes=1)
        idx = np.flatnonzero(np.repeat(touched, geom.sizes))
        for m, v in zip(out, values):
            v = v[:, idx] * np.sqrt(w)[:, None]
            m[np.ix_(idx, idx)] += v.conj().T @ v
    return out


def grid_mask(geom: PairGeometry, shape, radii) -> np.ndarray:
    """Sum of the core masks on a real-space FFT grid."""
    out = np.zeros(shape)
    shape = np.array(shape)
    scaled = geom.positions @ np.linalg.inv(geom.cell)
    steps = geom.cell / shape[:, None]
    heights = 1 / np.linalg.norm(np.linalg.inv(geom.cell), axis=0)
    for a in range(geom.natom):
        reach = radii[a] + HALF_WIDTH
        n = np.ceil(reach / heights * shape).astype(int) + 1
        centre = scaled[a] * shape
        base = np.round(centre).astype(int)
        box = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij"), -1).reshape(-1, 3)
        r = np.linalg.norm((box + base - centre) @ steps, axis=1)
        inside = r < reach
        np.add.at(out, tuple(((box[inside] + base) % shape).T), mask(r[inside], radii[a]))
    return out


def _good_size(n: int) -> int:
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def fine_sphere(geom: PairGeometry, kpt, g, factor=1.4):
    """Plane waves up to `factor` times the cutoff wave vector of g, and an FFT grid for them."""
    recip = TWO_PI * np.linalg.inv(geom.cell).T
    q2 = np.linalg.norm((g + np.asarray(kpt)) @ recip, axis=1).max() ** 2 * factor**2
    n = np.ceil(np.abs(g).max(0) * factor).astype(int) + 1
    grid = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij"), -1).reshape(-1, 3)
    q = (grid + np.asarray(kpt)) @ recip
    fine = grid[np.einsum("ij,ij->i", q, q) < q2]
    # products of the mask with orbitals must not wrap around
    shape = tuple(_good_size(int(m)) for m in np.abs(g).max(0) + n + 1)
    return fine, shape


class CoreFit:
    """Fits plane-wave PAW orbitals by Gaussians, trusting only the outside."""

    def __init__(self, geom: PairGeometry, kpts, overlaps, radii, prior: np.ndarray | None):
        self.geom, self.radii = geom, radii
        self.matrices, self._plain = [], []
        for s, inner in zip(overlaps, core_overlap(geom, kpts, radii)):
            m = s - (1 - INSIDE) * inner
            if np.isrealobj(s):
                m = m.real
            self._plain.append(m)
            if prior is not None:
                m = m + PRIOR * prior
            self.matrices.append((m + m.conj().T) / 2)
        self._masks = {}

    def __call__(self, ik: int, c: np.ndarray, kpt, g) -> tuple[np.ndarray, np.ndarray]:
        """Coefficients, and per band the part of the outside that they reproduce."""
        geom = self.geom
        fine, shape = fine_sphere(geom, kpt, g)
        if shape not in self._masks:
            self._masks = {shape: grid_mask(geom, shape, self.radii)}
        m = self._masks[shape]
        b = project(geom, c, kpt, g)
        norm = np.einsum("ij,ij->j", c.conj(), c).real
        for lo in range(0, c.shape[1], 32):
            part = c[:, lo : lo + 32]
            out = np.empty((len(fine), part.shape[1]), complex)
            for i in range(part.shape[1]):
                f = np.zeros(shape, complex)
                f[tuple(g.T)] = part[:, i]
                f = np.fft.fftn(np.fft.ifftn(f) * m)
                out[:, i] = f[tuple(fine.T)]
                norm[lo + i] -= (1 - INSIDE) * np.vdot(part[:, i], f[tuple(g.T)]).real
            b[:, lo : lo + 32] -= (1 - INSIDE) * project(geom, out, kpt, fine)
        x = np.linalg.solve(self.matrices[ik], b)
        rest = norm - 2 * np.einsum("ij,ij->j", x.conj(), b).real + np.einsum("ij,ij->j", x.conj(), self._plain[ik] @ x).real
        return x, 1 - rest / norm


def atomic_prior(system, geom: PairGeometry, potential_files) -> tuple[np.ndarray | None, list[str]]:
    """Penalty on everything that is not an occupied orbital of the free atom."""
    out = np.zeros((geom.nao, geom.nao))
    blocks, missing = {}, []
    for a, k in enumerate(system.atom_kind):
        kind = system.kinds[k]
        if k not in blocks:
            pot = find_gth(potential_files, kind)
            m = minimal_basis(kind.basis, pot) if pot else None
            if m is None:
                missing.append(kind.element)
                blocks[k] = None
            else:
                s = overlap_blocks(kind.basis, kind.basis, np.zeros((1, 3)))[0]
                blocks[k] = s - s @ m @ np.linalg.solve(m.T @ s @ m, m.T @ s)
        if blocks[k] is not None:
            sl = slice(geom.offsets[a], geom.offsets[a + 1])
            out[sl, sl] = blocks[k]
    return (out if any(b is not None for b in blocks.values()) else None), sorted(set(missing))
