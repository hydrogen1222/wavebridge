"""Crystal symmetry and its action on plane-wave orbitals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import WaveBridgeError
from .wavecar import reorder

TOL_K = 1e-5


@dataclass
class Operation:
    rot: np.ndarray  # integer, x' = rot x + trans (fractional)
    trans: np.ndarray

    def k(self, kpt) -> np.ndarray:
        return self.krot @ np.asarray(kpt)

    @property
    def krot(self) -> np.ndarray:
        return np.round(np.linalg.inv(self.rot).T).astype(int)


IDENTITY = Operation(np.eye(3, dtype=int), np.zeros(3))


def same_k(a, b) -> bool:
    d = np.asarray(a) - np.asarray(b)
    return bool(np.all(np.abs(d - np.round(d)) < TOL_K))


def lattice_rotations(cell: np.ndarray, tol=1e-4) -> list[np.ndarray]:
    """Integer matrices that map the lattice (rows of cell) onto itself."""
    metric = cell @ cell.T
    n = np.arange(-3, 4)
    combos = np.stack(np.meshgrid(n, n, n, indexing="ij"), -1).reshape(-1, 3)
    len2 = np.einsum("ij,jk,ik->i", combos, metric, combos)
    scale = np.trace(metric) / 3
    cand = [combos[np.abs(len2 - metric[i, i]) < tol * scale] for i in range(3)]
    out = []
    for a in cand[0]:
        for b in cand[1]:
            if abs(a @ metric @ b - metric[0, 1]) > tol * scale:
                continue
            for c in cand[2]:
                if abs(a @ metric @ c - metric[0, 2]) > tol * scale or abs(b @ metric @ c - metric[1, 2]) > tol * scale:
                    continue
                w = np.array([a, b, c]).T  # columns: images of the lattice vectors
                if abs(round(np.linalg.det(w))) == 1:
                    out.append(w)
    return out


def find_operations(cell, frac, species, tol=1e-3) -> list[Operation]:
    """Space group operations (tol in units of the cell length unit)."""
    frac = np.asarray(frac) % 1.0
    species = np.asarray(species)
    names, counts = np.unique(species, return_counts=True)
    rare = np.flatnonzero(species == names[np.argmin(counts)])
    groups = [np.flatnonzero(species == n) for n in names]
    ops = []
    for w in lattice_rotations(np.asarray(cell)):
        moved = frac @ w.T
        for j in rare:
            t = frac[j] - moved[rare[0]]
            t -= np.floor(t + 1e-9)
            shift = np.zeros(3)
            for g in groups:
                d = moved[g][:, None, :] + t - frac[g][None, :, :]
                d -= np.round(d)
                dist = np.linalg.norm(d @ cell, axis=-1)
                near = dist.argmin(axis=1)
                if dist[np.arange(len(g)), near].max() > tol or len(set(near)) != len(g):
                    break
                shift += d[np.arange(len(g)), near].sum(axis=0)
            else:
                ops.append(Operation(w, t - shift / len(frac)))
    ops.sort(key=lambda o: (not np.array_equal(o.rot, np.eye(3)), float(np.abs(o.trans - np.round(o.trans)).sum())))
    return ops or [IDENTITY]


def transform(c, g, kpt, op: Operation, reverse: bool, kpt_out, g_out) -> np.ndarray:
    """Rotate orbitals at kpt (optionally with time reversal) to kpt_out."""
    q = g + np.asarray(kpt)
    c = c * np.exp(-2j * np.pi * (q @ op.krot.T @ op.trans))[:, None]
    q = q @ op.krot.T
    if reverse:
        q, c = -q, c.conj()
    gnew = q - np.asarray(kpt_out)
    gint = np.round(gnew).astype(int)
    if np.abs(gnew - gint).max() > 1e-4:
        raise ValueError("operation does not map one k-point onto the other")
    return reorder(gint, c, g_out)


def _same(a, b) -> np.ndarray:
    d = a - b
    return np.all(np.abs(d - np.round(d)) < TOL_K, axis=-1)


def _rotations(ops) -> np.ndarray:
    return np.array([op.krot for op in ops])


def map_kpoint(target, kpts, ops):
    """(index, operation, time reversal) that yields `target`, or None."""
    return map_kpoints([target], kpts, ops)[0]


def map_kpoints(targets, kpts, ops) -> list:
    """map_kpoint for many targets."""
    kpts = np.asarray(kpts, float)
    signed = np.array([kpts, -kpts])
    turned = None
    out = []
    for t in np.asarray(targets, float):
        hit = np.argwhere(_same(signed, t))
        if len(hit):
            out.append((int(hit[0, 1]), IDENTITY, bool(hit[0, 0])))
            continue
        if turned is None:
            r = np.einsum("oij,kj->oki", _rotations(ops), kpts)
            turned = np.stack([r, -r], axis=2)  # operation, k-point, time reversal
        hit = np.argwhere(_same(turned, t))
        out.append((int(hit[0, 1]), ops[hit[0, 0]], bool(hit[0, 2])) if len(hit) else None)
    return out


def infer_mesh(kpts):
    """Smallest regular mesh (size, shift) containing the k-points and their negatives."""
    kpts = np.asarray(kpts, float)
    both = np.concatenate([kpts, -kpts])
    size, shift = [], []
    for x in both.T:
        for n in range(1, 200):
            y = (x - x[0]) * n
            if np.all(np.abs(y - np.round(y)) < 1e-4 * n):
                break
        else:
            raise WaveBridgeError("the k-points do not form a regular mesh (band-structure path?)")
        s = (x[0] * n) % 1.0 / n
        size.append(n)
        shift.append(0.0 if abs(s * n - 1) < 1e-4 * n or abs(s * n) < 1e-4 * n else s)
    return tuple(size), tuple(shift)


def mesh_points(size, shift) -> np.ndarray:
    n1, n2, n3 = size
    grid = np.array([(i, j, k) for k in range(n3) for j in range(n2) for i in range(n1)], float)
    k = grid / np.array(size) + np.array(shift)
    return np.where(k > 0.5 + 1e-9, k - 1, k)


def reduce_mesh(points, ops):
    """Irreducible k-points (first of each star, in mesh order) and weights."""
    points = np.asarray(points, float)
    turns = np.unique(np.concatenate([_rotations(ops), -_rotations(ops)]), axis=0)
    left = np.ones(len(points), bool)
    reps, weights = [], []
    for i, k in enumerate(points):
        if left[i]:
            star = _same((turns @ k)[:, None], points[None]).any(axis=0) & left
            left &= ~star
            reps.append(k)
            weights.append(np.count_nonzero(star))
    return np.array(reps), np.array(weights, float) / len(points)
