"""Regular k-meshes: between matrices at k and one matrix per class of image cells."""

from __future__ import annotations

import numpy as np

from .symmetry import mesh_points, same_k

TWO_PI = 2 * np.pi


class Mesh:
    """k = n / size + shift.

    P(R) repeats with period `size` (up to the phase that `shift` causes), so
    prod(size) classes of cells R hold everything. The Fourier transform is
    done one axis after the other with matrix products.
    """

    def __init__(self, size, shift):
        self.size, self.shift = tuple(int(n) for n in size), np.asarray(shift, float)
        self.points = mesh_points(self.size, self.shift)
        self.count = len(self.points)
        n1, n2, n3 = self.size
        self.classes = np.stack(np.meshgrid(range(n1), range(n2), range(n3), indexing="ij"), -1).reshape(-1, 3)
        self._f = []
        for n in self.size:
            f = np.exp(1j * TWO_PI * np.outer(np.arange(n), np.arange(n)) / n)
            self._f.append(f.real if n <= 2 else f)
        # mesh_points runs fastest along the first axis, the classes along the last
        self._order = np.arange(self.count).reshape(self.size).transpose(2, 1, 0).ravel()
        n = np.round((-self.points - self.shift) * self.size).astype(int) % self.size
        partner = n[:, 0] + n1 * (n[:, 1] + n2 * n[:, 2])
        #: index of -k, or -1 if it is not on the mesh
        self.partner = np.array([p if same_k(self.points[p], -k) else -1 for p, k in zip(partner, self.points)])
        here = np.arange(self.count)
        #: one of k and -k, both carry the same information
        self.half = here[(self.partner < 0) | (here <= self.partner)]
        self.weights = np.where((self.partner == here) | (self.partner < 0), 1.0, 2.0)[self.half] / self.count

    def class_of(self, cells) -> np.ndarray:
        c = np.asarray(cells) % self.size
        return (c[..., 0] * self.size[1] + c[..., 1]) * self.size[2] + c[..., 2]

    def phase(self, cells) -> np.ndarray:
        """exp(2 pi i cell.shift), real where possible."""
        if not np.any(self.shift):
            return np.ones(np.shape(cells)[:-1])
        return np.exp(1j * TWO_PI * (np.asarray(cells) @ self.shift))

    def _apply(self, x, f):
        n1, n2, n3 = self.size
        m = x.shape[-1]
        x = f[0] @ x.reshape(n1, -1)
        x = np.matmul(f[1], x.reshape(n1, n2, -1))
        return np.matmul(f[2], x.reshape(n1 * n2, n3, -1)).reshape(-1, m)

    def to_k(self, t: np.ndarray) -> np.ndarray:
        """Sum over classes of exp(2 pi i k.R) P(R); t (class, m) includes phase(R)."""
        return self._apply(t, self._f)[self._order]

    def to_classes(self, p: np.ndarray) -> np.ndarray:
        """Inverse of to_k."""
        back = np.empty_like(p)
        back[self._order] = p
        return self._apply(back, [f.conj() for f in self._f]) / self.count

    def unfold(self, p: np.ndarray) -> np.ndarray:
        """Matrices at the `half` points -> all points, with P(-k) = P(k)*."""
        out = np.empty((self.count, *p.shape[1:]), p.dtype)
        out[self.half] = p
        rest = np.setdiff1d(np.arange(self.count), self.half)
        where = np.empty(self.count, int)
        where[self.half] = np.arange(len(self.half))
        out[rest] = p[where[self.partner[rest]]].conj()
        return out
