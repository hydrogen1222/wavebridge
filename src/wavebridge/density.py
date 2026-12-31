"""Overlap and density matrices between k-space and CP2K's image cells."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .basis import BasisSet, overlap_blocks
from .cp2k_files import KpReader, ShellLayout
from .errors import WaveBridgeError
from .mesh import TWO_PI, Mesh


def wrap_positions(positions: np.ndarray, cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CP2K's pbc(): move atoms to [-1/2, 1/2). Returns (positions, fractional).

    Image cells and Bloch phases in CP2K refer to these positions. The
    arithmetic follows CP2K so that an atom at exactly 1/2 goes the same way.
    """
    ortho = np.count_nonzero(cell - np.diag(np.diag(cell))) == 0
    if ortho:
        h = np.diag(cell)
        s = (1.0 / h) * positions
    else:
        s = positions @ np.linalg.inv(cell)
    n = np.where(s >= 0, np.floor(s + 0.5), np.ceil(s - 0.5))  # ANINT
    # np.floor(s + 0.5) rounds 0.49999999999999994 up; ANINT does not
    n = np.where((np.abs(s - np.trunc(s)) < 0.5), np.trunc(s), n)
    out = positions - n @ cell
    return out, s - n


@dataclass
class Overlaps:
    """Overlap integrals between two kinds of atoms, sorted by atom pair."""

    pair: np.ndarray  # index into PairGeometry.pairs
    cells: np.ndarray
    values: np.ndarray  # (n, nao_a * nao_b)
    starts: np.ndarray  # first entry of every pair
    block: np.ndarray  # the elements (pair, nao_a * nao_b) that each pair fills


@dataclass
class PairGeometry:
    """Atoms in CP2K's gauge plus the bookkeeping of its symmetric storage.

    Matrices are Hermitian, so only the blocks of atoms a <= b are kept, one
    after the other in a flat array ("packed").
    """

    cell: np.ndarray
    positions: np.ndarray  # wrapped, Bohr
    atom_basis: list[BasisSet]

    def __post_init__(self):
        n = len(self.positions)
        self.natom = n
        self.sizes = np.array([b.nao for b in self.atom_basis])
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)])
        self.nao = int(self.offsets[-1])
        self.delta = self.positions[None, :, :] - self.positions[:, None, :]  # r_b - r_a
        self._overlaps = None

        a, b = np.triu_indices(n)
        self.pairs = a, b
        #: the stored block (a <= b) at image c is P_ab(sign * c)
        self.sign = np.where(((a + b) % 2 == 0) | (a == b), 1, -1)
        size = self.sizes[a] * self.sizes[b]
        self.start = np.concatenate([[0], np.cumsum(size)])
        self.packed = int(self.start[-1])
        self.pair_of = np.repeat(np.arange(len(a)), size)
        inside = np.arange(self.packed) - self.start[self.pair_of]
        width = self.sizes[b][self.pair_of]
        self.rows = self.offsets[a][self.pair_of] + inside // width
        self.cols = self.offsets[b][self.pair_of] + inside % width
        self._half = np.where(a == b, 0.5, 1.0)[self.pair_of]

    def pack(self, full: np.ndarray) -> np.ndarray:
        return full[..., self.rows, self.cols]

    def unpack(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros((*v.shape[:-1], self.nao, self.nao), v.dtype)
        out[..., self.rows, self.cols] = v * self._half
        return out + np.swapaxes(out, -1, -2).conj()

    def cutoffs(self, eps=1e-13) -> np.ndarray:
        """Distance beyond which two atoms' functions do not overlap."""
        a = np.array([b.min_exp for b in self.atom_basis])
        return np.sqrt(-np.log(eps) * (a[:, None] + a[None, :]) / (a[:, None] * a[None, :]))

    def cells_within(self, dmax: float) -> np.ndarray:
        """All lattice translations that can bring two atoms closer than dmax."""
        heights = 1 / np.linalg.norm(np.linalg.inv(self.cell), axis=0)
        n = np.ceil(dmax / heights + 1).astype(int)
        grid = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij"), -1).reshape(-1, 3)
        return grid[np.lexsort((grid[:, 0], grid[:, 1], grid[:, 2]))]

    def moved(self, flips: np.ndarray) -> PairGeometry:
        """The same crystal with atoms taken from other image cells (integers, one row per atom)."""
        out = replace(self, positions=self.positions + flips @ self.cell)
        a, b = self.pairs
        back = flips[a] - flips[b]
        out._overlaps = [replace(o, cells=o.cells + back[o.pair]) for o in self.overlaps()]
        return out

    # -- overlap ---------------------------------------------------------------

    def overlaps(self, eps=1e-12) -> list[Overlaps]:
        """<a in cell 0 | b in cell R> for all pairs a <= b in reach."""
        if self._overlaps is None:
            cut = self.cutoffs(eps)
            cells = self.cells_within(cut.max())
            shifts = cells @ self.cell
            kind = np.unique([id(b) for b in self.atom_basis], return_inverse=True)[1]
            a, b = self.pairs
            self._overlaps = []
            for x, y in sorted(set(zip(kind[a], kind[b]))):
                which = np.flatnonzero((kind[a] == x) & (kind[b] == y))
                self._overlaps.append(self._integrals(which, cells, shifts, cut[a[which[0]], b[which[0]]]))
        return self._overlaps

    def _integrals(self, which, cells, shifts, cut) -> Overlaps:
        a, b = (x[which] for x in self.pairs)
        ba, bb = self.atom_basis[a[0]], self.atom_basis[b[0]]
        delta = self.delta[a, b]
        pair, cell = [], []
        for lo in range(0, len(which), 2000):
            d = delta[lo : lo + 2000]
            # |d + t|^2 without storing the vectors
            r2 = np.einsum("ij,ij->i", d, d)[:, None] + 2 * d @ shifts.T + np.einsum("ij,ij->i", shifts, shifts)
            i, j = np.nonzero(r2 < cut**2)
            pair.append(i + lo)
            cell.append(j)
        i, j = np.concatenate(pair), np.concatenate(cell)
        values = np.empty((len(i), ba.nao * bb.nao))
        step = max(1, 2_000_000 // (ba.nao * bb.nao * 40))
        for lo in range(0, len(i), step):
            p, c = i[lo : lo + step], j[lo : lo + step]
            values[lo : lo + step] = overlap_blocks(ba, bb, delta[p] + shifts[c]).reshape(len(p), -1)
        starts = np.flatnonzero(np.diff(i, prepend=-1))
        block = self.start[which[i[starts]]][:, None] + np.arange(ba.nao * bb.nao)
        return Overlaps(which[i], cells[j], values, starts, block)

    def overlap(self, kpts) -> list[np.ndarray]:
        """S(k) for every k; real where possible."""
        out = []
        for k in np.asarray(kpts, float):
            real = bool(np.all(np.abs(2 * k - np.round(2 * k)) < 1e-10))
            v = np.zeros(self.packed, float if real else complex)
            for o in self.overlaps():
                angle = TWO_PI * (o.cells @ k)
                ph = np.cos(angle) if real else np.exp(1j * angle)
                v[o.block] = np.add.reduceat(ph[:, None] * o.values, o.starts, axis=0)
            out.append(self.unpack(v))
        return out

    # -- .kp file -> P(k) ------------------------------------------------------

    def electrons(self, kp: KpData) -> float:
        """Number of electrons, summed in real space; wrong if the image cells do not fit."""
        low = kp.cells.min(axis=0)
        table = np.full(kp.cells.max(axis=0) - low + 1, -1)
        table[tuple((kp.cells - low).T)] = np.arange(len(kp.cells))
        a, b = self.pairs
        twice = np.where(a == b, 1.0, 2.0)
        total = 0.0
        for o in self.overlaps():
            c = o.cells * self.sign[o.pair][:, None] - low
            ok = np.all((c >= 0) & (c < table.shape), axis=1)
            image = np.full(len(c), -1)
            image[ok] = table[tuple(c[ok].T)]
            use = np.flatnonzero(image >= 0)
            width = np.arange(o.values.shape[1])
            for lo in range(0, len(use), 20000):
                u = use[lo : lo + 20000]
                at = self.start[o.pair[u]][:, None] + width
                for data in kp.data:
                    part = np.einsum("ij,ij->i", data[image[u][:, None], at], o.values[u])
                    total += float(part @ twice[o.pair[u]])
        return total

    def _shortest(self, cells: np.ndarray, size) -> np.ndarray:
        """(cell, pair): 1/degeneracy where cell is the closest of its class, else 0."""
        a, b = self.pairs
        around = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3) * np.asarray(size)
        out = np.empty((len(cells), len(a)))
        for i, c in enumerate(cells):
            here = self.delta[a, b] + (c * self.sign[:, None]) @ self.cell
            d0 = np.linalg.norm(here, axis=1)
            best, deg = np.ones(len(a), bool), np.zeros(len(a))
            for t in around @ self.cell:
                d = np.sqrt(((here + t) ** 2).sum(axis=1))
                best &= d > d0 - 1e-6
                deg += np.abs(d - d0) <= 1e-6
            out[i] = np.where(best, 1 / deg, 0.0)
        return out

    def fold(self, kp: KpData, mesh: Mesh) -> tuple[list[np.ndarray], np.ndarray]:
        """P(R) of a .kp file, one packed matrix per class of cells and spin.

        Also returns, per class and atom pair, whether the file had it.
        """
        weight = self._shortest(kp.cells, mesh.size)
        dtype = complex if np.any(mesh.shift) else float
        out = [np.zeros((mesh.count, self.packed), dtype) for _ in kp.data]
        found = np.zeros((mesh.count, len(self.sign)))
        for ic, cell in enumerate(kp.cells):
            if not weight[ic].any():
                continue
            stored = np.maximum.reduceat(np.abs(kp.data[0][ic]), self.start[:-1]) > 0
            for sign in (1, -1):
                w = weight[ic] * (self.sign == sign)
                if w.any():
                    i = mesh.class_of(sign * cell)
                    found[i] += w * stored
                    f = w[self.pair_of] * mesh.phase(sign * cell)
                    for t, data in zip(out, kp.data):
                        t[i] += f * data[ic]
        return out, found > 0.999

    def interpolate(self, t: np.ndarray, mesh: Mesh, targets) -> np.ndarray:
        """Packed P at new k-points from the classes of a mesh (sensible for insulators)."""
        a, b = self.pairs
        delta = self.delta[a, b]
        around = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3) * mesh.size
        targets = np.asarray(targets, float) - mesh.shift
        out = np.zeros((len(targets), self.packed), complex)
        for c, ti in zip(mesh.classes, t):
            cells = around + (c + np.array(mesh.size) // 2) % mesh.size - np.array(mesh.size) // 2
            d = np.sqrt(((delta[:, None, :] + (cells @ self.cell)[None]) ** 2).sum(axis=-1))
            near = d < d.min(axis=1, keepdims=True) + 1e-6
            w = near / near.sum(axis=1, keepdims=True)
            use = near.any(axis=0)
            f = np.exp(1j * TWO_PI * (targets @ cells[use].T)) @ w[:, use].T
            for p, fk in zip(out, f):
                p += fk[self.pair_of] * ti
        return out

    # -- P(k) -> .kp file ------------------------------------------------------

    def kp_images(self, eps=1e-15) -> np.ndarray:
        cut = self.cutoffs(eps)
        cells = self.cells_within(cut.max())
        keep = [c for c in cells if (np.linalg.norm(self.delta + c @ self.cell, axis=-1) < cut).any()]
        keep = np.array(keep)
        return keep[np.lexsort((keep[:, 0], keep[:, 1], keep[:, 2], np.abs(keep).sum(1)))]

    def kp_matrix(self, cell, t: np.ndarray, mesh: Mesh, eps=1e-15) -> np.ndarray:
        """The raw symmetric matrix that CP2K expects for one image cell."""
        a, b = self.pairs
        cut = self.cutoffs(eps)[a, b]
        near = np.linalg.norm(self.delta[a, b] + (np.asarray(cell) * self.sign[:, None]) @ self.cell, axis=1) < cut
        v = np.zeros(self.packed)
        for sign in (1, -1):
            use = (near & (self.sign == sign))[self.pair_of]
            if use.any():
                r = sign * np.asarray(cell)
                v[use] = (t[mesh.class_of(r)][use] * np.conj(mesh.phase(r))).real
        out = np.zeros((self.nao, self.nao))
        out[self.rows, self.cols] = v
        off = self._half == 1.0
        out[self.cols[off], self.rows[off]] = v[off]
        return out


@dataclass
class KpData:
    """Contents of a .kp file with packed matrices."""

    cells: np.ndarray
    data: np.ndarray  # (spin, image, packed)

    @classmethod
    def read(cls, path, geom: PairGeometry) -> KpData:
        with KpReader(path) as reader:
            check_layout(reader.layout, geom.atom_basis, path)
            data = np.empty((reader.nspin, reader.nimage, geom.packed))
            cells = np.empty((reader.nimage, 3), int)
            at = geom.cols * geom.nao + geom.rows
            for i, (spin, cell, matrix) in enumerate(reader.images()):
                cells[i % reader.nimage] = cell
                np.take(matrix.T.ravel(), at, out=data[spin, i % reader.nimage], mode="clip")
        return cls(cells, data)


def check_layout(layout: ShellLayout, atom_basis: list[BasisSet], path) -> None:
    mine = ShellLayout.from_basis(atom_basis)
    if len(layout.nset) != len(atom_basis):
        raise WaveBridgeError(
            f"{path} holds {len(layout.nset)} atoms, the CP2K input {len(atom_basis)}: they do not belong together"
        )
    for i, (a, b) in enumerate(zip(layout.per_atom(), mine.per_atom())):
        if a != b:
            raise WaveBridgeError(
                f"{path}: the basis functions of atom {i + 1} do not match the CP2K input "
                f"(shell sizes {a} in the file, {b} from {atom_basis[i].name}). Same basis set? Same atom order?"
            )
