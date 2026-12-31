"""Overlap and density matrices between k-space and CP2K's image cells."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .basis import BasisSet, overlap_blocks
from .cp2k_files import KpReader, ShellLayout
from .errors import WaveBridgeError
from .linalg import cholesky

TWO_PI = 2 * np.pi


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


def class_cells(mesh) -> np.ndarray:
    """One lattice vector per class of images on a k-mesh."""
    n1, n2, n3 = (int(x) for x in mesh)
    return np.array([(i, j, k) for i in range(n1) for j in range(n2) for k in range(n3)])


def class_index(cell, mesh) -> int:
    i, j, k = (int(c) % int(n) for c, n in zip(cell, mesh))
    return (i * int(mesh[1]) + j) * int(mesh[2]) + k


@dataclass
class PairGeometry:
    """Atoms in CP2K's gauge plus the bookkeeping of its symmetric storage."""

    cell: np.ndarray
    positions: np.ndarray  # wrapped, Bohr
    atom_basis: list[BasisSet]

    def __post_init__(self):
        n = len(self.positions)
        self.natom = n
        self.sizes = np.array([b.nao for b in self.atom_basis])
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)])
        self.nao = int(self.offsets[-1])
        self.ao_atom = np.repeat(np.arange(n), self.sizes)
        self.delta = self.positions[None, :, :] - self.positions[:, None, :]  # r_b - r_a
        i, j = np.indices((n, n))
        #: the stored block (a <= b) at image c is P_ab(sign * c)
        self.sign = np.where((i + j) % 2 == 0, 1, -1)
        self.upper = i < j
        self.diag = i == j

    def spread(self, atom_matrix: np.ndarray) -> np.ndarray:
        """Atom-pair quantity -> AO-pair quantity."""
        return atom_matrix[np.ix_(self.ao_atom, self.ao_atom)]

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

    # -- overlap ---------------------------------------------------------------

    def overlap(self, kpts: np.ndarray, eps=1e-13) -> list[np.ndarray]:
        """S(k) for every k; real for Gamma."""
        kpts = np.asarray(kpts, float)
        real = [bool(np.all(np.abs(2 * k - np.round(2 * k)) < 1e-10)) for k in kpts]
        out = [np.zeros((self.nao, self.nao), float if r else complex) for r in real]
        cut = self.cutoffs(eps)
        cells = self.cells_within(cut.max())
        shifts = cells @ self.cell
        groups: dict[int, list[int]] = {}
        for i, b in enumerate(self.atom_basis):
            groups.setdefault(id(b), []).append(i)
        kinds = list(groups.values())
        for x, atoms_a in enumerate(kinds):
            for atoms_b in kinds[x:]:
                self._add_overlap(out, real, kpts, cells, shifts, cut, np.array(atoms_a), np.array(atoms_b))
        for s in out:
            low = np.tril_indices(self.nao, -1)
            s[low] = s.conj().T[low]
        return out

    def _add_overlap(self, out, real, kpts, cells, shifts, cut, atoms_a, atoms_b):
        ba, bb = self.atom_basis[atoms_a[0]], self.atom_basis[atoms_b[0]]
        dmax2 = cut[atoms_a[0], atoms_b[0]] ** 2
        na, nb = len(atoms_a), len(atoms_b)
        blocks = [np.zeros((na * nb, ba.nao, bb.nao), s.dtype) for s in out]
        delta = self.delta[np.ix_(atoms_a, atoms_b)].reshape(-1, 3)
        found = []
        for ic, t in enumerate(shifts):
            d = delta + t
            near = np.flatnonzero(np.einsum("ij,ij->i", d, d) < dmax2)
            if len(near):
                found.append((np.full(len(near), ic), near))
        ic = np.concatenate([f[0] for f in found]) if found else np.zeros(0, int)
        pair = np.concatenate([f[1] for f in found]) if found else np.zeros(0, int)
        step = max(1, 4_000_000 // (ba.nao * bb.nao * 40))
        for lo in range(0, len(ic), step):
            i, p = ic[lo : lo + step], pair[lo : lo + step]
            vals = overlap_blocks(ba, bb, delta[p] + shifts[i])
            for ik, k in enumerate(kpts):
                ph = np.exp(1j * TWO_PI * (cells[i] @ k))
                if real[ik]:
                    ph = ph.real
                np.add.at(blocks[ik], p, ph[:, None, None] * vals)
        for ik, s in enumerate(out):
            for x, a in enumerate(atoms_a):
                for y, b in enumerate(atoms_b):
                    blk = blocks[ik][x * nb + y]
                    if a <= b:
                        s[self.offsets[a] : self.offsets[a + 1], self.offsets[b] : self.offsets[b + 1]] = blk
                    else:
                        s[self.offsets[b] : self.offsets[b + 1], self.offsets[a] : self.offsets[a + 1]] = blk.conj().T

    # -- Wigner-Seitz weights --------------------------------------------------

    def nearest_weight(self, cell: np.ndarray, mesh, sign: int) -> np.ndarray:
        """1/degeneracy where image sign*cell is the closest one of its class.

        On a k-mesh N, P(R) repeats (up to a phase) with period N*a; every
        class needs exactly one representative, best the shortest one.
        """
        mesh = np.asarray(mesh)
        here = self.delta + (sign * cell) @ self.cell
        d0 = np.linalg.norm(here, axis=-1)
        best = np.ones_like(d0, bool)
        deg = np.zeros_like(d0)
        for l1 in (-1, 0, 1):
            for l2 in (-1, 0, 1):
                for l3 in (-1, 0, 1):
                    d = np.linalg.norm(here + (np.array([l1, l2, l3]) * mesh) @ self.cell, axis=-1)
                    best &= d > d0 - 1e-6
                    deg += np.abs(d - d0) <= 1e-6
        return np.where(best, 1.0 / deg, 0.0)

    def nearest_cells(self, mesh) -> np.ndarray:
        n = [np.arange(-m - 1, m + 2) for m in mesh]
        return np.stack(np.meshgrid(*n, indexing="ij"), -1).reshape(-1, 3)

    # -- .kp file -> P(k) ------------------------------------------------------

    def density_from_kp(self, reader: KpReader, mesh, kpts) -> tuple[list[list[np.ndarray]], np.ndarray]:
        """P(k) for any k from a .kp file written with k-mesh `mesh`.

        Exact for k on the mesh as long as every class of images is in the
        file. Also returns, per class and atom pair, whether it was found.
        """
        kpts = np.asarray(kpts, float)
        out = [[np.zeros((self.nao, self.nao), complex) for _ in kpts] for _ in range(reader.nspin)]
        upper = self.spread(self.upper)
        diag = self.spread(self.diag)
        starts = self.offsets[:-1]
        mesh = np.asarray(mesh)
        found = np.zeros((int(np.prod(mesh)), self.natom, self.natom))
        plus = self.sign > 0
        for isp, cell, mat in reader.images():
            wp, wm = self.nearest_weight(cell, mesh, 1), self.nearest_weight(cell, mesh, -1)
            w = np.where(self.diag | plus, wp, wm)
            if not w.any():
                continue
            if isp == 0:
                stored = np.maximum.reduceat(np.maximum.reduceat(np.abs(mat), starts, 0), starts, 1) > 0
                here = w * stored * (self.upper | self.diag)
                found[class_index(cell, mesh)] += np.where(self.diag | plus, here, 0)
                found[class_index(-cell, mesh)] += np.where(self.diag | plus, 0, here)
            for ik, k in enumerate(kpts):
                ph = np.exp(1j * TWO_PI * (cell @ k))
                atom = np.where(self.diag | plus, ph, ph.conjugate()) * w
                out[isp][ik] += self.spread(atom) * mat * (upper | diag)
        for per_spin in out:
            for ik, p in enumerate(per_spin):
                off = p * upper
                p[...] = off + off.conj().T + p * diag
                p[...] = (p + p.conj().T) / 2
        found += np.swapaxes(found[[class_index(-c, mesh) for c in class_cells(mesh)]], 1, 2) * self.upper.T
        return out, found > 0.999

    def complete_density(self, pk, sk, kpts, mesh, found, nocc: int, maxocc: float, weights,
                         steps=200, tol=1e-7):
        """Fill in blocks that the .kp file does not contain.

        CP2K drops P(R) for atoms too far apart to overlap. With integer
        occupations P(k) S(k) is maxocc times a projector of rank nocc, which
        fixes the missing blocks: project, refill, repeat (with Anderson
        mixing). `weights` allow for a mesh from which -k was left out.
        Returns (P(k), last change relative to maxocc).
        """
        cells = class_cells(mesh)
        lost = [(c, self.spread(~f)) for c, f in zip(cells, found) if not f.all()]
        if not lost:
            return pk, 0.0
        kpts = np.asarray(kpts)
        phases = [np.exp(1j * TWO_PI * (kpts @ c)) for c, _ in lost]
        ells = [cholesky(s) for s in sk]
        where = [np.nonzero(mask) for _, mask in lost]
        ends = np.cumsum([0] + [len(w[0]) for w in where])
        x = np.zeros(ends[-1])  # the missing elements of P(R)

        def refill():
            new = [p.copy() for p in pk]
            for at, lo, hi, ph in zip(where, ends, ends[1:], phases):
                for p, f in zip(new, ph):
                    p[at] += f * x[lo:hi]
            return new

        xs, rs, change = [], [], np.inf
        cur = refill()
        for _ in range(steps):
            proj = []
            for p, ell in zip(cur, ells):
                a = ell.conj().T @ p @ ell
                _, u = np.linalg.eigh((a + a.conj().T) / 2)
                c = np.linalg.solve(ell.conj().T, u[:, -nocc:])
                proj.append(maxocc * c @ c.conj().T)
            res = np.concatenate([sum((w * f.conjugate() * p[at]).real for w, f, p in zip(weights, ph, proj))
                                  for at, ph in zip(where, phases)]) - x
            last, change = change, np.abs(res).max() / maxocc
            if change > 2 * last:  # the extrapolation went astray: forget the history
                xs, rs = [], []
            xs, rs = (xs + [x])[-6:], (rs + [res])[-6:]
            x = x + res
            if len(rs) > 1 and change > tol:
                dr = np.array([res - r for r in rs[:-1]])
                dx = np.array([xs[-1] - y for y in xs[:-1]])
                gamma = np.linalg.lstsq(dr @ dr.T, dr @ res, rcond=1e-12)[0]
                x = x - gamma @ (dx + dr)
            cur = refill()
            if change < tol:
                break
        return cur, float(change)

    def interpolate_density(self, pk: list[np.ndarray], kmesh_points, mesh, targets) -> list[np.ndarray]:
        """P at new k-points from P on a full mesh (sensible for insulators)."""
        kmesh_points = np.asarray(kmesh_points, float)
        out = [np.zeros((self.nao, self.nao), complex) for _ in targets]
        for cell in self.nearest_cells(mesh):
            w = self.nearest_weight(cell, mesh, 1)
            if not w.any():
                continue
            ph = np.exp(-1j * TWO_PI * (kmesh_points @ cell)) / len(kmesh_points)
            pr = sum(f * p for f, p in zip(ph, pk)) * self.spread(w)
            for p, k in zip(out, targets):
                p += np.exp(1j * TWO_PI * (cell @ np.asarray(k))) * pr
        return [(p + p.conj().T) / 2 for p in out]

    # -- P(k) -> .kp file ------------------------------------------------------

    def kp_images(self, eps=1e-15) -> np.ndarray:
        cut = self.cutoffs(eps)
        cells = self.cells_within(cut.max())
        keep = [c for c in cells if (np.linalg.norm(self.delta + c @ self.cell, axis=-1) < cut).any()]
        keep = np.array(keep)
        return keep[np.lexsort((keep[:, 0], keep[:, 1], keep[:, 2], np.abs(keep).sum(1)))]

    def kp_matrix(self, cell, kpts, weights, pk: list[np.ndarray], eps=1e-15) -> np.ndarray:
        """The raw symmetric matrix that CP2K expects for one image cell."""
        cut = self.cutoffs(eps)
        upper, diag = self.spread(self.upper), self.spread(self.diag)
        total = np.zeros((self.nao, self.nao))
        for sign in (1, -1):
            r = sign * np.asarray(cell)
            near = np.linalg.norm(self.delta + r @ self.cell, axis=-1) < cut
            pairs = near & self.upper & (self.sign == sign)
            if sign == 1:
                pairs |= near & self.diag
            if not pairs.any():
                continue
            pr = np.zeros((self.nao, self.nao))
            for k, w, p in zip(kpts, weights, pk):
                ph = w * np.exp(-1j * TWO_PI * (r @ np.asarray(k)))
                pr += ph.real * p.real - ph.imag * p.imag
            total += pr * self.spread(pairs)
        off = total * upper
        return off + off.T + total * diag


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
