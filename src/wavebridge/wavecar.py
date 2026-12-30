"""Reading and writing VASP WAVECAR files."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import VASP_HSQDTM
from .errors import WaveBridgeError

_SINGLE, _DOUBLE = 45200, 45210


def g_vectors(kpt, cell: np.ndarray, encut: float, gamma_half=False) -> np.ndarray:
    """Integer G with hbar^2 |k+G|^2 / 2m < ENCUT, in VASP's order.

    `cell` has the lattice vectors as rows, in Angstrom. `gamma_half` selects
    the half sphere stored by the Gamma-only build (vasp_gam).
    """
    recip = 2 * np.pi * np.linalg.inv(cell).T
    gmax = np.sqrt(encut / VASP_HSQDTM)
    n = np.floor(gmax * np.linalg.norm(cell, axis=1) / (2 * np.pi)).astype(int) + 2
    axes = [np.concatenate([np.arange(0, m + 1), np.arange(-m, 0)]) for m in n]
    g3, g2, g1 = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    g = np.stack([g1.ravel(), g2.ravel(), g3.ravel()], axis=1)
    q = (g + np.asarray(kpt)) @ recip
    g = g[VASP_HSQDTM * np.einsum("ij,ij->i", q, q) < encut]
    if gamma_half:
        x, y, z = g.T
        g = g[(x > 0) | ((x == 0) & (y > 0)) | ((x == 0) & (y == 0) & (z >= 0))]
    return g


@dataclass
class KBlock:
    kpt: np.ndarray
    eig: np.ndarray  # eV
    occ: np.ndarray  # 0 ... 1


class Wavecar:
    """Random access to a WAVECAR; coefficients always come as a full sphere."""

    def __init__(self, path):
        self.path = str(path)
        try:
            self._f = open(path, "rb")
        except OSError as exc:
            raise WaveBridgeError(f"cannot open {path}: {exc.strerror}") from exc
        self._f.seek(0, 2)
        size = self._f.tell()
        if size < 24:
            raise WaveBridgeError(f"{path} is empty: VASP did not write it (LWAVE = .FALSE., or the run stopped early)")
        self._f.seek(0)
        recl, nspin, tag = np.fromfile(self._f, "<f8", 3)
        if not (24 <= recl < 1e12 and nspin in (1.0, 2.0)):
            raise WaveBridgeError(f"{path} is not a WAVECAR file")
        if int(tag) not in (_SINGLE, _DOUBLE):
            raise WaveBridgeError(f"{path}: WAVECAR format {int(tag)} is not supported")
        self._recl, self.nspin = int(recl), int(nspin)
        self._dtype = np.dtype("<c8" if int(tag) == _SINGLE else "<c16")
        head = self._read(1, "<f8", 13)
        self.nk, self.nb = int(head[0]), int(head[1])
        self.encut, self.cell, self.efermi = float(head[2]), head[3:12].reshape(3, 3), float(head[12])
        if size < self._recl * (2 + self.nspin * self.nk * (self.nb + 1)):
            raise WaveBridgeError(f"{path} is incomplete: VASP was stopped while writing it")
        self.blocks = [[None] * self.nk for _ in range(self.nspin)]
        self._npw = np.zeros(self.nk, int)
        for s in range(self.nspin):
            for k in range(self.nk):
                rec = self._read(self._rec(s, k), "<f8", 4 + 3 * self.nb)
                self._npw[k] = int(rec[0])
                band = rec[4:].reshape(self.nb, 3)
                self.blocks[s][k] = KBlock(rec[1:4].copy(), band[:, 0].copy(), band[:, 2].copy())
        self.kpts = np.array([b.kpt for b in self.blocks[0]])
        self._g = {}
        self.gamma_only = False
        full = len(self.g(0))
        if self._npw[0] == 2 * full:
            raise WaveBridgeError(f"{path} comes from a non-collinear run (vasp_ncl); CP2K has no counterpart for it")
        if self._npw[0] != full:
            if self.nk == 1 and not self.kpts.any() and self._npw[0] == (full + 1) // 2:
                self.gamma_only = True
            else:
                raise WaveBridgeError(
                    f"{path}: expected {full} plane waves at the first k-point, the file has {self._npw[0]}"
                )

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _rec(self, spin, k, band=-1):
        return 2 + (spin * self.nk + k) * (self.nb + 1) + band + 1

    def _read(self, record, dtype, count):
        self._f.seek(record * self._recl)
        return np.fromfile(self._f, dtype, count)

    def g(self, k: int) -> np.ndarray:
        if k not in self._g:
            self._g[k] = g_vectors(self.kpts[k], self.cell, self.encut)
        return self._g[k]

    def coefficients(self, spin: int, k: int, bands=None) -> np.ndarray:
        """(npw, nband) in the order of g(k)."""
        bands = range(self.nb) if bands is None else bands
        n = int(self._npw[k])
        raw = np.stack([self._read(self._rec(spin, k, b), self._dtype, n) for b in bands], axis=1).astype(complex)
        if not self.gamma_only:
            return raw
        half = g_vectors(self.kpts[k], self.cell, self.encut, gamma_half=True)
        return expand_half(half, raw, self.g(k))


def _lookup(g_from: np.ndarray, g_to: np.ndarray) -> np.ndarray:
    """Index into g_from for every row of g_to; -1 if it is not there."""
    span = int(max(np.abs(g_from).max(), np.abs(g_to).max())) + 1
    base = 2 * span + 1

    def key(g):
        return ((g[:, 0] + span) * base + g[:, 1] + span) * base + g[:, 2] + span

    kf, kt = key(g_from.astype(np.int64)), key(g_to.astype(np.int64))
    order = np.argsort(kf)
    pos = np.clip(np.searchsorted(kf[order], kt), 0, len(kf) - 1)
    hit = order[pos]
    return np.where(kf[hit] == kt, hit, -1)


def reorder(g_from, c, g_to) -> np.ndarray:
    idx = _lookup(g_from, g_to)
    out = np.zeros((len(g_to),) + c.shape[1:], c.dtype)
    ok = idx >= 0
    out[ok] = c[idx[ok]]
    return out


def expand_half(g_half, c, g_full) -> np.ndarray:
    """Half sphere of vasp_gam (weight sqrt 2 off G = 0) -> full sphere."""
    scale = np.where(np.any(g_half != 0, axis=1), 1 / np.sqrt(2), 1.0)[:, None]
    zero = ~np.any(g_full != 0, axis=1)
    full = reorder(g_half, c * scale, g_full)
    minus = reorder(-g_half, (c * scale).conj(), g_full)
    minus[zero] = 0
    return full + minus


def write_wavecar(path, cell, encut, efermi, blocks, coefficients, gamma_only=False) -> None:
    """blocks[spin][k] are KBlock; coefficients(spin, k) gives (npw, nband)."""
    nspin, nk, nb = len(blocks), len(blocks[0]), len(blocks[0][0].eig)
    kpts = [b.kpt for b in blocks[0]]
    npw = [len(g_vectors(k, cell, encut, gamma_only)) for k in kpts]
    recl = _record_length(max(npw), nb)
    with open(path, "wb") as f:

        def put(record, array):
            f.seek(record * recl)
            array.tofile(f)

        put(0, np.array([recl, nspin, _SINGLE], "<f8"))
        put(1, np.concatenate([[nk, nb, encut], np.asarray(cell).ravel(), [efermi]]).astype("<f8"))
        for s in range(nspin):
            for k in range(nk):
                first = 2 + (s * nk + k) * (nb + 1)
                b = blocks[s][k]
                band = np.stack([b.eig, np.zeros(nb), b.occ], axis=1)
                put(first, np.concatenate([[npw[k]], b.kpt, band.ravel()]).astype("<f8"))
                c = coefficients(s, k)
                if c.shape != (npw[k], nb):
                    raise ValueError(f"coefficient shape {c.shape}, expected {(npw[k], nb)}")
                c = np.asarray(c, "<c8")
                for i in range(nb):
                    put(first + 1 + i, c[:, i].copy())
        f.truncate(recl * (2 + nspin * nk * (nb + 1)))


def _record_length(npw: int, nb: int) -> int:
    """Bytes per record: one band, or one k-point header if that is longer."""
    return max(16 * ((npw + 1) // 2), 8 * (3 * nb + 4), 104)
