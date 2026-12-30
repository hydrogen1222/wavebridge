"""CP2K wavefunction files: .wfn (Gamma), .kp (k-point density matrix), .mokp (text)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .basis import BasisSet, basis_from_shells
from .constants import CP2K_BOHR
from .errors import WaveBridgeError
from .fortran import FortranReader, FortranWriter


@dataclass
class ShellLayout:
    """The AO bookkeeping that heads both binary files."""

    nset: np.ndarray
    nshell: np.ndarray  # (natom, nset_max)
    nso: np.ndarray  # (natom, nset_max, nshell_max)

    @classmethod
    def from_basis(cls, atom_basis: list[BasisSet]) -> ShellLayout:
        nset = np.array([len(b.sets) for b in atom_basis])
        nshell = np.zeros((len(atom_basis), nset.max()), int)
        most = max(len(s.shells) for b in atom_basis for s in b.sets)
        nso = np.zeros((len(atom_basis), nset.max(), most), int)
        for i, b in enumerate(atom_basis):
            for j, st in enumerate(b.sets):
                nshell[i, j] = len(st.shells)
                nso[i, j, : len(st.shells)] = [2 * s.l + 1 for s in st.shells]
        return cls(nset, nshell, nso)

    @property
    def nao(self) -> int:
        return int(self.nso.sum())

    def per_atom(self) -> list[tuple[int, ...]]:
        return [tuple(int(x) for x in row.ravel() if x) for row in self.nso]

    @classmethod
    def read(cls, f: FortranReader, natom, nset_max, nshell_max) -> ShellLayout:
        nset = f.ints().copy()
        nshell = f.ints().reshape(natom, nset_max)
        nso = f.ints().reshape(natom, nset_max, nshell_max)
        return cls(nset, nshell, nso)

    def write(self, f: FortranWriter) -> None:
        f.ints(self.nset)
        f.ints(self.nshell)
        f.ints(self.nso)


@dataclass
class WfnSpin:
    coef: np.ndarray  # (nao, nmo)
    eig: np.ndarray  # Hartree
    occ: np.ndarray
    homo: int
    lfomo: int
    nelectron: int


@dataclass
class WfnFile:
    layout: ShellLayout
    spins: list[WfnSpin]


def read_wfn(path) -> WfnFile:
    with FortranReader(path) as f:
        head = f.ints()
        if len(head) == 1:
            raise WaveBridgeError(f"{path} is a k-point restart file (.kp), not a .wfn file")
        if len(head) != 5:
            raise WaveBridgeError(f"{path} is not a CP2K .wfn file")
        natom, nspin, nao, nset_max, nshell_max = (int(x) for x in head)
        layout = ShellLayout.read(f, natom, nset_max, nshell_max)
        if layout.nao != nao:
            raise WaveBridgeError(f"{path}: inconsistent number of basis functions")
        spins = []
        for _ in range(nspin):
            if f.at_end():
                raise WaveBridgeError(f"{path}: file ends before the last spin channel")
            nmo, homo, lfomo, nel = (int(x) for x in f.ints())
            data = f.doubles()
            coef = np.empty((nao, nmo))
            for i in range(nmo):
                coef[:, i] = f.doubles()
            spins.append(WfnSpin(coef, data[:nmo].copy(), data[nmo:].copy(), homo, lfomo, nel))
        if not f.at_end():
            raise WaveBridgeError(f"{path}: unexpected data at the end (real-time propagation file?)")
    return WfnFile(layout, spins)


def write_wfn(path, wfn: WfnFile) -> None:
    lay = wfn.layout
    natom, nset_max, nshell_max = lay.nso.shape
    with FortranWriter(path) as f:
        f.ints(natom, len(wfn.spins), lay.nao, nset_max, nshell_max)
        lay.write(f)
        for s in wfn.spins:
            f.ints(s.coef.shape[1], s.homo, s.lfomo, s.nelectron)
            f.doubles(s.eig, s.occ)
            for col in np.asarray(s.coef, "<f8").T:
                f.record(col.copy())


class KpReader:
    """Streams a .kp file: P(R) as one dense matrix per image cell.

    CP2K keeps P(R) in a "symmetric" matrix type although P(R) is not
    symmetric; density.PairGeometry undoes that.
    """

    def __init__(self, path):
        self.path = str(path)
        self._f = f = FortranReader(path)
        head = f.ints()
        if len(head) == 5:
            raise WaveBridgeError(f"{path} is a Gamma-point file (.wfn), not a .kp file")
        if len(head) != 1:
            raise WaveBridgeError(f"{path} is not a CP2K .kp file")
        if head[0] != 1:
            raise WaveBridgeError(f"{path}: .kp format version {head[0]} is not supported")
        natom, nao, nset_max, nshell_max = (int(x) for x in f.ints())
        self.nao = nao
        self.layout = ShellLayout.read(f, natom, nset_max, nshell_max)
        self._first = f.ints()
        self.nspin, self.nimage = int(self._first[1]), int(self._first[2])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._f.__exit__()

    def images(self):
        """Yield (ispin, cell, matrix) for every spin and image cell."""
        f, head = self._f, self._first
        while True:
            ispin, nspin, nimage = (int(x) for x in head)
            for _ in range(nimage):
                cell = f.ints()[1:].copy()
                mat = np.empty((self.nao, self.nao), order="F")
                for j in range(self.nao):  # by column; blocks of one atom are not symmetric
                    mat[:, j] = f.doubles()
                yield ispin - 1, cell, mat
            if ispin == nspin:
                return  # newer versions append entropy and Fermi level; not needed here
            head = f.ints()


def write_kp(path, layout: ShellLayout, cells: np.ndarray, matrix, nspin: int) -> None:
    """matrix(ispin, icell) returns the raw (symmetric) matrix of one image."""
    natom, nset_max, nshell_max = layout.nso.shape
    with FortranWriter(path) as f:
        f.ints(1)
        f.ints(natom, layout.nao, nset_max, nshell_max)
        layout.write(f)
        for ispin in range(nspin):
            f.ints(ispin + 1, nspin, len(cells))
            for ic, c in enumerate(cells):
                f.ints(ic + 1, c)
                for col in np.asarray(matrix(ispin, ic), "<f8").T:
                    f.record(col.copy())


@dataclass
class MokpFile:
    cell: np.ndarray  # rows, Bohr
    elements: list[str]
    zval: list[int]
    positions: np.ndarray  # Bohr
    atom_basis: list[BasisSet] | None  # None when written with OVERLAP_MATRIX
    kpts: np.ndarray
    weights: np.ndarray
    #: indexed [ispin][ikpt]
    coef: list = field(default_factory=list)
    eig: np.ndarray | None = None  # (nspin, nk, nmo), Hartree
    occ: np.ndarray | None = None


_ANGULAR = "spdfgh"


def _floats(lines) -> np.ndarray:
    """Fortran drops the E of three-digit exponents: 1.0-246."""
    text = " ".join(lines)
    try:
        return np.array(text.split(), float)
    except ValueError:
        return np.array(re.sub(r"(\d)([-+]\d{3})\b", r"\1E\2", text).split(), float)


def read_mokp(path) -> MokpFile:
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    if not lines or not lines[0].startswith("# CP2K_KPOINT_MO_DUMP"):
        raise WaveBridgeError(f"{path} is not a CP2K .mokp file")
    if "Version 2" not in lines[0]:
        raise WaveBridgeError(f"{path}: unknown .mokp version: {lines[0][2:]}")
    if not lines[-1].startswith("# END_OF_FILE"):
        raise WaveBridgeError(f"{path}: file is incomplete (CP2K did not finish writing it)")
    scale = 1 / CP2K_BOHR if "Angstrom" in lines[1] else 1.0
    natom, nspin, nao, nk = (int(x) for x in lines[2].split("=")[1].split())
    nmo = int(lines[3].split("=")[1])
    i = next(j for j, ln in enumerate(lines) if ln.startswith("# CELL_VECTORS")) + 1
    cell = np.array([[float(x) for x in ln.split()] for ln in lines[i : i + 3]]) * scale
    i += 4
    atoms = [ln.split() for ln in lines[i : i + natom]]
    i += natom + 1
    ktab = np.array([[float(x) for x in ln.split()[1:]] for ln in lines[i : i + nk]])
    i += nk
    atom_basis = None
    if lines[i].startswith("# GTO_BASIS"):
        i += 1
        atom_basis = []
        for _ in range(natom):
            i += 1  # "iatom 0"
            shells = []
            while lines[i].strip():
                sym, nprim = lines[i].split()[:2]
                tab = np.array([[float(x) for x in ln.split()] for ln in lines[i + 1 : i + 1 + int(nprim)]])
                shells.append((_ANGULAR.index(sym.lower()), tab[:, 0], tab[:, 1]))
                i += 1 + int(nprim)
            i += 1
            atom_basis.append(basis_from_shells("mokp", shells))
    coef = [[None] * nk for _ in range(nspin)]
    eig, occ = np.empty((nspin, nk, nmo)), np.empty((nspin, nk, nmo))
    starts = [j for j, ln in enumerate(lines) if ln.startswith("# BEGIN_KPOINT_SPIN")]
    if len(starts) != nk * nspin:
        raise WaveBridgeError(f"{path}: expected {nk * nspin} orbital blocks, found {len(starts)}")
    for j in starts:
        ik, isp = (int(x) - 1 for x in lines[j].split("=")[1].split())
        c = np.zeros((nao, nmo), complex)
        j += 1
        while not lines[j].startswith("# END_KPOINT_SPIN"):
            title = lines[j]
            end = j + 1
            while not lines[end].startswith("#"):
                end += 1
            body = lines[j + 1 : end]
            if title.startswith(("# EIGENVALUES", "# OCCUPATIONS")):
                values = _floats(body)
                (eig if "EIGEN" in title else occ)[isp, ik] = values
            elif title.startswith("# MO_COEFF") and body:
                tab = _floats(body).reshape(-1, 3)
                factor = 1.0 if "_RE" in title else 1j
                c[tab[:, 1].astype(int) - 1, tab[:, 0].astype(int) - 1] += factor * tab[:, 2]
            j = end
        coef[isp][ik] = c
    return MokpFile(
        cell=cell,
        elements=[a[1] for a in atoms],
        zval=[int(a[3]) for a in atoms],
        positions=np.array([[float(x) for x in a[4:7]] for a in atoms]) * scale,
        atom_basis=atom_basis,
        kpts=ktab[:, :3],
        weights=ktab[:, 3],
        coef=coef,
        eig=eig,
        occ=occ,
    )
