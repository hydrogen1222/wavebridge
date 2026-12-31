"""Enough of the CP2K input language to find the structure, basis and k-points."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config
from .basis import BasisSet, _data_lines, read_cp2k_basis
from .constants import CP2K_BOHR
from .errors import WaveBridgeError


@dataclass
class Section:
    name: str
    arg: str = ""
    keys: list[tuple[str, str]] = field(default_factory=list)
    subs: list[Section] = field(default_factory=list)

    def sub(self, *path) -> Section | None:
        here = self
        for name in path:
            here = next((s for s in here.subs if s.name == name), None)
            if here is None:
                return None
        return here

    def all(self, name) -> list[Section]:
        return [s for s in self.subs if s.name == name]

    def get(self, key, default=None):
        for k, v in self.keys:
            if k == key:
                return v
        return default

    def get_all(self, key) -> list[str]:
        return [v for k, v in self.keys if k == key]


def _truth(text: str | None, default=False, lone=True) -> bool:
    if text is None:
        return default
    text = text.strip().upper()
    if not text:
        return lone
    return text in ("T", ".T.", "TRUE", ".TRUE.", "ON", "YES", "1")


def _preprocess(path: Path, variables: dict, depth=0) -> list[str]:
    if depth > 20:
        raise WaveBridgeError(f"{path}: too many nested @INCLUDE")
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise WaveBridgeError(f"cannot read CP2K input {path}: {exc.strerror}") from exc

    def expand(line):
        def repl(m):
            name, _, dflt = (m.group(1) or m.group(2)).partition("-")
            if name.upper() in variables:
                return variables[name.upper()]
            if dflt:
                return dflt
            raise WaveBridgeError(f"{path}: variable ${{{name}}} is not set in the input")

        return re.sub(r"\$\{([^}]+)\}|\$(\w+)", repl, line)

    out, active, pending = [], [True], ""
    for raw in text.splitlines():
        line = re.split(r"[#!]", raw, maxsplit=1)[0].strip()
        if pending:
            line, pending = pending + " " + line, ""
        if not line:
            continue
        if line.endswith("\\"):
            pending = line[:-1].strip()
            continue
        word = line.split()[0].upper()
        if word == "@ENDIF":
            active.pop()
            continue
        if word == "@IF":
            if not all(active):
                active.append(False)
                continue
            cond = expand(line[3:]).strip().strip("()").strip()
            if "==" in cond:
                a, b = (x.strip().strip("'\"") for x in cond.split("==", 1))
                active.append(a.upper() == b.upper())
            elif "/=" in cond:
                a, b = (x.strip().strip("'\"") for x in cond.split("/=", 1))
                active.append(a.upper() != b.upper())
            else:
                active.append(cond not in ("", "0"))
            continue
        if not all(active):
            continue
        if word == "@SET":
            _, name, value = (line.split(None, 2) + [""])[:3]
            variables[name.upper()] = expand(value).strip().strip("'\"")
        elif word == "@INCLUDE":
            name = expand(line.split(None, 1)[1]).strip().strip("'\"")
            out += _preprocess(path.parent / name, variables, depth + 1)
        elif word.startswith("@"):
            raise WaveBridgeError(f"{path}: preprocessor directive {word} is not supported")
        else:
            out.append(expand(line))
    return out


def parse_sections(path) -> Section:
    root = Section("ROOT")
    stack = [root]
    for line in _preprocess(Path(path), {}):
        if line[0] == "&":
            name, _, arg = line[1:].strip().partition(" ")
            name = name.upper()
            if name == "END" or name.startswith("END") and name[3:] == stack[-1].name:
                if len(stack) == 1:
                    raise WaveBridgeError(f"{path}: &END without a matching section")
                stack.pop()
            else:
                sec = Section(name, arg.strip().strip("'\""))
                stack[-1].subs.append(sec)
                stack.append(sec)
        else:
            key, _, value = line.partition(" ")
            value = value.strip()
            if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"" and value.count(value[0]) == 2:
                value = value[1:-1]
            stack[-1].keys.append((key.upper(), value))
    if len(stack) != 1:
        raise WaveBridgeError(f"{path}: section &{stack[-1].name} is not closed")
    if root.sub("FORCE_EVAL") is None:
        raise WaveBridgeError(f"{path}: this does not look like a CP2K input (no &FORCE_EVAL)")
    return root


def _with_unit(value: str, default: float) -> tuple[float, list[str]]:
    """Split '[unit] a b c' into (factor to Bohr, tokens)."""
    m = re.match(r"\s*\[(\w+)\](.*)", value)
    if not m:
        return default, value.split()
    unit = m.group(1).lower()
    factors = {"angstrom": 1 / CP2K_BOHR, "bohr": 1.0, "nm": 10 / CP2K_BOHR, "pm": 0.01 / CP2K_BOHR}
    if unit not in factors:
        raise WaveBridgeError(f"length unit [{unit}] in the CP2K input is not supported")
    return factors[unit], m.group(2).split()


@dataclass
class KPointMesh:
    """k = shift + n / size, in units of the reciprocal lattice vectors."""

    size: tuple[int, int, int]
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def points(self) -> np.ndarray:
        n1, n2, n3 = self.size
        grid = np.array([(i, j, k) for k in range(n3) for j in range(n2) for i in range(n1)], float)
        return grid / np.array(self.size) + np.array(self.shift)


@dataclass
class Kind:
    label: str
    element: str
    basis: BasisSet
    potential: str
    zval: int | None  # valence electrons; None if it could not be found


@dataclass
class Cp2kSystem:
    path: Path
    project: str
    cell: np.ndarray  # rows are the lattice vectors, Bohr
    positions: np.ndarray  # (natom, 3), Bohr, as given in the input
    kinds: list[Kind]
    atom_kind: np.ndarray
    kmesh: KPointMesh | None = None  # None: Gamma-point code
    klist: np.ndarray | None = None  # explicit k-points instead of a mesh
    uks: bool = False
    charge: int = 0
    multiplicity: int = 0
    added_mos: int = 0
    restart_name: str | None = None
    eps_default: float = 1e-10
    potential_files: list[Path] = field(default_factory=list)

    @property
    def natom(self) -> int:
        return len(self.positions)

    @property
    def elements(self) -> list[str]:
        return [self.kinds[k].element for k in self.atom_kind]

    @property
    def atom_basis(self) -> list[BasisSet]:
        return [self.kinds[k].basis for k in self.atom_kind]

    @property
    def nelectron(self) -> int | None:
        z = [self.kinds[k].zval for k in self.atom_kind]
        return None if None in z else sum(z) - self.charge


def data_directories(input_path: Path, extra=None) -> list[Path]:
    """Places where CP2K's own basis and potential files may be."""
    out = [Path(extra)] if extra else []
    out += [input_path.parent, Path.cwd()]
    if config.folder("CP2K_DATA_DIR"):
        out.append(config.folder("CP2K_DATA_DIR"))
    if os.environ.get("CP2K_DATA_DIR"):
        out.append(Path(os.environ["CP2K_DATA_DIR"]))
    for name in sorted(input_path.parent.glob("*.out"))[:5]:
        with open(name, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                m = re.search(r"CP2K\| Data directory path\s+(\S+)", line)
                if m:
                    out.append(Path(m.group(1)))
                if m or i > 200:
                    break
    for exe in ("cp2k.psmp", "cp2k.ssmp", "cp2k.popt", "cp2k.sopt", "cp2k"):
        found = shutil.which(exe)
        if found:
            real = Path(found).resolve()
            for up in list(real.parents)[1:4]:
                out += [up / "share" / "cp2k" / "data", up / "data"]
    return out


def _find(name: str, dirs: list[Path]) -> Path | None:
    p = Path(name)
    if p.is_absolute():
        return p if p.is_file() else None
    return next((d / name for d in dirs if (d / name).is_file()), None)


def _valence(element: str, potential: str, basis: str, files: list[Path]) -> int | None:
    for name in (potential, basis):
        m = re.search(r"-q(\d+)$", name, re.IGNORECASE)
        if m:
            return int(m.group(1))
    for path in files:
        lines = list(_data_lines(path))
        for i, line in enumerate(lines):
            tok = line.split()
            if tok[0].upper() == element.upper() and potential.upper() in [t.upper() for t in tok[1:]]:
                try:
                    return sum(int(x) for x in lines[i + 1].split())
                except (ValueError, IndexError):
                    continue
    return None


def _read_cell(sec: Section | None, path) -> np.ndarray:
    if sec is None:
        raise WaveBridgeError(f"{path}: no &CELL in &SUBSYS")
    if sec.get("CELL_FILE_NAME"):
        raise WaveBridgeError(f"{path}: CELL_FILE_NAME is not supported; put the cell vectors into &CELL")
    ang = 1 / CP2K_BOHR
    if sec.get("A") and not sec.get("ABC"):  # CP2K prefers ABC if both are there
        rows = []
        for key in "ABC":
            fac, tok = _with_unit(sec.get(key) or "", ang)
            rows.append([float(x) * fac for x in tok[:3]])
        cell = np.array(rows)
    elif sec.get("ABC"):
        fac, tok = _with_unit(sec.get("ABC"), ang)
        a, b, c = (float(x) * fac for x in tok[:3])
        angles = sec.get("ALPHA_BETA_GAMMA")
        al, be, ga = np.radians([float(x) for x in angles.split()[:3]]) if angles else [np.pi / 2] * 3
        ca, cb, cg, sg = np.cos(al), np.cos(be), np.cos(ga), np.sin(ga)
        cy = (ca - cb * cg) / sg
        cell = np.array([[a, 0, 0], [b * cg, b * sg, 0], [c * cb, c * cy, c * np.sqrt(1 - cb**2 - cy**2)]])
        cell[np.abs(cell) < 1e-12] = 0.0
    else:
        raise WaveBridgeError(f"{path}: &CELL needs A/B/C or ABC")
    periodic = (sec.get("PERIODIC") or "XYZ").upper()
    if periodic != "XYZ":
        raise WaveBridgeError(f"{path}: PERIODIC {periodic}; VASP cells are always periodic, use PERIODIC XYZ")
    mult = sec.get("MULTIPLE_UNIT_CELL")
    if mult and mult.split()[:3] != ["1", "1", "1"]:
        raise WaveBridgeError(f"{path}: MULTIPLE_UNIT_CELL is not supported; write the full supercell")
    return cell


def _canonical(sec: Section, cell: np.ndarray) -> np.ndarray:
    """CANONICALIZE TRUE turns the cell so that A || x and B lies in the xy plane."""
    if not _truth(sec.get("CANONICALIZE"), default=False):
        return cell
    out = np.linalg.cholesky(cell @ cell.T)
    out[np.abs(out) < 1e-12] = 0.0
    return out


def _read_atoms(subsys: Section, cell: np.ndarray, path: Path):
    ang = 1 / CP2K_BOHR
    topo = subsys.sub("TOPOLOGY")
    if topo:
        mult = topo.get("MULTIPLE_UNIT_CELL")
        if mult and mult.split()[:3] != ["1", "1", "1"]:
            raise WaveBridgeError(f"{path}: MULTIPLE_UNIT_CELL is not supported; write the full supercell")
        if topo.sub("CENTER_COORDINATES") and _truth(topo.sub("CENTER_COORDINATES").arg, lone=True):
            raise WaveBridgeError(f"{path}: CENTER_COORDINATES moves the atoms; remove it from the input")
    coord = subsys.sub("COORD")
    if coord and any(k not in ("UNIT", "SCALED") for k, _ in coord.keys):
        scaled = any(k == "SCALED" and _truth(v) for k, v in coord.keys)
        unit = (coord.get("UNIT") or "angstrom").lower()
        fac = {"angstrom": ang, "bohr": 1.0}.get(unit)
        if fac is None:
            raise WaveBridgeError(f"{path}: coordinate UNIT {unit} is not supported")
        rows = [(k, [float(x) for x in v.split()[:3]]) for k, v in coord.keys if k not in ("UNIT", "SCALED")]
        labels = [k for k, _ in rows]
        xyz = np.array([v for _, v in rows])
        return labels, xyz @ cell if scaled else xyz * fac
    name = topo.get("COORD_FILE_NAME") if topo else None
    if not name:
        raise WaveBridgeError(f"{path}: no atoms found (neither &COORD nor COORD_FILE_NAME)")
    fmt = (topo.get("COORD_FILE_FORMAT") or topo.get("COORDINATE") or "XYZ").upper()
    if fmt != "XYZ":
        raise WaveBridgeError(f"{path}: COORD_FILE_FORMAT {fmt} is not supported; use XYZ or &COORD")
    xyz_path = path.parent / name.strip("'\"")
    try:
        lines = xyz_path.read_text().splitlines()
    except OSError as exc:
        raise WaveBridgeError(f"cannot read {xyz_path}: {exc.strerror}") from exc
    n = int(lines[0].split()[0])
    rows = [ln.split() for ln in lines[2 : 2 + n]]
    return [r[0].upper() for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows]) * ang


def _read_kpoints(dft: Section, path):
    sec = dft.sub("KPOINTS")
    if sec is None:
        return None, None
    scheme = (sec.get("SCHEME") or "NONE").split()
    kind = scheme[0].upper()
    if kind == "NONE":
        return None, None
    if kind == "GAMMA":
        return KPointMesh((1, 1, 1)), None
    if kind == "MONKHORST-PACK":
        size = tuple(int(x) for x in scheme[1:4])
        if _truth(sec.get("GAMMA_CENTERED"), default=False):
            return KPointMesh(size), None
        return KPointMesh(size, tuple((1 - n) / (2 * n) for n in size)), None
    if kind == "MACDONALD":
        size = tuple(int(x) for x in scheme[1:4])
        extra = [float(x) for x in scheme[4:7]]
        centred = _truth(sec.get("GAMMA_CENTERED"), default=False)
        base = [0.0 if centred else (1 - n) / (2 * n) for n in size]
        return KPointMesh(size, tuple(b + s for b, s in zip(base, extra))), None
    if kind == "GENERAL":
        if (sec.get("UNITS") or "B_VECTOR").upper() != "B_VECTOR":
            raise WaveBridgeError(f"{path}: only UNITS B_VECTOR is supported for SCHEME GENERAL")
        return None, np.array([[float(x) for x in v.split()[:4]] for v in sec.get_all("KPOINT")])
    raise WaveBridgeError(f"{path}: k-point SCHEME {kind} is not supported")


def read_system(path, data_dir=None, need_basis=True) -> Cp2kSystem:
    path = Path(path)
    if re.search(r"\.(wfn|kp|mokp)(\.bak-\d+)?$", path.name):
        inputs = sorted(p.name for p in path.parent.glob("*.inp"))
        raise WaveBridgeError(f"{path.name} is a wavefunction file; give the CP2K input instead"
                              + (f" ({', '.join(inputs)})" if inputs else "") + ". The wavefunction file next to it is found by itself")
    root = parse_sections(path)
    force = root.sub("FORCE_EVAL")
    dft, subsys = force.sub("DFT"), force.sub("SUBSYS")
    if dft is None or subsys is None:
        raise WaveBridgeError(f"{path}: &DFT or &SUBSYS is missing")
    cell = _read_cell(subsys.sub("CELL"), path)
    labels, positions = _read_atoms(subsys, cell, path)
    turned = _canonical(subsys.sub("CELL"), cell)
    if turned is not cell:
        positions, cell = positions @ np.linalg.inv(cell) @ turned, turned

    dirs = data_directories(path, data_dir)
    basis_names = [n for v in dft.get_all("BASIS_SET_FILE_NAME") for n in v.split()] or ["BASIS_SET"]
    pot_names = (dft.get("POTENTIAL_FILE_NAME") or "POTENTIAL").split()
    basis_files = [p for p in (_find(n.strip("'\""), dirs) for n in basis_names) if p]
    pot_files = [p for p in (_find(n.strip("'\""), dirs) for n in pot_names) if p]

    by_label = {s.arg.upper(): s for s in subsys.all("KIND")}
    kinds, index, atom_kind = [], {}, []
    for label in labels:
        if label not in index:
            sec = by_label.get(label) or by_label.get(re.sub(r"\d.*", "", label)) or by_label.get("DEFAULT")
            if sec is None:
                raise WaveBridgeError(f"{path}: there is no &KIND for atom label {label}")
            element = (sec.get("ELEMENT") or re.match(r"[A-Za-z]+", label).group(0)).split()[0].capitalize()
            index[label] = len(kinds)
            kinds.append(_read_kind(label, element, sec, basis_files, pot_files, basis_names, path, need_basis))
        atom_kind.append(index[label])

    kmesh, klist = _read_kpoints(dft, path)
    scf = dft.sub("SCF")
    qs = dft.sub("QS")
    added = (scf.get("ADDED_MOS") if scf else None) or "0"
    glob = root.sub("GLOBAL")
    restart = dft.get("WFN_RESTART_FILE_NAME") or dft.get("RESTART_FILE_NAME")
    return Cp2kSystem(
        path=path,
        project=((glob.get("PROJECT") or glob.get("PROJECT_NAME")) if glob else None) or "PROJECT",
        cell=cell,
        positions=positions,
        kinds=kinds,
        atom_kind=np.array(atom_kind),
        kmesh=kmesh,
        klist=klist,
        uks=any(_truth(v) for k in ("UKS", "LSD", "SPIN_POLARIZED", "UNRESTRICTED_KOHN_SHAM") for v in dft.get_all(k)),
        charge=int((dft.get("CHARGE") or "0").split()[0]),
        multiplicity=int((dft.get("MULTIPLICITY") or dft.get("MULTIP") or "0").split()[0]),
        added_mos=int(added.split()[0]),
        restart_name=restart.strip("'\"") if restart else None,
        eps_default=float(((qs.get("EPS_DEFAULT") if qs else None) or "1e-10").split()[0].upper().replace("D", "E")),
        potential_files=pot_files,
    )


def _read_kind(label, element, sec, basis_files, pot_files, basis_names, path, need_basis) -> Kind:
    basis_name = None
    for value in sec.get_all("BASIS_SET"):
        tok = value.split()
        if len(tok) == 1:
            basis_name = tok[0]
        elif tok[0].upper() == "ORB":
            basis_name = tok[-1]
    pot = (sec.get("POTENTIAL") or sec.get("POT") or "").split()
    pot = pot[-1] if pot else ""
    if pot.upper() == "ALL":
        raise WaveBridgeError(
            f"{path}: kind {label} is all-electron (POTENTIAL ALL). wavebridge only converts "
            "calculations with GTH pseudopotentials, because VASP keeps the core frozen."
        )
    if not need_basis:
        return Kind(label, element, None, pot, _valence(element, pot, basis_name or "", pot_files))
    if basis_name is None:
        raise WaveBridgeError(f"{path}: kind {label} has no BASIS_SET <name>")
    if not basis_files:
        raise WaveBridgeError(
            f"cannot find the basis set file {' or '.join(basis_names)}. Tell wavebridge once where "
            f"CP2K's data folder is: wavebridge config CP2K_DATA_DIR=/path/to/cp2k/data (saved in {config.config_path()})"
        )
    for f in basis_files:
        basis = read_cp2k_basis(f, element, basis_name)
        if basis:
            return Kind(label, element, basis, pot, _valence(element, pot, basis_name, pot_files))
    raise WaveBridgeError(f"basis set {element} {basis_name} is not in {', '.join(map(str, basis_files))}")
