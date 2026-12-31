"""The VASP text files that decide what a WAVECAR must look like."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path

import numpy as np

from .errors import WaveBridgeError


@dataclass
class Poscar:
    cell: np.ndarray  # rows, Angstrom
    elements: list[str]
    frac: np.ndarray
    blocks: list[str]  # the element line; one POTCAR data set each


def read_poscar(path) -> Poscar:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        factors = [float(x) for x in lines[1].split()[:3] if re.match(r"^[-+.\dEe]+$", x)]
        cell = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)])
        if len(factors) == 3:
            scale = np.array(factors)
        else:
            f = factors[0]
            scale = np.full(3, f if f > 0 else (-f / abs(np.linalg.det(cell))) ** (1 / 3))
        cell = cell * scale
        if re.match(r"^\s*\d", lines[5]):
            raise WaveBridgeError(f"{path}: the line with the element names is missing (old VASP 4 format)")
        names = [re.split(r"[_/]", x)[0].capitalize() for x in lines[5].split()]
        counts = [int(x) for x in lines[6].split()[: len(names)]]
        i = 7
        if lines[i].strip()[:1] in "Ss":
            i += 1
        cartesian = lines[i].strip()[:1] in "CcKk"
        n = sum(counts)
        xyz = np.array([[float(x) for x in ln.split()[:3]] for ln in lines[i + 1 : i + 1 + n]])
        if len(xyz) != n:
            raise ValueError("too few atoms")
    except (IndexError, ValueError) as exc:
        raise WaveBridgeError(f"cannot read {path}: {exc}") from exc
    frac = (xyz * scale) @ np.linalg.inv(cell) if cartesian else xyz
    return Poscar(cell, [e for e, c in zip(names, counts) for _ in range(c)], frac, names)


def read_incar(path) -> dict[str, str]:
    tags = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = re.split(r"[#!]", line, maxsplit=1)[0]
        for part in line.split(";"):
            key, eq, value = part.partition("=")
            if eq and key.split() and value.split():
                tags.setdefault(key.split()[-1].upper(), value.strip())
    return tags


def _number(tags, key, cast=float):
    try:
        return cast(float(tags[key].split()[0])) if key in tags else None
    except ValueError:
        raise WaveBridgeError(f"INCAR: cannot read {key} = {tags[key]}") from None


def read_ibzkpt(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[1].split()[0])
    if n <= 0 or not lines[2].strip()[:1] in "RrFf":
        return None
    return np.array([[float(x) for x in ln.split()[:3]] for ln in lines[3 : 3 + n]])


def read_kpoints(path):
    """('list', kpts) or ('mesh', size, shift)."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        n = int(lines[1].split()[0])
        mode = lines[2].strip()[:1].upper()
        if n > 0:
            if mode == "L":
                raise WaveBridgeError(f"{path} is a band-structure path; wavebridge needs the mesh of the SCF run")
            if mode in ("C", "K"):
                raise WaveBridgeError(f"{path}: Cartesian k-points are not supported, use reciprocal coordinates")
            return "list", np.array([[float(x) for x in ln.split()[:3]] for ln in lines[3 : 3 + n]])
        if mode not in ("G", "M"):
            raise WaveBridgeError(f"{path}: only Gamma-centred and Monkhorst-Pack meshes are supported")
        size = tuple(int(x) for x in lines[3].split()[:3])
        extra = [float(x) for x in lines[4].split()[:3]] if len(lines) > 4 and lines[4].split() else [0.0] * 3
    except (IndexError, ValueError) as exc:
        raise WaveBridgeError(f"cannot read {path}: {exc}") from exc
    shift = [s / m + (0.5 / m if mode == "M" and m % 2 == 0 else 0.0) for s, m in zip(extra, size)]
    return "mesh", size, tuple(shift)


def read_potcar_header(path):
    """[(TITEL, ZVAL, ENMAX)]: only these three header fields are used."""
    out, titel, zval = [], None, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "TITEL" in line:
                titel = line.split("=")[1].strip()
            elif "ZVAL" in line:
                zval = float(line.split("ZVAL")[1].replace("=", " ").split()[0])
            elif "ENMAX" in line:
                enmax = float(re.search(r"ENMAX\s*=\s*([\d.]+)", line).group(1))
                out.append([titel, zval, enmax])
    if not out or any(z is None for _, z, _ in out):
        raise WaveBridgeError(f"cannot read the header of {path}")
    return [tuple(x) for x in out]


def read_titles(folder) -> list[str]:
    """Names of the potentials (Li_sv, S ...) that the OUTCAR of a run lists."""
    path = Path(folder) / "OUTCAR"
    out = []
    if path.is_file():
        with open(path, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                m = re.search(r"TITEL\s*=\s*\S+\s+(\S+)", line)
                if m:
                    out.append(m.group(1))
                if i > 20000:
                    break
    return out


def read_core_radii(folder, order) -> dict[str, float]:
    """RCORE of every element (Bohr) from the OUTCAR or the POTCAR header."""
    for name in ("OUTCAR", "POTCAR"):
        path = Path(folder) / name
        if not path.is_file():
            continue
        found = []
        with open(path, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                m = re.search(r"RCORE\s*=\s*([\d.]+)", line)
                if m:
                    found.append(float(m.group(1)))
                if len(found) == len(order) or (name == "OUTCAR" and i > 20000):
                    break
        if len(found) == len(order):
            return dict(zip(order, found))
    return {}


@dataclass
class VaspSetup:
    """What the target run expects, and where each value was found."""

    folder: Path | None = None
    poscar: Poscar | None = None
    encut: float | None = None
    nbands: int | None = None
    ispin: int | None = None
    isym: int = 2
    kpts: np.ndarray | None = None
    mesh: tuple | None = None  # (size, shift) still to be reduced by symmetry
    nelect: float | None = None
    zval: dict[str, float] = field(default_factory=dict)
    source: dict[str, str] = field(default_factory=dict)

    def default_nbands(self, nelect: float, natom: int) -> int:
        n = max(ceil(nelect / 2 + natom / 2), ceil(0.6 * nelect))
        return int(n)


def read_setup(folder) -> VaspSetup:
    folder = Path(folder)
    if not folder.is_dir():
        raise WaveBridgeError(f"{folder} is not a folder")
    out = VaspSetup(folder=folder)

    def have(name):
        p = folder / name
        return p if p.is_file() and p.stat().st_size else None

    if have("POSCAR"):
        out.poscar = read_poscar(folder / "POSCAR")
    tags = read_incar(folder / "INCAR") if have("INCAR") else {}
    if tags.get("LNONCOLLINEAR", tags.get("LSORBIT", "F")).upper().lstrip(".").startswith("T"):
        raise WaveBridgeError("the INCAR asks for a non-collinear run; CP2K orbitals cannot start that")
    out.ispin = _number(tags, "ISPIN", int) or (1 if tags else None)
    isym = _number(tags, "ISYM", int)
    out.isym = 2 if isym is None else isym
    for name, key in (("encut", "ENCUT"), ("nbands", "NBANDS"), ("nelect", "NELECT")):
        value = _number(tags, key, int if key == "NBANDS" else float)
        if value is not None:
            setattr(out, name, value)
            out.source[name] = "INCAR"

    if have("OUTCAR"):
        found, enmax = {}, []
        with open(folder / "OUTCAR", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                for key, pat in (("nbands", r"NBANDS=\s*(\d+)"), ("encut", r"ENCUT\s*=\s*([\d.]+) eV"),
                                 ("nelect", r"NELECT\s*=\s*([\d.]+)")):
                    m = re.search(pat, line)
                    if m and key not in found:
                        found[key] = float(m.group(1))
                m = re.search(r"ENMAX\s*=\s*([\d.]+)", line)
                if m:
                    enmax.append(float(m.group(1)))
                if len(found) == 3 or i > 20000:
                    break
        # ENCUT is printed with one decimal; the default is the largest ENMAX
        if enmax and "encut" in found and abs(max(enmax) - found["encut"]) < 0.06:
            found["encut"] = max(enmax)
        for key, value in found.items():
            if getattr(out, key) is None:
                setattr(out, key, int(value) if key == "nbands" else value)
                out.source[key] = "OUTCAR"
    if have("POTCAR"):
        header = read_potcar_header(folder / "POTCAR")
        if out.encut is None:
            out.encut, out.source["encut"] = max(h[2] for h in header), "POTCAR (largest ENMAX)"
        if out.poscar:
            if len(out.poscar.blocks) == len(header):
                out.zval = {e: h[1] for e, h in zip(out.poscar.blocks, header)}
                if out.nelect is None:
                    out.nelect = sum(out.zval[e] for e in out.poscar.elements)
                    out.source["nelect"] = "POTCAR"

    if have("KPOINTS"):
        what = read_kpoints(folder / "KPOINTS")
        if what[0] == "list":
            out.kpts, out.source["kpts"] = what[1], "KPOINTS"
        else:
            out.mesh = what[1:]
            out.source["kpts"] = "KPOINTS"
    if have("IBZKPT"):
        ibz = read_ibzkpt(folder / "IBZKPT")
        if ibz is not None and out.kpts is None:
            if out.mesh is None or _fits(ibz, out.mesh):
                out.kpts, out.source["kpts"] = ibz, "IBZKPT"
    return out


def _fits(kpts, mesh) -> bool:
    size, shift = np.array(mesh[0]), np.array(mesh[1])
    x = (kpts - shift) * size
    return bool(np.all(np.abs(x - np.round(x)) < 1e-4 * size.max())) and len(kpts) <= size.prod()
