import lzma
import shutil
from pathlib import Path

import numpy as np
import pytest

from wavebridge.atom import atomic_orbitals, find_gth
from wavebridge.constants import CP2K_BOHR
from wavebridge.cp2k_input import read_system

DATA = Path(__file__).parent / "data"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Never touch the settings of whoever runs the tests."""
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.delenv("WAVEBRIDGE_CONFIG", raising=False)
    monkeypatch.delenv("CP2K_DATA_DIR", raising=False)
    return folder


@pytest.fixture
def case(tmp_path):
    """Copy one CP2K run into a scratch folder and return its input file."""

    def copy(name):
        shutil.copytree(DATA, tmp_path / "data", dirs_exist_ok=True)
        folder = tmp_path / "data" / name
        for packed in folder.glob("*.xz"):
            packed.with_suffix("").write_bytes(lzma.decompress(packed.read_bytes()))
            packed.unlink()
        return folder / f"{name}.inp"

    return copy


def _block(values):
    return "".join(" " + "".join(f"{x:16.8E}" for x in values[i : i + 5]) + "\n" for i in range(0, len(values), 5))


def synthetic_potcar(system, order, encut):
    """A file in the POTCAR layout with made-up partial waves (no VASP data).

    The 'all-electron' waves are the orbitals of the GTH atom, the 'pseudo'
    waves are smoothed copies, so the exact answer is known.
    """
    text = ""
    r = np.exp(np.linspace(np.log(1e-3), np.log(2.6), 500))
    rc = 1.6
    for element in order:
        kind = next(k for k in system.kinds if k.element == element)
        waves = {}
        for l, c in atomic_orbitals(kind.basis, find_gth(system.potential_files, kind)):
            shells = [(st.exps, s.coefs) for st in kind.basis.sets for s in st.shells if s.l == l]
            waves.setdefault(l, []).append(sum(x * r**l * (np.exp(-np.outer(r**2, a)) @ d) for x, (a, d) in zip(c, shells)))
        waves[0] = waves[0] + [np.exp(-0.35 * r**2), np.exp(-0.9 * r)][: 3 - len(waves[0])]
        waves.setdefault(1, [r * np.exp(-0.3 * r**2), r * np.exp(-1.2 * r**2)])
        part = "".join(
            f" Non local Part\n  {l}  {len(w)}  1.5\n" + _block(np.zeros(len(w) ** 2))
            + (" Reciprocal Space Part\n" + _block(np.zeros(100)) + " Real Space Part\n" + _block(np.zeros(100))) * len(w)
            for l, w in sorted(waves.items())
        )
        text += (
            f"  PAW_PBE {element} synthetic\n   {kind.zval:.8f}\n parameters from PSCTR are:\n   VRHFIN ={element}: none\n"
            f"   TITEL  = PAW_PBE {element} synthetic\n   POMASS =    1.000; ZVAL   = {kind.zval:8.3f}    mass and valenz\n"
            f"   RCORE  = {rc:8.3f}    outmost cutoff radius\n   ENMAX  =  {encut:.3f}; ENMIN  =  100.000 eV\n local part\n  1.0\n"
            + part + f" PAW radial sets\n  500  {2.6 * CP2K_BOHR:.5f}\n(5E20.12)\n augmentation charges (non sperical)\n"
            + _block(np.zeros(4)) + " uccopancies in atom\n" + _block(np.zeros(4))
            + " grid\n" + _block(r * CP2K_BOHR) + " aepotential\n" + _block(0 * r) + " core charge-density\n" + _block(0 * r)
        )
        for _, group in sorted(waves.items()):
            for f in group:
                smooth = np.where(r < rc, f * (1 - 0.6 * (1 - (r / rc) ** 2) ** 3), f)
                for title, g in ((" pseudo wavefunction", smooth), (" ae wavefunction", f)):
                    text += title + "\n" + _block(g * r / CP2K_BOHR**0.5)
        text += " End of Dataset\n"
    return text


@pytest.fixture
def vasp_folder(tmp_path):
    """A VASP folder that belongs to a CP2K input."""

    def make(inp, encut=500, incar="", mesh=(1, 1, 1), style="Gamma", shift=(0, 0, 0), rotate=None, order=("Li", "H")):
        system = read_system(inp)
        folder = tmp_path / "vasp"
        folder.mkdir(exist_ok=True)
        frac = system.positions @ np.linalg.inv(system.cell) + np.array(shift)
        cell = system.cell * CP2K_BOHR
        if rotate is not None:
            cell = cell @ rotate
        rows = [(e, x) for e in order for el, x in zip(system.elements, frac) if el == e]
        lines = ["test", "1.0"] + [" ".join(f"{v:.12f}" for v in row) for row in cell]
        lines += [" ".join(order), " ".join(str(system.elements.count(e)) for e in order), "Direct"]
        lines += [" ".join(f"{v:.12f}" for v in x) for _, x in rows]
        (folder / "POSCAR").write_text("\n".join(lines) + "\n")
        (folder / "KPOINTS").write_text(f"mesh\n0\n{style}\n{' '.join(map(str, mesh))}\n0 0 0\n")
        (folder / "INCAR").write_text(f"ENCUT = {encut}   ! comment\nNBANDS = 12\n{incar}\n")
        (folder / "POTCAR").write_text(synthetic_potcar(system, order, encut))
        return folder

    return make
