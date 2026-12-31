"""The CP2K input reader and the VASP text files."""

import numpy as np
import pytest

from wavebridge import WaveBridgeError
from wavebridge.constants import CP2K_BOHR
from wavebridge.cp2k_input import parse_sections, read_system
from wavebridge.density import wrap_positions
from wavebridge.gauge import candidates, is_ambiguous
from wavebridge.vasp_files import read_incar, read_kpoints, read_poscar


def test_preprocessor(tmp_path):
    (tmp_path / "part.inc").write_text("&KIND H\n  ELEMENT H\n&END KIND\n")
    (tmp_path / "a.inp").write_text(
        "@SET NAME water # comment\n@SET FLAG 1\n&GLOBAL\n  PROJECT ${NAME}_run ! x\n&END GLOBAL\n&FORCE_EVAL\n"
        "  &SUBSYS\n@INCLUDE 'part.inc'\n  &END\n@IF ${FLAG} == 1\n  METHOD \\\n   QS\n@ENDIF\n@IF ${FLAG} == 2\n  BAD x\n@ENDIF\n&END\n"
    )
    root = parse_sections(tmp_path / "a.inp")
    assert root.sub("GLOBAL").get("PROJECT") == "water_run"
    assert root.sub("FORCE_EVAL").get("METHOD") == "QS"
    assert root.sub("FORCE_EVAL").get("BAD") is None
    assert root.sub("FORCE_EVAL", "SUBSYS", "KIND").arg == "H"


def test_other_ways_to_write_the_structure(case):
    inp = case("radical_uks")
    ref = read_system(inp)
    text = inp.read_text()
    cell_start, cell_end = text.index("      A 4.6"), text.index("    &END CELL")
    text = text[:cell_start] + "      ABC [bohr] " + " ".join(str(x / CP2K_BOHR) for x in (4.6, 4.8, 5.0)) + "\n" + text[cell_end:]
    a, b = text.index("    &COORD"), text.index("    &END COORD\n") + len("    &END COORD\n")
    xyz = ref.positions * CP2K_BOHR
    (inp.parent / "mol.xyz").write_text("3\n\n" + "\n".join(f"{e} {x[0]} {x[1]} {x[2]}" for e, x in zip(ref.elements, xyz)))
    inp.write_text(text[:a] + "    &TOPOLOGY\n      COORD_FILE_NAME mol.xyz\n      COORD_FILE_FORMAT XYZ\n    &END TOPOLOGY\n" + text[b:])
    new = read_system(inp)
    assert np.allclose(new.cell, ref.cell)
    assert np.allclose(new.positions, ref.positions)
    assert new.uks and new.multiplicity == 2 and new.nelectron == 5


def test_canonical_cell(case):
    inp = case("rocksalt_kpoints")
    ref = read_system(inp)
    inp.write_text(inp.read_text().replace("    &END CELL", "      CANONICALIZE TRUE\n    &END CELL"))
    new = read_system(inp)
    assert np.allclose(np.triu(new.cell, 1), 0)
    assert np.allclose(new.cell @ new.cell.T, ref.cell @ ref.cell.T)
    assert np.allclose(new.positions @ np.linalg.inv(new.cell), ref.positions @ np.linalg.inv(ref.cell))


def test_missing_basis_file_is_explained(case):
    inp = case("skew_gamma")
    inp.write_text(inp.read_text().replace("../BASIS_TEST", "NOWHERE"))
    with pytest.raises(WaveBridgeError, match="wavebridge config"):
        read_system(inp)


def test_wrapping():
    cell = np.eye(3) * 10.0
    pos, frac = wrap_positions(np.array([[4.0, 5.0, 6.0], [-4.0, -6.0, 26.0]]), cell)
    assert np.allclose(frac, [[0.4, -0.5, -0.4], [-0.4, 0.4, -0.4]])
    assert np.allclose(pos, frac * 10)


def test_atoms_on_the_boundary(case):
    system = read_system(case("rocksalt_kpoints"))
    assert is_ambiguous(system)
    seen = {tuple(np.round(g.positions[1] @ np.linalg.inv(system.cell), 3)) for g in candidates(system)}
    assert len(seen) == 8  # each axis can go either way
    assert not is_ambiguous(read_system(case("skew_gamma")))


def test_poscar_variants(tmp_path):
    (tmp_path / "P").write_text("x\n-64.0\n1 0 0\n0 1 0\n0 0 1\nLi_sv S\n1 1\nSelective dynamics\nCartesian\n0 0 0 T T T\n0.5 0.5 0.5 F F F\n")
    p = read_poscar(tmp_path / "P")
    assert np.allclose(p.cell, np.eye(3) * 4)
    assert p.elements == ["Li", "S"]
    assert np.allclose(p.frac[1], 0.5)


def test_incar_and_kpoints(tmp_path):
    (tmp_path / "INCAR").write_text("# ENCUT = 400\nISTART =  1   (read)\nENCUT = 520 ; ISPIN = 2 ! two\n")
    tags = read_incar(tmp_path / "INCAR")
    assert tags["ENCUT"].split()[0] == "520" and tags["ISPIN"].split()[0] == "2" and tags["ISTART"].split()[0] == "1"
    (tmp_path / "K").write_text("k\n0\nMonkhorst-Pack\n4 3 2\n0 0 0\n")
    kind, size, shift = read_kpoints(tmp_path / "K")
    assert (kind, size) == ("mesh", (4, 3, 2)) and np.allclose(shift, [0.125, 0, 0.25])
    (tmp_path / "K").write_text("k\n20\nLine-mode\nreciprocal\n0 0 0\n0.5 0 0\n")
    with pytest.raises(WaveBridgeError, match="band-structure"):
        read_kpoints(tmp_path / "K")


def test_quoted_names_as_in_restart_files(case):
    inp = case("skew_gamma")
    text = inp.read_text().replace("&KIND H", '&KIND "H"').replace("BASIS_SET TEST-SPDF", 'BASIS_SET "TEST-SPDF"')
    inp.write_text(text.replace("PROJECT skew_gamma", 'PROJECT_NAME "skew_gamma"'))
    system = read_system(inp)
    assert system.project == "skew_gamma" and system.nelectron == 8
