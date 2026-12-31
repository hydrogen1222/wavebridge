"""Both directions, end to end."""

import numpy as np
import pytest

from wavebridge import WaveBridgeError, to_cp2k, to_vasp
from wavebridge.cli import main
from wavebridge.convert import Report, _filled, _geometry, load_source
from wavebridge.cp2k_files import read_wfn
from wavebridge.cp2k_input import read_system
from wavebridge.inspect import compare
from wavebridge.symmetry import find_operations, infer_mesh, mesh_points, reduce_mesh
from wavebridge.wavecar import Wavecar


def shared(system, a, b):
    """Smallest overlap of the occupied spaces of two .wfn files."""
    s = _geometry(system).overlap([[0, 0, 0]])[0]
    out = 1.0
    for x, y in zip(read_wfn(a).spins, read_wfn(b).spins):
        cx, cy = x.coef[:, x.occ > 0.5], y.coef[:, y.occ > 0.5]
        assert cx.shape == cy.shape
        out = min(out, np.linalg.svd(cx.T @ s @ cy, compute_uv=False).min() ** 2)
    return out


ROTATION = np.linalg.qr(np.array([[1.0, 0.3, 0.2], [-0.2, 1.0, 0.5], [0.1, -0.4, 1.0]]))[0]
ROTATION *= np.linalg.det(ROTATION)


@pytest.mark.parametrize("options", [{}, {"shift": (0.13, 0.27, -0.4)}, {"rotate": ROTATION}, {"order": ("H", "Li")}])
def test_gamma_round_trip(case, vasp_folder, tmp_path, options):
    """CP2K -> VASP -> CP2K, also with another origin, orientation and atom order."""
    inp = case("skew_gamma")
    vasp = vasp_folder(inp, encut=900, **options)
    rep = to_vasp(inp, vasp_dir=vasp)
    assert not rep.warnings
    back = tmp_path / "back.wfn"
    assert not to_cp2k(vasp, inp, output=back).warnings
    assert shared(read_system(inp), inp.with_name("skew_gamma-RESTART.wfn"), back) > 0.999


def test_norm_in_paw_metric(case, vasp_folder):
    """The orbitals must be normalised in VASP's sense without any fitting."""
    inp = case("skew_gamma")
    rep = to_vasp(inp, vasp_dir=vasp_folder(inp, encut=900))
    error = float(dict(rep.facts)["norm in VASP's metric"].split()[2])
    assert error < 3


def test_added_mos(case, vasp_folder, tmp_path):
    """Empty orbitals are passed on when the CP2K input asks for them."""
    inp = case("skew_gamma")
    vasp = vasp_folder(inp)
    to_vasp(inp, vasp_dir=vasp)
    inp.write_text(inp.read_text().replace("      SCF_GUESS ATOMIC", "      SCF_GUESS ATOMIC\n      ADDED_MOS 3"))
    to_cp2k(vasp, inp, output=tmp_path / "back.wfn")
    spin = read_wfn(tmp_path / "back.wfn").spins[0]
    s = _geometry(read_system(inp)).overlap([[0, 0, 0]])[0]
    assert spin.coef.shape[1] == 7 and (spin.homo, spin.lfomo, spin.nelectron) == (4, 5, 8)
    assert np.abs(spin.coef.T @ s @ spin.coef - np.eye(7)).max() < 1e-8


def test_vasp_gam_format(case, vasp_folder, tmp_path):
    inp = case("skew_gamma")
    vasp = vasp_folder(inp)
    to_vasp(inp, vasp_dir=vasp)
    to_vasp(inp, vasp_dir=vasp, output=tmp_path / "WAVECAR_gam", gamma_only=True)
    with Wavecar(tmp_path / "WAVECAR_gam") as w:
        assert w.gamma_only
        c = w.coefficients(0, 0)
        assert np.abs(c.conj().T @ c - np.diag(np.diag(c.conj().T @ c)))[4:, 4:].max() < 1e-5
    assert compare(vasp / "WAVECAR", tmp_path / "WAVECAR_gam")[0]["worst"] == pytest.approx(1, abs=1e-4)


def test_spin_polarised(case, vasp_folder, tmp_path):
    inp = case("radical_uks")
    vasp = vasp_folder(inp, encut=900, incar="ISPIN = 2")
    to_vasp(inp, vasp_dir=vasp)
    with Wavecar(vasp / "WAVECAR") as w:
        assert w.nspin == 2
        assert [w.blocks[s][0].occ.sum() for s in (0, 1)] == [3, 2]
    to_cp2k(vasp, inp, output=tmp_path / "back.wfn")
    assert [s.nelectron for s in read_wfn(tmp_path / "back.wfn").spins] == [3, 2]
    assert shared(read_system(inp), inp.with_name("radical_uks-RESTART.wfn"), tmp_path / "back.wfn") > 0.999


@pytest.mark.parametrize("isym", [2, 0, -1])
def test_kpoints_and_symmetry(case, vasp_folder, tmp_path, isym):
    """CP2K -> irreducible k-points -> unfolded -> .kp gives back the density."""
    inp = case("rocksalt_kpoints")
    vasp = vasp_folder(inp, encut=900, incar=f"ISYM = {isym}", mesh=(2, 2, 2), style="Monkhorst")
    to_vasp(inp, vasp_dir=vasp)
    with Wavecar(vasp / "WAVECAR") as w:
        assert w.nk == {2: 2, 0: 4, -1: 8}[isym]
    back = tmp_path / "back.kp"
    to_cp2k(vasp, inp, output=back)
    system = read_system(inp)
    a, geom = load_source(system, inp.with_name("rocksalt_kpoints-RESTART.kp"), Report())
    b, _ = load_source(system, back, Report())
    for ca, cb, s in zip(a.coef[0], b.coef[0], geom.overlap(a.kpts)):
        assert np.linalg.svd(ca.conj().T @ s @ cb, compute_uv=False).min() ** 2 > 0.998


def test_other_mesh_is_interpolated(case, vasp_folder):
    inp = case("rocksalt_kpoints")
    rep = to_vasp(inp, vasp_dir=vasp_folder(inp, mesh=(3, 3, 3)))
    assert any("interpolated" in w for w in rep.warnings)
    assert float(dict(rep.facts)["interpolation purity"].split()[0]) > 0.9


def test_mokp_brings_empty_bands_and_energies(case, vasp_folder):
    inp = case("rocksalt_kpoints")
    vasp = vasp_folder(inp, mesh=(2, 2, 2), style="Monkhorst")
    to_vasp(inp, inp.with_name("rocksalt_kpoints-1_0.mokp"), vasp)
    with Wavecar(vasp / "WAVECAR") as w:
        for b in w.blocks[0]:
            assert np.all(np.diff(b.eig[:2]) >= -1e-6) and b.eig[0] < -30  # Li 1s
            assert b.occ.sum() == pytest.approx(2)


def test_mesh_reduction():
    cell = np.eye(3) * 4.0
    ops = find_operations(cell, np.zeros((1, 3)), ["H"])
    assert len(ops) == 48
    kpts, weights = reduce_mesh(mesh_points((3, 3, 3), (0, 0, 0)), ops)
    assert np.allclose(weights * 27, [1, 6, 12, 8])
    assert infer_mesh(kpts) == ((3, 3, 3), (0.0, 0.0, 0.0))
    with pytest.raises(WaveBridgeError):
        infer_mesh([[0, 0, 0], [0.123456, 0, 0], [0.3217, 0.1, 0]])


def test_refuses_what_cannot_work(case, vasp_folder, tmp_path):
    inp = case("skew_gamma")
    vasp = vasp_folder(inp)
    to_vasp(inp, vasp_dir=vasp)
    with pytest.raises(WaveBridgeError, match="already exists"):
        to_vasp(inp, vasp_dir=vasp)
    with pytest.raises(WaveBridgeError, match="too small"):
        to_vasp(inp, vasp_dir=vasp, nbands=2, force=True)
    potcar = (vasp / "POTCAR").read_text()
    (vasp / "POTCAR").write_text(potcar.replace("ZVAL   =    3.000", "ZVAL   =    1.000"))
    (vasp / "POTCAR").write_text(potcar.replace("ZVAL   =    3.000", "ZVAL   =    4.000"))
    with pytest.raises(WaveBridgeError, match="Li: CP2K 3, VASP 4"):
        to_vasp(inp, vasp_dir=vasp, force=True)
    (vasp / "POTCAR").write_text(potcar)
    text = inp.read_text()
    inp.write_text(text.replace("0.47 0.08 0.04", "0.25 0.35 0.3"))
    with pytest.raises(WaveBridgeError, match="do not match"):
        to_vasp(inp, vasp_dir=vasp, force=True)
    (vasp / "POSCAR").unlink()
    with pytest.raises(WaveBridgeError, match="does not belong"):
        to_vasp(inp, vasp_dir=vasp, force=True)
    inp.write_text(text.replace("GTH-PBE-q1", "ALL"))
    with pytest.raises(WaveBridgeError, match="all-electron"):
        to_vasp(inp, vasp_dir=vasp, force=True)


@pytest.mark.parametrize("name, mesh", [("skew_gamma", (1, 1, 1)), ("rocksalt_kpoints", (2, 2, 2))])
def test_semicore_states_are_left_out(case, vasp_folder, name, mesh, tmp_path):
    """Li with one valence electron in VASP and three in CP2K."""
    inp = case(name)
    vasp = vasp_folder(inp, mesh=mesh, style="Monkhorst" if mesh != (1, 1, 1) else "Gamma")
    text = (vasp / "POTCAR").read_text()
    (vasp / "POTCAR").write_text(text.replace("ZVAL   =    3.000", "ZVAL   =    1.000"))
    n = read_system(inp).elements.count("Li")
    folder = inp.parent
    # orbitals with energies: the same as leaving out the lowest ones
    energies = next(iter([*folder.glob("*.mokp"), *folder.glob("*.wfn")]))
    rep = to_vasp(inp, energies, vasp_dir=vasp, output=tmp_path / "auto")
    assert dict(rep.facts)["semicore left out"].startswith(f"Li s: {n} orbitals")
    to_vasp(inp, energies, vasp_dir=vasp, output=tmp_path / "lowest", drop_lowest=n)
    results = [tmp_path / "lowest"]
    if name == "rocksalt_kpoints":  # a density matrix has no energies
        to_vasp(inp, folder / f"{name}-RESTART.kp", vasp_dir=vasp, output=tmp_path / "density")
        results.append(tmp_path / "density")
    for other in results:
        for r in compare(tmp_path / "auto", other):
            assert r["worst"] > 0.995


def test_missing_vasp_files_are_named(case, vasp_folder):
    inp = case("skew_gamma")
    vasp = vasp_folder(inp)
    (vasp / "POTCAR").unlink()
    (vasp / "INCAR").write_text("ISTART = 1\n")
    with pytest.raises(WaveBridgeError, match="has no POTCAR"):
        to_vasp(inp, vasp_dir=vasp)


def test_small_displacements_are_followed(case, vasp_folder):
    inp = case("skew_gamma")
    vasp = vasp_folder(inp)
    pos = (vasp / "POSCAR").read_text().replace("0.470000000000", "0.476000000000")
    (vasp / "POSCAR").write_text(pos)
    rep = to_vasp(inp, vasp_dir=vasp)
    assert any("follow the atoms" in w for w in rep.warnings)


def test_only_gamma_of_a_mesh(case, vasp_folder, tmp_path):
    """A Gamma-point input takes the Gamma orbitals of a WAVECAR with more k-points."""
    inp = case("skew_gamma")
    vasp = vasp_folder(inp, encut=900, mesh=(2, 1, 1))
    to_vasp(inp, vasp_dir=vasp)
    rep = to_cp2k(vasp, inp, output=tmp_path / "back.wfn")
    assert any("Gamma only" in w for w in rep.warnings)
    assert shared(read_system(inp), inp.with_name("skew_gamma-RESTART.wfn"), tmp_path / "back.wfn") > 0.95


def test_without_potcar_there_is_a_warning(case, vasp_folder, tmp_path):
    inp = case("skew_gamma")
    vasp = vasp_folder(inp, incar="NELECT = 8")
    (vasp / "POTCAR").unlink()
    assert any("no POTCAR" in w for w in to_vasp(inp, vasp_dir=vasp).warnings)
    rep = to_cp2k(vasp, inp, output=tmp_path / "back.wfn")
    assert any("no POTCAR" in w for w in rep.warnings)
    assert shared(read_system(inp), inp.with_name("skew_gamma-RESTART.wfn"), tmp_path / "back.wfn") > 0.95


def test_command_line(case, vasp_folder, capsys):
    inp = case("skew_gamma")
    vasp = vasp_folder(inp)
    assert main(["to-vasp", str(inp), str(vasp)]) == 0
    assert "ISTART = 1" in capsys.readouterr().out
    assert main(["to-vasp", str(inp), str(vasp)]) == 1
    assert "--force" in capsys.readouterr().err
    assert main(["to-cp2k", str(vasp), str(inp), "-f"]) == 0
    assert "SCF_GUESS RESTART" in capsys.readouterr().out
    assert main(["info", str(vasp / "WAVECAR"), str(inp.with_name("skew_gamma-RESTART.wfn"))]) == 0
    assert main(["compare", str(vasp / "WAVECAR"), str(vasp / "WAVECAR")]) == 0
    assert "1.0000" in capsys.readouterr().out


def test_started_inside_the_vasp_folder(case, vasp_folder, monkeypatch, tmp_path, capsys):
    inp = case("skew_gamma")
    vasp = vasp_folder(inp)
    monkeypatch.chdir(vasp)
    assert main(["to-vasp", str(inp)]) == 0
    assert (vasp / "WAVECAR").is_file()
    assert main(["to-vasp", str(inp.with_name("skew_gamma-RESTART.wfn"))]) == 1
    assert "give the CP2K input instead (" in capsys.readouterr().err
    monkeypatch.chdir(tmp_path)
    assert main(["to-vasp", str(inp)]) == 1
    assert "which VASP folder?" in capsys.readouterr().err


def test_other_mesh_with_semicore_states(case, vasp_folder):
    """Different k-meshes in the two codes, and Li 1s only in CP2K."""
    inp = case("rocksalt_kpoints")
    vasp = vasp_folder(inp, mesh=(3, 3, 3))
    text = (vasp / "POTCAR").read_text()
    (vasp / "POTCAR").write_text(text.replace("ZVAL   =    3.000", "ZVAL   =    1.000"))
    facts = dict(to_vasp(inp, inp.with_name("rocksalt_kpoints-RESTART.kp"), vasp_dir=vasp).facts)
    assert float(facts["interpolation purity"].split()[0]) > 0.9
    assert "found to 9" in facts["semicore left out"] or "found to 100" in facts["semicore left out"]


def test_filling_of_a_metal():
    """The number of filled orbitals follows the density, the last one is filled partly."""
    occupations = [np.array([1.02, 0.97, 0.9]), np.array([1.0, 0.8, 0.1])]
    weights = np.array([0.25, 0.75])
    filled = _filled(occupations, weights, 1.6)
    assert [f.tolist() for f in filled] == [[1, 1, 1], pytest.approx([1, (1.6 - 1.5) / 0.75, 0])]
    assert sum(w * f.sum() for w, f in zip(weights, filled)) == pytest.approx(1.6)
