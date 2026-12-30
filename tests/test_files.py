"""File formats, checked against files written by CP2K itself."""

import numpy as np
import pytest

from wavebridge import WaveBridgeError
from wavebridge.convert import Report, _geometry, _load_kp, _load_mokp, _system_mesh
from wavebridge.cp2k_files import KpReader, _floats, read_mokp, read_wfn, write_kp, write_wfn
from wavebridge.cp2k_input import read_system
from wavebridge.fortran import FortranReader, FortranWriter
from wavebridge.wavecar import KBlock, Wavecar, expand_half, g_vectors, write_wavecar


@pytest.mark.parametrize("name", ["skew_gamma", "radical_uks"])
def test_wfn_is_orthonormal(case, name):
    """Fixes normalisation, shell order and the signs of s to f functions."""
    system = read_system(case(name))
    wfn = read_wfn(system.path.parent / f"{name}-RESTART.wfn")
    s = _geometry(system).overlap([[0, 0, 0]])[0]
    for spin in wfn.spins:
        n = spin.coef.shape[1]
        assert np.abs(spin.coef.T @ s @ spin.coef - np.eye(n)).max() < 1e-6
    assert sum(sp.occ.sum() for sp in wfn.spins) == pytest.approx(system.nelectron)


def test_wfn_round_trip(case, tmp_path):
    path = case("radical_uks").with_name("radical_uks-RESTART.wfn")
    write_wfn(tmp_path / "copy.wfn", read_wfn(path))
    assert (tmp_path / "copy.wfn").read_bytes() == path.read_bytes()


def test_kp_and_mokp_agree(case):
    """The density matrix alone gives the same occupied space as the orbitals."""
    system = read_system(case("rocksalt_kpoints"))
    folder = system.path.parent
    rep = Report()
    a, geom = _load_mokp(system, folder / "rocksalt_kpoints-1_0.mokp", _system_mesh(system), rep)
    b, geom_b = _load_kp(system, folder / "rocksalt_kpoints-RESTART.kp", _system_mesh(system), rep)
    assert np.allclose(geom.positions, geom_b.positions)
    assert not rep.warnings
    for k, s in zip(a.kpts, geom.overlap(a.kpts)):
        i = next(i for i, q in enumerate(a.kpts) if np.allclose(q, k))
        j, conj = next((j, c) for j, q in enumerate(b.kpts) for c in (False, True)
                       if np.allclose((q if not c else -q) - k, np.round((q if not c else -q) - k), atol=1e-6))
        ca = a.coef[0][i][:, a.occ[0][i] > 0.5]
        cb = b.coef[0][j].conj() if conj else b.coef[0][j]
        assert np.linalg.svd(ca.conj().T @ s @ cb, compute_uv=False).min() == pytest.approx(1, abs=1e-5)


def test_written_kp_matches_cp2k(case, tmp_path):
    """Rebuild CP2K's own file from its orbitals, block by block."""
    system = read_system(case("rocksalt_kpoints"))
    folder = system.path.parent
    src, geom = _load_mokp(system, folder / "rocksalt_kpoints-1_0.mokp", _system_mesh(system), Report())
    pk = [2 * (c * o) @ c.conj().T for c, o in zip(src.coef[0], src.occ[0])]
    cells = geom.kp_images()
    with KpReader(folder / "rocksalt_kpoints-RESTART.kp") as f:
        layout, theirs = f.layout, {tuple(c): m for _, c, m in f.images()}
    write_kp(tmp_path / "mine.kp", layout, cells, lambda s, i: geom.kp_matrix(cells[i], src.kpts, src.weights, pk), 1)
    with KpReader(tmp_path / "mine.kp") as f:
        mine = {tuple(c): m for _, c, m in f.images()}
    assert set(theirs) <= set(mine)
    for c, m in theirs.items():
        stored = m != 0
        assert np.abs((mine[c] - m)[stored]).max(initial=0) < 2e-6


def test_wavecar_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    cell = np.array([[4.0, 0, 0], [1.0, 4.2, 0], [0.3, -0.5, 5.0]])
    kpts = [np.zeros(3), np.array([0.25, 0.5, -0.25])]
    data = {}
    blocks = [[KBlock(k, rng.normal(size=5), rng.random(5)) for k in kpts] for _ in range(2)]
    for s in range(2):
        for i, k in enumerate(kpts):
            n = len(g_vectors(k, cell, 200))
            data[s, i] = (rng.normal(size=(n, 5)) + 1j * rng.normal(size=(n, 5))).astype(np.complex64)
    write_wavecar(tmp_path / "W", cell, 200, 1.5, blocks, lambda s, k: data[s, k])
    with Wavecar(tmp_path / "W") as w:
        assert (w.nspin, w.nk, w.nb, w.encut, w.efermi) == (2, 2, 5, 200, 1.5)
        for (s, k), c in data.items():
            assert np.array_equal(w.coefficients(s, k), c)
            assert np.allclose(w.blocks[s][k].eig, blocks[s][k].eig)


def test_half_sphere():
    cell = np.diag([4.0, 5.0, 6.0])
    full, half = g_vectors([0, 0, 0], cell, 150), g_vectors([0, 0, 0], cell, 150, gamma_half=True)
    assert len(half) == (len(full) + 1) // 2
    c = np.random.default_rng(1).normal(size=(len(half), 2)) + 0j
    x = expand_half(half, c, full)
    assert np.allclose(np.linalg.norm(x, axis=0), np.linalg.norm(c, axis=0))


def test_long_fortran_records(tmp_path, monkeypatch):
    import wavebridge.fortran as f

    monkeypatch.setattr(f, "_MAX_SUBRECORD", 100)
    x = np.arange(64.0)
    with FortranWriter(tmp_path / "r") as w:
        w.doubles(x)
        w.ints(7)
    with FortranReader(tmp_path / "r") as r:
        assert np.array_equal(r.doubles(), x)
        assert r.ints()[0] == 7


def test_three_digit_exponents():
    assert np.allclose(_floats(["1.5-246 2.0E-01", "-3.25+101"]), [1.5e-246, 0.2, -3.25e101])


def test_damaged_files(case, tmp_path):
    good = case("skew_gamma").with_name("skew_gamma-RESTART.wfn").read_bytes()
    bad = tmp_path / "bad.wfn"
    bad.write_bytes(good[:-50])
    with pytest.raises(WaveBridgeError):
        read_wfn(bad)
    (tmp_path / "W").write_bytes(b"")
    with pytest.raises(WaveBridgeError, match="empty"):
        Wavecar(tmp_path / "W")
    text = case("rocksalt_kpoints").with_name("rocksalt_kpoints-1_0.mokp").read_text().splitlines()
    (tmp_path / "cut.mokp").write_text("\n".join(text[:100]))
    with pytest.raises(WaveBridgeError, match="incomplete"):
        read_mokp(tmp_path / "cut.mokp")
