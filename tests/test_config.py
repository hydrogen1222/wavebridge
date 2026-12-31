"""~/.wavebridge and the potential library."""

import gzip

import pytest

from wavebridge import WaveBridgeError, config, to_cp2k, to_vasp
from wavebridge.cli import main
from wavebridge.wavecar import Wavecar


@pytest.fixture
def library(tmp_path, vasp_folder):
    """A potential library with several choices for Li, made from the synthetic POTCAR."""

    def make(inp):
        folder = vasp_folder(inp)
        li, h = [x + " End of Dataset\n" for x in (folder / "POTCAR").read_text().split(" End of Dataset\n") if x.strip()]
        one = li.replace("ZVAL   =    3.000", "ZVAL   =    1.000")
        root = tmp_path / "potpaw_PBE"
        for name, text in (("Li", one), ("Li_sv", li), ("Li_sv_GW", li), ("H", h), ("H.5", h), ("H_h", h)):
            (root / name).mkdir(parents=True)
            title = text.replace(f"PAW_PBE {name[0:2] if name[:2] == 'Li' else 'H'} synthetic", f"PAW_PBE {name} test")
            (root / name / "POTCAR").write_text(title)
        (folder / "POTCAR").unlink()
        return root, folder

    return make


def test_everything_from_the_config_file(case, library, home, capsys):
    """No POTCAR and no basis set near the input: both come from ~/.wavebridge."""
    inp = case("skew_gamma")
    root, vasp = library(inp)
    data = home / "cp2k data"
    data.mkdir()
    for name, new in (("BASIS_TEST", "BASIS_MOLOPT"), ("POTENTIAL_TEST", "POTENTIAL")):
        (inp.parent.parent / name).rename(data / new)
    inp.write_text(inp.read_text().replace("../BASIS_TEST", "BASIS_MOLOPT").replace("../POTENTIAL_TEST", "POTENTIAL"))
    assert main(["to-vasp", str(inp), str(vasp)]) == 1
    assert "wavebridge config CP2K_DATA_DIR=" in capsys.readouterr().err

    assert main(["config", f"CP2K_DATA_DIR={data}", f"PBE_PATH={root}"]) == 0
    out = capsys.readouterr().out
    assert "[ok]" in out and "ok, 6 potentials" in out
    assert main(["to-vasp", str(inp), str(vasp)]) == 0
    assert "written: Li_sv H " in capsys.readouterr().out  # three valence electrons, no GW set
    text = (vasp / "POTCAR").read_text()
    assert text.count("End of Dataset") == 2 and "Li_sv test" in text
    assert "norm in VASP's metric" in dict(to_vasp(inp, vasp_dir=vasp, force=True).facts)


def test_finished_run_without_potcar(case, library, tmp_path):
    """to-cp2k looks up the potentials that the OUTCAR names and leaves the folder alone."""
    inp = case("skew_gamma")
    root, vasp = library(inp)
    config.save({"PBE_PATH": str(root)})
    to_vasp(inp, vasp_dir=vasp)
    (vasp / "POTCAR").unlink()
    (vasp / "OUTCAR").write_text("   TITEL  = PAW_PBE Li_sv 10Sep2004\n   TITEL  = PAW_PBE H 15Jun2001\n")
    rep = to_cp2k(vasp, inp, output=tmp_path / "x.wfn")
    assert not rep.warnings
    assert dict(rep.facts)["POTCAR"].startswith("Li_sv H")
    assert not (vasp / "POTCAR").exists()


def test_choice_of_potentials(case, library):
    inp = case("skew_gamma")
    root, vasp = library(inp)
    config.save({"PBE_PATH": str(root), "POTCAR_Li": "Li"})
    rep = to_vasp(inp, vasp_dir=vasp)  # Li has one electron, CP2K three
    assert "Li: CP2K 3, VASP 1" in dict(rep.facts)["semicore left out"]
    (vasp / "POTCAR").unlink()
    (vasp / "WAVECAR").unlink()
    with pytest.raises(WaveBridgeError, match="order of the POSCAR"):
        to_vasp(inp, vasp_dir=vasp, potcars=["H", "Li_sv"])
    rep = to_vasp(inp, vasp_dir=vasp, potcars=["Li_sv", "H_h"])
    assert "Li_sv H_h" in dict(rep.facts)["POTCAR"]
    with pytest.raises(WaveBridgeError, match="already exists"):
        to_vasp(inp, vasp_dir=vasp, potcars=["Li_sv", "H"], force=True)
    with Wavecar(vasp / "WAVECAR") as w:
        assert w.nb == 12


def test_library_layouts(case, library, tmp_path, monkeypatch):
    """One folder level too high, compressed files, and the settings of vaspkit."""
    inp = case("skew_gamma")
    root, vasp = library(inp)
    packed = root / "Li_sv" / "POTCAR"
    (root / "Li_sv" / "POTCAR.gz").write_bytes(gzip.compress(packed.read_bytes()))
    packed.unlink()
    upper = tmp_path / "all"
    upper.mkdir()
    root.rename(upper / "PBE")
    monkeypatch.setenv("SOMEWHERE", str(tmp_path))
    (tmp_path / "home" / ".vaspkit").write_text("VASP5  .TRUE.\nPBE_PATH   $SOMEWHERE/all   # comment\n")
    assert "Li_sv H" in dict(to_vasp(inp, vasp_dir=vasp).facts)["POTCAR"]


def test_config_file_is_edited_in_place(home, capsys):
    assert main(["config"]) == 0
    path = home / ".wavebridge"
    before = path.read_text(encoding="utf-8")
    assert "CP2K_DATA_DIR =" in before and capsys.readouterr().out.count("(not set)") == 3
    config.save({"PBE_PATH": "~/pot"})
    after = path.read_text(encoding="utf-8")
    assert f"PBE_PATH = {home / 'pot'}" in after
    assert len(after.splitlines()) == len(before.splitlines())
    main(["config"])
    assert "NOT FOUND" in capsys.readouterr().out
    assert main(["config", "PBE_PAHT=/x"]) == 1
    assert "unknown setting" in capsys.readouterr().err


def test_missing_library_is_explained(case, library):
    inp = case("skew_gamma")
    _, vasp = library(inp)
    (vasp / "INCAR").write_text("ISTART = 1\n")
    with pytest.raises(WaveBridgeError, match="PBE_PATH"):
        to_vasp(inp, vasp_dir=vasp)
