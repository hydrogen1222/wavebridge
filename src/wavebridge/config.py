"""The settings file ~/.wavebridge: where CP2K's data and VASP's potentials are."""

from __future__ import annotations

import os
import re
from pathlib import Path

from .errors import WaveBridgeError

TEMPLATE = """\
# wavebridge 的配置文件。写法和 ~/.vaspkit 一样：名称 = 路径，# 后面是注释。
# 改完运行 wavebridge config，可以检查路径对不对。

# CP2K 的 data 文件夹，里面有 BASIS_MOLOPT、POTENTIAL 等文件
CP2K_DATA_DIR = {cp2k}

# VASP 的 PBE 赝势库，里面是 Li、Li_sv、S 这样的文件夹，每个文件夹里有 POTCAR
PBE_PATH = {pbe}

# VASP 的 LDA 赝势库，不用 LDA 就空着
LDA_PATH = {lda}

# 赝势默认按价电子数自动选，和 CP2K 保持一致（例如 GTH-PBE-q3 对应 Li_sv）。
# 想固定用某一个，就去掉下面行首的 # 并改成需要的名称：
# POTCAR_Li = Li_sv
"""
PATHS = ("CP2K_DATA_DIR", "PBE_PATH", "LDA_PATH")


def config_path() -> Path:
    return Path(os.environ.get("WAVEBRIDGE_CONFIG") or Path.home() / ".wavebridge")


def _parse(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*([A-Za-z]\w*)\s*(?:=|\s)\s*([^#]*)", line)  # vaspkit allows "NAME value" too
        if m and m.group(2).strip():
            out[m.group(1)] = m.group(2).strip().strip("'\"")
    return out


def _folder(text: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(text)))


def load() -> dict[str, str]:
    """Settings of ~/.wavebridge; potential folders fall back to ~/.vaspkit."""
    out = {}
    vaspkit = Path.home() / ".vaspkit"
    if vaspkit.is_file():
        out = {k: v for k, v in _parse(vaspkit).items() if k in ("PBE_PATH", "LDA_PATH")}
    if config_path().is_file():
        out.update(_parse(config_path()))
    return out


def folder(name: str) -> Path | None:
    value = load().get(name)
    return _folder(value) if value else None


def save(values: dict[str, str]) -> None:
    """Create the file if needed and set some of its entries; other lines stay."""
    path = config_path()
    if not path.is_file():
        known = load()
        path.write_text(
            TEMPLATE.format(cp2k=os.environ.get("CP2K_DATA_DIR", ""), pbe=known.get("PBE_PATH", ""), lda=known.get("LDA_PATH", "")),
            encoding="utf-8",
        )
    if not values:
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    for key, value in values.items():
        if key not in PATHS and not re.fullmatch(r"POTCAR_[A-Z][a-z]?", key):
            raise WaveBridgeError(f"unknown setting {key}; known are {', '.join(PATHS)} and POTCAR_<element>")
        if key in PATHS and value:
            value = str(_folder(value).absolute())
        new = f"{key} = {value}"
        at = next((i for i, line in enumerate(lines) if re.match(rf"\s*{key}\b", line)), None)
        if at is None:
            lines.append(new)
        else:
            lines[at] = new
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check() -> list[tuple[str, str]]:
    """Every setting and whether it is usable."""
    from .potcar import count_potentials

    values, rows = load(), []
    for key in PATHS:
        text = values.get(key)
        if not text:
            rows.append((key, "(not set)"))
            continue
        p = _folder(text)
        if not p.is_dir():
            state = "NOT FOUND: no such folder"
        elif key == "CP2K_DATA_DIR":
            missing = [n for n in ("BASIS_MOLOPT", "POTENTIAL") if not (p / n).is_file()]
            state = "ok" if not missing else f"PROBLEM: no {' and '.join(missing)} in it"
        else:
            n = count_potentials(p)
            state = f"ok, {n} potentials" if n else "PROBLEM: no folders with a POTCAR in it"
        rows.append((key, f"{p}  [{state}]"))
    rows += [(k, v) for k, v in values.items() if k.startswith("POTCAR_")]
    return rows
