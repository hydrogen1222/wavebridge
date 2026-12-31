"""Finding potentials in the user's own VASP potential library."""

from __future__ import annotations

import gzip
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import config
from .errors import WaveBridgeError

_FILES = ("POTCAR", "POTCAR.gz", "POTCAR.Z")
#: which of several potentials with the right number of electrons to prefer
_ORDER = ("", "_sv", "_pv", "_d", "_3", "_2")


@dataclass
class Potential:
    name: str
    path: Path
    zval: float

    def read(self) -> str:
        return _read(self.path)


def _read(path: Path) -> str:
    if path.suffix == ".gz":
        return gzip.decompress(path.read_bytes()).decode("utf-8", "replace")
    if path.suffix == ".Z":
        try:
            done = subprocess.run(["gzip", "-dc", str(path)], capture_output=True, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise WaveBridgeError(f"cannot unpack {path}; unpack it by hand with: gzip -d {path}") from exc
        return done.stdout.decode("utf-8", "replace")
    return path.read_text(encoding="utf-8", errors="replace")


def _file_in(folder: Path) -> Path | None:
    return next((folder / n for n in _FILES if (folder / n).is_file()), None)


def _root(library: Path) -> Path:
    """The folder that holds Li, Li_sv ...; allows one level of nesting."""
    if not library.is_dir():
        raise WaveBridgeError(f"the potential folder {library} does not exist; correct it in {config.config_path()}")
    if _children(library):
        return library
    inner = [d for d in sorted(library.iterdir()) if d.is_dir() and _children(d)]
    if len(inner) == 1:
        return inner[0]
    if inner:
        raise WaveBridgeError(f"{library} holds several potential libraries ({', '.join(d.name for d in inner)}); "
                              f"put one of them into {config.config_path()}")
    raise WaveBridgeError(f"there is no POTCAR in the folders of {library}; correct it in {config.config_path()}")


def _children(folder: Path) -> list[Path]:
    return [d for d in sorted(folder.iterdir()) if d.is_dir() and _file_in(d)]


def count_potentials(library: Path) -> int:
    try:
        return len(_children(_root(library)))
    except WaveBridgeError:
        return 0


def _load(folder: Path) -> Potential:
    path = _file_in(folder)
    m = re.search(r"ZVAL\s*=\s*([\d.]+)", _read(path)[:20000])
    if not m:
        raise WaveBridgeError(f"{path} does not look like a POTCAR")
    return Potential(folder.name, path, float(m.group(1)))


def library_for(system) -> Path | None:
    """The library that fits the functional of the CP2K potentials, if configured."""
    names = [k.potential.upper() for k in system.kinds]
    lda = all("PADE" in n or "LDA" in n for n in names)
    path = config.folder("LDA_PATH" if lda else "PBE_PATH")
    return _root(path) if path else None


def choose(library: Path, element: str, zval: int | None, wanted: str | None = None) -> Potential:
    """The potential for one element: by name, or by the number of valence electrons."""
    wanted = wanted or config.load().get(f"POTCAR_{element}")
    if wanted:
        if _file_in(library / wanted) is None:
            raise WaveBridgeError(f"there is no potential {wanted} in {library}")
        return _load(library / wanted)
    folders = [d for d in _children(library) if d.name == element or d.name.startswith(element + "_")]
    if not folders:
        raise WaveBridgeError(f"there is no potential for {element} in {library}")
    everything = [_load(d) for d in folders]
    if zval is None:
        raise WaveBridgeError(f"the number of valence electrons of {element} is unknown; name its potential with "
                              f"--potcar or POTCAR_{element} in {config.config_path()}")
    fits = [p for p in everything if abs(p.zval - zval) < 0.01 and "_GW" not in p.name]
    if not fits:
        have = ", ".join(f"{p.name} ({p.zval:g})" for p in everything)
        raise WaveBridgeError(f"CP2K treats {zval} electrons of {element} as valence, but no potential in {library} does: "
                              f"{have}. Pick one with --potcar: semicore states that only CP2K has are left out by themselves")

    def rank(p):
        end = p.name[len(element):]
        return (_ORDER.index(end) if end in _ORDER else len(_ORDER), len(end), end)

    return min(fits, key=rank)


def collect(system, blocks: list[str], names: list[str] | None = None) -> list[Potential] | None:
    """One potential per species of the POSCAR; None if no library is configured."""
    library = library_for(system)
    if library is None:
        if names:
            raise WaveBridgeError(f"--potcar needs the potential library: set PBE_PATH in {config.config_path()}")
        return None
    if names and len(names) != len(blocks):
        raise WaveBridgeError(f"--potcar names {len(names)} potentials, the POSCAR has {len(blocks)}: {' '.join(blocks)}")
    zval = {k.element: k.zval for k in system.kinds}
    out = []
    for i, element in enumerate(blocks):
        if names and re.split(r"[_.]", names[i])[0] != element:
            raise WaveBridgeError(f"--potcar {' '.join(names)} does not follow the order of the POSCAR: {' '.join(blocks)}")
        out.append(choose(library, element, zval.get(element), names[i] if names else None))
    return out
