"""wavebridge: hand CP2K and VASP wavefunctions to each other as initial guesses."""

__version__ = "0.2.2"

from .errors import WaveBridgeError

__all__ = ["Report", "WaveBridgeError", "__version__", "to_cp2k", "to_vasp"]


def __getattr__(name):  # numpy is loaded late, so that the command line can limit its threads first
    if name in ("Report", "to_cp2k", "to_vasp"):
        from . import convert

        return getattr(convert, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
