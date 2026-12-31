"""Command line interface."""

from __future__ import annotations

import argparse
import os
import sys
import time

from . import __version__
from .errors import WaveBridgeError

# Most matrices are small: on a many-core machine numpy would lose time by
# handing them to all cores. Set OMP_NUM_THREADS to choose another number.
if "OMP_NUM_THREADS" not in os.environ:
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_name, str(min(4, os.cpu_count() or 1)))


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="wavebridge",
        description="Use a converged CP2K run as the starting guess for VASP, and the other way round.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  wavebridge config                             create ~/.wavebridge and check its paths
  wavebridge to-vasp cp2k/Li2S.inp vasp/        write vasp/WAVECAR from the CP2K run
  wavebridge to-cp2k vasp/WAVECAR cp2k/Li2S.inp write the .wfn or .kp that Li2S.inp needs
  wavebridge info vasp/WAVECAR                  what is in this file?
  wavebridge compare old/WAVECAR new/WAVECAR    how similar are the occupied states?""",
    )
    p.add_argument("--version", action="version", version=f"wavebridge {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    a = sub.add_parser("to-vasp", help="CP2K -> VASP: write a WAVECAR")
    a.add_argument("input", help="CP2K input (or PROJECT-1.restart after an optimisation)")
    a.add_argument("paths", nargs="*", metavar="VASP_DIR | FILE",
                   help="folder with POSCAR, INCAR, KPOINTS, POTCAR (WAVECAR goes there; default: this folder), and if it is not found "
                        "by itself the CP2K file: .wfn, .kp or .mokp")
    a.add_argument("-o", "--output", help="write to this file instead of VASP_DIR/WAVECAR")
    a.add_argument("--encut", type=float, help="ENCUT in eV (default: from the VASP folder)")
    a.add_argument("--nbands", type=int, help="NBANDS (default: from the VASP folder)")
    a.add_argument("--ispin", type=int, choices=(1, 2), help="ISPIN (default: from the INCAR)")
    a.add_argument("--drop-lowest", type=int, default=0, metavar="N",
                   help="leave out the N lowest orbitals per spin (semicore states that VASP's POTCAR has frozen)")
    a.add_argument("--potcar", nargs="+", metavar="NAME",
                   help="potentials for a missing POTCAR, in POSCAR order, for example Li_sv S (default: same valence "
                        "electrons as in CP2K)")
    a.add_argument("--gamma-only", action="store_true", help="write the format of vasp_gam")

    b = sub.add_parser("to-cp2k", help="VASP -> CP2K: write a .wfn or .kp file")
    b.add_argument("wavecar", help="WAVECAR, or the folder that holds it")
    b.add_argument("input", help="CP2K input of the run to be started")
    b.add_argument("-o", "--output", help="output file (default: the restart name that the CP2K input expects)")
    b.add_argument("--poscar", help="POSCAR of the VASP run (default: next to the WAVECAR)")

    for q in (a, b):
        q.add_argument("--cp2k-data", metavar="DIR", help="folder with CP2K's basis set files (default: CP2K_DATA_DIR in ~/.wavebridge)")
        q.add_argument("-f", "--force", action="store_true", help="replace an existing output file")

    c = sub.add_parser("info", help="describe a WAVECAR, .wfn, .kp or .mokp file")
    c.add_argument("files", nargs="+")
    d = sub.add_parser("compare", help="compare the occupied states of two WAVECAR files")
    d.add_argument("a")
    d.add_argument("b")
    e = sub.add_parser("config", help="show or change ~/.wavebridge: CP2K's data folder and VASP's potentials")
    e.add_argument("settings", nargs="*", metavar="NAME=VALUE", help="for example PBE_PATH=~/potpaw_PBE.64")
    return p


def _sort_paths(paths):
    folder = restart = None
    for p in paths:
        if os.path.isdir(p):
            if folder:
                raise WaveBridgeError(f"two folders given: {folder} and {p}")
            folder = p
        elif os.path.isfile(p):
            if restart:
                raise WaveBridgeError(f"two wavefunction files given: {restart} and {p}")
            restart = p
        else:
            raise WaveBridgeError(f"{p} does not exist")
    if folder is None and any(os.path.isfile(n) for n in ("POSCAR", "INCAR", "POTCAR")):
        folder = "."  # started inside the VASP folder
    return folder, restart


def _show(text):
    """One line that is overwritten; only for a person at a terminal."""
    if sys.stderr.isatty():
        print(f"\r\033[K{text}" + (" ..." if text else ""), end="", file=sys.stderr, flush=True)


def _config(settings):
    from . import config

    new = not config.config_path().is_file()
    pairs = {}
    for text in settings:
        name, eq, value = text.partition("=")
        if not eq:
            raise WaveBridgeError(f"write settings as NAME=VALUE, not {text}")
        pairs[name.strip()] = value.strip()
    config.save(pairs)
    print(f"{'created' if new else 'settings in'} {config.config_path()}")
    _table(config.check())


def _table(rows, indent="  "):
    width = max(len(a) for a, _ in rows)
    for a, b in rows:
        print(f"{indent}{a:<{width}}  {b}")


def _print_report(rep, where, start):
    _show("")
    print(f"wrote {rep.output} ({time.time() - start:.1f} s)")
    _table(rep.facts)
    for w in rep.warnings:
        print(f"\nnote: {w}")
    print(f"\n{where}")
    for line in rep.next_steps:
        print(f"  {line}")


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    start = time.time()
    try:
        if args.command == "to-vasp":
            from .convert import to_vasp

            vasp_dir, restart = _sort_paths(args.paths)
            rep = to_vasp(args.input, restart, vasp_dir, args.output, args.encut, args.nbands, args.ispin,
                          args.drop_lowest, args.gamma_only, args.cp2k_data, args.force, args.potcar, _show)
            _print_report(rep, "INCAR settings that use it:", start)
        elif args.command == "to-cp2k":
            from .convert import to_cp2k

            rep = to_cp2k(args.wavecar, args.input, args.output, args.cp2k_data, args.force, args.poscar, _show)
            _print_report(rep, "CP2K input settings that use it:", start)
        elif args.command == "config":
            _config(args.settings)
        elif args.command == "info":
            from .inspect import describe

            for i, f in enumerate(args.files):
                print(("\n" if i else "") + str(f))
                _table(describe(f))
        else:
            from .inspect import compare

            print("shared part of the occupied states (1 = identical)")
            print("  spin  k-point                     bands     mean    worst")
            for r in compare(args.a, args.b):
                k = "(" + ", ".join(f"{x + 0.0:.4f}" for x in r["kpt"]) + ")"
                if r["mean"] is None:
                    print(f"  {r['spin']:<4}  {k:<26}  {r['bands'][0]}/{r['bands'][1]}: different occupation")
                else:
                    print(f"  {r['spin']:<4}  {k:<26}  {r['bands'][0]:<6} {r['mean']:7.4f}  {r['worst']:7.4f}")
    except WaveBridgeError as exc:
        _show("")
        print(f"wavebridge: {exc}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        return 0
    except OSError as exc:
        print(f"wavebridge: {exc.filename or 'file error'}: {exc.strerror}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
