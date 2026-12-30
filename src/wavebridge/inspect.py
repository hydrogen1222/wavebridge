"""Summaries of single files and comparison of two WAVECARs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .cp2k_files import KpReader, read_mokp, read_wfn
from .errors import WaveBridgeError
from .symmetry import same_k
from .wavecar import Wavecar


def kind_of(path: Path) -> str:
    if path.suffix.lower() == ".mokp":
        return "mokp"
    if not path.is_file():
        raise WaveBridgeError(f"{path} does not exist")
    with open(path, "rb") as f:
        head = f.read(24)
    if len(head) < 24:
        raise WaveBridgeError(f"{path} is empty or too short")
    if head.startswith(b"# CP2K_KPOINT"):
        return "mokp"
    n = int.from_bytes(head[:4], "little")
    if n == 20:
        return "wfn"
    if n == 4:
        return "kp"
    return "wavecar"


def _levels(eig, occ, scale=1.0):
    filled = eig[occ > 1e-3]
    empty = eig[occ <= 1e-3]
    text = f"{len(eig)} bands, {len(filled)} occupied"
    if len(filled):
        text += f", highest {filled.max() * scale:.3f} eV"
    if len(empty) and np.any(empty):
        text += f", lowest empty {empty.min() * scale:.3f} eV"
    return text


def describe(path) -> list[tuple[str, str]]:
    path = Path(path)
    if path.is_dir():
        path = path / "WAVECAR"
    kind = kind_of(path)
    if kind == "wavecar":
        with Wavecar(path) as w:
            out = [("type", "VASP WAVECAR" + (" (vasp_gam)" if w.gamma_only else "")),
                   ("ENCUT", f"{w.encut:g} eV"), ("spin channels", str(w.nspin)), ("bands", str(w.nb)),
                   ("cell lengths", " ".join(f"{x:.4f}" for x in np.linalg.norm(w.cell, axis=1)) + " Angstrom")]
            for s in range(w.nspin):
                for k in range(w.nk):
                    b = w.blocks[s][k]
                    name = f"k-point {k + 1}" + (f" spin {s + 1}" if w.nspin == 2 else "")
                    out.append((name, "(" + ", ".join(f"{x:.4f}" for x in b.kpt + 0.0) + ")  "
                                + f"{int(w._npw[k])} plane waves, " + _levels(b.eig, b.occ)))
        return out
    if kind == "wfn":
        w = read_wfn(path)
        out = [("type", "CP2K Gamma-point orbitals (.wfn)"), ("atoms", str(len(w.layout.nset))),
               ("basis functions", str(w.layout.nao))]
        for i, s in enumerate(w.spins):
            out.append((f"spin {i + 1}", _levels(s.eig, s.occ, 27.21138386) + f", {s.nelectron} electrons"))
        return out
    if kind == "kp":
        with KpReader(path) as r:
            return [("type", "CP2K k-point density matrix (.kp)"), ("atoms", str(len(r.layout.nset))),
                    ("basis functions", str(r.nao)), ("spin channels", str(r.nspin)), ("image cells", str(r.nimage))]
    m = read_mokp(path)
    return [("type", "CP2K k-point orbitals (.mokp)"), ("atoms", str(len(m.elements))),
            ("basis functions", str(m.coef[0][0].shape[0])), ("spin channels", str(len(m.coef))),
            ("k-points", str(len(m.kpts))), ("bands", str(m.eig.shape[2]))]


def compare(path_a, path_b) -> list[dict]:
    """How much of the occupied space two WAVECARs share, per spin and k-point."""
    rows = []
    with Wavecar(path_a) as a, Wavecar(path_b) as b:
        if a.nspin != b.nspin:
            raise WaveBridgeError("the two files have different numbers of spin channels")
        if np.abs(a.cell - b.cell).max() > 1e-3:
            raise WaveBridgeError("the two files have different cells")
        for s in range(a.nspin):
            for ka, kpt in enumerate(a.kpts):
                kb = next((i for i, k in enumerate(b.kpts) if same_k(k, kpt)), None)
                if kb is None:
                    continue
                na, nb = (int((x.blocks[s][k].occ > 0.5).sum()) for x, k in ((a, ka), (b, kb)))
                if na != nb or na == 0:
                    rows.append({"spin": s + 1, "kpt": kpt, "bands": (na, nb), "mean": None, "worst": None})
                    continue
                ca, cb = a.coefficients(s, ka, range(na)), b.coefficients(s, kb, range(nb))
                if len(ca) != len(cb):
                    from .wavecar import reorder

                    cb = reorder(b.g(kb), cb, a.g(ka))
                qa, qb = np.linalg.qr(ca)[0], np.linalg.qr(cb)[0]
                sv = np.linalg.svd(qa.conj().T @ qb, compute_uv=False)
                rows.append({"spin": s + 1, "kpt": kpt, "bands": (na, nb),
                             "mean": float(np.mean(sv**2)), "worst": float(sv.min() ** 2)})
    if not rows:
        raise WaveBridgeError("the two files have no k-point in common")
    return rows
