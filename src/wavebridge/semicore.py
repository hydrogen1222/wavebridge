"""Leaving out semicore states that CP2K treats as valence and VASP keeps in the core.

Semicore orbitals in a solid are practically those of the free atom. That
identifies them without orbital energies, which a .kp file does not have.
"""

from __future__ import annotations

import numpy as np

from .atom import atomic_orbitals, find_gth
from .density import PairGeometry
from .errors import WaveBridgeError
from .linalg import lowdin

#: surplus electrons -> angular momenta of the lowest shells that hold them
_SHELLS = {2: "s", 6: "p", 8: "sp", 10: "d", 12: "sd", 16: "pd", 18: "spd", 14: "f"}


def surplus(system, zval: dict[str, float]) -> dict[str, tuple[int, float]]:
    """{element: (CP2K's, VASP's valence electrons)} where the two differ."""
    return {k.element: (k.zval, zval[k.element]) for k in system.kinds
            if k.zval is not None and k.element in zval and abs(k.zval - zval[k.element]) > 0.01}


def explain(differ) -> str:
    return "; ".join(f"{e}: CP2K {a:g}, VASP {b:g}" for e, (a, b) in differ.items())


def shells(system, differ) -> dict[int, str]:
    """{kind: letters of the shells to leave out}; raises if that is impossible."""
    advice = "Choose potentials with the same number of valence electrons in both codes"
    out = {}
    for i, kind in enumerate(system.kinds):
        if kind.element not in differ:
            continue
        a, b = differ[kind.element]
        if a < b:
            raise WaveBridgeError(f"VASP treats more electrons as valence than CP2K ({explain(differ)}), and CP2K's file does "
                                  f"not hold those orbitals. {advice}, for example a POTCAR without _sv or _pv")
        letters = _SHELLS.get(round(a - b))
        pot = find_gth(system.potential_files, kind)
        held = [l for l, _ in atomic_orbitals(kind.basis, pot)] if pot else []
        if not letters or any("spdf".index(x) not in held for x in letters):
            raise WaveBridgeError(f"the two codes treat different electrons as valence ({explain(differ)}), and the shells "
                                  f"that make the difference are not clear. {advice}")
        out[i] = letters
    return out


def orbitals(system, geom: PairGeometry, letters: dict[int, str]) -> np.ndarray:
    """Free-atom semicore orbitals of all atoms as columns over the AOs."""
    per_kind = {}
    for i, text in letters.items():
        kind = system.kinds[i]
        atom = atomic_orbitals(kind.basis, find_gth(system.potential_files, kind))
        columns = []
        for l in ("spdf".index(x) for x in text):
            c = next(c for ll, c in atom if ll == l)  # the lowest one comes first
            starts, at = [], 0
            for st in kind.basis.sets:
                for s in st.shells:
                    if s.l == l:
                        starts.append(at)
                    at += 2 * s.l + 1
            for m in range(2 * l + 1):
                x = np.zeros(kind.basis.nao)
                x[np.array(starts) + m] = c
                columns.append(x)
        per_kind[i] = np.array(columns).T
    out = []
    for a, k in enumerate(system.atom_kind):
        if k in per_kind:
            x = np.zeros((geom.nao, per_kind[k].shape[1]))
            x[geom.offsets[a] : geom.offsets[a + 1]] = per_kind[k]
            out.append(x)
    return np.concatenate(out, axis=1)


def leave_out(core: np.ndarray, coef, eig, occ, overlaps):
    """Remove the semicore space from orbitals [spin][k]; also returns how clearly it was found (1 = exactly)."""
    clear = 1.0
    new_c, new_e, new_o = [], [] if eig is not None else None, []
    cores = [lowdin(core.astype(s.dtype), s) for s in overlaps]
    n = core.shape[1]
    for spin, (cs, os_) in enumerate(zip(coef, occ)):
        cc, ee, oo = [], [], []
        for ik, (c, o, s, a) in enumerate(zip(cs, os_, overlaps, cores)):
            full = o > 0.9  # semicore states are always filled
            if full.sum() < n:
                raise WaveBridgeError("the CP2K file has fewer filled orbitals than semicore states")
            u, sv, _ = np.linalg.svd(c[:, full].conj().T @ (s @ a))
            clear = min(clear, float(sv.min() ** 2))
            u = u[:, n:]
            if eig is not None:
                e, v = np.linalg.eigh((u.conj().T * eig[spin][ik][full]) @ u)
                u = u @ v
                ee.append(np.concatenate([e, eig[spin][ik][~full]]))
            cc.append(np.concatenate([c[:, full] @ u, c[:, ~full]], axis=1))
            oo.append(np.concatenate([np.einsum("ij,i,ij->j", u.conj(), o[full], u).real, o[~full]]))
        new_c.append(cc)
        new_o.append(oo)
        if eig is not None:
            new_e.append(ee)
    return new_c, new_e, new_o, clear
