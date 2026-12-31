"""Contracted Gaussian basis sets: parsing, Fourier transforms and overlaps."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gamma, pi

import numpy as np

from .errors import WaveBridgeError
from .harmonics import cartesian_exponents, solid_harmonic_matrix, solid_harmonics


@dataclass
class Shell:
    l: int
    #: coefficients d_p of r^l exp(-a_p r^2) Y_lm, normalised to 1
    coefs: np.ndarray


@dataclass
class ShellSet:
    """Shells that share one list of exponents."""

    exps: np.ndarray
    shells: list[Shell] = field(default_factory=list)


@dataclass
class BasisSet:
    name: str
    sets: list[ShellSet]

    @property
    def nao(self) -> int:
        return sum(2 * s.l + 1 for st in self.sets for s in st.shells)

    @property
    def min_exp(self) -> float:
        return min(float(st.exps.min()) for st in self.sets)

    @property
    def momenta(self) -> np.ndarray:
        """l of every function."""
        return np.concatenate([[s.l] * (2 * s.l + 1) for st in self.sets for s in st.shells])

    def fourier(self, q: np.ndarray) -> np.ndarray:
        """Integral of exp(-i q.r) phi(r) for a function at the origin, without the factor (-i)^l; (nq, nao)."""
        q2 = np.einsum("ij,ij->i", q, q)
        lmax = max(s.l for st in self.sets for s in st.shells)
        ylm = [solid_harmonics(l, q) for l in range(lmax + 1)]
        cols = []
        for st in self.sets:
            gauss = np.exp(-q2[:, None] / (4 * st.exps)) * (pi / st.exps) ** 1.5
            for s in st.shells:
                radial = gauss @ (s.coefs * (2 * st.exps) ** (-s.l))
                cols.append(radial[:, None] * ylm[s.l])
        return np.concatenate(cols, axis=1)


def make_shell(l: int, exps: np.ndarray, raw: np.ndarray) -> Shell:
    """Normalise a contraction given for normalised primitives."""
    d = np.asarray(raw, float) * exps ** (0.25 * (2 * l + 3))
    psum = exps[:, None] + exps[None, :]
    norm2 = d @ (gamma(l + 1.5) / 2 / psum ** (l + 1.5)) @ d
    if not norm2 > 0:
        raise WaveBridgeError("basis set contains a contraction that is zero")
    return Shell(l, d / np.sqrt(norm2))


def basis_from_shells(name: str, shells) -> BasisSet:
    """shells: iterable of (l, exponents, raw coefficients), in AO order."""
    sets: list[ShellSet] = []
    for l, exps, raw in shells:
        exps = np.asarray(exps, float)
        if not sets or sets[-1].exps.shape != exps.shape or not np.allclose(sets[-1].exps, exps, rtol=1e-12):
            sets.append(ShellSet(exps))
        sets[-1].shells.append(make_shell(l, exps, raw))
    return BasisSet(name, sets)


def _data_lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.split("#")[0].split("!")[0].strip()
            if line:
                yield line


def read_cp2k_basis(path, element: str, name: str) -> BasisSet | None:
    """Look up one basis set in a CP2K basis file; None if it is not there."""
    lines = list(_data_lines(path))
    want = name.upper()
    for i, line in enumerate(lines):
        tok = line.split()
        if tok[0].upper() != element.upper() or want not in [t.upper() for t in tok[1:]]:
            continue
        try:
            values = iter(" ".join(lines[i + 1 : i + 400]).split())
            sets = []
            for _ in range(int(next(values))):
                _n, lmin, lmax, nexp = (int(next(values)) for _ in range(4))
                nshell = [int(next(values)) for _ in range(lmin, lmax + 1)]
                table = np.array(
                    [[float(next(values).upper().replace("D", "E")) for _ in range(1 + sum(nshell))]
                     for _ in range(nexp)]
                )
                st, col = ShellSet(table[:, 0]), 1
                for l, count in zip(range(lmin, lmax + 1), nshell):
                    for _ in range(count):
                        st.shells.append(make_shell(l, st.exps, table[:, col]))
                        col += 1
                sets.append(st)
        except (ValueError, StopIteration) as exc:
            raise WaveBridgeError(f"{path}: cannot read basis set {element} {name}: {exc}") from exc
        return BasisSet(name, sets)
    return None


def _overlap_1d(la: int, lb: int, pa, pb, half_p):
    """1D overlap integrals over x^i x^j exp(-p x^2), without sqrt(pi/p)."""
    s = [[None] * (lb + 1) for _ in range(la + 1)]
    s[0][0] = np.ones_like(pa)
    for i in range(la + 1):
        for j in range(lb + 1):
            if i == j == 0:
                continue
            if i > 0:
                v = pa * s[i - 1][j]
                if i > 1:
                    v = v + (i - 1) * half_p * s[i - 2][j]
                if j > 0:
                    v = v + j * half_p * s[i - 1][j - 1]
            else:
                v = pb * s[0][j - 1]
                if j > 1:
                    v = v + (j - 1) * half_p * s[0][j - 2]
            s[i][j] = v
    return s


def overlap_blocks(ba: BasisSet, bb: BasisSet, d: np.ndarray) -> np.ndarray:
    """<a at 0 | b at d> for displacements d (n, 3) in Bohr; (n, nao_a, nao_b)."""
    n = len(d)
    out = np.zeros((n, ba.nao, bb.nao))
    d2 = np.einsum("ij,ij->i", d, d)[:, None, None]
    ia0 = 0
    for sa in ba.sets:
        la_max = max(s.l for s in sa.shells)
        jb0 = 0
        for sb in bb.sets:
            lb_max = max(s.l for s in sb.shells)
            a, b = sa.exps[None, :, None], sb.exps[None, None, :]
            p = a + b
            pref = (pi / p) ** 1.5 * np.exp(-a * b / p * d2)
            half_p = np.broadcast_to(0.5 / p, pref.shape)
            axes = [
                _overlap_1d(la_max, lb_max, b / p * d[:, x, None, None], -a / p * d[:, x, None, None], half_p)
                for x in range(3)
            ]
            cache = {}
            ia = ia0
            for shell_a in sa.shells:
                jb = jb0
                na = 2 * shell_a.l + 1
                for shell_b in sb.shells:
                    nb = 2 * shell_b.l + 1
                    key = (shell_a.l, shell_b.l)
                    if key not in cache:
                        cache[key] = np.stack(
                            [np.stack([pref * axes[0][e[0]][f[0]] * axes[1][e[1]][f[1]] * axes[2][e[2]][f[2]]
                                       for f in cartesian_exponents(shell_b.l)])
                             for e in cartesian_exponents(shell_a.l)]
                        )
                    cart = np.einsum("efnpq,p,q->nef", cache[key], shell_a.coefs, shell_b.coefs, optimize=True)
                    out[:, ia : ia + na, jb : jb + nb] = (
                        solid_harmonic_matrix(shell_a.l) @ cart @ solid_harmonic_matrix(shell_b.l).T
                    )
                    jb += nb
                ia += na
            jb0 += sum(2 * s.l + 1 for s in sb.shells)
        ia0 += sum(2 * s.l + 1 for s in sa.shells)
    return out
