"""Real solid harmonics as Cartesian polynomials, ordered m = -l ... l."""

from __future__ import annotations

from functools import cache
from math import comb, factorial, pi, sqrt

import numpy as np


def _mul(p, q):
    out = {}
    for (a, b, c), x in p.items():
        for (d, e, f), y in q.items():
            key = (a + d, b + e, c + f)
            out[key] = out.get(key, 0.0) + x * y
    return out


def _power(p, n):
    out = {(0, 0, 0): 1.0}
    for _ in range(n):
        out = _mul(out, p)
    return out


@cache
def cartesian_exponents(l: int):
    return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


@cache
def solid_harmonic_matrix(l: int) -> np.ndarray:
    """Matrix M with r^l Y_lm(r) = sum_c M[m + l, c] x^lx y^ly z^lz.

    m > 0 goes with Re (x + iy)^m, m < 0 with Im (x + iy)^|m|, without the
    Condon-Shortley phase, so l = 1 is ordered (y, z, x).
    """
    exps = cartesian_exponents(l)
    index = {e: i for i, e in enumerate(exps)}
    out = np.zeros((2 * l + 1, len(exps)))
    r2 = {(2, 0, 0): 1.0, (0, 2, 0): 1.0, (0, 0, 2): 1.0}
    for m in range(l + 1):
        axial = {}
        for k in range((l - m) // 2 + 1):
            c = (-1) ** k * 2.0**-l * comb(l, k) * comb(2 * l - 2 * k, l)
            c *= factorial(l - 2 * k) / factorial(l - 2 * k - m)
            for e, v in _mul(_power(r2, k), {(0, 0, l - 2 * k - m): 1.0}).items():
                axial[e] = axial.get(e, 0.0) + c * v
        norm = sqrt(factorial(l - m) / factorial(l + m)) * sqrt((2 * l + 1) / (4 * pi))
        if m:
            norm *= sqrt(2.0)
        real, imag = {}, {}
        for j in range(m + 1):  # (x + iy)^m
            target = real if j % 2 == 0 else imag
            sign = 1.0 if j % 4 in (0, 1) else -1.0
            target[(m - j, j, 0)] = sign * comb(m, j)
        for part, row in ((real, l + m), (imag, l - m)):
            if part and (m or part is real):
                for e, v in _mul(axial, part).items():
                    out[row, index[e]] += norm * v
    return out


def solid_harmonics(l: int, xyz: np.ndarray) -> np.ndarray:
    """r^l Y_lm for points xyz (n, 3); returns (n, 2l + 1)."""
    if l == 0:
        return np.full((len(xyz), 1), 1.0 / sqrt(4 * pi), xyz.dtype)
    pw = [np.ones_like(xyz)]
    for _ in range(l):
        pw.append(pw[-1] * xyz)
    mono = np.stack(
        [pw[a][:, 0] * pw[b][:, 1] * pw[c][:, 2] for a, b, c in cartesian_exponents(l)], axis=1
    )
    return mono @ solid_harmonic_matrix(l).T.astype(xyz.dtype)
