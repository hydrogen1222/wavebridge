"""Free pseudo-atoms with GTH potentials, solved in the CP2K basis set.

Only the shape of the orbitals near the nucleus is used, so a spherical,
spin-averaged LDA atom is good enough.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, gamma, sqrt

import numpy as np

from .basis import BasisSet, _data_lines


@dataclass
class GthPotential:
    electrons: list[int]  # per angular momentum
    rloc: float
    cloc: list[float]
    channels: list[tuple[float, np.ndarray]]  # (r_l, h_ij)

    @property
    def zion(self) -> int:
        return sum(self.electrons)

    @property
    def core_radius(self) -> float:
        return max([self.rloc] + [r for r, h in self.channels if h.size])


def read_gth(path, element: str, name: str, zval: int | None = None) -> GthPotential | None:
    lines = list(_data_lines(path))
    for i, line in enumerate(lines):
        tok = line.split()
        if tok[0].upper() != element.upper() or name.upper() not in [t.upper() for t in tok[1:]]:
            continue
        try:
            electrons = [int(x) for x in lines[i + 1].split()]
            if zval is not None and sum(electrons) != zval:
                continue
            j = i + 2
            while not lines[j].split()[0].replace(".", "").replace("-", "").isdigit():
                j += 1  # keywords such as NLCC blocks are not supported
                if j > i + 6:
                    return None
            val = lines[j].split()
            n = int(val[1])
            cloc = [float(x) for x in val[2 : 2 + n]]
            nl = int(lines[j + 1].split()[0])
            j += 2
            channels = []
            for _ in range(nl):
                tok = lines[j].split()
                r, m = float(tok[0]), int(tok[1])
                h = np.zeros((m, m))
                row = [float(x) for x in tok[2:]]
                for a in range(m):
                    if a:
                        j += 1
                        row = [float(x) for x in lines[j].split()]
                    h[a, a:] = row[: m - a]
                    h[a:, a] = h[a, a:]
                j += 1
                channels.append((r, h))
        except (ValueError, IndexError):
            return None
        return GthPotential(electrons, float(val[0]), cloc, channels)
    return None


def find_gth(files, kind) -> GthPotential | None:
    """The potential of a CP2K kind from the first file that has it."""
    found = (read_gth(f, kind.element, kind.potential, kind.zval) for f in files)
    return next((p for p in found if p), None)


def _lda(rho):
    """Pade form of the LDA (Goedecker, Teter, Hutter 1996): (exc, vxc)."""
    a = (0.4581652932831429, 2.217058676663745, 0.7405551735357053, 0.01968227878617998)
    b = (1.0, 4.504130959426697, 1.110667363742916, 0.02359291751427506)
    rs = (3 / (4 * np.pi * np.maximum(rho, 1e-20))) ** (1 / 3)
    top = a[0] + rs * (a[1] + rs * (a[2] + rs * a[3]))
    bot = rs * (b[0] + rs * (b[1] + rs * (b[2] + rs * b[3])))
    dtop = a[1] + rs * (2 * a[2] + 3 * rs * a[3])
    dbot = b[0] + rs * (2 * b[1] + rs * (3 * b[2] + 4 * rs * b[3]))
    exc = -top / bot
    return exc, exc + rs / 3 * (dtop * bot - top * dbot) / bot**2


def atomic_orbitals(basis: BasisSet, pot: GthPotential) -> list[tuple[int, np.ndarray]]:
    """Occupied orbitals as (l, coefficients over the basis' l-shells in order)."""
    r = np.exp(np.linspace(np.log(1e-4), np.log(40.0), 1200))
    dr = r * (np.log(40.0) - np.log(1e-4)) / 1199
    w = r**2 * dr
    lmax = len(pot.electrons) - 1
    radial = {}
    for l in range(lmax + 1):
        rows = []
        for st in basis.sets:
            for s in st.shells:
                if s.l == l:
                    g = np.exp(-np.outer(r**2, st.exps))
                    f = r**l * (g @ s.coefs)
                    df = r ** max(l - 1, 0) * (l * (g @ s.coefs) if l else 0) - 2 * r ** (l + 1) * (g @ (s.coefs * st.exps))
                    rows.append((f, df))
        if pot.electrons[l] and not rows:
            return []
        radial[l] = rows
    x = r / pot.rloc
    vloc = -pot.zion / r * np.array([erf(t / sqrt(2)) for t in x])
    vloc += np.exp(-(x**2) / 2) * sum((c * x ** (2 * i) for i, c in enumerate(pot.cloc)), np.zeros_like(r))
    fixed, smat = {}, {}
    for l, rows in radial.items():
        if not rows:
            continue
        f = np.array([a for a, _ in rows])
        df = np.array([b for _, b in rows])
        smat[l] = (f * w) @ f.T
        h = 0.5 * ((df * w) @ df.T + l * (l + 1) * (f * dr) @ f.T) + (f * (w * vloc)) @ f.T
        if l < len(pot.channels) and pot.channels[l][1].size:
            rl, hij = pot.channels[l]
            m = len(hij)
            proj = []
            for i in range(1, m + 1):
                p = l + (4 * i - 1) / 2
                proj.append(sqrt(2) * r ** (l + 2 * (i - 1)) * np.exp(-(r**2) / (2 * rl**2)) / (rl**p * sqrt(gamma(p))))
            b = (f * w) @ np.array(proj).T
            h += b @ hij @ b.T
        fixed[l] = h
    v = np.zeros_like(r)
    rho = np.zeros_like(r)
    result = []
    for it in range(150):
        result, new = [], np.zeros_like(r)
        for l, h0 in fixed.items():
            left = pot.electrons[l]
            if not left:
                continue
            f = np.array([a for a, _ in radial[l]])
            ell = np.linalg.cholesky(smat[l])
            a = np.linalg.solve(ell, np.linalg.solve(ell, h0 + (f * (w * v)) @ f.T).T)
            _, u = np.linalg.eigh((a + a.T) / 2)
            c = np.linalg.solve(ell.T, u)
            n = 0
            while left > 0 and n < c.shape[1]:
                occ = min(left, 2 * (2 * l + 1))
                result.append((l, c[:, n]))
                new += occ * (c[:, n] @ f) ** 2 / (4 * np.pi)
                left -= occ
                n += 1
        change = np.sum(np.abs(new - rho) * w) * 4 * np.pi
        rho = new if it == 0 else rho + 0.3 * (new - rho)
        inner = np.cumsum(rho * w) * 4 * np.pi
        outer = np.cumsum((rho * r * dr)[::-1])[::-1] * 4 * np.pi
        v = inner / r + outer + _lda(rho)[1]
        if change < 1e-6:
            break
    return result


def minimal_basis(basis: BasisSet, pot: GthPotential) -> np.ndarray | None:
    """Occupied atomic orbitals as columns over all AOs of one atom."""
    cols = []
    where: dict[int, list[int]] = {}
    pos = 0
    for st in basis.sets:
        for s in st.shells:
            where.setdefault(s.l, []).append(pos)
            pos += 2 * s.l + 1
    for l, c in atomic_orbitals(basis, pot):
        for m in range(2 * l + 1):
            col = np.zeros(basis.nao)
            col[[p + m for p in where[l]]] = c
            cols.append(col)
    return np.array(cols).T if cols else None
