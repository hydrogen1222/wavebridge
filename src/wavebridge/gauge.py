"""Which periodic image of an atom does CP2K use?

CP2K folds atoms into [-1/2, 1/2). For an atom at exactly 1/2 the outcome
depends on the last bit of a multiplication, so on the compiler. Everything
with k-points refers to the chosen image, and a wrong choice scrambles the
density. The files themselves tell which choice is right.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .cp2k_input import Cp2kSystem
from .density import PairGeometry, wrap_positions

EDGE = 1e-7


def _groups(system: Cp2kSystem):
    """Sets of (atom, axis) that sit on the boundary and round the same way."""
    raw = system.positions @ np.linalg.inv(system.cell)
    _, frac = wrap_positions(system.positions, system.cell)
    out: dict[tuple, list[tuple[int, int]]] = {}
    for a, x in np.argwhere(np.abs(np.abs(frac) - 0.5) < EDGE):
        key = (int(x), round(float(raw[a, x]), 6))
        if np.count_nonzero(system.cell - np.diag(np.diag(system.cell))):
            key += tuple(np.round(raw[a], 6))  # in a skewed cell the other coordinates matter too
        out.setdefault(key, []).append((int(a), int(x)))
    return list(out.values()), frac


def is_ambiguous(system: Cp2kSystem) -> bool:
    return bool(_groups(system)[0])


def candidates(system: Cp2kSystem, limit=256):
    """Geometries for every possible choice, the most likely one first."""
    base, _ = wrap_positions(system.positions, system.cell)
    groups, frac = _groups(system)
    here = PairGeometry(system.cell, base, system.atom_basis)
    n = 0
    combos = sorted(product((0, 1), repeat=min(len(groups), 12)), key=sum)
    for flips in combos:
        move = np.zeros(base.shape, int)
        for flip, members in zip(flips, groups):
            for a, x in members if flip else ():
                move[a, x] += 1 if frac[a, x] < 0 else -1
        yield here.moved(move) if move.any() else here
        n += 1
        if n >= limit:
            return


def choose(system: Cp2kSystem, error, good=1e-3):
    """The geometry with the smallest error(geometry), and that error."""
    best = None
    for geom in candidates(system):
        e = error(geom)
        if best is None or e < best[1]:
            best = (geom, e)
        if e < good:
            break
    return best
