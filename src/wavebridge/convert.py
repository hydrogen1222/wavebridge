"""The two conversions: CP2K -> WAVECAR and WAVECAR -> CP2K."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import config, gauge, potcar, semicore, vasp_files
from .atom import find_gth
from .constants import CP2K_BOHR, CP2K_HARTREE
from .core import CoreFit, atomic_prior, core_radii
from .cp2k_files import ShellLayout, WfnFile, WfnSpin, read_mokp, read_wfn, write_kp, write_wfn
from .cp2k_input import Cp2kSystem, KPointMesh, read_system
from .density import KpData, PairGeometry, check_layout, wrap_positions
from .errors import WaveBridgeError
from .inspect import kind_of
from .linalg import lowdin, natural_orbitals, orthonormalise, orthonormaliser, real_orbitals
from .mesh import Mesh
from .paw import PawFit, PawTransform, fit_starts, is_real, parse_partial_waves, read_partial_waves
from .planewaves import smooth_complement, to_plane_waves
from .symmetry import IDENTITY, find_operations, infer_mesh, map_kpoints, mesh_points, reduce_mesh, same_k, transform
from .wavecar import KBlock, Wavecar, g_vectors, reorder, write_wavecar


@dataclass
class Report:
    """What happened, for the user to read."""

    facts: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    output: Path | None = None
    #: called with a short text at every stage
    progress: Callable[[str], None] = lambda text: None

    def fact(self, name, value):
        self.facts.append((name, str(value)))

    def warn(self, text):
        if text not in self.warnings:
            self.warnings.append(text)


# -- structure matching --------------------------------------------------------


def match_structure(elements_a, frac_a, elements_b, frac_b, cell, tol=0.5):
    """Find how structure b sits relative to a.

    Returns (order, shift, moved): atom order[i] of b belongs to atom i of a,
    x_b = x_a + shift + small displacement; `moved` is the largest of those
    displacements in units of `cell`.
    """
    ea, eb = np.array(elements_a), np.array(elements_b)
    if sorted(ea) != sorted(eb):
        raise WaveBridgeError(
            "the CP2K input and the POSCAR are different structures: "
            f"{_formula(ea)} against {_formula(eb)}"
        )
    names, counts = np.unique(ea, return_counts=True)
    rare = names[np.argmin(counts)]
    best = None
    first = np.flatnonzero(ea == rare)[0]
    shifts = [np.zeros(3)] + [frac_b[j] - frac_a[first] for j in np.flatnonzero(eb == rare)]
    for shift in shifts:
        order, moved, mean = np.zeros(len(ea), int), 0.0, np.zeros(3)
        for n in names:
            ia, ib = np.flatnonzero(ea == n), np.flatnonzero(eb == n)
            d = frac_b[ib][None] - frac_a[ia][:, None] - shift
            d -= np.round(d)
            dist = np.linalg.norm(d @ cell, axis=-1)
            pick = dist.argmin(axis=1)
            if len(set(pick)) != len(ia):
                break
            order[ia] = ib[pick]
            moved = max(moved, dist[np.arange(len(ia)), pick].max())
            mean += d[np.arange(len(ia)), pick].sum(axis=0)
        else:
            if best is None or moved < best[2] - 1e-6:
                refine = mean / len(ea) if np.any(shift) else np.zeros(3)
                best = (order, shift + refine, moved)
            if moved < 1e-3:
                break
    if best is None or best[2] > tol:
        raise WaveBridgeError(
            "the atoms of the CP2K input and the POSCAR do not match. Use the same structure in both "
            "programs (for a relaxed CP2K run take the PROJECT-1.restart file instead of the input)."
        )
    return best


def _formula(elements) -> str:
    names, counts = np.unique(elements, return_counts=True)
    return "".join(f"{n}{c}" for n, c in zip(names, counts))


def _check_cells(cell_a, cell_b, rep: Report, what: str) -> bool:
    """Compare lattices by lengths and angles; True if they differ noticeably."""
    ga, gb = cell_a @ cell_a.T, cell_b @ cell_b.T
    err = np.abs(ga - gb).max() / np.abs(ga).max()
    if err > 0.05:
        la, lb = (np.linalg.norm(c, axis=1).round(4) for c in (cell_a, cell_b))
        raise WaveBridgeError(f"{what} have different cells: {la} against {lb} Angstrom")
    if err > 1e-4:
        rep.warn(f"{what} have slightly different cells ({100 * err / 2:.2f} % strain); the orbitals are carried over")
        return True
    return False


def _output(path: Path, force: bool) -> Path:
    if path.exists() and path.stat().st_size and not force:
        raise WaveBridgeError(f"{path} already exists; use --force to replace it, or -o to write somewhere else")
    return path


# -- CP2K side -----------------------------------------------------------------


@dataclass
class Source:
    """CP2K orbitals on a list of k-points; occ runs from 0 to 1 per spin."""

    kpts: np.ndarray
    coef: list  # [spin][k] -> (nao, nband)
    eig: list | None  # eV
    occ: list
    mesh: tuple  # (size, shift) of the full mesh
    kind: str
    weights: np.ndarray | None = None  # None: all equal
    #: P(R) as it is in a .kp file, per spin and class of cells, scaled to occupations 0 ... 1
    classes: list | None = None


def find_restart(system: Cp2kSystem) -> Path:
    folder = system.path.parent
    names = []
    if system.restart_name:
        names.append(system.restart_name)
    names += [f"{system.project}{end}" for end in ("-RESTART.wfn", "-RESTART.kp")]
    kpoint = system.kmesh is not None or system.klist is not None
    if kpoint:
        names = [n for n in names if not n.endswith(".wfn")]
        mokp = sorted(folder.glob(f"{system.project}*.mokp"), key=lambda p: p.stat().st_mtime)
        if mokp:
            return mokp[-1]
    else:
        names = [n for n in names if not n.endswith(".kp")]
    for n in names:
        if (folder / n).is_file():
            return folder / n
    raise WaveBridgeError(f"no wavefunction file found next to {system.path} (looked for {', '.join(names)})")


def _geometry(system: Cp2kSystem) -> PairGeometry:
    return PairGeometry(system.cell, wrap_positions(system.positions, system.cell)[0], system.atom_basis)


def _system_mesh(system: Cp2kSystem) -> KPointMesh:
    if system.kmesh:
        return system.kmesh
    if system.klist is not None:
        return KPointMesh(*infer_mesh(system.klist[:, :3]))
    return KPointMesh((1, 1, 1))


def load_source(system: Cp2kSystem, restart: Path, rep: Report) -> tuple[Source, PairGeometry]:
    mesh = _system_mesh(system)
    kind = kind_of(restart)
    if kind == "mokp":
        return _load_mokp(system, restart, mesh, rep)
    if kind == "kp":
        return _load_kp(system, restart, mesh, rep)
    if kind != "wfn":
        raise WaveBridgeError(f"{restart} is not a CP2K wavefunction file")
    wfn = read_wfn(restart)
    if system.kmesh is not None and max(system.kmesh.size) > 1:
        raise WaveBridgeError(f"{restart} is a Gamma-point file, but the CP2K input uses a k-mesh")
    check_layout(wfn.layout, system.atom_basis, restart)
    geom = _geometry(system)
    s = geom.overlap([[0, 0, 0]])[0]
    full = 2.0 if len(wfn.spins) == 1 else 1.0
    spins = [sp for sp in wfn.spins if sp.coef.shape[1]]
    _check_norm(max(_norm_error(sp.coef, s) for sp in spins), restart, rep)
    return (
        Source(np.zeros((1, 3)), [[sp.coef] for sp in wfn.spins], [[sp.eig * CP2K_HARTREE] for sp in wfn.spins],
               [[sp.occ / full] for sp in wfn.spins], ((1, 1, 1), (0.0,) * 3), "Gamma-point orbitals (.wfn)"),
        geom,
    )


def _norm_error(c, s) -> float:
    return float(np.abs(c.conj().T @ (s @ c) - np.eye(c.shape[1])).max())


def _check_norm(err: float, path, rep, tol=1e-3):
    if err > 0.05:
        raise WaveBridgeError(
            f"{path} does not belong to this input: with its structure and basis set the orbitals are not "
            f"orthonormal (error {err:.2g}). After a geometry or cell optimisation use the PROJECT-1.restart "
            "file as input, it has the final structure."
        )
    if err > tol:
        rep.warn(f"the orbitals fit this structure only roughly (orthonormality error {err:.1e}); "
                 "the input may hold an older geometry")


def _load_mokp(system, path, mesh, rep) -> tuple[Source, PairGeometry]:
    m = read_mokp(path)
    if m.elements != system.elements:
        raise WaveBridgeError(f"{path} and {system.path} hold different atoms")
    nao = sum(b.nao for b in system.atom_basis)
    if m.coef[0][0].shape[0] != nao:
        raise WaveBridgeError(f"{path}: {m.coef[0][0].shape[0]} basis functions, the input gives {nao}")
    geom, err = gauge.choose(system, lambda g: _mokp_error(g, m))
    _check_norm(err, path, rep)
    full = 2.0 if len(m.coef) == 1 else 1.0
    return Source(m.kpts, m.coef, [[e * CP2K_HARTREE for e in per] for per in m.eig],
                  [[o / full for o in per] for per in m.occ], (mesh.size, mesh.shift), "k-point orbitals (.mokp)",
                  m.weights / m.weights.sum()), geom


def _mokp_error(geom: PairGeometry, m) -> float:
    return max(_norm_error(c, s) for per_spin in m.coef for c, s in zip(per_spin, geom.overlap(m.kpts)))


def _kp_error(geom: PairGeometry, system, kp: KpData) -> float:
    """Deviation of the electron count, which only the right image choice gets right."""
    nel = geom.electrons(kp)
    return abs(nel - (system.nelectron or round(nel)))


def _read_kp(system, path) -> tuple[KpData, PairGeometry, float]:
    """The file and the geometry whose image cells fit it."""
    kp = KpData.read(path, _geometry(system))
    if gauge.is_ambiguous(system):
        geom, err = gauge.choose(system, lambda g: _kp_error(g, system, kp), good=1e-2)
    else:
        geom = _geometry(system)
        err = _kp_error(geom, system, kp)
    return kp, geom, err


def _load_kp(system, path, kmesh, rep) -> tuple[Source, PairGeometry]:
    kp, geom, _ = _read_kp(system, path)
    mesh = Mesh(kmesh.size, kmesh.shift)
    nel = geom.electrons(kp)
    if abs(nel - round(nel)) > 0.02:
        if abs(nel - round(nel)) > 0.2:
            raise WaveBridgeError(f"{path} does not belong to this input: it gives {nel:.3f} electrons")
        rep.warn(f"the density matrix adds up to {nel:.3f} electrons")
    folded, found = geom.fold(kp, mesh)
    full = 2.0 if len(kp.data) == 1 else 1.0
    del kp
    kpts = mesh.points[mesh.half]
    s = geom.overlap(kpts)
    coef, occ = [], []
    for t in folded:
        raw = [natural_orbitals(geom.unpack(p), x) for p, x in zip(mesh.to_k(t)[mesh.half], s)]
        if found.all():
            low, high = min(n[-1] for _, n in raw) / full, max(n[0] for _, n in raw) / full
            if high > 1.2 or low < -0.2:
                raise WaveBridgeError(f"{path} does not belong to this input: occupations from {low:.2f} to {high:.2f}")
            keep = [np.maximum(n / full, 0) for _, n in raw]
        else:
            count = sum(w * n.sum() for w, (_, n) in zip(mesh.weights, raw)) / full
            keep = _filled([n / full for _, n in raw], mesh.weights, count)
        coef.append([c[:, n > 1e-3] for (c, _), n in zip(raw, keep)])
        occ.append([np.minimum(n[n > 1e-3], 1) for n in keep])
    if not found.all():
        rep.fact("blocks not in .kp file", f"{100 * (~found).mean():.1f} %, restored by filling whole orbitals")
    return Source(kpts, coef, None, occ, (mesh.size, tuple(mesh.shift)), "k-point density matrix (.kp)", mesh.weights,
                  [t / full for t in folded]), geom


def _filled(occupations, weights, count) -> list[np.ndarray]:
    """Occupations 1 or 0, filled from the largest natural occupation downwards.

    CP2K drops P(R) for atoms too far apart to overlap, which blurs the
    occupations, but hardly turns the space of the occupied orbitals (1e-4 or
    less, below the difference between the GTH and PAW methods). In a metal
    the number of filled orbitals may differ from k-point to k-point; the last
    one is filled partly.
    """
    if abs(count - round(count)) < 0.02:
        count = round(count)
    size = [len(n) for n in occupations]
    order = np.argsort(-np.concatenate(occupations), kind="stable")
    w = np.repeat(weights, size)[order]
    out = np.zeros(len(order))
    out[order] = np.clip((count - (np.cumsum(w) - w)) / w, 0, 1)
    return np.split(out, np.cumsum(size)[:-1])


def _star_weights(kpts, setup, ops) -> np.ndarray:
    """Share of the full mesh that every (irreducible) k-point stands for."""
    equal = np.full(len(kpts), 1 / len(kpts))
    try:
        points = mesh_points(*(setup.mesh or infer_mesh(kpts)))
    except WaveBridgeError:
        return equal
    hits = map_kpoints(points, kpts, ops)
    if any(h is None for h in hits):
        return equal
    count = np.bincount([h[0] for h in hits], minlength=len(kpts))
    return count / len(points) if count.all() else equal


def _interpolated(src: Source, geom: PairGeometry, targets, weights, rep: Report) -> Source:
    """Orbitals at k-points that the CP2K run did not have, through P(R)."""
    mesh = Mesh(*src.mesh)
    classes = src.classes
    if classes is None:
        hits = map_kpoints(mesh.points[mesh.half], src.kpts, [IDENTITY])
        if any(h is None for h in hits):
            raise WaveBridgeError(
                "the k-points in the CP2K file are reduced by symmetry; run CP2K with SYMMETRY OFF "
                "in &KPOINTS, or use the same k-mesh in VASP"
            )
        classes = []
        for per_c, per_o in zip(src.coef, src.occ):
            p = np.array([geom.pack(q.conj() if rev else q) for q, rev in
                          (((per_c[i] * per_o[i]) @ per_c[i].conj().T, rev) for i, _, rev in hits)])
            classes.append(mesh.to_classes(mesh.unfold(p)))
    s_new = geom.overlap(targets)
    coef, occ = [], []
    purity = 1.0
    source = src.weights if src.weights is not None else np.full(len(src.kpts), 1 / len(src.kpts))
    for t, per_o in zip(classes, src.occ):
        raw = [natural_orbitals(geom.unpack(v), s) for v, s in zip(geom.interpolate(t, mesh, targets), s_new)]
        filled = _filled([n for _, n in raw], weights, sum(w * o.sum() for w, o in zip(source, per_o)))
        purity = min(purity, *(float(np.minimum(n[x > 0.5], 1).mean()) for (_, n), x in zip(raw, filled) if (x > 0.5).any()))
        coef.append([c[:, x > 1e-3] for (c, _), x in zip(raw, filled)])
        occ.append([x[x > 1e-3] for x in filled])
    text = f"the CP2K run has a {'x'.join(map(str, mesh.size))} k-mesh; orbitals at other k-points are interpolated"
    if purity < 0.9:
        text += f", and badly so (purity {purity:.2f}). Expect little help from this guess: use the same mesh in both codes"
    rep.warn(text)
    rep.fact("interpolation purity", f"{purity:.3f} (1 is perfect)")
    return Source(np.asarray(targets), coef, None, occ, src.mesh, src.kind, weights)


# -- CP2K -> VASP --------------------------------------------------------------


def to_vasp(cp2k_input, restart=None, vasp_dir=None, output=None, encut=None, nbands=None, ispin=None,
            drop_lowest=0, gamma_only=False, cp2k_data=None, force=False, potcars=None, progress=None) -> Report:
    rep = Report(progress=progress or (lambda text: None))
    system = read_system(cp2k_input, cp2k_data)
    restart = Path(restart) if restart else find_restart(system)
    if not restart.is_file():
        raise WaveBridgeError(f"{restart} does not exist")
    out_path = _output(Path(output) if output else (Path(vasp_dir) if vasp_dir else Path.cwd()) / "WAVECAR", force)
    if vasp_dir:
        _provide_potcar(vasp_dir, system, potcars, rep)
    setup = vasp_files.read_setup(vasp_dir) if vasp_dir else vasp_files.VaspSetup()

    # the structure that VASP will see
    cell = system.cell * CP2K_BOHR
    frac = system.positions @ np.linalg.inv(system.cell)
    shift = np.zeros(3)
    moved = strained = False
    if setup.poscar:
        order, shift, dist = match_structure(system.elements, frac, setup.poscar.elements, setup.poscar.frac, cell)
        strained = _check_cells(cell, setup.poscar.cell, rep, "the CP2K input and the POSCAR")
        cell = setup.poscar.cell
        moved = dist > 2e-3
        if np.abs((shift - np.round(shift)) @ cell).max() > 1e-3:
            rep.fact("origin shift", np.array2string(shift - np.round(shift), precision=4))
        if moved:
            rep.warn(f"atoms differ by up to {dist:.3f} Angstrom between CP2K input and POSCAR; the orbitals follow the atoms")
    else:
        rep.warn("no POSCAR given, so it was not checked that both runs use the same structure and origin")

    encut = encut or setup.encut
    if not encut:
        missing = [n for n in ("POSCAR", "INCAR", "KPOINTS", "POTCAR") if vasp_dir and not (Path(vasp_dir) / n).is_file()]
        if missing:
            raise WaveBridgeError(f"{Path(vasp_dir).resolve()} has no {', '.join(missing)}. Copy the input files of the "
                                  "VASP run into this folder first, then repeat the command"
                                  + (f". A missing POTCAR is made by itself once PBE_PATH is set in {config.config_path()}"
                                     if "POTCAR" in missing else ""))
        if not vasp_dir:
            raise WaveBridgeError("which VASP folder? Run this inside the folder with POSCAR, INCAR, KPOINTS and POTCAR, "
                                  f"or name it: wavebridge to-vasp {cp2k_input} VASP_FOLDER")
        raise WaveBridgeError("ENCUT is unknown: give --encut, or put ENCUT into the INCAR of the VASP folder")
    if setup.poscar:
        ops = find_operations(cell, setup.poscar.frac, setup.poscar.elements)
    else:
        ops = find_operations(cell, frac, system.elements)
    kpts = _target_kpoints(setup, ops, system, rep)
    if gamma_only and (len(kpts) > 1 or np.abs(kpts).max() > 1e-9):
        raise WaveBridgeError("--gamma-only is for vasp_gam, which has the Gamma point only")

    # compare the valence electrons before the long part starts
    differ = {} if drop_lowest else semicore.surplus(system, setup.zval)
    extra = semicore.shells(system, differ)

    rep.progress(f"reading {restart.name} ({restart.stat().st_size / 1e6:.0f} MB)")
    src, geom = load_source(system, restart, rep)
    rep.fact("source", f"{restart.name}: {src.kind}")
    ispin = ispin or setup.ispin or len(src.coef)
    src = _match_spin(src, ispin, geom, rep)

    # crystal symmetry may swap the sublattices of a magnetic structure, +k/-k never does
    hits = map_kpoints(kpts, src.kpts, ops if ispin == 1 else [IDENTITY])
    if any(h is None for h in hits):
        src = _interpolated(src, geom, kpts, _star_weights(kpts, setup, ops), rep)
        hits = map_kpoints(kpts, src.kpts, [IDENTITY])

    if moved or strained:
        geom = _carry(geom, system, cell, setup.poscar, order, shift)
        overlaps = geom.overlap(src.kpts)
        src.coef = [[orthonormalise(c, o, s) for c, o, s in zip(cs, os_, overlaps)] for cs, os_ in zip(src.coef, src.occ)]

    if extra:
        core = semicore.orbitals(system, geom, extra)
        c, e, o, clear = semicore.leave_out(core, src.coef, src.eig, src.occ, geom.overlap(src.kpts))
        if clear < 0.7:
            raise WaveBridgeError(f"the two codes treat different electrons as valence ({semicore.explain(differ)}), and the "
                                  "surplus orbitals of CP2K could not be told apart from the others. Choose potentials with "
                                  "the same number of valence electrons in both codes")
        src = replace(src, coef=c, eig=e, occ=o)
        names = ", ".join(dict.fromkeys(f"{system.kinds[i].element} {'+'.join(x)}" for i, x in extra.items()))
        rep.fact("semicore left out", f"{names}: {core.shape[1]} orbitals, found to {100 * clear:.1f} % ({semicore.explain(differ)})")
    nel = _electrons(src)
    if drop_lowest:
        src = _drop(src, drop_lowest)
        nel -= drop_lowest * 2
    if setup.nelect and abs(nel - setup.nelect) > 0.01:
        raise WaveBridgeError(
            f"CP2K has {nel:g} valence electrons, VASP expects {setup.nelect:g} ({setup.source.get('nelect')}). Choose "
            "potentials with the same number of valence electrons in both codes, and the same total charge."
        )

    natom = system.natom
    most = max(c.shape[1] for cs in src.coef for c in cs)
    nocc = max(int((o > 1e-3).sum()) for os_ in src.occ for o in os_)
    if nbands is None:
        nbands = setup.nbands
    if nbands is None:
        nbands = max(setup.default_nbands(nel, natom), nocc + 1)
        rep.next_steps.append(f"NBANDS = {nbands}")
        rep.warn(f"NBANDS is unknown; {nbands} was used. VASP rounds NBANDS up to a multiple of its cores: "
                 "if OUTCAR shows another number, repeat with --nbands")
    if nbands < nocc:
        raise WaveBridgeError(f"NBANDS = {nbands} is too small for {nocc} occupied orbitals")

    paw = _paw_transform(setup.folder, geom, system, rep)
    lost, norm_error = 0.0, 0.0
    blocks, data = [[] for _ in range(ispin)], {}
    fermi = _fermi(src)
    for s in range(ispin):
        for ik, (k, (i, op, rev)) in enumerate(zip(kpts, hits)):
            rep.progress(f"k-point {s * len(kpts) + ik + 1} of {ispin * len(kpts)}")
            n = min(nbands, src.coef[s][i].shape[1])
            occ = np.zeros(nbands)
            occ[:n] = src.occ[s][i][:n]
            k_src = src.kpts[i]
            real = is_real(src.coef[s][i], k_src)
            g_src, g_out = g_vectors(k_src, cell, encut), g_vectors(k, cell, encut)
            full = occ[:n] > 1e-3
            if paw:
                c, metric = paw(src.coef[s][i][:, :n], k_src, g_src)
                norm_error = max(norm_error, float(np.abs(np.diag(metric).real - 1)[full].max()))
                c = c @ orthonormaliser(metric, occ[:n])
            else:
                c = to_plane_waves(geom, src.coef[s][i][:, :n], k_src, g_src)
                lost = max(lost, float((1 - np.linalg.norm(c, axis=0) ** 2)[full].max()))
                c = orthonormalise(c, occ[:n])
            # the operations refer to VASP's origin, so move there first
            if np.any(shift) and not (moved or strained):
                c *= np.exp(-2j * np.pi * ((g_src + k_src) @ shift))[:, None]
            c = transform(c, g_src, k_src, op, rev, k, g_out)
            if nbands > n:
                c = np.concatenate([c, smooth_complement(c, nbands - n, k, g_out, cell, real)], axis=1)
            eig = _energies(src, s, i, n, nbands, occ, fermi)
            blocks[s].append(KBlock(np.asarray(k, float), eig, occ))
            if gamma_only:
                c = _half(c, occ > 1e-3, g_out, g_vectors(k, cell, encut, gamma_half=True))
            data[s, ik] = c.astype(np.complex64)
    rep.progress(f"writing {out_path.name}")
    write_wavecar(out_path, cell, encut, fermi, blocks, lambda s, k: data[s, k], gamma_only)

    rep.output = out_path
    rep.fact("k-points", f"{len(kpts)} ({setup.source.get('kpts', 'from the CP2K mesh')})")
    rep.fact("bands", f"{nbands} ({min(most, nbands)} from CP2K, {max(0, nbands - most)} filled in)")
    rep.fact("spin channels", ispin)
    rep.fact("electrons", f"{nel:g}")
    rep.fact("ENCUT", f"{encut:g} eV" + (f" ({setup.source['encut']})" if "encut" in setup.source else ""))
    if paw:
        rep.fact("core regions", "rebuilt with the partial waves of the POTCAR")
        rep.fact("norm in VASP's metric", f"1 within {100 * norm_error:.1f} % before orthonormalisation")
        if norm_error > 0.2:
            rep.warn("the orbitals do not fit the POTCAR well (norm check above 20 %); do the two potentials describe "
                     "the same valence electrons? Compare the first SCF steps with a run from scratch")
    elif lost > 0.1:
        rep.warn("ENCUT cuts off a sizeable part of the CP2K orbitals; the guess will be poor")
    rep.next_steps = ["ISTART = 1", "ICHARG = 0"] + rep.next_steps
    if "encut" not in setup.source or encut != setup.encut:
        rep.next_steps.append(f"ENCUT = {encut:g}")
    if ispin == 2:
        rep.next_steps.append("ISPIN = 2")
    return rep


def _partial_waves(folder, system, rep):
    """(species of the POSCAR, partial waves of each), or None with a warning."""
    folder = Path(folder) if folder else None
    if folder is None or not (folder / "POSCAR").is_file():
        rep.warn("no VASP folder with a POSCAR, so the POTCAR could not be used. " + _POOR)
        return None
    blocks = vasp_files.read_poscar(folder / "POSCAR").blocks
    if (folder / "POTCAR").is_file():
        sets = read_partial_waves(folder / "POTCAR")
    else:
        # a finished run: its OUTCAR tells which potentials were used
        titles = vasp_files.read_titles(folder)
        found = potcar.collect(system, blocks, titles if len(titles) == len(blocks) else None) if _has_library(system) else None
        if found is None:
            rep.warn(f"there is no POTCAR in {folder.resolve()}, and PBE_PATH is not set in {config.config_path()}. " + _POOR)
            return None
        rep.fact("POTCAR", " ".join(p.name for p in found) + f" (from {found[0].path.parent.parent})")
        if len(titles) != len(blocks):
            rep.warn("the potentials were chosen by their number of electrons; if VASP used others, put its POTCAR into the folder")
        sets = [w for p in found for w in parse_partial_waves(p.read(), p.path)]
    if not sets:
        rep.warn("the POTCAR is not a PAW potential. " + _POOR)
        return None
    if [p.element for p in sets] != blocks:
        raise WaveBridgeError(f"the POTCAR is for {' '.join(p.element for p in sets)}, the POSCAR lists {' '.join(blocks)}")
    return blocks, sets


_POOR = ("It is needed to translate the orbitals near the nuclei; without it the guess is usually no better than "
         "starting from scratch")


def _has_library(system) -> bool:
    return potcar.library_for(system) is not None


def _provide_potcar(folder, system, names, rep) -> None:
    """Write a POTCAR into a VASP folder that has none."""
    folder = Path(folder)
    if (folder / "POTCAR").is_file():
        if names:
            raise WaveBridgeError(f"{folder / 'POTCAR'} already exists; --potcar only applies to a folder without one")
        return
    if not (folder / "POSCAR").is_file():
        return
    found = potcar.collect(system, vasp_files.read_poscar(folder / "POSCAR").blocks, names)
    if found:
        (folder / "POTCAR").write_text("".join(p.read() for p in found), encoding="utf-8")
        rep.fact("POTCAR", "written: " + " ".join(p.name for p in found) + f" (from {found[0].path.parent.parent})")


def _paw_transform(folder, geom, system, rep) -> PawTransform | None:
    """PAW data of the VASP run, or None with a warning."""
    got = _partial_waves(folder, system, rep)
    if got is None:
        return None
    order, sets = got
    by_element = dict(zip(order, sets))
    starts, missing = [], set()
    for kind in system.kinds:
        pot = find_gth(system.potential_files, kind)
        if pot is None:
            missing.add(kind.element)
        starts.append(fit_starts(kind.basis, pot, by_element[kind.element]))
    if missing:
        rep.warn(f"no GTH potential found for {', '.join(sorted(missing))}: a default fitting range was used. "
                 f"Set CP2K_DATA_DIR in {config.config_path()}")
    return PawTransform(geom, [by_element[e] for e in system.elements], [starts[k] for k in system.atom_kind])


def _target_kpoints(setup, ops, system, rep) -> np.ndarray:
    if setup.kpts is not None:
        return np.where(np.abs(setup.kpts) < 1e-12, 0.0, setup.kpts)
    if setup.mesh is not None:
        size, shift = setup.mesh
    else:
        m = _system_mesh(system)
        size, shift = m.size, m.shift
        rep.warn("no KPOINTS found; the k-mesh of the CP2K run is used")
    points = mesh_points(size, shift)
    if setup.isym == -1:
        return points
    if setup.isym == 0:
        ops = [IDENTITY]
    elif setup.ispin == 2:
        rep.warn("the irreducible k-points were derived from the structure alone; magnetic order can lower the "
                 "symmetry. If VASP lists other k-points, put its IBZKPT into the folder and repeat")
    kpts, _ = reduce_mesh(points, ops)
    if len(points) > 1:
        rep.warn(f"no IBZKPT found: {len(kpts)} irreducible k-points were generated here. "
                 "Check that VASP reports the same number and order")
    return kpts


def _carry(geom, system, cell, poscar, order, shift) -> PairGeometry:
    """Put the Gaussians on VASP's atoms and lattice."""
    metric_cell = cell / CP2K_BOHR
    old = geom.positions @ np.linalg.inv(geom.cell)
    new = poscar.frac[order]
    new = new - np.round(new - old - shift)  # stay in the same image as before
    return PairGeometry(metric_cell, new @ metric_cell, geom.atom_basis)


def _match_spin(src: Source, ispin: int, geom, rep) -> Source:
    have = len(src.coef)
    if have == ispin:
        return src
    if ispin == 2:
        rep.warn("CP2K ran without spin polarisation: both spin channels start equal, so VASP starts non-magnetic")
        return replace(src, coef=src.coef * 2, eig=src.eig * 2 if src.eig else None, occ=src.occ * 2,
                       classes=src.classes * 2 if src.classes else None)
    rep.warn("CP2K ran spin-polarised, ISPIN = 1 asks for an average: the magnetisation is lost")
    coef, occ = [], []
    for i, s in enumerate(geom.overlap(src.kpts)):
        p = sum((src.coef[x][i] * src.occ[x][i]) @ src.coef[x][i].conj().T for x in (0, 1)) / 2
        c, n = natural_orbitals(p, s)
        use = n > 1e-6
        coef.append(c[:, use])
        occ.append(np.clip(n[use], 0, 1))
    return replace(src, coef=[coef], eig=None, occ=[occ], classes=[sum(src.classes) / 2] if src.classes else None)


def _electrons(src: Source) -> float:
    per = 2.0 if len(src.coef) == 1 else 1.0
    return float(round(per * sum(np.average([o.sum() for o in os_], weights=src.weights) for os_ in src.occ), 3))


def _drop(src: Source, n: int) -> Source:
    if src.eig is None:
        raise WaveBridgeError("--drop-lowest needs orbital energies; a .kp file has none, print &MO_KP in CP2K instead")
    order = [[np.argsort(e, kind="stable")[n:] for e in es] for es in src.eig]
    take = lambda x: [[a[..., o] for a, o in zip(xs, os_)] for xs, os_ in zip(x, order)]
    return replace(src, coef=take(src.coef), eig=take(src.eig), occ=take(src.occ))


def _fermi(src: Source) -> float:
    if src.eig is None:
        return 0.0
    top = max(float(e[o > 1e-3].max()) for es, os_ in zip(src.eig, src.occ) for e, o in zip(es, os_) if (o > 1e-3).any())
    return top + 0.5


def _energies(src, s, i, n, nbands, occ, fermi) -> np.ndarray:
    """Energies in eV; placeholders keep filled states below empty ones."""
    out = np.empty(nbands)
    if src.eig is not None:
        out[:n] = src.eig[s][i][:n]
    else:
        out[:n] = np.where(occ[:n] > 0.5, fermi - 5.0, fermi + 5.0)
    start = max(fermi + 5.0, out[:n].max() + 1.0 if n else fermi)
    out[n:] = start + 0.1 * np.arange(nbands - n)
    return out


def _half(c, occupied, g_full, g_half) -> np.ndarray:
    """Orbitals that are real in space, on the half sphere of vasp_gam."""
    c = c.copy()
    for part in (occupied, ~occupied):  # filled and empty states must not mix
        x = c[:, part]
        minus = reorder(-g_full, x.conj(), g_full)
        if part.any() and np.abs(minus - x).max() > 1e-7:
            both = np.concatenate([(x + minus) / 2, (x - minus) / 2j], axis=1)
            gram = (both.conj().T @ both).real
            _, u = np.linalg.eigh(gram)
            c[:, part] = lowdin(both @ u[:, -x.shape[1] :])
    scale = np.where(np.any(g_half != 0, axis=1), np.sqrt(2), 1.0)[:, None]
    return reorder(g_full, c, g_half) * scale


# -- VASP -> CP2K --------------------------------------------------------------


def to_cp2k(wavecar, cp2k_input, output=None, cp2k_data=None, force=False, poscar=None, progress=None) -> Report:
    rep = Report(progress=progress or (lambda text: None))
    wavecar = Path(wavecar)
    if wavecar.is_dir():
        wavecar = wavecar / "WAVECAR"
    system = read_system(cp2k_input, cp2k_data)
    kpoint = system.kmesh is not None or system.klist is not None
    ext = ".kp" if kpoint else ".wfn"
    default = system.path.parent / (system.restart_name or f"{system.project}-RESTART{ext}")
    out_path = _output(Path(output) if output else default, force)

    with Wavecar(wavecar) as wav:
        cell = system.cell * CP2K_BOHR
        _check_cells(wav.cell, cell, rep, "the WAVECAR and the CP2K input")
        frac = system.positions @ np.linalg.inv(system.cell)
        shift = np.zeros(3)
        atoms = (frac, system.elements)
        poscar = Path(poscar) if poscar else wavecar.parent / "POSCAR"
        if poscar.is_file():
            pos = vasp_files.read_poscar(poscar)
            _, shift, dist = match_structure(system.elements, frac, pos.elements, pos.frac, cell)
            if np.abs((shift - np.round(shift)) @ cell).max() > 1e-3:
                rep.fact("origin shift", np.array2string(shift - np.round(shift), precision=4))
            atoms = (pos.frac, pos.elements)
            if dist > 0.01:
                rep.warn(f"atoms differ by up to {dist:.3f} Angstrom between POSCAR and CP2K input")
        else:
            rep.warn("no POSCAR next to the WAVECAR, so it was not checked that both runs use the same structure and origin")

        if wav.nspin == 2 and not system.uks:
            raise WaveBridgeError("the WAVECAR is spin-polarised (ISPIN = 2) but the CP2K input is not: add UKS to &DFT")
        nspin = 2 if system.uks else 1
        if nspin > wav.nspin:
            if system.multiplicity not in (0, 1):
                raise WaveBridgeError("the WAVECAR has no spin polarisation, but the CP2K input asks for "
                                      f"MULTIPLICITY {system.multiplicity}: run VASP with ISPIN = 2")
            rep.warn("VASP ran without spin polarisation: both spin channels start equal")

        geom = _calibrated(system, rep) if kpoint else _geometry(system)
        if kpoint:
            _write_kp(wav, system, geom, find_operations(wav.cell, *atoms), shift, nspin, out_path, rep)
        else:
            _write_gamma(wav, system, geom, shift, nspin, out_path, rep)

    rep.output = out_path
    name = os.path.relpath(out_path, system.path.parent)
    rep.next_steps = [f"&DFT       WFN_RESTART_FILE_NAME {name}", "&DFT/&SCF  SCF_GUESS RESTART"]
    return rep


def _calibrated(system, rep) -> PairGeometry:
    """Geometry with CP2K's choice of images, checked against an older file if needed."""
    if not gauge.is_ambiguous(system):
        return _geometry(system)
    folder = system.path.parent
    for path in sorted([*folder.glob("*.mokp"), *folder.glob("*.kp")], key=lambda p: -p.stat().st_mtime):
        try:
            if kind_of(path) == "mokp":
                m = read_mokp(path)
                if m.elements != system.elements:
                    continue
                geom, err = gauge.choose(system, lambda g, m=m: _mokp_error(g, m))
            else:
                _, geom, err = _read_kp(system, path)
        except (WaveBridgeError, ValueError):
            continue
        if err < 0.02:
            rep.fact("image choice", f"taken from {path.name}")
            return geom
    rep.warn("some atoms sit exactly at 1/2 of the cell, where rounding decides which image CP2K uses. The usual choice "
             "was taken. If the first SCF energy is far off, run CP2K once with MAX_SCF 1 and repeat this command "
             "with --force: it then learns the choice from the .kp file of that run")
    return _geometry(system)


def _bands_at(wav: Wavecar, spin, k, bands, shift):
    c = wav.coefficients(spin, k, bands)
    if np.any(shift):  # VASP's origin -> CP2K's origin
        c = c * np.exp(2j * np.pi * ((wav.g(k) + wav.kpts[k]) @ shift))[:, None]
    return c


def _core_fit(system, geom, wav, kpts, overlaps, rep):
    """The best available way from VASP's orbitals to CP2K's basis functions."""
    folder = Path(wav.path).parent
    prior, missing = atomic_prior(system, geom, system.potential_files)
    if missing:
        rep.warn(f"no GTH potential found for {', '.join(missing)}: the orbitals near these nuclei are less accurate. "
                 f"Set CP2K_DATA_DIR in {config.config_path()}")
    paw = _paw_transform(folder, geom, system, rep)
    if paw:
        need = 8 * len(wav.g(0)) * geom.nao
        if 2.5 * need < _memory():
            rep.fact("core regions", "translated with the partial waves of the POTCAR")
            return PawFit(paw, overlaps, prior)
        rep.warn(f"the accurate translation of the core regions would need {2.5 * need / 2**30:.0f} GB of memory; "
                 "a simpler one was used")
    rep.fact("core regions", "fitted from outside the cores")
    rcore = vasp_files.read_core_radii(folder, _vasp_order(wav, system))
    return CoreFit(geom, kpts, overlaps, core_radii(geom, system.elements, rcore), prior)


def _memory() -> float:
    """Free memory in bytes; unlimited if the system does not tell."""
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return float("inf")


def _vasp_order(wav, system):
    path = Path(wav.path).parent / "POSCAR"
    return vasp_files.read_poscar(path).blocks if path.is_file() else list(dict.fromkeys(system.elements))


def _check_electrons(system, nel, rep):
    want = system.nelectron
    if want is None:
        rep.warn("the number of valence electrons of the CP2K potentials is unknown (POTENTIAL file not found), so it was not compared")
    elif abs(want - nel) > 0.01:
        raise WaveBridgeError(
            f"VASP has {nel:g} valence electrons, the CP2K input expects {want}. Choose potentials with the same "
            "number of valence electrons in both codes (for example Li_sv with GTH-PBE-q3)."
        )


def _write_gamma(wav, system, geom, shift, nspin, path, rep):
    ik = next((i for i, k in enumerate(wav.kpts) if same_k(k, [0, 0, 0])), None)
    if ik is None:
        raise WaveBridgeError("the WAVECAR has no Gamma point, but the CP2K input is a Gamma-point run; add &KPOINTS there")
    if wav.nk > 1:
        rep.warn(f"the WAVECAR has {wav.nk} k-points, CP2K runs at Gamma only: just the Gamma orbitals are used")
    s = geom.overlap([[0, 0, 0]])[0]
    full = 2.0 if nspin == 1 else 1.0
    counts = _gamma_occupations(wav, system, ik, nspin)
    _check_electrons(system, sum(counts) * full, rep)
    spins, worst = [], 1.0
    fit = _core_fit(system, geom, wav, [[0, 0, 0]], [s], rep)
    for isp in range(nspin):
        rep.progress(f"spin {isp + 1} of {nspin}")
        source = min(isp, wav.nspin - 1)
        blk = wav.blocks[source][ik]
        nocc = counts[isp]
        nmo = min(nocc + system.added_mos, wav.nb, geom.nao)
        if nocc > wav.nb:
            raise WaveBridgeError(f"spin {isp + 1} needs {nocc} orbitals, the WAVECAR has {wav.nb} bands")
        if nmo == 0:
            spins.append(WfnSpin(np.zeros((geom.nao, 0)), np.zeros(0), np.zeros(0), 0, 1, 0))
            continue
        occ = np.zeros(nmo)
        occ[:nocc] = 1.0
        c = _bands_at(wav, source, ik, range(nmo), shift)
        coef, kept = fit(0, c, wav.kpts[ik], wav.g(ik))
        worst = min(worst, float(kept[:nocc].min()))
        coef = orthonormalise(coef, occ, s)
        # occupied and empty states are made real separately, so they do not mix
        parts = [real_orbitals(coef[:, a:b], blk.eig[a:b], s) for a, b in ((0, nocc), (nocc, nmo)) if b > a]
        coef = np.concatenate([p[0] for p in parts], axis=1)
        eig = np.concatenate([p[1] for p in parts]) / CP2K_HARTREE
        if system.added_mos:  # smearing: keep VASP's occupations
            occ = np.clip(blk.occ[:nmo], 0, 1)
            occ *= nocc / occ.sum()
        homo = int(np.flatnonzero(occ > 1e-10)[-1]) + 1
        partial = np.flatnonzero(occ < 1 - 1e-10)
        lfomo = int(partial[0]) + 1 if len(partial) else nmo + 1
        spins.append(WfnSpin(coef, eig, occ * full, homo, lfomo, round(nocc * full)))
    write_wfn(path, WfnFile(ShellLayout.from_basis(system.atom_basis), spins))
    rep.fact("target", "Gamma-point orbitals (.wfn)")
    rep.fact("orbitals", " + ".join(str(sp.coef.shape[1]) for sp in spins))
    _fit_quality(rep, worst)


def _gamma_occupations(wav, system, ik, nspin) -> list[int]:
    nel = [float(wav.blocks[min(s, wav.nspin - 1)][ik].occ.sum()) for s in range(nspin)]
    if nspin == 2 and system.multiplicity and system.nelectron is not None:
        n, m = system.nelectron, system.multiplicity
        want = [(n + m - 1) // 2, (n - m + 1) // 2]
        return want
    return [round(x) for x in nel]


def _fit_quality(rep, worst):
    rep.fact("fit", f"{100 * worst:.2f} % of the worst occupied orbital")
    if worst < 0.9:
        rep.warn("the Gaussian basis misses a sizeable part of the VASP orbitals; the guess may be poor")


def _write_kp(wav, system, geom, ops, shift, nspin, path, rep):
    size, mshift = infer_mesh(wav.kpts)
    if wav.nspin == 2:
        ops = _spin_safe(wav, ops, rep)
    mesh = Mesh(size, mshift)
    todo, weights = mesh.points[mesh.half], mesh.weights
    hits = map_kpoints(todo, wav.kpts, ops)
    if any(h is None for h in hits):
        raise WaveBridgeError(
            f"the {wav.nk} k-points in the WAVECAR do not add up to a regular "
            f"{'x'.join(map(str, size))} mesh; use the WAVECAR of the SCF run, not of a band structure"
        )
    cp2k_mesh = _system_mesh(system)
    same = cp2k_mesh.size == size and all(same_k(k, k2) for k, k2 in [(np.array(mshift), _first(cp2k_mesh, mshift))])
    if not same:
        rep.warn(f"VASP used a {'x'.join(map(str, size))} mesh, CP2K uses {'x'.join(map(str, cp2k_mesh.size))}; "
                 "the density still carries over")
    full = 2.0 if nspin == 1 else 1.0
    s = geom.overlap(todo)
    density, worst, total = [], 1.0, 0.0
    fit = _core_fit(system, geom, wav, todo, s, rep)
    for isp in range(wav.nspin):
        cache, per_k = {}, []
        for ik, (k, sk, w, (i, op, rev)) in enumerate(zip(todo, s, weights, hits)):
            rep.progress(f"k-point {isp * len(todo) + ik + 1} of {wav.nspin * len(todo)}")
            occ_all = wav.blocks[isp][i].occ
            use = np.flatnonzero(occ_all > 1e-6)
            occ = np.clip(occ_all[use], 0, None)
            total += w * occ.sum() * (2.0 if wav.nspin == 1 else 1.0)
            if i not in cache:
                cache = {i: wav.coefficients(isp, i, use)}
            g_out = g_vectors(k, wav.cell, wav.encut)
            c = transform(cache[i], wav.g(i), wav.kpts[i], op, rev, k, g_out)
            if np.any(shift):
                c = c * np.exp(2j * np.pi * ((g_out + k) @ shift))[:, None]
            coef, kept = fit(ik, c, k, g_out)
            worst = min(worst, float(kept[occ > 1e-3].min()))
            coef = orthonormalise(coef, occ, sk)
            per_k.append(geom.pack(full * (coef * occ) @ coef.conj().T))
        density.append(mesh.to_classes(mesh.unfold(np.array(per_k))))
    _check_electrons(system, round(total, 3), rep)
    if nspin > wav.nspin:
        density = density * 2
    rep.progress(f"writing {path.name}")
    cells = geom.kp_images()
    write_kp(path, ShellLayout.from_basis(system.atom_basis), cells,
             lambda isp, ic: geom.kp_matrix(cells[ic], density[isp], mesh), nspin)
    rep.fact("target", "k-point density matrix (.kp)")
    rep.fact("VASP k-points", f"{wav.nk} stored, {mesh.count} in the full mesh")
    rep.fact("symmetry operations", len(ops))
    rep.fact("image cells", len(cells))
    _fit_quality(rep, worst)


def _first(mesh: KPointMesh, shift):
    """The point of `mesh` closest to `shift`, to compare two meshes."""
    pts = mesh.points()
    d = pts - np.asarray(shift)
    d -= np.round(d)
    return pts[np.argmin(np.linalg.norm(d, axis=1))]


def _spin_safe(wav: Wavecar, ops, rep):
    """Keep the operations that leave both spin densities unchanged.

    The structure alone does not know about magnetic order, so each operation
    is tried on the occupied orbitals at a k-point that it maps to itself.
    """
    tests = sorted(range(wav.nk), key=lambda k: float(np.linalg.norm(wav.kpts[k])))
    cache = {}
    good, unknown = [], 0
    for op in ops:
        ik = next((k for k in tests if same_k(op.k(wav.kpts[k]), wav.kpts[k])), None)
        if ik is None:
            unknown += 1
            continue
        ok = True
        for isp in (0, 1):
            if (isp, ik) not in cache:
                occ = wav.blocks[isp][ik].occ > 0.5
                cache[isp, ik] = np.linalg.qr(wav.coefficients(isp, ik, np.flatnonzero(occ)))[0]
            q = cache[isp, ik]
            r = transform(q, wav.g(ik), wav.kpts[ik], op, False, wav.kpts[ik], wav.g(ik))
            overlap = np.linalg.norm(q.conj().T @ r) ** 2 / max(q.shape[1], 1)
            ok &= overlap > 1 - 1e-2 / max(q.shape[1], 1) ** 0.5
        if ok:
            good.append(op)
    if unknown:
        rep.warn(f"{unknown} symmetry operations could not be checked against the magnetic order and were not used")
    return good or [IDENTITY]
