"""STEP (ISO 10303-21, schema AUTOMOTIVE_DESIGN, AP214) output of a closed triangle surface as a faceted B-rep.

What is written: one ``FACETED_BREP`` per body (edge-connected shell), its faces planar ``FACE_SURFACE`` s on a
``PLANE``, bounded by ``POLY_LOOP`` s. Edge-connected triangles on one plane are merged into one face (outer loop and
inner loops for holes), so the flat faces of a part — cut planes, voxel faces, the ends of a bore — become single
faces; a curved surface stays one face per triangle. CAD systems import the file as a solid (volume, mass,
sections, Boolean operations) but not as editable smooth surfaces: there is no surface fit (NURBS patches over a
quad layout need a reverse-engineering tool). Checks: docs/olcumler/step_cikti_onkayit.md (ST0-ST9), including an
independent read with OpenCASCADE (gmsh) in a separate interpreter.

Refused (ValueError): a surface that is not closed and manifold (open, non-manifold or misoriented edges,
non-manifold vertices), a shell of zero or negative volume (an inner cavity, or inward triangles: a cavity needs
``BREP_WITH_VOIDS``, not written), degenerate triangles, non-finite coordinates, a length unit outside m / cm /
mm / um / km. Vertices with exactly equal coordinates are merged first (the voxel surfaces of
:func:`toporlogy.post.export.voxel_surface` repeat them); nothing is moved.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from toporlogy.post.mesh import components, edge_report, enclosed_volume

__all__ = ["write_step", "STEP_UNITS"]

STEP_UNITS = {"m": "$", "cm": ".CENTI.", "mm": ".MILLI.", "um": ".MICRO.", "km": ".KILO."}
_NORMAL_TOL = 1e-9          # |n - n_seed| for a triangle to join a planar face
_PLANE_TOL = 1e-9           # distance to the seed plane, relative to the bounding-box diagonal


def _real(x: float) -> str:
    """A STEP REAL: shortest round-trip repr with a decimal point ("1.", "2.5E-07")."""
    s = repr(float(x)).upper()
    if "." not in s:
        s = s.replace("E", ".E") if "E" in s else s + "."
    return s


def _text(s: str) -> str:
    return "'" + str(s).replace("'", "''").encode("ascii", "replace").decode("ascii") + "'"


def _prepare(V: Any, F: Any) -> tuple[np.ndarray, np.ndarray, float]:
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    if V.ndim != 2 or V.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3 or len(F) == 0:
        raise ValueError("write_step needs V (n, 3) and a non-empty F (m, 3)")
    if not np.isfinite(V).all():
        raise ValueError("write_step: non-finite vertex coordinates")
    Vu, inv = np.unique(V, axis=0, return_inverse=True)
    F = inv.ravel()[F]
    used = np.unique(F)
    if len(used) != len(Vu):
        new = -np.ones(len(Vu), np.int64)
        new[used] = np.arange(len(used))
        Vu, F = Vu[used], new[F]
    diag = float(np.linalg.norm(Vu.max(0) - Vu.min(0)))
    rep = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])
    a2 = np.linalg.norm(np.cross(Vu[F[:, 1]] - Vu[F[:, 0]], Vu[F[:, 2]] - Vu[F[:, 0]]), axis=1)
    bad = rep | (a2 <= (1e-12 * diag) ** 2)
    if bad.any():
        raise ValueError(f"write_step: {int(bad.sum())} degenerate triangle(s) (repeated vertex or zero area); "
                         "clean the surface first")
    er = edge_report(F, len(Vu))
    if er["open"] or er["non_manifold"] or er["misoriented"] or er["non_manifold_vertices"]:
        raise ValueError(f"write_step needs a closed manifold surface: open {er['open']}, non-manifold "
                         f"{er['non_manifold']}, misoriented {er['misoriented']}, non-manifold vertices "
                         f"{er['non_manifold_vertices']} (after merging equal vertices); STL / PLY / OBJ write it")
    return Vu, F, diag


def _planar_faces(V: np.ndarray, F: np.ndarray, diag: float) -> list[tuple[np.ndarray, list[list[int]]]]:
    """[(unit normal, [outer loop, inner loops...])] covering all triangles of one closed shell (``F``)."""
    m = len(F)
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    d = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    owner = np.tile(np.arange(m), 3)
    across = {}                                            # directed edge (a, b) -> triangle that owns (b, a)
    for (a, b), f in zip(d.tolist(), owner.tolist(), strict=True):
        across[(b, a)] = f
    region = -np.ones(m, np.int64)
    out: list[tuple[np.ndarray, list[list[int]]]] = []
    tol_d = _PLANE_TOL * diag
    for seed in range(m):
        if region[seed] >= 0:
            continue
        rid = len(out)
        n0 = nrm[seed]
        c0 = float(n0 @ V[F[seed, 0]])
        region[seed] = rid
        members, stack = [seed], [seed]
        while stack:
            f = stack.pop()
            for k in range(3):
                g = across[(int(F[f, k]), int(F[f, (k + 1) % 3]))]
                if region[g] >= 0 or np.abs(nrm[g] - n0).max() > _NORMAL_TOL:
                    continue
                if np.abs(V[F[g]] @ n0 - c0).max() > tol_d:
                    continue
                region[g] = rid
                members.append(g)
                stack.append(g)
        loops = _loops(V, F[members], n0) if len(members) > 1 else None
        if loops is None:                                  # a single triangle, or a region whose boundary pinches
            out.extend((nrm[f], [F[f].tolist()]) for f in members)
        else:
            out.append((n0, loops))
    return out


def _loops(V: np.ndarray, Fr: np.ndarray, n0: np.ndarray) -> list[list[int]] | None:
    """Boundary loops of a planar triangle region, outer first; None if a vertex has two outgoing boundary edges
    or the loops do not consist of exactly one counter-clockwise (outer) loop with clockwise holes."""
    d = np.concatenate([Fr[:, [0, 1]], Fr[:, [1, 2]], Fr[:, [2, 0]]]).tolist()
    inner = set(map(tuple, d))
    nxt: dict[int, int] = {}
    for a, b in d:
        if (b, a) in inner:
            continue
        if a in nxt:
            return None
        nxt[a] = b
    loops, area = [], []
    while nxt:
        start, cur = next(iter(nxt.items()))
        loop = [start]
        del nxt[start]
        while cur != start:
            loop.append(cur)
            if cur not in nxt:
                return None
            cur = nxt.pop(cur)
        P = V[loop]
        area.append(float(0.5 * n0 @ np.cross(P, np.roll(P, -1, axis=0)).sum(0)))
        loops.append(loop)
    pos = [i for i, a in enumerate(area) if a > 0]
    total = 0.5 * float(np.linalg.norm(np.cross(V[Fr[:, 1]] - V[Fr[:, 0]], V[Fr[:, 2]] - V[Fr[:, 0]]), axis=1).sum())
    if len(pos) != 1 or abs(sum(area) - total) > 1e-9 * total:
        return None
    return [loops[pos[0]]] + [lp for i, lp in enumerate(loops) if i != pos[0]]


def write_step(path: str | Path, V: Any, F: Any, length_unit: str = "mm", name: str | None = None) -> str:
    """Write the closed surface (V, F) (outward triangles, coordinates in ``length_unit``) as a faceted B-rep STEP
    file (module notes). Returns the path."""
    if length_unit not in STEP_UNITS:
        raise ValueError(f"write_step: length_unit one of {sorted(STEP_UNITS)}, got {length_unit!r}")
    path = Path(path)
    Vu, Fu, diag = _prepare(V, F)
    n_shell, lab = components(Fu, len(Vu))
    shells = []
    for c in range(n_shell):
        Fc = Fu[lab == c]
        vol = enclosed_volume(Vu, Fc)
        if not vol > 0:
            raise ValueError(f"write_step: shell {c} has volume {vol:.6g} <= 0 (an inner cavity or inward "
                             "triangles); a faceted B-rep with voids is not written")
        shells.append(Fc)
    name = path.stem if name is None else name
    lines: list[str] = []

    def add(text: str) -> int:
        lines.append(text)
        return len(lines)

    ctx = add("APPLICATION_CONTEXT('automotive design')")
    add(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{ctx})")
    pctx = add(f"PRODUCT_CONTEXT('',#{ctx},'mechanical')")
    prod = add(f"PRODUCT({_text(name)},{_text(name)},'',(#{pctx}))")
    add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{prod}))")
    pdf = add(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
    pdc = add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{ctx},'design')")
    pd = add(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdc})")
    pds = add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
    lu = add(f"(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT({STEP_UNITS[length_unit]},.METRE.))")
    au = add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
    su = add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
    unc = add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({_real(max(1e-7 * diag, 1e-12))}),#{lu},"
              "'distance_accuracy_value','confusion accuracy')")
    gctx = add(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))"
               f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{lu},#{au},#{su}))REPRESENTATION_CONTEXT('',''))")
    o = add("CARTESIAN_POINT('',(0.,0.,0.))")
    ez = add("DIRECTION('',(0.,0.,1.))")
    ex = add("DIRECTION('',(1.,0.,0.))")
    axis = add(f"AXIS2_PLACEMENT_3D('',#{o},#{ez},#{ex})")
    first_pt = len(lines) + 1
    for p in Vu:
        add(f"CARTESIAN_POINT('',({_real(p[0])},{_real(p[1])},{_real(p[2])}))")
    directions: dict[tuple[float, float, float], int] = {}
    breps = []
    for Fc in shells:
        faces = []
        for n, loops in _planar_faces(Vu, Fc, diag):
            key = (float(n[0]), float(n[1]), float(n[2]))
            if key not in directions:
                directions[key] = add(f"DIRECTION('',({_real(key[0])},{_real(key[1])},{_real(key[2])}))")
            ax = add(f"AXIS2_PLACEMENT_3D('',#{first_pt + loops[0][0]},#{directions[key]},$)")
            pl = add(f"PLANE('',#{ax})")
            bounds = []
            for i, lp in enumerate(loops):
                pts = ",".join(f"#{first_pt + v}" for v in lp)
                poly = add(f"POLY_LOOP('',({pts}))")
                bounds.append(add(f"{'FACE_OUTER_BOUND' if i == 0 else 'FACE_BOUND'}('',#{poly},.T.)"))
            faces.append(add(f"FACE_SURFACE('',({','.join(f'#{b}' for b in bounds)}),#{pl},.T.)"))
        sh = add(f"CLOSED_SHELL('',({','.join(f'#{f}' for f in faces)}))")
        breps.append(add(f"FACETED_BREP('',#{sh})"))
    rep = add(f"FACETED_BREP_SHAPE_REPRESENTATION({_text(name)},({','.join(f'#{b}' for b in breps)},#{axis}),"
              f"#{gctx})")
    add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")
    head = ("ISO-10303-21;\nHEADER;\n"
            "FILE_DESCRIPTION(('toporlogy faceted B-rep'),'2;1');\n"
            f"FILE_NAME({_text(path.name)},'',(''),(''),'toporlogy','toporlogy','');\n"
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(head)
        fh.writelines(f"#{i}={t};\n" for i, t in enumerate(lines, start=1))
        fh.write("ENDSEC;\nEND-ISO-10303-21;\n")
    return str(path)

