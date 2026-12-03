"""ASM Z13 slice: frictionless node-to-node contact by the primal-dual active-set method (preregistration
docs/foundations/prereg/ASM_Z13_contact.md; check IDs ZC01–ZC06)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import scipy.linalg as sla
from scipy.optimize import nnls

from toporlogy.core.linear_elastic import isotropic_plane_strain, isotropic_stiffness
from toporlogy.fem.mesh.contact import ContactNotConverged, gap_operator, node_pairs, solve_contact
from toporlogy.fem.mesh.interface import split_mesh
from toporlogy.fem.mesh.mesh import box, rectangle
from toporlogy.fem.mesh.problem import Dirichlet, ElasticProblem

E, NU = 70e9, 0.3
P0 = 1e6


def dofs_of(nodes, comps, ncomp):
    nodes = np.atleast_1d(np.asarray(nodes, np.int64))
    return np.concatenate([ncomp * nodes + c for c in comps])


def nearest(mesh, x):
    return int(np.argmin(np.linalg.norm(mesh.points - np.asarray(x, float), axis=1)))


def stacked_blocks(element: str):
    """Two blocks [0, 1] x [0, 1] and [0, 1] x [1, 2] (2-D) or [0,1]^2 x [0, 1] and x [1, 2] (3-D), split at the
    interface; returns split mesh, problem, pairs."""
    if element == "H8":
        sm = split_mesh(box(2, 2, 4, 1.0, 1.0, 2.0, "H8"), 2, 1.0)
        D = isotropic_stiffness(E, NU)
    else:
        sm = split_mesh(rectangle(4, 4, 1.0, 2.0, element), 1, 1.0)
        D = isotropic_plane_strain(E, NU)
    return sm, ElasticProblem(sm.mesh, D), node_pairs(sm)


def beam_on_block(element: str, shift=(0.0, 0.0)):
    """Foundation [0, 2] x [0, 0.5] under a beam [0, 2] x [0.5, 0.7] (2-D) or the 3-D extrusion over y in [0, 0.5];
    pressure P0 on the top for x <= 1, upward traction 0.3 P0 for x >= 1.5; bottom fixed (or moved rigidly by
    ``shift``), the beam held against rigid sliding."""
    if element == "H8":
        sm = split_mesh(box(8, 2, 7, 2.0, 0.5, 0.7, "H8"), 2, 0.5)
        D, dim = isotropic_stiffness(E, NU), 3
    else:
        sm = split_mesh(rectangle(16, 7, 2.0, 0.7, element), 1, 0.5)
        D, dim = isotropic_plane_strain(E, NU), 2
    mesh = sm.mesh
    prob = ElasticProblem(mesh, D)
    up = dim - 1
    top = 0.7
    f = prob.pressure(mesh.facets_where(lambda X: (X[:, up] > top - 1e-12) & (X[:, 0] < 1.0 + 1e-12)), P0)
    t = np.zeros(dim)
    t[up] = 0.3 * P0
    f = f + prob.traction(mesh.facets_where(lambda X: (X[:, up] > top - 1e-12) & (X[:, 0] > 1.5 - 1e-12)), t)
    s = np.zeros(dim)
    s[0], s[up] = shift
    bottom = mesh.nodes_where(lambda X: X[:, up] < 1e-12)
    pairs_bc = [(dofs_of(bottom, [c], dim), s[c]) for c in range(dim)]
    if dim == 2:
        pairs_bc.append((dofs_of(nearest(mesh, (0.0, top)), [0], 2), s[0]))
    else:
        pairs_bc.append((dofs_of(nearest(mesh, (0.0, 0.0, top)), [0, 1], 3), [s[0], s[1]]))
        pairs_bc.append((dofs_of(nearest(mesh, (2.0, 0.0, top)), [1], 3), s[1]))
    return sm, prob, node_pairs(sm), f, Dirichlet(pairs_bc)


def dual_nnls(prob, f, bc, pairs):
    """Independent solution: the dual LCP min 1/2 l S l + q l, l >= 0 solved by Lawson-Hanson NNLS."""
    c = bc.dofs
    free = np.setdiff1d(prob.active, c)
    K = prob.K.toarray()
    G = gap_operator(pairs, prob.ndof, prob.ncomp).toarray()
    Uc = bc.values[:, 0]
    cf = sla.cho_factor(K[np.ix_(free, free)])
    rhs = f[free] - K[np.ix_(free, c)] @ Uc
    Gf = G[:, free]
    S = Gf @ sla.cho_solve(cf, Gf.T)
    q = Gf @ sla.cho_solve(cf, rhs) + G[:, c] @ Uc
    L = np.linalg.cholesky(S)
    lam, _ = nnls(L.T, -np.linalg.solve(L, q), maxiter=50 * len(q))
    u = np.zeros(prob.ndof)
    u[c] = Uc
    u[free] = sla.cho_solve(cf, rhs + Gf.T @ lam)
    return u, lam


# --------------------------------------------------------------------------------------------------------- ZC01
@pytest.mark.parametrize("element", ["Q4", "Q9", "H8"])
def test_ZC01_patch_test_uniform_pressure(element):
    sm, prob, pairs = stacked_blocks(element)
    mesh = sm.mesh
    dim = mesh.dim
    up = dim - 1
    f = prob.pressure(mesh.facets_where(lambda X: X[:, up] > 2.0 - 1e-12), P0)
    bcs = [(dofs_of(mesh.nodes_where(lambda X: X[:, up] < 1e-12), [up], dim), 0.0),
           (dofs_of(mesh.nodes_where(lambda X: X[:, 0] < 1e-12), [0], dim), 0.0)]
    if dim == 3:
        bcs.append((dofs_of(mesh.nodes_where(lambda X: X[:, 1] < 1e-12), [1], dim), 0.0))
    r = solve_contact(prob, f, Dirichlet(bcs), pairs)
    X = mesh.points
    if dim == 2:
        ex, ey = P0 * NU * (1 + NU) / E, -P0 * (1 - NU * NU) / E
        ue = np.column_stack([ex * X[:, 0], ey * X[:, 1]])
    else:
        ue = np.column_stack([NU * P0 / E * X[:, 0], NU * P0 / E * X[:, 1], -P0 / E * X[:, 2]])
    scale = float(np.abs(ue).max())
    e_p = float(np.abs(r.force / pairs.weight / P0 - 1.0).max())
    e_u = float(np.abs(r.u.reshape(-1, dim) - ue).max()) / scale
    e_g = float(np.abs(r.gap).max()) / scale
    print(f"\nZC01 {element}: {len(pairs.minus)} pairs, active {int(r.active.sum())}, solves {r.iterations}; nodal "
          f"pressure error {e_p:.1e}; displacement vs exact uniaxial {e_u:.1e}; max |gap|/|u| {e_g:.1e}")
    assert np.all(r.active) and e_p <= 1e-10 and e_u <= 1e-10 and e_g <= 1e-12


# --------------------------------------------------------------------------------------------------------- ZC02
def test_ZC02_lift_off_rigid_motion():
    sm, prob, pairs = stacked_blocks("Q9")
    mesh = sm.mesh
    d = 1e-4
    top = mesh.nodes_where(lambda X: X[:, 1] > 2.0 - 1e-12)
    bc = Dirichlet([(dofs_of(mesh.nodes_where(lambda X: X[:, 1] < 1e-12), [1], 2), 0.0),
                    (dofs_of(mesh.nodes_where(lambda X: X[:, 0] < 1e-12), [0], 2), 0.0),
                    (dofs_of(top, [1], 2), d)])
    r = solve_contact(prob, np.zeros(prob.ndof), bc, pairs)
    U = r.u.reshape(-1, 2)
    upper = np.unique(mesh.cells[mesh.cell_points().mean(axis=1)[:, 1] > 1.0])
    lower = np.setdiff1d(np.arange(mesh.n_nodes), upper)
    e_gap = float(np.abs(r.gap / d - 1.0).max())
    e_up = max(float(np.abs(U[upper, 1] / d - 1.0).max()), float(np.abs(U[upper, 0]).max()) / d)
    e_lo = float(np.abs(U[lower]).max()) / d
    print(f"\nZC02 lift-off: active {int(r.active.sum())}, solves {r.iterations}; gap/d - 1 {e_gap:.1e}; upper block "
          f"rigid {e_up:.1e}; lower block |u|/d {e_lo:.1e}")
    assert not np.any(r.active) and np.all(r.force == 0.0) and e_gap <= 1e-12 and e_up <= 1e-12 and e_lo <= 1e-14


# --------------------------------------------------------------------------------------------------------- ZC03
@pytest.mark.xfail(strict=True, reason="ASM_Z13 run 1 (test design): the dual NNLS reference needs K_ff^-1, but the "
                   "beam held only by contact floats vertically and rotates without it, so K_ff is singular (Cholesky "
                   "fails in 3-D, returns a meaningless inverse in 2-D); post hoc ZC03b (KKT certificate)")
@pytest.mark.parametrize("element", ["Q4", "Q9", "H8"])
def test_ZC03_partial_contact_against_dual_nnls(element):
    sm, prob, pairs, f, bc = beam_on_block(element)
    r = solve_contact(prob, f, bc, pairs)
    u_ref, lam_ref = dual_nnls(prob, f, bc, pairs)
    lmax = float(r.force.max())
    umax = float(np.abs(r.u).max())
    e_l = float(np.abs(r.force - lam_ref).max()) / lmax
    e_u = float(np.abs(r.u - u_ref).max()) / umax
    up = sm.mesh.dim - 1
    Fy = float(f[up::sm.mesh.dim].sum())
    e_eq = abs(r.force.sum() + Fy) / abs(Fy)
    ia = r.active
    e_ga = float(np.abs(r.gap[ia]).max()) / umax
    g_min = float(r.gap[~ia].min()) / umax if np.any(~ia) else 0.0
    l_min = float(r.force[ia].min()) / lmax
    print(f"\nZC03 {element}: {len(ia)} pairs, {int(ia.sum())} closed, {int((~ia).sum())} open, solves {r.iterations}; "
          f"vs dual NNLS: force {e_l:.1e}, u {e_u:.1e}; equilibrium {e_eq:.1e}; |g| closed {e_ga:.1e}; min g open "
          f"{g_min:.1e}; min force closed {l_min:.1e}")
    assert int(ia.sum()) >= 2 and int((~ia).sum()) >= 2
    assert e_l <= 1e-8 and e_u <= 1e-8 and e_eq <= 1e-10 and e_ga <= 1e-12 and g_min >= 0.0 and l_min >= -1e-12


@pytest.mark.parametrize("element", ["Q4", "Q9", "H8"])
def test_ZC03b_posthoc_partial_contact_kkt_certificate(element):
    """Post hoc (ASM_Z13 run 1): the problem is a convex QP (K positive semidefinite, linear constraints), so the KKT
    conditions, evaluated here with a gap operator built by the test from the pair coordinates, are sufficient for
    a minimiser: stationarity on the free DOFs, prescribed values, g >= 0, lambda >= 0, lambda g = 0. ZC03's other
    clauses (open and closed pairs, equilibrium) are kept."""
    sm, prob, pairs, f, bc = beam_on_block(element)
    r = solve_contact(prob, f, bc, pairs)
    dim = sm.mesh.dim
    m = len(pairs.minus)
    G = np.zeros((m, prob.ndof))
    for i, (a, b) in enumerate(zip(pairs.minus, pairs.plus, strict=True)):
        assert np.allclose(sm.mesh.points[a], sm.mesh.points[b], rtol=0, atol=1e-12)
        G[i, dim * b:dim * b + dim] = pairs.normal
        G[i, dim * a:dim * a + dim] = -pairs.normal
    res = prob.K @ r.u - f - G.T @ r.force
    free = np.setdiff1d(prob.active, bc.dofs)
    fscale = max(float(np.abs(f).max()), float(r.force.max()))
    umax = float(np.abs(r.u).max())
    g = G @ r.u
    e_st = float(np.abs(res[free]).max()) / fscale
    e_bc = float(np.abs(r.u[bc.dofs] - bc.values[:, 0]).max())
    g_min = float(g.min()) / umax
    l_min = float(r.force.min()) / float(r.force.max())
    comp = float(np.abs(r.force * g).max()) / (float(r.force.max()) * umax)
    up = dim - 1
    Fy = float(f[up::dim].sum())
    e_eq = abs(r.force.sum() + Fy) / abs(Fy)
    n_closed = int(r.active.sum())
    print(f"\nZC03b {element}: {m} pairs, {n_closed} closed, {m - n_closed} open, solves {r.iterations}; stationarity "
          f"{e_st:.1e}; prescribed {e_bc:.1e}; min g {g_min:.1e}; min lambda {l_min:.1e}; |lambda g| {comp:.1e}; "
          f"equilibrium {e_eq:.1e}")
    assert n_closed >= 2 and m - n_closed >= 2 and e_eq <= 1e-10
    assert e_st <= 1e-10 and e_bc == 0.0 and g_min >= -1e-12 and l_min >= -1e-12 and comp <= 1e-12


# --------------------------------------------------------------------------------------------------------- ZC04
def test_ZC04_rigid_translation_invariance():
    a, b = 1e-5, -2e-5
    _, prob, pairs, f, bc = beam_on_block("Q9")
    r0 = solve_contact(prob, f, bc, pairs)
    _, prob1, pairs1, f1, bc1 = beam_on_block("Q9", shift=(a, b))
    r1 = solve_contact(prob1, f1, bc1, pairs1)
    e_l = float(np.abs(r1.force - r0.force).max()) / float(r0.force.max())
    e_u = float(np.abs(r1.u.reshape(-1, 2) - r0.u.reshape(-1, 2) - [a, b]).max()) / float(np.abs(r0.u).max())
    print(f"\nZC04 rigid translation ({a}, {b}): same active set {bool(np.array_equal(r0.active, r1.active))}; force "
          f"change {e_l:.1e}; displacement minus translation {e_u:.1e}")
    assert np.array_equal(r0.active, r1.active) and e_l <= 1e-10 and e_u <= 1e-10


# --------------------------------------------------------------------------------------------------------- ZC05
def test_ZC05_open_pairs_carry_no_force_and_closed_pairs_balance_reactions():
    sm, prob, pairs, f, bc = beam_on_block("Q9")
    r = solve_contact(prob, f, bc, pairs)
    mesh = sm.mesh
    lower = np.unique(mesh.cells[mesh.cell_points().mean(axis=1)[:, 1] < 0.5])
    Ku = prob.K @ r.u
    fl = np.zeros(prob.ndof)
    fl[1::2][pairs.minus] = -r.force                              # contact force on the lower (minus) nodes
    res_lower = np.abs((Ku - fl - r.reactions).reshape(-1, 2)[lower]).max() / float(r.force.max())
    open_force = float(np.abs(r.force[~r.active]).max()) if np.any(~r.active) else 0.0
    print(f"\nZC05 foundation equilibrium with the contact forces {res_lower:.1e}; force on open pairs {open_force}")
    assert res_lower <= 1e-10 and open_force == 0.0


# --------------------------------------------------------------------------------------------------------- ZC06
def test_ZC06_refusals_and_iteration_limit():
    sm, prob, pairs, f, bc = beam_on_block("Q9")
    with pytest.raises(ContactNotConverged):
        solve_contact(prob, f, bc, pairs, max_iter=1)
    with pytest.raises(ValueError):
        solve_contact(prob, f, bc, pairs, gap0=np.zeros(len(pairs.minus) + 1))
    with pytest.raises(ValueError):
        solve_contact(prob, f, bc, pairs, max_iter=0)
    with pytest.raises(ValueError):
        solve_contact(prob, f[:-1], bc, pairs)
    with pytest.raises(ValueError):
        solve_contact(prob, f, Dirichlet([(bc.dofs, 0.0)], n_cases=2), pairs)
    pts = sm.mesh.points.copy()
    pts[sm.plus_faces[0, 0], 0] += 1e-3
    bad = dataclasses.replace(sm, mesh=dataclasses.replace(sm.mesh, points=pts))
    with pytest.raises(ValueError):
        node_pairs(bad)
