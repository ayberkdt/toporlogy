"""ASM Z13b: 2-D node-to-node Coulomb friction by the primal-dual active set with stick/slip sets (preregistration
docs/foundations/prereg/ASM_Z13b_friction.md; check IDs ZF01–ZF06)."""
from __future__ import annotations

import numpy as np
import pytest

from toporlogy.core.linear_elastic import isotropic_plane_strain, isotropic_stiffness
from toporlogy.fem.mesh.contact import (OPEN, SLIP_NEG, SLIP_POS, STICK, node_pairs, solve_contact, solve_friction,
                                        tangent_operator)
from toporlogy.fem.mesh.interface import split_mesh
from toporlogy.fem.mesh.mesh import box, rectangle
from toporlogy.fem.mesh.problem import Dirichlet, ElasticProblem

E, NU = 70e9, 0.3
P0 = 1e6


def dofs_of(nodes, comps):
    nodes = np.atleast_1d(np.asarray(nodes, np.int64))
    return np.concatenate([2 * nodes + c for c in comps])


def nearest(mesh, x):
    return int(np.argmin(np.linalg.norm(mesh.points - np.asarray(x, float), axis=1)))


def blocks(element: str):
    sm = split_mesh(rectangle(4, 4, 1.0, 2.0, element), 1, 1.0)
    return sm, ElasticProblem(sm.mesh, isotropic_plane_strain(E, NU)), node_pairs(sm)


# --------------------------------------------------------------------------------------------------------- ZF01
@pytest.mark.parametrize("element", ["Q4", "Q9"])
def test_ZF01_large_friction_sticks_and_equals_the_unsplit_body(element):
    sm, prob, pairs = blocks(element)
    mesh = sm.mesh

    def loads(p, m):
        top = m.facets_where(lambda X: X[:, 1] > 2.0 - 1e-12)
        return p.pressure(top, P0) + p.traction(top, np.array([0.05 * P0, 0.0]))

    bc = Dirichlet([(dofs_of(mesh.nodes_where(lambda X: X[:, 1] < 1e-12), [0, 1]), 0.0)])
    r = solve_friction(prob, loads(prob, mesh), bc, pairs, mu=100.0)
    ref_mesh = rectangle(4, 4, 1.0, 2.0, element)
    ref = ElasticProblem(ref_mesh, isotropic_plane_strain(E, NU))
    s = ref.solve(loads(ref, ref_mesh), Dirichlet([(dofs_of(ref_mesh.nodes_where(lambda X: X[:, 1] < 1e-12),
                                                            [0, 1]), 0.0)]))
    uref = s.u[:, 0].reshape(-1, 2)
    idx = np.array([nearest(ref_mesh, x) for x in mesh.points])
    err = float(np.abs(r.u.reshape(-1, 2) - uref[idx]).max() / np.abs(uref).max())
    ratio = float((np.abs(r.friction) / (r.normal * 100.0)).max())
    print(f"\nZF01 {element}: status all STICK {bool(np.all(r.status == STICK))}; |u - u_unsplit| / max|u| {err:.1e}; "
          f"max |lambda_t| / (mu lambda_n) {ratio:.2e}; min lambda_n {r.normal.min():.3e} N; solves {r.iterations}")
    assert np.all(r.status == STICK) and err <= 1e-10 and np.all(r.normal > 0.0)


# --------------------------------------------------------------------------------------------------------- ZF02
def full_slip(element: str, shift=(0.0, 0.0)):
    sm, prob, pairs = blocks(element)
    mesh = sm.mesh
    bottom = mesh.nodes_where(lambda X: X[:, 1] < 1e-12)
    top = mesh.nodes_where(lambda X: X[:, 1] > 2.0 - 1e-12)
    sx, sy = shift
    f = np.zeros(prob.ndof)
    out = []
    u_prev = None
    for ux in (0.0, 1e-4):
        bc = Dirichlet([(dofs_of(bottom, [0]), sx), (dofs_of(bottom, [1]), sy), (dofs_of(top, [0]), sx + ux),
                        (dofs_of(top, [1]), sy - 1e-5)])
        r = solve_friction(prob, f, bc, pairs, mu=0.3, u_prev=u_prev)
        out.append(r)
        u_prev = r.u
    return out, top


@pytest.mark.parametrize("element", ["Q4", "Q9"])
def test_ZF02_full_slip_under_displacement_control(element):
    (r1, r2), top = full_slip(element)
    mu = 0.3
    e_law = float(np.abs(r2.friction - mu * r2.normal).max() / r2.normal.max())
    Rx = float(r2.reactions[dofs_of(top, [0])].sum())
    Ry = float(r2.reactions[dofs_of(top, [1])].sum())
    e_glob = abs(abs(Rx) - mu * abs(Ry)) / abs(Ry)
    e_sum = abs(r2.friction.sum() - mu * r2.normal.sum()) / r2.normal.sum()
    pen = float(np.abs(r2.gap[r2.status != OPEN]).max() / np.abs(r2.u).max())
    print(f"\nZF02 {element}: step 1 status counts {np.bincount(r1.status, minlength=4).tolist()}, step 2 "
          f"{np.bincount(r2.status, minlength=4).tolist()} (open, stick, slip+, slip-); lambda_t = mu lambda_n {e_law:.1e}; "
          f"|R_x| = mu |R_y| {e_glob:.1e}; sum {e_sum:.1e}; closed gaps / max|u| {pen:.1e}; slip increment min "
          f"{r2.slip.min():.3e} m; solves {r1.iterations}, {r2.iterations}")
    assert np.all(r2.status == SLIP_POS) and np.all(r2.normal > 0.0) and np.all(r2.slip > 0.0)
    assert e_law <= 1e-12 and e_glob <= 1e-10 and pen <= 1e-12


# --------------------------------------------------------------------------------------------------------- ZF03
LS, TS, PS, MUS = 0.1, 0.001, 1e6, 0.3
Q_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.3, 0.2, 0.1, 0.0]) * MUS * PS * LS


@pytest.fixture(scope="module")
def strip() -> dict:
    """Elastic strip [0, LS] x [TS, 2 TS] (nu = 0) on a fixed base [0, LS] x [0, TS], Q4 200 x 4; pressure PS on the
    top, then a pull Q (per unit thickness) on the left end face, loaded and unloaded through Q_LEVELS."""
    sm = split_mesh(rectangle(200, 4, LS, 2 * TS, "Q4"), 1, TS)
    mesh = sm.mesh
    prob = ElasticProblem(mesh, isotropic_plane_strain(E, 0.0))
    pairs = node_pairs(sm)
    base = mesh.nodes_where(lambda X: X[:, 1] < TS * (1 + 1e-9) - 1e-15)
    base = np.setdiff1d(base, pairs.plus)
    bc = Dirichlet([(dofs_of(base, [0, 1]), 0.0)])
    fp = prob.pressure(mesh.facets_where(lambda X: X[:, 1] > 2 * TS - 1e-12), PS)
    left = mesh.facets_where(lambda X: (X[:, 0] < 1e-12) & (X[:, 1] > TS + 1e-12))
    unit = prob.traction(left, np.array([-1.0 / TS, 0.0]))              # total pull 1 N per unit thickness
    steps = [solve_friction(prob, fp, bc, pairs, mu=MUS)]
    loads = [fp]
    for Q in Q_LEVELS:
        f = fp + Q * unit
        steps.append(solve_friction(prob, f, bc, pairs, mu=MUS, u_prev=steps[-1].u))
        loads.append(f)
    x = mesh.points[pairs.plus, 0]
    return {"prob": prob, "pairs": pairs, "steps": steps, "loads": loads, "x": x, "h": LS / 200}


def test_ZF03_pressure_patch_and_slip_zone_against_bar_theory(strip):
    st, pairs, x, h = strip["steps"], strip["pairs"], strip["x"], strip["h"]
    r0 = st[0]
    e_p = float(np.abs(r0.normal / pairs.weight - PS).max() / PS)
    lt0 = float(np.abs(r0.friction).max() / r0.normal.max())
    rows = []
    ok = True
    for k, Q in enumerate(Q_LEVELS[:4], start=1):
        r = st[k]
        slip = (r.status == SLIP_POS) | (r.status == SLIP_NEG)
        ls = float(x[slip].max()) if slip.any() else 0.0
        contiguous = bool(np.all(slip[x <= ls + 1e-12]))
        Lb = Q / (MUS * PS)
        fs = float(MUS * r.normal[slip].sum())
        eq = abs(r.friction.sum() - Q) / Q
        rows.append(f"Q {Q:.0f} N/m: slip pairs {int(slip.sum())}, l_s {ls * 1e3:.2f} mm, Q/(mu p) {Lb * 1e3:.2f} mm, "
                    f"ratio {ls / Lb:.4f}, contiguous {contiguous}, slip friction / Q {fs / Q:.4f}, sum lambda_t - Q "
                    f"{eq:.1e}")
        ok = ok and contiguous and eq <= 1e-10
        if k >= 2:
            ok = ok and 0.9 * Lb <= ls <= Lb + h
    print(f"\nZF03 pressure patch lambda_n / w - p {e_p:.1e}; step 1 max |lambda_t| / max lambda_n {lt0:.1e}; status "
          f"counts {np.bincount(r0.status, minlength=4).tolist()}\n" + "\n".join("ZF03 " + s for s in rows))
    assert e_p <= 1e-10 and lt0 <= 1e-10 and np.all(r0.status == STICK) and ok


# --------------------------------------------------------------------------------------------------------- ZF04
def test_ZF04_coulomb_conditions_dissipation_energy_identity_and_hysteresis(strip):
    st, loads, prob = strip["steps"], strip["loads"], strip["prob"]
    K = prob.K
    viol = slipneg = sticks = 0
    D_be = []
    W = U = Dt = 0.0
    Wsum = 0.0
    for k, r in enumerate(st):
        scale = np.abs(r.u).max()
        viol += int(np.sum(np.abs(r.friction) > MUS * r.normal * (1 + 1e-12) + 1e-12 * r.normal.max()))
        sl = (r.status == SLIP_POS) | (r.status == SLIP_NEG)
        slipneg += int(np.sum(r.friction[sl] * r.slip[sl] <= 0.0))
        sticks += int(np.sum(np.abs(r.slip[r.status == STICK]) > 1e-12 * scale))
        D_be.append(r.dissipation)
        up = st[k - 1] if k else None
        u0 = up.u if up else np.zeros(prob.ndof)
        f0 = loads[k - 1] if k else np.zeros(prob.ndof)
        du = r.u - u0
        dW = 0.5 * float((f0 + loads[k]) @ du)
        dU = 0.5 * float(r.u @ (K @ r.u)) - 0.5 * float(u0 @ (K @ u0))
        ln0 = up.normal if up else np.zeros_like(r.normal)
        lt0 = up.friction if up else np.zeros_like(r.friction)
        g0 = up.gap if up else np.zeros_like(r.gap)
        dD = 0.5 * float((lt0 + r.friction) @ r.slip) - 0.5 * float((ln0 + r.normal) @ (r.gap - g0))
        W += dW
        U += dU
        Dt += dD
        Wsum += abs(dW)
    e_id = abs(W - (U + Dt)) / Wsum
    T = tangent_operator(strip["pairs"], prob.ndof)
    s_end = T @ st[-1].u
    neg_seen = any(np.any(r.status == SLIP_NEG) for r in st[5:])
    print(f"\nZF04 Coulomb bound violations {viol}; slip pairs with lambda_t ds <= 0 {slipneg}; stick pairs with slip "
          f"{sticks}; min step dissipation {min(D_be):.3e} J/m; energy identity |W - U - D| / sum|dW| {e_id:.1e}; "
          f"cycle dissipation (trapezoid) {Dt:.4e} J/m, backward Euler {sum(D_be):.4e} J/m; residual slip at x = 0 "
          f"{abs(s_end).max():.3e} m; reverse slip on unloading {neg_seen}; sum lambda_t at Q = 0 "
          f"{st[-1].friction.sum():.1e} N/m")
    assert viol == 0 and slipneg == 0 and sticks == 0 and min(D_be) >= 0.0 and e_id <= 1e-10
    assert Dt > 0.0 and neg_seen and abs(s_end).max() > 0.0


# --------------------------------------------------------------------------------------------------------- ZF05
def test_ZF05_zero_friction_reproduces_frictionless_contact():
    sm = split_mesh(rectangle(16, 7, 2.0, 0.7, "Q4"), 1, 0.5)
    mesh = sm.mesh
    prob = ElasticProblem(mesh, isotropic_plane_strain(E, NU))
    pairs = node_pairs(sm)
    f = prob.pressure(mesh.facets_where(lambda X: (X[:, 1] > 0.7 - 1e-12) & (X[:, 0] < 1.0 + 1e-12)), P0)
    f = f + prob.traction(mesh.facets_where(lambda X: (X[:, 1] > 0.7 - 1e-12) & (X[:, 0] > 1.5 - 1e-12)),
                          np.array([0.0, 0.3 * P0]))
    bc = Dirichlet([(dofs_of(mesh.nodes_where(lambda X: X[:, 1] < 1e-12), [0, 1]), 0.0),
                    (dofs_of(nearest(mesh, (0.0, 0.7)), [0]), 0.0)])
    a = solve_contact(prob, f, bc, pairs)
    b = solve_friction(prob, f, bc, pairs, mu=0.0)
    eu = float(np.abs(a.u - b.u).max() / np.abs(a.u).max())
    el = float(np.abs(a.force - b.normal).max() / a.force.max())
    same = bool(np.array_equal(a.active, b.status != OPEN))
    print(f"\nZF05 mu = 0: |u - u_frictionless| {eu:.1e}; |lambda_n - lambda| {el:.1e}; max |lambda_t| "
          f"{np.abs(b.friction).max():.1e}; same active set {same} ({int(a.active.sum())} of {len(a.active)} closed); "
          f"solves {a.iterations} / {b.iterations}")
    assert eu <= 1e-12 and el <= 1e-12 and same and np.all(b.friction == 0.0)


# --------------------------------------------------------------------------------------------------------- ZF06
def test_ZF06_rigid_translation_invariance_and_refusals():
    (_, a), _ = full_slip("Q4")
    (_, b), _ = full_slip("Q4", shift=(0.3, -0.2))
    e_f = max(float(np.abs(a.normal - b.normal).max()), float(np.abs(a.friction - b.friction).max())) / a.normal.max()
    e_s = float(np.abs(a.slip - b.slip).max() / np.abs(a.slip).max())
    print(f"\nZF06 rigid translation (0.3, -0.2) m: forces {e_f:.1e}, slip increments {e_s:.1e}; status equal "
          f"{bool(np.array_equal(a.status, b.status))}")
    assert e_f <= 1e-9 and e_s <= 1e-9 and np.array_equal(a.status, b.status)
    sm, prob, pairs = blocks("Q4")
    f = np.zeros(prob.ndof)
    bc = Dirichlet([(dofs_of(sm.mesh.nodes_where(lambda X: X[:, 1] < 1e-12), [0, 1]), 0.0)])
    with pytest.raises(ValueError):
        solve_friction(prob, f, bc, pairs, mu=-0.1)
    with pytest.raises(ValueError):
        solve_friction(prob, f, bc, pairs, mu=0.3, u_prev=np.zeros(3))
    with pytest.raises(ValueError):
        solve_friction(prob, f, bc, pairs, mu=0.3, gap0=np.zeros(2))
    sm3 = split_mesh(box(2, 2, 4, 1.0, 1.0, 2.0, "H8"), 2, 1.0)
    p3 = ElasticProblem(sm3.mesh, isotropic_stiffness(E, NU))
    with pytest.raises(ValueError):
        solve_friction(p3, np.zeros(p3.ndof), Dirichlet(), node_pairs(sm3), mu=0.3)
    with pytest.raises(ValueError):
        tangent_operator(node_pairs(sm3), p3.ndof)
