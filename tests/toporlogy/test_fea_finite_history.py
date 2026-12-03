"""ASM FE-A: finite-strain history FE bridge, Total Lagrangian (preregistration
docs/foundations/prereg/ASM_FEA_finite_history.md; check IDs A01–A10; A11 is the run of the existing history FE tests)."""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import brentq

from toporlogy.core.constitutive import Kinematics, MaterialRequest, NeoHooke, TimeStep
from toporlogy.core.finite_plasticity import FiniteJ2Hencky, finite_history_evaluate
from toporlogy.core.hyperelastic import MooneyRivlin
from toporlogy.core.viscoplastic import PhysicalJ2
from toporlogy.fem.mesh.history import HistoryProblem, StepRejected
from toporlogy.fem.mesh.linear import Factorization
from toporlogy.fem.mesh.mesh import Mesh, box, perturb, rectangle

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203-fea:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


E, NU = 200e9, 0.3
K, G = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
SY, H = 250e6, 1e9
SINF, DELTA = 450e6, 20.0
C10, C01, KAPPA = 0.3e6, 0.05e6, 50e6
MU0 = 2 * (C10 + C01)


def f1(scale: float = 1.0) -> FiniteJ2Hencky:
    return FiniteJ2Hencky(K * scale, G * scale, SY * scale, H * scale)


def f1_voce() -> FiniteJ2Hencky:
    return FiniteJ2Hencky(K, G, SY, H, saturation_stress=SINF, saturation_rate=DELTA)


def mr() -> MooneyRivlin:
    return MooneyRivlin(C10, C01, KAPPA)


def presc_step(hp: HistoryProblem, t: float, dofs, vals, **kw):
    dofs, vals = np.asarray(dofs, np.int64), np.asarray(vals, float)
    order = np.argsort(dofs)
    return hp.step(TimeStep(float(t), 1.0), prescribed=(dofs[order], vals[order]), **kw)


def rollers(m: Mesh) -> np.ndarray:
    """x = 0: u_x = 0; y = 0: u_y = 0; (3-D) z = 0: u_z = 0."""
    P, d = m.points, m.dim
    dofs = []
    for c in range(d):
        dofs += [d * n + c for n in np.flatnonzero(np.isclose(P[:, c], 0.0))]
    return np.array(sorted(dofs), np.int64)


def right_x(m: Mesh, L: float) -> np.ndarray:
    return np.array([m.dim * n for n in np.flatnonzero(np.isclose(m.points[:, 0], L))], np.int64)


def uniaxial_bc(m: Mesh, L: float, ux: float):
    sup, rx = rollers(m), right_x(m, L)
    return np.concatenate([sup, rx]), np.concatenate([np.zeros(len(sup)), np.full(len(rx), ux)])


def affine_bc(m: Mesh, Fbar: np.ndarray, nodes=None):
    d = m.dim
    nodes = m.boundary_nodes() if nodes is None else nodes
    U = m.points @ (Fbar - np.eye(d)).T
    dofs = np.concatenate([d * nodes + c for c in range(d)])
    vals = np.concatenate([U[nodes, c] for c in range(d)])
    return dofs, vals, U


def voigt_S(S3: np.ndarray, d: int) -> np.ndarray:
    if d == 2:
        return np.array([S3[0, 0], S3[1, 1], S3[0, 1]])
    return np.array([S3[0, 0], S3[1, 1], S3[2, 2], S3[1, 2], S3[0, 2], S3[0, 1]])


def embed(Fd: np.ndarray) -> np.ndarray:
    F = np.eye(3)
    F[:len(Fd), :len(Fd)] = Fd
    return F


# --------------------------------------------------------------------------------------------------------- A01
def test_A01_undeformed_residual_and_small_strain_tangent():
    for m in (perturb(box(2, 2, 2), 0.08, seed=3), perturb(rectangle(3, 3), 0.08, seed=3)):
        hp = HistoryProblem(m, f1())
        ref = HistoryProblem(m, PhysicalJ2(K, G, SY, H))
        f, Kf = hp.linearize(np.zeros(hp.ndof), TimeStep(0.0, 1.0))
        _, Ks = ref.linearize(np.zeros(ref.ndof), TimeStep(0.0, 1.0))
        d = abs(Kf - Ks).max() / abs(Ks).max()
        print(f"\nA01 {m.element}: f_int max {np.abs(f).max():.1e}, tangent diff {d:.2e}")
        assert np.all(f == 0.0)
        assert d <= 1e-12


# --------------------------------------------------------------------------------------------------------- A02
def test_A02_rigid_rotation():
    axis = RNG.normal(size=3)
    axis /= np.linalg.norm(axis)
    W = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = expm(0.7 * W)
    for el in ("H8", "T4"):
        m = box(2, 2, 2, element=el)
        allnodes = np.arange(m.n_nodes)
        for name, model, scale in (("F1", f1(), SY), ("MR", mr(), MU0)):
            hp = HistoryProblem(m, model)
            dofs, vals, _ = affine_bc(m, R, allnodes)
            r = presc_step(hp, 0, dofs, vals)
            smax, fmax = np.abs(r.stress).max(), np.abs(r.reactions).max()
            print(f"\nA02 {el} {name}: max|S|/scale {smax / scale:.2e}, max|f|/(scale L^2) {fmax / (scale * 0.25):.2e}")
            assert smax <= 1e-10 * scale and fmax <= 1e-10 * scale * 0.25
    m = box(2, 2, 2)
    hp = HistoryProblem(m, f1())
    Fh = np.array([[1.03, 0.01, 0.0], [0.0, 0.985, 0.004], [0.002, 0.0, 0.99]])
    d1, v1, _ = affine_bc(m, Fh, np.arange(m.n_nodes))
    r1 = presc_step(hp, 0, d1, v1)
    p1 = hp.store.committed["p"].copy()
    assert p1.min() > 0
    d2, v2, _ = affine_bc(m, R @ Fh, np.arange(m.n_nodes))
    r2 = presc_step(hp, 1, d2, v2)
    eS = np.abs(r2.stress - r1.stress).max() / np.abs(r1.stress).max()
    ep = np.abs(hp.store.committed["p"] - p1).max()
    print(f"A02 rotated plastic state: S {eS:.2e}, |dp| {ep:.2e}")
    assert eS <= 1e-10 and ep <= 1e-14


# --------------------------------------------------------------------------------------------------------- A03
def mr_uniaxial_S11(lam: float) -> float:
    m = mr()

    def s22(lt: float) -> float:
        F = np.diag([lam, lt, lt])
        C = (F.T @ F)[None]
        S, _, _, _ = m.response(C, np.array([np.linalg.det(F)]), tangent=False)
        return float(S[0, 1, 1])

    lt = brentq(s22, 0.3, 1.2, xtol=1e-15, rtol=1e-15)
    F = np.diag([lam, lt, lt])
    S, _, _, _ = m.response((F.T @ F)[None], np.array([np.linalg.det(F)]), tangent=False)
    return float(S[0, 0, 0])


@pytest.mark.xfail(strict=True, reason="test design (ASM_FEA Result): the Mooney-Rivlin part steps lambda by 0.05 on "
                   "0.5 m elements; the first Newton iterate of HistoryProblem.step (previous interior nodes, new end "
                   "displacement) inverts an element of the nearly incompressible law (kappa/mu0 = 71) at lambda = 1.1, "
                   "and the step is rejected by design (the caller retries with a smaller step), which the test did not "
                   "do; post hoc variant below")
def test_A03_homogeneous_uniaxial_vs_material_point():
    L = 2.0
    ey, Et = SY / E, E * H / (E + H)
    emax = 0.05
    tmax = SY + Et * (emax - ey)
    eres = emax - tmax / E
    path = list(np.linspace(0, emax, 26)[1:]) + list(np.linspace(emax, eres, 6)[1:])
    for mname, m in (("plain", box(2, 1, 1, L, 1.0, 1.0)), ("perturbed", perturb(box(4, 2, 2, L, 1.0, 1.0), 0.05,
                                                                                   seed=7))):
        hp = HistoryProblem(m, f1())
        worst = 0.0
        for k, e in enumerate(path):
            dofs, vals = uniaxial_bc(m, L, L * (math.exp(e) - 1.0))
            r = presc_step(hp, k, dofs, vals, tol=1e-11)
            lam = math.exp(e)
            S = r.stress.reshape(-1, 6)
            ref = tmax - E * (emax - e) if k >= 25 else (E * e if e <= ey else SY + Et * (e - ey))
            tau11 = lam * lam * S[:, 0]                                    # τ11 = F11 S11 F11 (diagonal F)
            worst = max(worst, float(np.abs(tau11 - ref).max()) / SY,
                        float(np.abs(S[:, 1:]).max()) * lam / SY)
        print(f"\nA03 F1 {mname}: worst {worst:.2e} (tau11 vs closed form and |S_other| / sy)")
        assert worst <= 1e-8
    m = perturb(box(4, 2, 2, L, 1.0, 1.0), 0.05, seed=7)
    hp = HistoryProblem(m, mr())
    worst = 0.0
    for k, lam in enumerate(np.linspace(1.0, 1.5, 11)[1:]):
        dofs, vals = uniaxial_bc(m, L, L * (lam - 1.0))
        r = presc_step(hp, k, dofs, vals, tol=1e-11)
        S = r.stress.reshape(-1, 6)
        s11 = mr_uniaxial_S11(float(lam))
        worst = max(worst, float(np.abs(S[:, 0] - s11).max()) / abs(s11), float(np.abs(S[:, 1:]).max()) / abs(s11))
    print(f"A03 MR perturbed: worst rel {worst:.2e}; S11(1.5) {s11 / 1e6:.6f} MPa")
    assert worst <= 1e-8


def test_A03b_posthoc_homogeneous_uniaxial_mr_fifty_steps():
    """POST HOC (added after A03 failed on test design): the F1 part of A03 unchanged; the Mooney-Rivlin part with 50
    equal steps to lambda = 1.5 instead of 10; thresholds unchanged."""
    L = 2.0
    ey, Et = SY / E, E * H / (E + H)
    emax = 0.05
    tmax = SY + Et * (emax - ey)
    eres = emax - tmax / E
    path = list(np.linspace(0, emax, 26)[1:]) + list(np.linspace(emax, eres, 6)[1:])
    for mname, m in (("plain", box(2, 1, 1, L, 1.0, 1.0)),
                     ("perturbed", perturb(box(4, 2, 2, L, 1.0, 1.0), 0.05, seed=7))):
        hp = HistoryProblem(m, f1())
        worst = 0.0
        for k, e in enumerate(path):
            dofs, vals = uniaxial_bc(m, L, L * (math.exp(e) - 1.0))
            r = presc_step(hp, k, dofs, vals, tol=1e-11)
            lam = math.exp(e)
            S = r.stress.reshape(-1, 6)
            ref = tmax - E * (emax - e) if k >= 25 else (E * e if e <= ey else SY + Et * (e - ey))
            worst = max(worst, float(np.abs(lam * lam * S[:, 0] - ref).max()) / SY,
                        float(np.abs(S[:, 1:]).max()) * lam / SY)
        print(f"\nA03b F1 {mname}: worst {worst:.2e}")
        assert worst <= 1e-8
    m = perturb(box(4, 2, 2, L, 1.0, 1.0), 0.05, seed=7)
    hp = HistoryProblem(m, mr())
    worst = 0.0
    for k, lam in enumerate(np.linspace(1.0, 1.5, 51)[1:]):
        dofs, vals = uniaxial_bc(m, L, L * (lam - 1.0))
        r = presc_step(hp, k, dofs, vals, tol=1e-11)
        S = r.stress.reshape(-1, 6)
        s11 = mr_uniaxial_S11(float(lam))
        worst = max(worst, float(np.abs(S[:, 0] - s11).max()) / abs(s11), float(np.abs(S[:, 1:]).max()) / abs(s11))
    print(f"A03b MR perturbed (50 steps): worst rel {worst:.2e}; S11(1.5) {s11 / 1e6:.6f} MPa")
    assert worst <= 1e-8


# --------------------------------------------------------------------------------------------------------- A04
def test_A04_affine_patch():
    meshes = [perturb(rectangle(4, 3, element="Q4"), 0.06, seed=1), perturb(rectangle(4, 3, element="T3"), 0.06, seed=2),
              perturb(box(3, 3, 3, element="H8"), 0.05, seed=3), perturb(box(3, 3, 3, element="T4"), 0.05, seed=4)]
    for m in meshes:
        d = m.dim
        Hb = RNG.uniform(-1, 1, (d, d))
        Hb *= 0.06 / np.linalg.norm(Hb)
        for name, make in (("F1", f1), ("MR", mr)):
            model = make()
            hp = HistoryProblem(m, model)
            mp = model if name == "F1" else None
            st = mp.initial_state(1) if mp is not None else None
            eu = eS = 0.0
            interior = np.setdiff1d(np.arange(m.n_nodes), m.boundary_nodes())
            assert len(interior) > 0
            for k in (1, 2, 3):
                Fb = np.eye(d) + k / 3 * Hb
                dofs, vals, U = affine_bc(m, Fb)
                r = presc_step(hp, k, dofs, vals, tol=1e-12)
                u = r.u.reshape(-1, d)
                eu = max(eu, float(np.abs(u[interior] - U[interior]).max() / np.abs(U).max()))
                F3 = embed(Fb)
                if mp is not None:
                    out = mp.update(F3[None], st, MaterialRequest(tangent=False))
                    st = {kk: v.copy() for kk, v in out.trial_state.items()}
                    S3 = np.linalg.solve(F3, out.stress[0])
                else:
                    S3, _, _, _ = model.response((F3.T @ F3)[None], np.array([np.linalg.det(F3)]), tangent=False)
                    S3 = S3[0]
                Sref = voigt_S(S3, d)
                S = r.stress.reshape(-1, len(Sref))
                eS = max(eS, float(np.abs(S - Sref).max() / np.abs(Sref).max()))
            extra = "" if mp is None else f", p {float(st['p'][0]):.4f}"
            print(f"\nA04 {m.element} {name}: interior u {eu:.2e}, S {eS:.2e}{extra}")
            assert eu <= 1e-10 and eS <= 1e-9


# --------------------------------------------------------------------------------------------------------- A05
def committed_uniaxial(m: Mesh, model, L: float, strains) -> tuple[HistoryProblem, np.ndarray, np.ndarray]:
    hp = HistoryProblem(m, model)
    for k, e in enumerate(strains):
        dofs, vals = uniaxial_bc(m, L, L * e)
        r = presc_step(hp, k, dofs, vals, tol=1e-11)
    return hp, dofs, r.u


def test_A05_tangent_vs_fd():
    L = 1.0
    cases = []
    for el_mesh in (perturb(box(2, 2, 2, element="H8"), 0.06, seed=5), perturb(rectangle(3, 3), 0.06, seed=5)):
        cases.append(("F1 voce", el_mesh, f1_voce(), [0.004, 0.008]))
        cases.append(("MR", el_mesh, mr(), [0.1, 0.25]))
    print()
    for name, m, model, strains in cases:
        hp, pd, u = committed_uniaxial(m, model, L, strains)
        free = np.setdiff1d(np.unique(hp.cell_dofs), pd)
        u_t = 1.1 * u                                                  # a further loading increment (affine)
        st = TimeStep(10.0, 1.0)
        f0, Kt = hp.linearize(u_t, st)
        worst = 0.0
        for _ in range(4):
            v = np.zeros(hp.ndof)
            v[free] = RNG.normal(size=len(free))
            v /= np.linalg.norm(v)
            an = (Kt @ v)[free]
            best = math.inf
            for h in (1e-5, 1e-6, 1e-7, 1e-8):
                fp, _ = hp.linearize(u_t + h * L * v, st)
                fm, _ = hp.linearize(u_t - h * L * v, st)
                fd = ((fp - fm) / (2 * h * L))[free]
                best = min(best, float(np.linalg.norm(an - fd) / np.linalg.norm(an)))
            worst = max(worst, best)
        print(f"A05 {m.element} {name}: worst rel {worst:.2e}")
        assert worst <= 1e-6, (m.element, name)


# --------------------------------------------------------------------------------------------------------- A06
def newton_orders(hp: HistoryProblem, pd: np.ndarray, pv: np.ndarray, t: float) -> tuple[list[float], list[float]]:
    st = TimeStep(t, 1.0)
    free = np.setdiff1d(np.unique(hp.cell_dofs), pd)
    u = hp.u.copy()
    u[pd] = pv
    res = []
    for _ in range(12):
        f, Kt = hp.linearize(u, st)
        res.append(float(np.abs(f[free]).max()))
        if res[-1] <= 1e-14 * res[0]:
            break
        u[free] += Factorization(Kt[free][:, free], "general").solve(-f[free])
    qs = [math.log(res[k + 1] / res[k]) / math.log(res[k] / res[k - 1])
          for k in range(1, len(res) - 1) if res[k + 1] >= 1e-11 * res[0]]
    return res, qs


def test_A06_newton_quadratic():
    L = 1.0
    m = perturb(box(2, 2, 2), 0.06, seed=6)
    print()
    for name, model, strains, nxt in (("F1 linear plastic", f1(), [0.004], 0.012), ("MR", mr(), [0.1], 0.3)):
        hp, _, _ = committed_uniaxial(m, model, L, strains)
        pd, pv = uniaxial_bc(m, L, L * nxt)
        res, qs = newton_orders(hp, pd, pv, 5.0)
        print(f"A06 {name}: residuals {[f'{r:.2e}' for r in res]}, orders {[f'{q:.2f}' for q in qs]}")
        assert max(qs) >= 1.8, name


# --------------------------------------------------------------------------------------------------------- A07
def work_balance(N: int) -> tuple[float, float]:
    L = 2.0
    m = box(2, 1, 1, L, 1.0, 1.0)
    hp = HistoryProblem(m, f1())
    ey = SY / E
    es = np.concatenate([[ey], np.linspace(ey, 0.05, N + 1)[1:]])
    rx = right_x(m, L)
    W, D, R_prev, ux_prev, worst_reac = 0.0, 0.0, 0.0, 0.0, 0.0
    for k, e in enumerate(es):
        ux = L * (math.exp(e) - 1.0)
        dofs, vals = uniaxial_bc(m, L, ux)
        r = presc_step(hp, k, dofs, vals, tol=1e-12)
        order = np.argsort(dofs)
        reac = dict(zip(dofs[order], r.reactions))
        R = sum(reac[i] for i in rx)
        S = r.stress.reshape(-1, 6)
        P11 = math.exp(e) * S[:, 0]
        worst_reac = max(worst_reac, abs(R - P11.mean() * 1.0) / abs(R))
        W += 0.5 * (R + R_prev) * (ux - ux_prev)
        D += float(np.sum(r.diagnostics["dissipation"] * hp.dV))
        R_prev, ux_prev = R, ux
    psi = float(np.sum(r.diagnostics["energy"] * hp.dV))
    return abs(W - psi - D) / W, worst_reac


def test_A07_reactions_and_work_balance():
    errs, reac = {}, 0.0
    for N in (25, 50, 100):
        errs[N], rr = work_balance(N)
        reac = max(reac, rr)
    ratios = [errs[25] / errs[50], errs[50] / errs[100]]
    print(f"\nA07 reaction vs P11 A0 worst rel {reac:.2e}; e(N) {errs}; ratios {ratios}")
    assert reac <= 1e-10
    assert all(1.6 <= q <= 2.4 for q in ratios)


# --------------------------------------------------------------------------------------------------------- A08
def test_A08_rejection_and_rollback():
    L = 2.0
    m = box(2, 1, 1, L, 1.0, 1.0)

    def fresh():
        return HistoryProblem(m, f1())

    hp = fresh()
    d1, v1 = uniaxial_bc(m, L, L * 0.01)
    presc_step(hp, 0, d1, v1)
    u0, st0, nc = hp.u.copy(), {k: v.copy() for k, v in hp.store.committed.items()}, hp.store.n_commits
    for kw, ux in (({}, -1.5 * L), ({"max_iter": 1}, L * 0.08)):
        d2, v2 = uniaxial_bc(m, L, ux)
        with pytest.raises(StepRejected):
            presc_step(hp, 1, d2, v2, **kw)
        assert np.array_equal(hp.u, u0) and hp.store.n_commits == nc
        assert all(np.array_equal(hp.store.committed[k], st0[k]) for k in st0)
    d2, v2 = uniaxial_bc(m, L, L * 0.02)
    r = presc_step(hp, 1, d2, v2)
    ref = fresh()
    presc_step(ref, 0, d1, v1)
    rr = presc_step(ref, 1, d2, v2)
    print(f"\nA08 rejected {hp.n_rejected}; continued path bitwise equal")
    assert hp.n_rejected == 2
    assert np.array_equal(r.u, rr.u) and np.array_equal(r.stress, rr.stress)
    assert all(np.array_equal(hp.store.committed[k], ref.store.committed[k]) for k in st0)


# --------------------------------------------------------------------------------------------------------- A09
def test_A09_units_si_vs_mm_mpa():
    m_si = perturb(box(2, 2, 2), 0.06, seed=9)
    m_mm = Mesh(m_si.points * 1e3, m_si.cells, m_si.element)
    Hb = np.array([[0.03, 0.01, 0.0], [0.0, -0.012, 0.005], [0.004, 0.0, -0.01]])
    out = {}
    for name, m, s, lfac in (("si", m_si, 1.0, 1.0), ("mm", m_mm, 1e-6, 1e3)):
        hp = HistoryProblem(m, f1(s))
        for k in (1, 2):
            dofs, vals, _ = affine_bc(m, np.eye(3) + k / 2 * Hb)
            r = presc_step(hp, k, dofs, vals, tol=1e-12)
        out[name] = (r.u / lfac, r.stress / s, r.reactions, hp.store.committed["p"].copy())
    e = [float(np.abs(a - b).max() / np.abs(a).max()) for a, b in zip(out["si"], out["mm"])]
    print(f"\nA09 u {e[0]:.2e}, S {e[1]:.2e}, reactions {e[2]:.2e}, p {e[3]:.2e}")
    assert max(e) <= 1e-10


# --------------------------------------------------------------------------------------------------------- A10
def test_A10_refusals():
    m2 = rectangle(2, 2)
    with pytest.raises(ValueError, match="plane strain only"):
        HistoryProblem(m2, f1(), plane="stress")
    with pytest.raises(ValueError, match="small-strain"):
        HistoryProblem(m2, NeoHooke(0.3))
    with pytest.raises(ValueError):
        HistoryProblem(m2, object())
    model = f1()
    with pytest.raises(ValueError):
        model.evaluate(Kinematics(np.zeros((1, 3, 3)), "small", "3d"), None, model.initial_state(1))
    with pytest.raises(ValueError):
        finite_history_evaluate(model, Kinematics(np.zeros((1, 2, 2)), "finite", "stress"), model.initial_state(1),
                                MaterialRequest())
    print("\nA10 refusals raised")
