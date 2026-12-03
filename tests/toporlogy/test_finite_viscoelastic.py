"""ASM H2: finite-strain Maxwell viscoelasticity with Hencky branches (preregistration
docs/foundations/prereg/ASM_H2_finite_maxwell.md; check IDs V01–V10)."""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest
from scipy.linalg import expm, logm

from toporlogy.core.constitutive import InadmissibleState, MaterialRequest, NeoHooke, TimeStep
from toporlogy.core.finite_viscoelastic import FiniteMaxwellHencky
from toporlogy.core.hyperelastic import MooneyRivlin
from toporlogy.core.viscoelastic import WLFShift
from toporlogy.fem.mesh.history import HistoryProblem
from toporlogy.fem.mesh.mesh import box, perturb

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203-h2:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


C10, C01, KAPPA = 0.3e6, 0.05e6, 50e6
MU0 = 2 * (C10 + C01)
MU1, TAU1 = 0.5e6, 10.0
I3 = np.eye(3)
A_ISO = np.array([[0.3, 0.2, 0.0], [0.05, -0.1, 0.1], [0.0, 0.08, -0.2]])
F_GEN = 1.08 ** (1 / 3) * expm(A_ISO)                                       # det = 1.08


def eq() -> MooneyRivlin:
    return MooneyRivlin(C10, C01, KAPPA)


def one() -> FiniteMaxwellHencky:
    return FiniteMaxwellHencky(eq(), MU1, MU1 * TAU1)


def two() -> FiniteMaxwellHencky:
    mu = np.array([0.5e6, 0.2e6])
    return FiniteMaxwellHencky(eq(), mu, mu * np.array([10.0, 1.0]))


def dev(A: np.ndarray) -> np.ndarray:
    return A - np.trace(A) / 3.0 * I3


def rot(axis: np.ndarray, t: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    W = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return expm(t * W)


def rq(t: float, dt: float, tangent: bool = False, **kw) -> MaterialRequest:
    return MaterialRequest(energy=True, tangent=tangent, step=TimeStep(t, dt, **kw))


def run(m, Fs, dts, st=None, t0: float = 0.0):
    st = m.initial_state(1) if st is None else st
    outs, states, t = [], [st], t0
    for F, dt in zip(Fs, dts):
        out = m.update(np.asarray(F)[None], st, rq(t, dt))
        st = {k: v.copy() for k, v in out.trial_state.items()}
        outs.append(out)
        states.append(st)
        t += dt
    return outs, states


def random_path(n: int, amp: float = 0.03) -> list[np.ndarray]:
    Hs, Hk = [], np.zeros((3, 3))
    for _ in range(n):
        Hk = Hk + amp * RNG.uniform(-1, 1, (3, 3))
        Hs.append(I3 + Hk)
    return Hs


def eq_kirchhoff(F: np.ndarray) -> np.ndarray:
    S, _, _, _ = eq().response((F.T @ F)[None], np.array([np.linalg.det(F)]), tangent=False)
    return F @ S[0] @ F.T


# --------------------------------------------------------------------------------------------------------- V01
def test_V01_instantaneous_and_long_time_limits():
    m = two()
    Fs = random_path(3)
    _, states = run(m, Fs, [1.0, 1.0, 1.0])
    st = states[-1]
    F = Fs[-1] + 0.02 * RNG.uniform(-1, 1, (3, 3))
    o = m.update(F[None], st, rq(3.0, 0.0))
    tau = eq_kirchhoff(F)
    for i in range(2):
        Fv = st["Fv"][0, i]
        be = F @ np.linalg.inv(Fv.T @ Fv) @ F.T
        tau = tau + 2 * m.mu[i] * dev(0.5 * np.real(logm(be)))
    P_ref = tau @ np.linalg.inv(F).T
    e0 = float(np.linalg.norm(o.stress[0] - P_ref) / np.linalg.norm(P_ref))
    oinf = m.update(F[None], st, rq(3.0, 1e14 * 10.0))
    P_eq = eq_kirchhoff(F) @ np.linalg.inv(F).T
    einf = float(np.linalg.norm(oinf.stress[0] - P_eq) / np.linalg.norm(P_eq))
    print(f"\nV01 dt = 0 vs elastic formula {e0:.2e}; dt = 1e14 tau vs equilibrium {einf:.2e}")
    assert np.array_equal(o.trial_state["Fv"], st["Fv"])
    assert e0 <= 1e-12 and einf <= 1e-12


# --------------------------------------------------------------------------------------------------------- V02
def test_V02_small_amplitude_relaxation():
    g0 = 1e-6
    F = I3.copy()
    F[0, 1] = g0
    errs = {}
    for N in (50, 100, 200, 400):
        dt = 5 * TAU1 / N
        outs, _ = run(one(), [F] * (N + 1), [0.0] + [dt] * N)
        t = np.arange(N + 1) * dt
        tau12 = np.array([o.diagnostics["kirchhoff"][0, 0, 1] for o in outs])
        ref = (MU0 + MU1 * np.exp(-t / TAU1)) * g0
        errs[N] = float(np.abs(tau12 - ref).max() / (MU1 * g0))
    ratios = [errs[N] / errs[2 * N] for N in (50, 100, 200)]
    print(f"\nV02 e(N) {errs}, ratios {ratios}")
    assert all(1.6 <= r <= 2.4 for r in ratios)


# --------------------------------------------------------------------------------------------------------- V03
def test_V03_finite_relaxation_exact_and_convergence():
    Fu = np.diag([1.5, 1.5 ** -0.5, 1.5 ** -0.5])
    worst_a, errs = 0.0, {}
    for name, Fb in (("uniaxial", Fu), ("general", F_GEN)):
        e0 = dev(0.5 * np.real(logm(Fb @ Fb.T)))
        for mname, m in (("one", one()), ("two", two())):
            N = 200
            dt = 5 * TAU1 / N
            outs, _ = run(m, [Fb] * (N + 1), [0.0] + [dt] * N)
            ref0 = 2 * np.einsum("i,jk->ijk", m.mu, e0)
            for k, o in enumerate(outs):
                ref = sum(ref0[i] * (1 + dt / m.tau[i]) ** (-k) for i in range(len(m.mu)))
                worst_a = max(worst_a, float(np.linalg.norm(o.diagnostics["kirchhoff_branches"][0] - ref)
                                             / np.linalg.norm(ref0.sum(axis=0))))
        for N in (50, 100, 200, 400):
            dt = 5 * TAU1 / N
            outs, _ = run(one(), [Fb] * (N + 1), [0.0] + [dt] * N)
            t = np.arange(N + 1) * dt
            ref0 = 2 * MU1 * e0
            errs[(name, N)] = max(
                float(np.linalg.norm(o.diagnostics["kirchhoff_branches"][0] - ref0 * math.exp(-tk / TAU1))
                      / np.linalg.norm(ref0)) for o, tk in zip(outs, t))
    ratios = {name: [errs[(name, N)] / errs[(name, 2 * N)] for N in (50, 100, 200)] for name in ("uniaxial", "general")}
    print(f"\nV03 (a) worst {worst_a:.2e}; (b) ratios {ratios}")
    assert worst_a <= 1e-12
    assert all(1.6 <= r <= 2.4 for rr in ratios.values() for r in rr)


# --------------------------------------------------------------------------------------------------------- V04/V05
def test_V04_V05_dissipation_rotation_and_det_fv():
    Tp = 2 * TAU1
    out = {}
    detmax = 0.0
    for N in (100, 200, 400):
        ts = np.linspace(0, 2 * Tp, N + 1)
        Fs = [I3 + 0.5 * (1 - math.cos(2 * math.pi * t / Tp)) * (F_GEN - I3) for t in ts]
        m = two()
        outs, _ = run(m, Fs[1:], np.diff(ts))
        W = sum(float(np.einsum("ij,ij->", 0.5 * (Pa + o.stress[0]), Fb - Fa))
                for Pa, o, Fa, Fb in zip([np.zeros((3, 3))] + [o.stress[0] for o in outs[:-1]], outs, Fs[:-1], Fs[1:]))
        D = np.array([float(o.dissipation[0]) for o in outs])
        psi_end = float(outs[-1].energy[0])
        out[N] = (abs(W - psi_end - D.sum()) / D.sum(), D.min(), D.sum())
        detmax = max(detmax, max(float(o.diagnostics["det_Fv_minus_1"][0]) for o in outs))
    ratios = [out[N][0] / out[2 * N][0] for N in (100, 200)]
    print(f"\nV04 e(N), D_min, sum D: {out}; ratios {ratios}")
    assert all(v[1] >= 0.0 and v[2] > 0.0 for v in out.values())
    assert all(r >= 1.6 for r in ratios)
    axis = RNG.normal(size=3)
    N = 64
    dt = 5 * TAU1 / N
    held, sh = run(two(), [F_GEN] * (N + 1), [0.0] + [dt] * N)
    Rs = [rot(axis, 2 * math.pi * k / N) for k in range(N + 1)]
    rotd, sr = run(two(), [R @ F_GEN for R in Rs], [0.0] + [dt] * N)
    eT = max(float(np.linalg.norm(b.diagnostics["kirchhoff"][0] - R @ a.diagnostics["kirchhoff"][0] @ R.T)
                   / np.linalg.norm(a.diagnostics["kirchhoff"][0])) for a, b, R in zip(held, rotd, Rs))
    eF = max(float(np.linalg.norm(b["Fv"] - a["Fv"]) / np.linalg.norm(a["Fv"])) for a, b in zip(sh, sr))
    detmax = max(detmax, max(float(o.diagnostics["det_Fv_minus_1"][0]) for o in held + rotd))
    print(f"V04 rotation: tau {eT:.2e}, Fv {eF:.2e}; V05 max |det Fv - 1| {detmax:.2e}")
    assert eT <= 1e-11 and eF <= 1e-11
    assert detmax <= 1e-10
    m = two()
    for bad in (np.diag([-1.0, 1.0, 1.0]), np.full((3, 3), np.nan)):
        with pytest.raises(InadmissibleState):
            m.update(bad[None], m.initial_state(1), rq(0.0, 1.0))


# --------------------------------------------------------------------------------------------------------- V06
def test_V06_full_residual():
    m = two()
    Fs = random_path(30)
    outs, states = run(m, Fs, [0.5] * 30)
    wF = wP = 0.0
    for F, o, s0, s1 in zip(Fs, outs, states[:-1], states[1:]):
        tau = eq_kirchhoff(F)
        for i in range(2):
            Fv0, Fv1 = s0["Fv"][0, i], s1["Fv"][0, i]
            Fe = F @ np.linalg.inv(Fv1)
            Ce = Fe.T @ Fe
            Me = 2 * m.mu[i] * dev(0.5 * np.real(logm(Ce)))
            wF = max(wF, float(np.linalg.norm(Fv1 - expm(0.5 * dev(Me) / (2 * m.eta[i])) @ Fv0)
                               / np.linalg.norm(Fv0)))
            tau = tau + Fe @ np.linalg.solve(Ce, Me) @ Fe.T
        P_ref = tau @ np.linalg.inv(F).T
        wP = max(wP, float(np.linalg.norm(o.stress[0] - P_ref) / np.linalg.norm(P_ref)))
    print(f"\nV06 Fv residual {wF:.2e}, P residual {wP:.2e}")
    assert wF <= 1e-10 and wP <= 1e-10


# --------------------------------------------------------------------------------------------------------- V07
def fd_error(m, F, st, req_t, req, ndir: int = 6) -> float:
    A = m.update(F[None], st, req_t).tangent[0]
    worst = 0.0
    for _ in range(ndir):
        Hd = RNG.normal(size=(3, 3))
        Hd /= np.linalg.norm(Hd)
        an = np.einsum("iJkL,kL->iJ", A, Hd)
        best = math.inf
        for h in (1e-5, 1e-6, 1e-7, 1e-8):
            Pp = m.update((F + h * Hd)[None], st, req).stress[0]
            Pm = m.update((F - h * Hd)[None], st, req).stress[0]
            best = min(best, float(np.linalg.norm(an - (Pp - Pm) / (2 * h)) / np.linalg.norm(an)))
        worst = max(worst, best)
    return worst


def test_V07_tangent_fd():
    print()
    for name, m in (("one", one()), ("two", two())):
        Fs = random_path(4)
        _, states = run(m, Fs, [1.0] * 4)
        F = Fs[-1] + 0.02 * RNG.uniform(-1, 1, (3, 3))
        for dt in (1.0, 0.0):
            err = fd_error(m, F, states[-1], rq(4.0, dt, tangent=True), rq(4.0, dt))
            print(f"V07 {name} dt = {dt:g}: worst rel {err:.2e}")
            assert err <= 1e-6


# --------------------------------------------------------------------------------------------------------- V08
def test_V08_objectivity():
    m = two()
    Fs = random_path(30)
    axis = RNG.normal(size=3)
    Qs = [rot(axis, 0.37 * (k + 1)) for k in range(30)]
    o1, s1 = run(m, Fs, [0.5] * 30)
    o2, s2 = run(m, [Q @ F for Q, F in zip(Qs, Fs)], [0.5] * 30)
    eP = max(float(np.linalg.norm(b.stress[0] - Q @ a.stress[0]) / np.linalg.norm(a.stress[0]))
             for a, b, Q in zip(o1, o2, Qs))
    eF = max(float(np.linalg.norm(b["Fv"] - a["Fv"]) / np.linalg.norm(a["Fv"])) for a, b in zip(s1, s2))
    print(f"\nV08 P {eP:.2e}, Fv {eF:.2e}")
    assert eP <= 1e-11 and eF <= 1e-11


# --------------------------------------------------------------------------------------------------------- V09
def test_V09_restart_failure_batch_shift_refusals():
    m = two()
    Fs = random_path(20)
    _, s20 = run(m, Fs, [0.5] * 20)
    _, s10 = run(m, Fs[:10], [0.5] * 10)
    _, s1010 = run(m, Fs[10:], [0.5] * 10, st={k: v.copy() for k, v in s10[-1].items()}, t0=5.0)
    assert np.array_equal(s20[-1]["Fv"], s1010[-1]["Fv"])
    st = s10[-1]
    snap = st["Fv"].copy()
    with pytest.raises(InadmissibleState):
        m.update(np.diag([-1.0, 1.0, 1.0])[None], st, rq(5.0, 0.5))
    assert np.array_equal(st["Fv"], snap)
    Fb = np.stack(Fs[:6])
    stb = {"Fv": np.concatenate([s["Fv"] for s in s20[:6]])}
    ob = m.update(Fb, stb, rq(0.0, 0.5, tangent=True))
    eb = 0.0
    for i in range(6):
        oi = m.update(Fb[i:i + 1], {"Fv": stb["Fv"][i:i + 1]}, rq(0.0, 0.5, tangent=True))
        for a, b in ((ob.stress[i], oi.stress[0]), (ob.tangent[i], oi.tangent[0]),
                     (ob.trial_state["Fv"][i], oi.trial_state["Fv"][0])):
            eb = max(eb, float(np.linalg.norm(a - b) / np.linalg.norm(b)))
    shift = WLFShift(T_ref=300.0, C1=17.44, C2=51.6)
    aT = float(shift.aT(320.0))
    mu = np.array([0.5e6, 0.2e6])
    ms = FiniteMaxwellHencky(eq(), mu, mu * np.array([10.0, 1.0]), shift=shift)
    o_s = ms.update(Fs[3][None], s20[3], MaterialRequest(step=TimeStep(1.5, 0.5, temperature=320.0,
                                                                       temperature_prev=320.0)))
    o_i = m.update(Fs[3][None], s20[3], MaterialRequest(step=TimeStep(1.5, 0.5 / aT)))
    es = max(float(np.linalg.norm(o_s.stress[0] - o_i.stress[0]) / np.linalg.norm(o_i.stress[0])),
             float(np.linalg.norm(o_s.trial_state["Fv"] - o_i.trial_state["Fv"]) / np.linalg.norm(o_i.trial_state["Fv"])))
    print(f"\nV09 batch vs single {eb:.2e}; WLF shift (a_T = {aT:.3e}) vs isothermal dt/a_T {es:.2e}")
    assert eb <= 1e-12 and es <= 1e-13
    with pytest.raises(ValueError):
        FiniteMaxwellHencky(NeoHooke(0.3), 1.0, 1.0)
    with pytest.raises(ValueError):
        FiniteMaxwellHencky(eq(), [1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        FiniteMaxwellHencky(eq(), 1.0, 0.0)
    with pytest.raises(ValueError):
        m.update(I3[None], m.initial_state(1), MaterialRequest())


# --------------------------------------------------------------------------------------------------------- V10
def test_V10_fe_affine_relaxation():
    mesh = perturb(box(2, 2, 2), 0.06, seed=10)
    model = two()
    hp = HistoryProblem(mesh, model)
    Fb = I3 + 0.1 * (F_GEN - I3) / np.linalg.norm(F_GEN - I3)
    nodes = mesh.boundary_nodes()
    U = mesh.points @ (Fb - I3).T
    dofs = np.concatenate([3 * nodes + c for c in range(3)])
    vals = np.concatenate([U[nodes, c] for c in range(3)])
    o = np.argsort(dofs)
    interior = np.setdiff1d(np.arange(mesh.n_nodes), nodes)
    st = model.initial_state(1)
    eu = eS = 0.0
    t = 0.0
    for k in range(11):
        dt = 0.0 if k == 0 else 2.0
        r = hp.step(TimeStep(t, dt), prescribed=(dofs[o], vals[o]), tol=1e-11)
        mp = model.update(Fb[None], st, rq(t, dt))
        st = {kk: v.copy() for kk, v in mp.trial_state.items()}
        S3 = np.linalg.solve(Fb, mp.stress[0])
        Sref = np.array([S3[0, 0], S3[1, 1], S3[2, 2], S3[1, 2], S3[0, 2], S3[0, 1]])
        u = r.u.reshape(-1, 3)
        eu = max(eu, float(np.abs(u[interior] - U[interior]).max() / np.abs(U).max()))
        eS = max(eS, float(np.abs(r.stress.reshape(-1, 6) - Sref).max() / np.abs(Sref).max()))
        t += dt
    print(f"\nV10 interior u {eu:.2e}, S {eS:.2e}")
    assert eu <= 1e-10 and eS <= 1e-9
