"""ASM F2 (rate part): finite Perzyna viscoplasticity with Hencky elasticity (preregistration
docs/foundations/prereg/ASM_F2_finite_perzyna.md; check IDs P01–P09; P10 is the regression run)."""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest
from scipy.linalg import expm, logm

from toporlogy.core.constitutive import MaterialRequest, TimeStep
from toporlogy.core.finite_plasticity import FiniteJ2Hencky, FinitePerzynaHencky
from toporlogy.fem.mesh.history import HistoryProblem
from toporlogy.fem.mesh.mesh import box

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203-f2:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


E, NU = 200e9, 0.3
K, G = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
SY, H, SREF = 250e6, 1e9, 100e6
T_RELAX = 10.0
TAU0_P02 = T_RELAX * (E + H) / SREF
EDOT = 2.5e-5
I3 = np.eye(3)


def perz(tau0: float, m: float = 1.0) -> FinitePerzynaHencky:
    return FinitePerzynaHencky(K, G, SY, H, tau0, SREF, m)


def dev(A: np.ndarray) -> np.ndarray:
    return A - np.trace(A) / 3.0 * I3


def rot(axis: np.ndarray, t: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    W = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return expm(t * W)


def random_path(n: int, amp: float = 0.012) -> list[np.ndarray]:
    Hs, Hk = [], np.zeros((3, 3))
    for _ in range(n):
        Hk = Hk + amp * RNG.uniform(-1, 1, (3, 3))
        Hs.append(I3 + Hk)
    return Hs


def req(t: float, dt: float, tangent: bool = False) -> MaterialRequest:
    return MaterialRequest(energy=True, tangent=tangent, step=TimeStep(t, dt))


def run(m, Fs, dt: float = 1.0):
    st = m.initial_state(1)
    outs, states = [], [st]
    for k, F in enumerate(Fs):
        out = m.update(F[None], st, req(k * dt, dt))
        st = {kk: v.copy() for kk, v in out.trial_state.items()}
        outs.append(out)
        states.append(st)
    return outs, states


def closed_form(t: float, edot: float = EDOT, T: float = T_RELAX) -> float:
    ty = SY / (E * edot)
    if t <= ty:
        return E * edot * t
    s = t - ty
    p = E * edot / (E + H) * (s - T * (-math.expm1(-s / T)))
    return E * (edot * t - p)


def uniaxial_path(m, times: np.ndarray, edot: float = EDOT):
    """Uniaxial Kirchhoff stress path at constant log-strain rate; returns τ11 per step and outputs."""
    st, lt, out_t = m.initial_state(1), 1.0, []
    outs = []
    for t0, t1 in zip(times[:-1], times[1:]):
        lam = math.exp(edot * t1)
        for _ in range(30):
            F = np.diag([lam, lt, lt])
            out = m.update(F[None], st, req(t0, t1 - t0, tangent=True))
            if abs(out.diagnostics["kirchhoff"][0, 1, 1]) <= 1e-12 * SY:
                break
            A = out.tangent[0]
            lt -= out.stress[0, 1, 1] / (A[1, 1, 1, 1] + A[1, 1, 2, 2])
        assert abs(out.diagnostics["kirchhoff"][0, 1, 1]) <= 1e-10 * SY
        st = {kk: v.copy() for kk, v in out.trial_state.items()}
        out_t.append(float(out.diagnostics["kirchhoff"][0, 0, 0]))
        outs.append(out)
    return np.array(out_t), outs


def times_grid(N: int, edot: float = EDOT, e_end: float = 0.02) -> np.ndarray:
    ty, tend = SY / (E * edot), e_end / edot
    return np.concatenate([[0.0], np.linspace(ty, tend, N + 1)])


# --------------------------------------------------------------------------------------------------------- P01
def test_P01_rate_independent_limit_asymptotic():
    Fs = random_path(30)
    o_ri, _ = run(FiniteJ2Hencky(K, G, SY, H), Fs)

    def d(tau0: float, m: float) -> float:
        o, _ = run(perz(tau0, m), Fs)
        return max(float(np.linalg.norm(a.stress[0] - b.stress[0]) / np.linalg.norm(b.stress[0]))
                   for a, b in zip(o, o_ri))

    for m, taus, lo, hi in ((1.0, (1.0, 1e-2, 1e-4, 1e-6), 0.95, 1.05), (3.0, (1e-2, 1e-5, 1e-8), 0.30, 0.37)):
        ds = [d(t, m) for t in taus]
        dec = math.log10(taus[0] / taus[1])
        slopes = [math.log10(ds[i] / ds[i + 1]) / dec for i in range(len(ds) - 1)]
        print(f"\nP01 m = {m:g}: d {[f'{x:.2e}' for x in ds]}, slopes {[f'{s:.3f}' for s in slopes]}")
        assert all(lo <= s <= hi for s in slopes)


# --------------------------------------------------------------------------------------------------------- P02
def test_P02_dt_convergence_closed_form():
    errs = {}
    for N in (100, 200, 400, 800):
        ts = times_grid(N)
        tau, outs = uniaxial_path(perz(TAU0_P02), ts)
        ref = np.array([closed_form(t) for t in ts[1:]])
        errs[N] = float(np.abs(tau - ref).max()) / SY
        if N == 800:
            pend, tend = float(outs[-1].trial_state["p"][0]), tau[-1]
    ratios = [errs[N] / errs[2 * N] for N in (100, 200, 400)]
    print(f"\nP02 e(N) {errs}, ratios {ratios}; N = 800 end: tau11 {tend / 1e6:.3f} MPa (hand 318.4), p {pend:.6f} "
          f"(hand 0.018408)")
    assert all(1.6 <= r <= 2.4 for r in ratios)


# --------------------------------------------------------------------------------------------------------- P03
def test_P03_rate_sweep():
    ends, worst = [], 0.0
    for edot in (2.5e-7, 2.5e-6, 2.5e-5, 2.5e-4):
        ts = times_grid(400, edot)
        tau, _ = uniaxial_path(perz(TAU0_P02), ts, edot)
        ref = closed_form(float(ts[-1]), edot)
        worst = max(worst, abs(tau[-1] - ref) / SY)
        ends.append(tau[-1])
    print(f"\nP03 tau11(0.02) {[round(x / 1e6, 4) for x in ends]} MPa; worst |end - closed form|/sy {worst:.2e}")
    assert all(b > a for a, b in zip(ends[:-1], ends[1:]))
    assert worst <= 1e-3


# --------------------------------------------------------------------------------------------------------- P04
def test_P04_zero_dt_probe():
    m = perz(10.0)
    F1 = np.diag([1.02, 0.993, 0.99]) + 0.01 * np.outer([0, 0, 1], [1, 0, 0])
    out1 = m.update(F1[None], m.initial_state(1), req(0.0, 1.0))
    st = {k: v.copy() for k, v in out1.trial_state.items()}
    assert st["p"][0] > 0
    F2 = F1 + 0.01 * np.outer([1, 0, 0], [1, 0, 0])
    o = m.update(F2[None], st, req(1.0, 0.0))
    el = FiniteJ2Hencky(K, G, 1e12, H).update(F2[None], st, MaterialRequest(tangent=False))
    e = float(np.linalg.norm(o.stress[0] - el.stress[0]) / np.linalg.norm(el.stress[0]))
    print(f"\nP04 dt = 0: stress vs elastic trial {e:.2e}, plastic flag {o.diagnostics['plastic'][0]}")
    assert all(np.array_equal(o.trial_state[k], st[k]) for k in st)
    assert e <= 1e-12


# --------------------------------------------------------------------------------------------------------- P05
def full_residual(m, F, st_n, out, dt: float, tau0: float, mexp: float) -> dict[str, float]:
    Fp_n, p_n = st_n["Fp"][0], float(st_n["p"][0])
    Fp, p = out.trial_state["Fp"][0], float(out.trial_state["p"][0])
    dp = p - p_n
    Fe = F @ np.linalg.inv(Fp)
    Ee = 0.5 * np.real(logm(Fe.T @ Fe))
    M = 2 * G * dev(Ee) + K * np.trace(Ee) * I3
    q = math.sqrt(1.5) * np.linalg.norm(dev(M))
    f = q - (SY + H * p)
    r = {"detFp": abs(float(np.linalg.det(Fp)) - 1.0)}
    if dp > 0:
        N = 1.5 * dev(M) / q
        r["Fp"] = float(np.linalg.norm(Fp - expm(dp * N) @ Fp_n) / np.linalg.norm(Fp_n))
        r["rate"] = abs(dp - dt / tau0 * (max(f, 0.0) / SREF) ** mexp) / dp
    else:
        r["Fp"] = float(np.linalg.norm(Fp - Fp_n))
        r["rate"] = 0.0
    return r


def test_P05_full_residual_and_P08_dissipation():
    tau0 = 10.0
    for mexp in (1.0, 3.0):
        m = perz(tau0, mexp)
        Fs = random_path(30)
        outs, states = run(m, Fs)
        worst = {"detFp": 0.0, "Fp": 0.0, "rate": 0.0}
        nflow, dmin = 0, math.inf
        for F, o, s in zip(Fs, outs, states[:-1]):
            for k, v in full_residual(m, F, s, o, 1.0, tau0, mexp).items():
                worst[k] = max(worst[k], v)
            nflow += int(o.diagnostics["plastic"][0])
            dmin = min(dmin, float(o.dissipation[0]))
        over = max(float(o.diagnostics["overstress"][0]) for o in outs)
        print(f"\nP05 m = {mexp:g}: flowing {nflow}/30, max overstress {over / 1e6:.3f} MPa, worst {worst}, "
              f"D_min {dmin:.3e}")
        assert nflow > 0
        assert worst["Fp"] <= 1e-10 and worst["rate"] <= 1e-9 and worst["detFp"] <= 1e-10
        assert dmin >= 0.0
    _, outs = uniaxial_path(perz(TAU0_P02), times_grid(100))
    dmin = min(float(o.dissipation[0]) for o in outs)
    print(f"P08 uniaxial path D_min {dmin:.3e}")
    assert dmin >= 0.0


# --------------------------------------------------------------------------------------------------------- P06
def test_P06_objectivity():
    Fs = random_path(30)
    axis = RNG.normal(size=3)
    Qs = [rot(axis, 0.37 * (k + 1)) for k in range(30)]
    for mexp in (1.0, 3.0):
        m = perz(10.0, mexp)
        o1, s1 = run(m, Fs)
        o2, s2 = run(m, [Q @ F for Q, F in zip(Qs, Fs)])
        eP = max(float(np.linalg.norm(b.stress[0] - Q @ a.stress[0]) / np.linalg.norm(a.stress[0]))
                 for a, b, Q in zip(o1, o2, Qs))
        eF = max(float(np.linalg.norm(b["Fp"] - a["Fp"]) / np.linalg.norm(a["Fp"])) for a, b in zip(s1, s2))
        ep = max(abs(float(b["p"][0] - a["p"][0])) / float(a["p"][0]) for a, b in zip(s1[1:], s2[1:]) if a["p"][0] > 0)
        print(f"\nP06 m = {mexp:g}: P {eP:.2e}, Fp {eF:.2e}, p {ep:.2e}")
        assert eP <= 1e-11 and eF <= 1e-11 and ep <= 1e-11


# --------------------------------------------------------------------------------------------------------- P07
def fd_error(m, F, st, rq_t: MaterialRequest, rq: MaterialRequest, ndir: int = 6) -> float:
    A = m.update(F[None], st, rq_t).tangent[0]
    worst = 0.0
    for _ in range(ndir):
        Hd = RNG.normal(size=(3, 3))
        Hd /= np.linalg.norm(Hd)
        an = np.einsum("iJkL,kL->iJ", A, Hd)
        best = math.inf
        for h in (1e-5, 1e-6, 1e-7, 1e-8):
            Pp = m.update((F + h * Hd)[None], st, rq).stress[0]
            Pm = m.update((F - h * Hd)[None], st, rq).stress[0]
            best = min(best, float(np.linalg.norm(an - (Pp - Pm) / (2 * h)) / np.linalg.norm(an)))
        worst = max(worst, best)
    return worst


def test_P07_tangent_fd():
    F0 = np.diag([1.02, 0.993, 0.995]) + 0.004 * np.outer([1, 0, 0], [0, 0, 1])
    Fpl = np.diag([1.03, 0.99, 0.992]) + 0.006 * np.outer([0, 1, 0], [1, 0, 0])
    Fel = np.diag([1.0195, 0.993, 0.995]) + 0.004 * np.outer([1, 0, 0], [0, 0, 1])
    print()
    for mexp in (1.0, 3.0):
        m = perz(10.0, mexp)
        o0 = m.update(F0[None], m.initial_state(1), req(0.0, 1.0))
        st = {k: v.copy() for k, v in o0.trial_state.items()}
        rq_t, rq = req(1.0, 1.0, tangent=True), req(1.0, 1.0)
        assert m.update(Fpl[None], st, rq).diagnostics["plastic"][0] == 1.0
        assert m.update(Fel[None], st, rq).diagnostics["plastic"][0] == 0.0
        for name, F in (("flowing", Fpl), ("elastic", Fel)):
            err = fd_error(m, F, st, rq_t, rq)
            print(f"P07 m = {mexp:g} {name}: worst rel {err:.2e}")
            assert err <= 1e-6


# --------------------------------------------------------------------------------------------------------- P09
def test_P09_fe_homogeneous_bar_equals_material_point():
    L = 2.0
    ts = times_grid(100)
    tau_mp, _ = uniaxial_path(perz(TAU0_P02), ts)
    m = box(2, 1, 1, L, 1.0, 1.0)
    hp = HistoryProblem(m, perz(TAU0_P02))
    P = m.points
    sup = sorted([3 * n + c for c in range(3) for n in np.flatnonzero(np.isclose(P[:, c], 0.0))])
    rx = [3 * n for n in np.flatnonzero(np.isclose(P[:, 0], L))]
    worst = 0.0
    for k, (t0, t1) in enumerate(zip(ts[:-1], ts[1:])):
        lam = math.exp(EDOT * t1)
        dofs = np.array(sup + rx)
        vals = np.concatenate([np.zeros(len(sup)), np.full(len(rx), L * (lam - 1.0))])
        o = np.argsort(dofs)
        r = hp.step(TimeStep(float(t0), float(t1 - t0)), prescribed=(dofs[o], vals[o]), tol=1e-11)
        S = r.stress.reshape(-1, 6)
        worst = max(worst, float(np.abs(lam * lam * S[:, 0] - tau_mp[k]).max()) / SY)
    print(f"\nP09 FE vs material point worst |tau11|/sy {worst:.2e}")
    assert worst <= 1e-8
