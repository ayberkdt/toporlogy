"""ASM C1/C2: Chaboche cyclic plasticity and Hill48 anisotropic plasticity (preregistration
docs/foundations/prereg/ASM_C1C2_cyclic_hill.md; check IDs C01–C14, H20–H27)."""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest

from toporlogy.core import tensor as T
from toporlogy.core.constitutive import Kinematics, MaterialRequest, ReturnMappingFailure, drive_material_point
from toporlogy.core.cyclic_plasticity import Chaboche, Hill48, hill_matrix
from toporlogy.core.viscoplastic import PhysicalJ2

from test_history_more_models import _force_case

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


MPA = 1e6
K0, G0 = 166.67e9, 76.92e9
E0 = 9.0 * K0 * G0 / (3.0 * K0 + G0)
SY = 200 * MPA
HILL_COEF = (0.25, 0.35, 0.65, 1.2, 1.5, 1.8)
HSY = 250 * MPA
VA = np.array([0, 1, 2, 1, 0, 0])
VB = np.array([0, 1, 2, 2, 2, 1])
EYE = np.eye(3)
REQ = MaterialRequest(energy=True, tangent=True)
REQ_NT = MaterialRequest(energy=True, tangent=False)


def chab_full(gamma=(500.0, 50.0), **kw) -> Chaboche:
    return Chaboche(K0, G0, SY, C=(60e9, 5e9), gamma=gamma, Q=50 * MPA, b=10.0, **kw)


def chab_one(gamma: float = 100.0) -> Chaboche:
    return Chaboche(K0, G0, SY, C=(12e9,), gamma=(gamma,))


def hill(rotation=None, perfect: bool = False, coef=HILL_COEF) -> Hill48:
    if perfect:
        return Hill48(K0, G0, HSY, coef, rotation=rotation)
    return Hill48(K0, G0, HSY, coef, hardening=1e9, saturation_stress=300 * MPA, saturation_rate=20.0,
                  rotation=rotation)


def t_of_v(e6: np.ndarray) -> np.ndarray:
    """Engineering Voigt strain (..., 6) → symmetric tensor (..., 3, 3)."""
    e6 = np.asarray(e6, float)
    out = np.zeros(e6.shape[:-1] + (3, 3))
    for a, (i, j) in enumerate(zip(VA, VB, strict=True)):
        v = e6[..., a] if i == j else 0.5 * e6[..., a]
        out[..., i, j] = v
        out[..., j, i] = v
    return out


def rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def dev(A: np.ndarray) -> np.ndarray:
    return A - (np.trace(A, axis1=-2, axis2=-1) / 3.0)[..., None, None] * EYE


def ddot(A, B):
    return np.einsum("...ij,...ij->...", A, B)


def random_path(nsteps: int, n: int = 1, size: float = 2e-3) -> list[np.ndarray]:
    inc = RNG.normal(size=(nsteps, n, 3, 3))
    inc = 0.5 * (inc + np.swapaxes(inc, -1, -2))
    inc *= size / np.sqrt(ddot(inc, inc))[..., None, None]
    return list(np.cumsum(inc, axis=0))


def walk(model, path, state=None, req=REQ):
    """[(update, committed before the step, eps)] along a strain path (each eps (n, 3, 3))."""
    st = model.initial_state(len(path[0])) if state is None else state
    out = []
    for e in path:
        u = model.update(e, st, req)
        out.append((u, st, e))
        st = u.trial_state
    return out


def uniaxial(model, sig):
    s = np.zeros((len(sig), 6))
    s[:, 0] = sig
    return drive_material_point(model, np.zeros_like(s), s, np.zeros(6, bool), tol=1e-12 * float(np.abs(s).max()))


def ep11(state) -> float:
    return float(np.asarray(state["plastic_strain"]).reshape(3, 3)[0, 0])


def fd_tangent(model, eps, committed, h):
    """Central FD of the Voigt stress in the engineering Voigt strain at one point."""
    C = np.zeros((6, 6))
    for a in range(6):
        d = np.zeros(6)
        d[a] = h
        dt = t_of_v(d)[None]
        sp = model.update(eps + dt, committed, REQ_NT).stress[0][VA, VB]
        sm = model.update(eps - dt, committed, REQ_NT).stress[0][VA, VB]
        C[:, a] = (sp - sm) / (2.0 * h)
    return C


def energy_checks(model, steps, sy):
    """C10/H27: D >= sy dp (1 - 1e-12) and the discrete energy identity; returns (min margin, max identity err)."""
    worst_margin, worst_id = np.inf, 0.0
    psi_prev = np.zeros(len(steps[0][2]))
    eps_prev = np.zeros_like(steps[0][2])
    for u, st, e in steps:
        p_n, p = np.asarray(st["alpha"]), np.asarray(u.trial_state["alpha"])
        dp = p - p_n
        D = u.dissipation
        worst_margin = min(worst_margin, float(np.min(D - sy * dp * (1.0 - 1e-12))))
        de = e - eps_prev
        dee = de - (u.trial_state["plastic_strain"] - np.asarray(st["plastic_strain"]))
        tr = np.trace(dee, axis1=1, axis2=2)
        half = 0.5 * (model.K * tr ** 2 + 2.0 * model.G * ddot(dev(dee), dev(dee)))
        lhs = ddot(u.stress, de) - (u.energy - psi_prev) - D
        scale = np.maximum.reduce([np.abs(ddot(u.stress, de)), np.abs(psi_prev), np.abs(u.energy)])
        worst_id = max(worst_id, float(np.max(np.abs(lhs - half) / scale)))
        psi_prev, eps_prev = u.energy, e
    return worst_margin, worst_id


# ===================================================================================================== Chaboche
def test_c01_linear_kinematic_uniaxial_exact() -> None:
    C = 60e9
    m = Chaboche(K0, G0, SY, C=(C,), gamma=(0.0,))
    sig = np.arange(1, 31) * (SY + 300 * MPA) / 30
    mp = uniaxial(m, sig)
    ref = sig / E0 + np.where(sig > SY, (sig - SY) / C, 0.0)
    err = rel(mp.strain[:, 0], ref)
    print(f"C01 {err:.2e}")
    assert err <= 1e-10


def _c02_err(N: int) -> float:
    C, g = 12e9, 100.0
    m = Chaboche(K0, G0, SY, C=(C,), gamma=(g,))
    sig = np.concatenate([[SY], SY + 0.8 * C / g * np.arange(1, N + 1) / N])
    mp = uniaxial(m, sig)
    exact = math.log(5.0) / g
    return (ep11(mp.states[-1]) - exact) / exact


def test_c02_monotonic_af_rectangle_rule_order() -> None:
    e320, e640 = _c02_err(320), _c02_err(640)
    print(f"C02 e320={e320:.4e} e640={e640:.4e} N*e640={640 * e640:.5f} ratio={e320 / e640:.4f}")
    assert e640 > 0.0
    assert 0.98 <= 640 * e640 <= 1.01
    assert 1.9 <= e320 / e640 <= 2.1


def test_c02b_voce_only_equals_physical_j2() -> None:
    a = Chaboche(K0, G0, SY, Q=50 * MPA, b=10.0)
    j = PhysicalJ2(K0, G0, SY, saturation_stress=SY + 50 * MPA, saturation_rate=10.0)
    path = random_path(12, n=4)
    wa, wj = walk(a, path), walk(j, path)
    assert sum(float(u.diagnostics["plastic"].sum()) for u, _, _ in wa) > 0
    es = max(rel(ua.stress, uj.stress) for (ua, _, _), (uj, _, _) in zip(wa, wj, strict=True))
    ee = max(rel(ua.trial_state["plastic_strain"], uj.trial_state["plastic_strain"])
             for (ua, _, _), (uj, _, _) in zip(wa, wj, strict=True) if np.any(uj.trial_state["alpha"] > 0))
    ep = max(rel(ua.trial_state["alpha"], uj.trial_state["alpha"])
             for (ua, _, _), (uj, _, _) in zip(wa, wj, strict=True) if np.any(uj.trial_state["alpha"] > 0))
    ec = max(rel(ua.tangent, uj.tangent) for (ua, _, _), (uj, _, _) in zip(wa, wj, strict=True))
    print(f"C02b stress {es:.2e} ep {ee:.2e} p {ep:.2e} tangent {ec:.2e}")
    assert es <= 1e-11 and ee <= 1e-11 and ep <= 1e-11
    assert ec <= 1e-10


def test_c02c_linear_kinematic_equals_isotropic_on_radial_path() -> None:
    C = 20e9
    a = Chaboche(K0, G0, SY, C=(C,), gamma=(0.0,))
    j = PhysicalJ2(K0, G0, SY, hardening=C)
    E = RNG.normal(size=(3, 3))
    E = 0.5 * (E + E.T)
    E *= 1.0 / np.sqrt(ddot(E, E))
    path = [t * 1e-3 * E[None] for t in np.linspace(1.0, 12.0, 12)]
    wa, wj = walk(a, path), walk(j, path)
    assert wa[-1][0].diagnostics["plastic"][0] == 1.0
    es = max(rel(ua.stress, uj.stress) for (ua, _, _), (uj, _, _) in zip(wa, wj, strict=True))
    ee = rel(wa[-1][0].trial_state["plastic_strain"], wj[-1][0].trial_state["plastic_strain"])
    print(f"C02c stress {es:.2e} ep {ee:.2e}")
    assert es <= 1e-11 and ee <= 1e-11


def test_c03_bauschinger_linear_kinematic() -> None:
    C = 60e9
    m = Chaboche(K0, G0, SY, C=(C,), gamma=(0.0,))
    smax = SY + 150 * MPA
    sig = np.concatenate([np.arange(1, 36) * smax / 35, [smax - 2 * SY + 1 * MPA, smax - 2 * SY - 1 * MPA]])
    mp = uniaxial(m, sig)
    s_top, s_el, s_pl = mp.states[34], mp.states[35], mp.states[36]
    assert np.array_equal(np.asarray(s_top["plastic_strain"]), np.asarray(s_el["plastic_strain"]))
    d = ep11(s_pl) - ep11(s_el)
    err = abs(d - (-1 * MPA / C)) / (1 * MPA / C)
    print(f"C03 reverse plastic increment rel err {err:.2e}")
    assert err <= 1e-9


def _shear_loop(N: int, cycles: int = 6, amp: float = 0.02):
    m = chab_one()
    half = [np.linspace(amp, -amp, N + 1)[1:], np.linspace(-amp, amp, N + 1)[1:]]
    g = np.concatenate([np.linspace(0.0, amp, N // 2 + 1)[1:]] + half * cycles)
    st = m.initial_state(1)
    tau, gp, steps = np.empty(len(g)), np.empty(len(g)), []
    for k, gk in enumerate(g):
        e = np.zeros((1, 3, 3))
        e[0, 0, 1] = e[0, 1, 0] = 0.5 * gk
        u = m.update(e, st, REQ_NT)
        steps.append((u, st, e))
        st = u.trial_state
        tau[k] = u.stress[0, 0, 1]
        gp[k] = 2.0 * st["plastic_strain"][0, 0, 1]
    last = slice(len(g) - 2 * N, len(g))
    tmax, tmin = tau[last].max(), tau[last].min()
    epa = (gp[last].max() - gp[last].min()) / (2.0 * math.sqrt(3.0))
    pred = SY + m.C[0] / m.gamma[0] * math.tanh(m.gamma[0] * epa)
    return abs(math.sqrt(3.0) * tmax - pred) / pred, tmax, tmin, m, steps


def test_c04_c05_stabilized_shear_loop() -> None:
    e1, *_ = _shear_loop(1000)
    e2, tmax, tmin, m, steps = _shear_loop(2000)
    print(f"C04 e1000={e1:.3e} e2000={e2:.3e} ratio={e1 / e2:.3f}; C05 asym={abs(tmax + tmin) / tmax:.2e}")
    assert e2 <= 2e-3
    assert 1.5 <= e1 / e2 <= 2.5
    assert abs(tmax + tmin) <= 1e-6 * tmax
    margin, _ = energy_checks(m, steps, SY)
    print(f"C10 (loop) min D - sy dp = {margin:.3e}")
    assert margin >= 0.0


def _ratchet(N: int, gamma: float):
    m = Chaboche(K0, G0, SY, C=(12e9,), gamma=(gamma,))
    smax, smin = 300 * MPA, -180 * MPA
    d = (smax - smin) / N
    up0 = np.arange(1, round(smax / d) + 1) * d
    down = smax - np.arange(1, N + 1) * d
    up = smin + np.arange(1, N + 1) * d
    sig = np.concatenate([up0, down, up, down, up])
    mp = uniaxial(m, sig)
    i1 = len(up0) - 1
    i2, i3 = i1 + 2 * N, i1 + 4 * N
    assert sig[i2] == smax and sig[i3] == smax
    return ep11(mp.states[i3]) - ep11(mp.states[i2])


def test_c06_ratcheting_closed_form_and_negative_control() -> None:
    delta = 0.01 * math.log(140.0 / 44.0)
    r480, r960 = _ratchet(480, 100.0), _ratchet(960, 100.0)
    e480, e960 = abs(r480 - delta) / delta, abs(r960 - delta) / delta
    lin = _ratchet(480, 0.0)
    print(f"C06 delta={delta:.6e} r480={r480:.6e} r960={r960:.6e} e480={e480:.3e} e960={e960:.3e} "
          f"ratio={e480 / e960:.3f}; C06n linear={lin:.2e}")
    assert e960 <= 2e-2
    assert 1.7 <= e480 / e960 <= 2.3
    assert abs(lin) <= 1e-12
    assert r960 > 0.5 * delta


def _c07_path():
    m = chab_full()
    steps = walk(m, random_path(12, n=3))
    return m, steps


def test_c07_backward_euler_equations_and_negative_control() -> None:
    m, steps = _c07_path()
    n_plastic, worst = 0, np.zeros(4)
    dir_gap = 0.0
    for u, st, e in steps:
        pl = u.diagnostics["plastic"] == 1.0
        sig, ep, X, p = u.stress, u.trial_state["plastic_strain"], u.trial_state["backstress"], u.trial_state["alpha"]
        ee = e - ep
        sig_ref = m.K * np.trace(ee, axis1=1, axis2=2)[:, None, None] * EYE + 2.0 * m.G * dev(ee)
        worst[3] = max(worst[3], rel(sig, sig_ref))
        if not pl.any():
            continue
        n_plastic += int(pl.sum())
        dep = (ep - st["plastic_strain"])[pl]
        dp = (p - st["alpha"])[pl]
        xi = dev(sig[pl]) - X[pl].sum(axis=1)
        q = math.sqrt(1.5) * np.sqrt(ddot(xi, xi))
        worst[0] = max(worst[0], rel(dep, 1.5 * dp[:, None, None] * xi / q[:, None, None]))
        lhs = X[pl] * (1.0 + m.gamma[None, :, None, None] * dp[:, None, None, None])
        rhs = st["backstress"][pl] + (2.0 / 3.0) * m.C[None, :, None, None] * dep[:, None]
        worst[1] = max(worst[1], rel(lhs, rhs))
        worst[2] = max(worst[2], float(np.max(np.abs(q - SY - m.R(p[pl]))) / SY))
        ee_n = e[pl] - st["plastic_strain"][pl]
        xi_tr = 2.0 * m.G * dev(ee_n) - st["backstress"][pl].sum(axis=1)
        n_tr = xi_tr / np.sqrt(ddot(xi_tr, xi_tr))[:, None, None]
        n_end = xi / np.sqrt(ddot(xi, xi))[:, None, None]
        dir_gap = max(dir_gap, float(np.max(np.sqrt(ddot(n_tr - n_end, n_tr - n_end)))))
    print(f"C07 plastic points {n_plastic}; flow {worst[0]:.2e} backstress {worst[1]:.2e} yield {worst[2]:.2e} "
          f"elastic law {worst[3]:.2e}; C07n trial-vs-end direction gap {dir_gap:.2e}")
    assert n_plastic > 0
    assert worst[0] <= 1e-10 and worst[1] <= 1e-10 and worst[2] <= 1e-10 and worst[3] <= 1e-12
    assert dir_gap > 1e-3


def test_c07r_rotation_covariance() -> None:
    m, steps = _c07_path()
    u, st, e = steps[6]
    Q = T.random_rotations(1, RNG)[0]
    rot = lambda A: Q @ A @ Q.T                                     # noqa: E731
    st_r = {"plastic_strain": rot(st["plastic_strain"]), "alpha": st["alpha"].copy(),
            "backstress": np.einsum("ip,nmpq,jq->nmij", Q, st["backstress"], Q)}
    ur = m.update(rot(e), st_r, REQ)
    err = max(rel(ur.stress, rot(u.stress)), rel(ur.trial_state["plastic_strain"], rot(u.trial_state["plastic_strain"])),
              rel(ur.trial_state["backstress"], np.einsum("ip,nmpq,jq->nmij", Q, u.trial_state["backstress"], Q)))
    print(f"C07r {err:.2e}")
    assert err <= 1e-11


def _plastic_points(m, steps, k=3):
    out = []
    for u, st, e in steps:
        for i in np.flatnonzero(u.diagnostics["plastic"] == 1.0):
            out.append((m, e[i:i + 1], {f: np.asarray(v)[i:i + 1] for f, v in st.items()}, u.tangent[i]))
    return out[-k:]


@pytest.mark.parametrize("gamma", [(500.0, 50.0), (0.0, 0.0)])
def test_c08_tangent_vs_fd(gamma) -> None:
    m = chab_full(gamma=gamma)
    steps = walk(m, random_path(12, n=2))
    pts = _plastic_points(m, steps)
    assert pts
    worst, asym = 0.0, 0.0
    for mm, e, st, C in pts:
        worst = max(worst, min(rel(fd_tangent(mm, e, st, h), C) for h in (1e-5, 1e-6, 1e-7, 1e-8, 1e-9)))
        asym = max(asym, float(np.linalg.norm(C - C.T) / np.linalg.norm(C)))
    print(f"C08 gamma={gamma} FD {worst:.2e}; C08s asymmetry {asym:.2e}")
    assert worst <= 1e-6
    if gamma[0] == 0.0:
        assert asym <= 1e-12
    else:
        assert asym > 1e-8


def test_c09_local_failure_leaves_committed_state() -> None:
    m = chab_full(local_max_iter=0)
    st = chab_full().initial_state(1)
    st = {k: v.copy() for k, v in st.items()}
    st["backstress"][0, 0] = np.diag([30e6, -15e6, -15e6])
    before = {k: v.copy() for k, v in st.items()}
    e = np.zeros((1, 3, 3))
    e[0] = np.diag([4e-3, -2e-3, -2e-3])
    with pytest.raises(ReturnMappingFailure):
        m.update(e, st, REQ)
    assert all(np.array_equal(before[k], st[k]) for k in st)


def test_c10_energy_on_random_path() -> None:
    m, steps = _c07_path()
    margin, ident = energy_checks(m, steps, SY)
    print(f"C10 min D - sy dp = {margin:.3e}; identity {ident:.2e}")
    assert margin >= 0.0
    assert ident <= 1e-10


@pytest.mark.xfail(strict=True, reason="test design (ASM_C1C2 Result): the preregistered times t = 0.25k include the "
                   "zero-load levels t = 1, 2, 3, 4 (sin(pi t) ~ 1e-16), where HistoryProblem's residual criterion, "
                   "relative to the applied force, is unattainable; post hoc variant below")
def test_c11_fe_bar_chaboche_and_hill() -> None:
    times = np.linspace(0.25, 4.0, 16)
    e1 = _force_case(chab_full(), times, lambda t: 280 * MPA * math.sin(math.pi * t))
    times2 = np.linspace(0.1, 1.0, 10)
    e2 = _force_case(hill(), times2, lambda t: 1.1 * HSY / math.sqrt(HILL_COEF[1] + HILL_COEF[2]) * t)
    print(f"C11 chaboche {e1:.2e} hill {e2:.2e}")
    assert e1 <= 1e-8 and e2 <= 1e-8


def test_c11_posthoc_fe_bar_load_levels_away_from_zero() -> None:
    """Post hoc (written after the first run, ASM_C1C2 Result): the C11 comparison at t = 0.125 + 0.25k, k = 0..15
    (two cycles, 16 steps, no zero load level; peak |load| = 280 sin(3 pi/8) = 258.7 MPa, plastic in both
    directions); Hill48 part unchanged. Threshold unchanged (1e-8)."""
    times = 0.125 + 0.25 * np.arange(16)
    e1 = _force_case(chab_full(), times, lambda t: 280 * MPA * math.sin(math.pi * t))
    times2 = np.linspace(0.1, 1.0, 10)
    e2 = _force_case(hill(), times2, lambda t: 1.1 * HSY / math.sqrt(HILL_COEF[1] + HILL_COEF[2]) * t)
    print(f"C11 post hoc chaboche {e1:.2e} hill {e2:.2e}")
    assert e1 <= 1e-8 and e2 <= 1e-8


@pytest.mark.parametrize("which", ["chaboche", "hill"])
def test_c12_batch_and_plane_strain(which) -> None:
    m = chab_full() if which == "chaboche" else hill(rotation=T.random_rotations(1, RNG)[0])
    path = random_path(8, n=8)
    wb = walk(m, path)
    eb = 0.0
    for i in range(8):
        wi = walk(m, [e[i:i + 1] for e in path])
        eb = max(eb, max(rel(ub.stress[i:i + 1], ui.stress) for (ub, _, _), (ui, _, _) in zip(wb, wi, strict=True)))
    u0, st0, _ = wb[3]
    e2 = RNG.normal(size=(8, 2, 2)) * 2e-3
    e2 = 0.5 * (e2 + np.swapaxes(e2, 1, 2))
    e3 = np.zeros((8, 3, 3))
    e3[:, :2, :2] = e2
    r = m.evaluate(Kinematics(e2, "small", plane="strain"), None, st0, REQ)
    u = m.update(e3, st0, REQ)
    S_ref = np.stack([u.stress[:, 0, 0], u.stress[:, 1, 1], u.stress[:, 0, 1]], axis=1)
    eps2 = max(rel(r.stress, S_ref), rel(r.diagnostics["sigma_zz"], u.stress[:, 2, 2]),
               rel(r.tangent, u.tangent[:, [0, 1, 5]][:, :, [0, 1, 5]]))
    print(f"C12 {which} batch {eb:.2e} plane strain {eps2:.2e}")
    assert eb <= 1e-12 and eps2 <= 1e-14


@pytest.mark.parametrize("which", ["chaboche", "hill"])
def test_c13_units(which) -> None:
    s = 1e-6
    if which == "chaboche":
        a = chab_full()
        b = Chaboche(K0 * s, G0 * s, SY * s, C=(60e9 * s, 5e9 * s), gamma=(500.0, 50.0), Q=50 * MPA * s, b=10.0)
    else:
        a = hill()
        b = Hill48(K0 * s, G0 * s, HSY * s, HILL_COEF, hardening=1e9 * s, saturation_stress=300 * MPA * s,
                   saturation_rate=20.0)
    path = random_path(10, n=3)
    wa, wb = walk(a, path), walk(b, path)
    pairs = list(zip(wa, wb, strict=True))
    assert np.any(wa[-1][0].trial_state["alpha"] > 0)
    err = max(rel(ub.stress, s * ua.stress) for (ua, _, _), (ub, _, _) in pairs)
    err = max(err, max(max(rel(ub.trial_state["alpha"], ua.trial_state["alpha"]),
                           rel(ub.trial_state["plastic_strain"], ua.trial_state["plastic_strain"]))
                       for (ua, _, _), (ub, _, _) in pairs if np.any(ua.trial_state["alpha"] > 0)))
    print(f"C13 {which} {err:.2e}")
    assert err <= 1e-12


def test_c14_refusals() -> None:
    bad = [dict(C=(0.0,), gamma=(1.0,)), dict(C=(1e9,), gamma=(-1.0,)), dict(C=(1e9, 2e9), gamma=(1.0,)),
           dict(Q=1e6, b=0.0)]
    for kw in bad:
        with pytest.raises(ValueError):
            Chaboche(K0, G0, SY, **kw)
    for args in [(K0, G0, 0.0), (0.0, G0, SY), (K0, -1.0, SY)]:
        with pytest.raises(ValueError):
            Chaboche(*args)
    for coef in [(0.5, 0.5, 0.5, 1.5, 1.5), (-0.1, -0.1, -0.1, 1.5, 1.5, 1.5), (0.5, 0.5, 0.5, 0.0, 1.5, 1.5)]:
        with pytest.raises(ValueError):
            Hill48(K0, G0, HSY, coef)
    with pytest.raises(ValueError):
        Hill48(K0, G0, HSY, HILL_COEF, saturation_rate=5.0)
    for m in (chab_full(), hill()):
        with pytest.raises(ValueError):
            m.evaluate(Kinematics(np.zeros((1, 2, 2)), "small", plane="stress"), None, m.initial_state(1), REQ)


# ===================================================================================================== Hill48
def test_h20_von_mises_coefficients_equal_physical_j2() -> None:
    a = Hill48(K0, G0, HSY, (0.5, 0.5, 0.5, 1.5, 1.5, 1.5), hardening=1e9, saturation_stress=300 * MPA,
               saturation_rate=20.0)
    j = PhysicalJ2(K0, G0, HSY, hardening=1e9, saturation_stress=300 * MPA, saturation_rate=20.0)
    path = random_path(12, n=4)
    wa, wj = walk(a, path), walk(j, path)
    pairs = list(zip(wa, wj, strict=True))
    assert sum(float(ua.diagnostics["plastic"].sum()) for (ua, _, _), _ in pairs) > 0
    es = max(rel(ua.stress, uj.stress) for (ua, _, _), (uj, _, _) in pairs)
    est = max(max(rel(ua.trial_state["plastic_strain"], uj.trial_state["plastic_strain"]),
                  rel(ua.trial_state["alpha"], uj.trial_state["alpha"]))
              for (ua, _, _), (uj, _, _) in pairs if np.any(uj.trial_state["alpha"] > 0))
    ec = max(rel(ua.tangent, uj.tangent) for (ua, _, _), (uj, _, _) in pairs)
    print(f"H20 stress {es:.2e} state {est:.2e} tangent {ec:.2e}")
    assert es <= 1e-11 and est <= 1e-11 and ec <= 1e-10


def _rz(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _plateau(R, pred):
    m = hill(rotation=R, perfect=True)
    e = np.zeros((20, 6))
    e[:, 0] = np.linspace(0.1, 2.0, 20) * pred / E0
    mp = drive_material_point(m, e, np.zeros((20, 6)), np.array([True] + [False] * 5), tol=1e-6)
    return mp


def test_h21_h22_uniaxial_yield_lankford_and_negative_controls() -> None:
    F, G, H, L, M, N = HILL_COEF
    axes = {1: (np.eye(3), HSY / math.sqrt(G + H)),
            2: (np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), HSY / math.sqrt(F + H)),
            3: (np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]), HSY / math.sqrt(F + G))}
    worst = 0.0
    for k, (R, pred) in axes.items():
        mp = _plateau(R, pred)
        worst = max(worst, abs(mp.stress[-1, 0] - pred) / pred)
        if k == 1:
            dep = np.asarray(mp.states[-1]["plastic_strain"]).reshape(3, 3) - \
                np.asarray(mp.states[-2]["plastic_strain"]).reshape(3, 3)
            r = dep[1, 1] / dep[2, 2]
            plateau1 = mp.stress[-1, 0]
    for deg in (15.0, 30.0, 60.0):
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        pred = HSY / math.sqrt(G * c ** 4 + F * s ** 4 + H * (c * c - s * s) ** 2 + 2 * N * s * s * c * c)
        mp = _plateau(_rz(-th), pred)
        worst = max(worst, abs(mp.stress[-1, 0] - pred) / pred)
    lank = abs(r - H / G) / (H / G)
    neg_a = abs(plateau1 - HSY / math.sqrt(F + H)) / plateau1
    neg_b = abs(r - G / H) / abs(r)
    print(f"H21 yield {worst:.2e}; H22 Lankford r={r:.12f} err {lank:.2e}; H22n {neg_a:.3e} {neg_b:.3e}")
    assert worst <= 1e-10 and lank <= 1e-10
    assert neg_a > 1e-2 and neg_b > 1e-2


def test_h23_hydrostatic_invariance() -> None:
    m = hill(rotation=T.random_rotations(1, RNG)[0])
    steps = walk(m, random_path(6, n=4))
    _, st, e = steps[-1]
    u1 = m.update(e, st, REQ)
    u2 = m.update(e + 0.05 * EYE, st, REQ)
    assert np.any(u1.diagnostics["plastic"] == 1.0)
    edp = rel(u2.diagnostics["delta_p"], u1.diagnostics["delta_p"])
    eep = rel(u2.trial_state["plastic_strain"], u1.trial_state["plastic_strain"])
    es = rel(u2.stress, u1.stress + 3.0 * m.K * 0.05 * EYE)
    print(f"H23 dp {edp:.2e} ep {eep:.2e} stress {es:.2e}")
    assert edp <= 1e-10 and eep <= 1e-10 and es <= 1e-12


def _h24_path():
    R = T.random_rotations(1, RNG)[0]
    m = hill(rotation=R)
    return m, R, walk(m, random_path(12, n=3))


def test_h24_backward_euler_equations() -> None:
    m, R, steps = _h24_path()
    Mm = hill_matrix(*HILL_COEF)
    worst, n_pl = np.zeros(3), 0
    for u, st, e in steps:
        ee = e - u.trial_state["plastic_strain"]
        sig_ref = m.K * np.trace(ee, axis1=1, axis2=2)[:, None, None] * EYE + 2.0 * m.G * dev(ee)
        worst[0] = max(worst[0], rel(u.stress, sig_ref))
        pl = u.diagnostics["plastic"] == 1.0
        if not pl.any():
            continue
        n_pl += int(pl.sum())
        sm = T.tensor_to_mandel(R.T @ u.stress[pl] @ R)
        dep = u.trial_state["plastic_strain"][pl] - st["plastic_strain"][pl]
        dm = T.tensor_to_mandel(R.T @ dep @ R)
        q = np.sqrt(np.einsum("ni,ij,nj->n", sm, Mm, sm))
        dp = (u.trial_state["alpha"] - st["alpha"])[pl]
        worst[1] = max(worst[1], rel(dm, dp[:, None] * (sm @ Mm) / q[:, None]))
        worst[2] = max(worst[2], float(np.max(np.abs(q - m.kappa(u.trial_state["alpha"][pl]))) / HSY))
    print(f"H24 plastic points {n_pl}; elastic law {worst[0]:.2e} flow {worst[1]:.2e} yield {worst[2]:.2e}")
    assert n_pl > 0
    assert worst[0] <= 1e-12 and worst[1] <= 1e-10 and worst[2] <= 1e-10


def test_h25_rotation() -> None:
    R = T.random_rotations(1, RNG)[0]
    a, b = hill(), hill(rotation=R)
    path = random_path(10, n=3)
    wa = walk(a, path)
    wb = walk(b, [R @ e @ R.T for e in path])
    pairs = list(zip(wa, wb, strict=True))
    assert np.any(wa[-1][0].trial_state["alpha"] > 0)
    err = max(rel(ub.stress, R @ ua.stress @ R.T) for (ua, _, _), (ub, _, _) in pairs)
    err = max(err, max(rel(ub.trial_state["alpha"], ua.trial_state["alpha"])
                       for (ua, _, _), (ub, _, _) in pairs if np.any(ua.trial_state["alpha"] > 0)))
    print(f"H25 {err:.2e}")
    assert err <= 1e-11


def test_h26_tangent_vs_fd_and_symmetry() -> None:
    m, R, steps = _h24_path()
    pts = _plastic_points(m, steps)
    assert pts
    worst, asym = 0.0, 0.0
    for mm, e, st, C in pts:
        worst = max(worst, min(rel(fd_tangent(mm, e, st, h), C) for h in (1e-5, 1e-6, 1e-7, 1e-8, 1e-9)))
        asym = max(asym, float(np.linalg.norm(C - C.T) / np.linalg.norm(C)))
    print(f"H26 FD {worst:.2e} asymmetry {asym:.2e}")
    assert worst <= 1e-6 and asym <= 1e-12


def test_h27_energy() -> None:
    m, R, steps = _h24_path()
    margin, ident = energy_checks(m, steps, HSY)
    print(f"H27 min D - sy dp = {margin:.3e}; identity {ident:.2e}")
    assert margin >= 0.0 and ident <= 1e-10
