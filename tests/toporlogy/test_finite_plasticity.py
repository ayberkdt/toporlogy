"""ASM F1: multiplicative finite-strain J2 plasticity with Hencky elasticity (preregistration
docs/foundations/prereg/ASM_F1_finite_j2.md; check IDs F01–F10)."""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest
from scipy.linalg import expm, logm

from toporlogy.core.constitutive import InadmissibleState, MaterialRequest
from toporlogy.core.finite_plasticity import FiniteJ2Hencky
from toporlogy.core.viscoplastic import PhysicalJ2

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203-f1:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


E, NU = 200e9, 0.3
K, G = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
SY, H = 250e6, 1e9
SINF, DELTA = 450e6, 20.0
I3 = np.eye(3)


def lin(**kw) -> FiniteJ2Hencky:
    return FiniteJ2Hencky(K, G, kw.pop("yield_stress", SY), kw.pop("hardening", H), **kw)


def voce() -> FiniteJ2Hencky:
    return FiniteJ2Hencky(K, G, SY, H, saturation_stress=SINF, saturation_rate=DELTA)


def dev(A: np.ndarray) -> np.ndarray:
    return A - np.trace(A) / 3.0 * I3


def rot(axis: np.ndarray, t: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    W = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return expm(t * W)


def step(m: FiniteJ2Hencky, F: np.ndarray, st: dict, tangent: bool = False):
    out = m.update(F[None], st, MaterialRequest(energy=True, tangent=tangent))
    return out, {k: v.copy() for k, v in out.trial_state.items()}


def full_residual(m: FiniteJ2Hencky, F: np.ndarray, st_n: dict, out) -> dict[str, float]:
    """Independent check of the full update equations (scipy logm/expm, Mandel stress in the intermediate
    configuration); returns the F06 residuals of one step."""
    Fp_n, p_n = st_n["Fp"][0], float(st_n["p"][0])
    Fp, p = out.trial_state["Fp"][0], float(out.trial_state["p"][0])
    dp = p - p_n
    Fe = F @ np.linalg.inv(Fp)
    Ce = Fe.T @ Fe
    Ee = 0.5 * np.real(logm(Ce))
    M = 2 * G * dev(Ee) + K * np.trace(Ee) * I3
    q = math.sqrt(1.5) * np.linalg.norm(dev(M))
    kap = float(m.small.kappa(np.array([p]))[0])
    P_ref = Fe @ np.linalg.solve(Ce, M) @ np.linalg.inv(Fp).T
    r = {"P": float(np.linalg.norm(out.stress[0] - P_ref) / max(np.linalg.norm(P_ref), 1.0))}
    if out.diagnostics["plastic"][0] == 1.0:
        N = 1.5 * dev(M) / q
        r["Fp"] = float(np.linalg.norm(Fp - expm(dp * N) @ Fp_n) / np.linalg.norm(Fp_n))
        r["f"] = abs(q - kap) / SY
        r["dp_elastic"] = 0.0
    else:
        r["Fp"] = float(np.linalg.norm(Fp - Fp_n))
        r["f"] = max(q - kap, 0.0) / SY
        r["dp_elastic"] = abs(dp)
    r["detFp"] = abs(float(np.linalg.det(Fp)) - 1.0)
    return r


def run_path(m: FiniteJ2Hencky, Fs, st=None, check=True):
    """Drive a path; returns outputs, states and the worst F06 residuals."""
    st = m.initial_state(1) if st is None else st
    worst = {"P": 0.0, "Fp": 0.0, "f": 0.0, "dp_elastic": 0.0, "detFp": 0.0}
    outs, states, nplastic, dmin = [], [st], 0, math.inf
    for F in Fs:
        out, new = step(m, F, st)
        if check:
            for k, v in full_residual(m, F, st, out).items():
                worst[k] = max(worst[k], v)
        nplastic += int(out.diagnostics["plastic"][0])
        dmin = min(dmin, float(out.dissipation[0]))
        outs.append(out)
        states.append(new)
        st = new
    return outs, states, worst, nplastic, dmin


def check_worst(worst: dict) -> None:
    assert worst["Fp"] <= 1e-10, worst
    assert worst["f"] <= 1e-9, worst
    assert worst["dp_elastic"] == 0.0, worst
    assert worst["P"] <= 1e-10, worst
    assert worst["detFp"] <= 1e-10, worst


def random_path(n: int, amp: float = 0.012) -> list[np.ndarray]:
    """Non-proportional path of deformation gradients (random walk of the displacement gradient)."""
    Hs, Hk = [], np.zeros((3, 3))
    for _ in range(n):
        Hk = Hk + amp * RNG.uniform(-1, 1, (3, 3))
        Hs.append(I3 + Hk)
    return Hs


# --------------------------------------------------------------------------------------------------------- F01
def test_F01a_elastic_hencky_vs_scipy_logm():
    m = lin(yield_stress=1e12)
    worst = 0.0
    for _ in range(20):
        F = I3 + 0.1 * RNG.uniform(-1, 1, (3, 3))                     # ‖F − 1‖ ≤ 0.3
        assert np.linalg.det(F) > 0
        out, _ = step(m, F, m.initial_state(1))
        e = 0.5 * np.real(logm(F @ F.T))
        tau = 2 * G * dev(e) + K * np.trace(e) * I3
        P = tau @ np.linalg.inv(F).T
        worst = max(worst, float(np.linalg.norm(out.stress[0] - P) / np.linalg.norm(P)))
    print(f"\nF01a worst rel {worst:.2e}")
    assert worst <= 1e-11


def test_F01b_small_strain_limit():
    m, ss = lin(), PhysicalJ2(K, G, SY, H)
    worst = 0.0
    for _ in range(10):
        A = RNG.uniform(-1, 1, (3, 3))
        eps = 0.5 * (A + A.T)
        eps *= 1e-7 / np.linalg.norm(eps)
        out, _ = step(m, I3 + eps, m.initial_state(1))
        sig = ss.update(eps[None], ss.initial_state(1), MaterialRequest()).stress[0]
        worst = max(worst, float(np.linalg.norm(out.stress[0] - sig) / np.linalg.norm(sig)))
    print(f"\nF01b worst rel {worst:.2e}")
    assert worst <= 1e-5


def test_F01c_elastic_branch_state_bitwise():
    m = lin()
    _, st = step(m, np.diag([1.01, 0.997, 0.997]), m.initial_state(1))
    assert st["p"][0] > 0
    out, new = step(m, np.diag([1.009, 0.997, 0.997]), st)
    assert out.diagnostics["plastic"][0] == 0.0
    assert np.array_equal(new["Fp"], st["Fp"]) and np.array_equal(new["p"], st["p"])


# --------------------------------------------------------------------------------------------------------- F02
def uniaxial_step(m: FiniteJ2Hencky, lam: float, lt: float, st: dict):
    """Lateral stretch by Newton on P22 = 0 (F = diag(λ, λt, λt)); |τ22| ≤ 1e-10 σ_y."""
    for _ in range(30):
        F = np.diag([lam, lt, lt])
        out = m.update(F[None], st, MaterialRequest(energy=True, tangent=True))
        tau22 = out.diagnostics["kirchhoff"][0, 1, 1]
        if abs(tau22) <= 1e-12 * SY:
            break
        A = out.tangent[0]
        lt -= out.stress[0, 1, 1] / (A[1, 1, 1, 1] + A[1, 1, 2, 2])
    assert abs(out.diagnostics["kirchhoff"][0, 1, 1]) <= 1e-10 * SY
    return out, lt


def test_F02_uniaxial_load_unload_closed_form():
    m = lin()
    ey, Et = SY / E, E * H / (E + H)
    emax = 0.05
    tmax = SY + Et * (emax - ey)
    eres = emax - tmax / E
    path = list(np.linspace(0, emax, 51)[1:]) + list(np.linspace(emax, eres, 11)[1:])
    st, lt, worst, unloading = m.initial_state(1), 1.0, 0.0, False
    for k, e in enumerate(path):
        out, lt = uniaxial_step(m, math.exp(e), lt, st)
        st = {kk: v.copy() for kk, v in out.trial_state.items()}
        unloading = k >= 50
        ref = tmax - E * (emax - e) if unloading else (E * e if e <= ey else SY + Et * (e - ey))
        t11 = out.diagnostics["kirchhoff"][0, 0, 0]
        worst = max(worst, abs(t11 - ref) / SY)
    print(f"\nF02 tau11(0.05) hand {tmax / 1e6:.4f} MPa, residual strain {eres:.6f}, worst |tau11 - ref|/sy {worst:.2e},"
          f" final tau11 {t11:.3e} Pa, p {st['p'][0]:.6f}")
    assert worst <= 1e-9
    assert abs(t11) <= 1e-9 * SY


# --------------------------------------------------------------------------------------------------------- F03
def test_F03_simple_shear():
    Fs = []
    for g in np.linspace(0, 1, 51)[1:]:
        F = I3.copy()
        F[0, 1] = g
        Fs.append(F)
    for name, m in (("linear", lin()), ("voce", voce())):
        outs, states, worst, npl, dmin = run_path(m, Fs)
        t12 = outs[-1].diagnostics["kirchhoff"][0, 0, 1]
        print(f"\nF03 {name}: plastic steps {npl}/50, tau12(1) {t12 / 1e6:.4f} MPa, p {states[-1]['p'][0]:.5f}, "
              f"worst {worst}, D_min {dmin:.3e}")
        check_worst(worst)
        assert npl > 0 and dmin >= 0.0


# --------------------------------------------------------------------------------------------------------- F04
def test_F04_objectivity_superposed_rotation():
    Fs = random_path(30)
    axis = RNG.normal(size=3)
    Qs = [rot(axis, 0.37 * (k + 1)) for k in range(30)]
    for name, m in (("linear", lin()), ("voce", voce())):
        o1, s1, w1, npl, dmin = run_path(m, Fs)
        o2, s2, w2, _, dmin2 = run_path(m, [Q @ F for Q, F in zip(Qs, Fs)])
        eP = max(float(np.linalg.norm(b.stress[0] - Q @ a.stress[0]) / np.linalg.norm(a.stress[0]))
                 for a, b, Q in zip(o1, o2, Qs))
        eF = max(float(np.linalg.norm(b["Fp"] - a["Fp"]) / np.linalg.norm(a["Fp"])) for a, b in zip(s1, s2))
        ep = max(abs(float(b["p"][0] - a["p"][0])) / max(float(a["p"][0]), 1e-300) for a, b in zip(s1[1:], s2[1:])
                 if a["p"][0] > 0)
        print(f"\nF04 {name}: plastic steps {npl}/30, p_end {s1[-1]['p'][0]:.5f}, P {eP:.2e}, Fp {eF:.2e}, p {ep:.2e}")
        assert npl > 0
        assert eP <= 1e-11 and eF <= 1e-11 and ep <= 1e-11
        check_worst(w1)
        check_worst(w2)
        assert min(dmin, dmin2) >= 0.0


# --------------------------------------------------------------------------------------------------------- F05/F06
def test_F05_F06_det_fp_and_full_residual_all_histories():
    paths = {"shear": [I3 + g * np.outer([1, 0, 0], [0, 1, 0]) for g in np.linspace(0, 1, 51)[1:]],
             "random": random_path(30),
             "isochoric": [np.diag([lm, lm ** -0.5, lm ** -0.5]) for lm in np.exp(np.linspace(0, 0.1, 51)[1:])]}
    for pname, Fs in paths.items():
        for mname, m in (("linear", lin()), ("voce", voce())):
            _, states, worst, npl, _ = run_path(m, Fs)
            jp = max(abs(float(np.linalg.det(s["Fp"][0])) - 1.0) for s in states)
            print(f"\nF05/F06 {pname}/{mname}: plastic {npl}/{len(Fs)}, max|det Fp - 1| {jp:.2e}, worst {worst}")
            assert jp <= 1e-10
            check_worst(worst)


# --------------------------------------------------------------------------------------------------------- F07
def fd_error(m: FiniteJ2Hencky, F: np.ndarray, st: dict, ndir: int = 6) -> tuple[float, float]:
    out = m.update(F[None], st, MaterialRequest(tangent=True))
    A = out.tangent[0]
    worst, hbest = 0.0, 0.0
    for _ in range(ndir):
        Hd = RNG.normal(size=(3, 3))
        Hd /= np.linalg.norm(Hd)
        an = np.einsum("iJkL,kL->iJ", A, Hd)
        best = math.inf
        for h in (1e-5, 1e-6, 1e-7, 1e-8):
            Pp = m.update((F + h * Hd)[None], st, MaterialRequest(tangent=False)).stress[0]
            Pm = m.update((F - h * Hd)[None], st, MaterialRequest(tangent=False)).stress[0]
            err = float(np.linalg.norm(an - (Pp - Pm) / (2 * h)) / np.linalg.norm(an))
            if err < best:
                best, hb = err, h
        if best > worst:
            worst, hbest = best, hb
    return worst, hbest


def test_F07_tangent_vs_central_fd():
    cases = {}
    m = lin()
    _, st1 = step(m, np.diag([1.02, 0.993, 0.995]) + 0.004 * np.outer([1, 0, 0], [0, 0, 1]), m.initial_state(1))
    Fpl = np.diag([1.03, 0.99, 0.992]) + 0.006 * np.outer([0, 1, 0], [1, 0, 0])
    Fel = np.diag([1.0195, 0.993, 0.995]) + 0.004 * np.outer([1, 0, 0], [0, 0, 1])
    o_el = m.update(Fel[None], st1, MaterialRequest())
    o_pl = m.update(Fpl[None], st1, MaterialRequest())
    assert o_el.diagnostics["plastic"][0] == 0.0 and o_el.diagnostics["yield_residual"][0] < -1e-3 * SY
    assert o_pl.diagnostics["plastic"][0] == 1.0
    cases["elastic (unloaded)"] = (m, Fel, st1)
    cases["plastic linear"] = (m, Fpl, st1)
    mv = voce()
    _, stv = step(mv, np.diag([1.02, 0.993, 0.995]) + 0.004 * np.outer([1, 0, 0], [0, 0, 1]), mv.initial_state(1))
    assert mv.update(Fpl[None], stv, MaterialRequest()).diagnostics["plastic"][0] == 1.0
    cases["plastic voce"] = (mv, Fpl, stv)
    lu = 1.03
    Fu = np.diag([lu, lu ** -0.5, lu ** -0.5])
    assert m.update(Fu[None], m.initial_state(1), MaterialRequest()).diagnostics["plastic"][0] == 1.0
    cases["plastic repeated eigenvalues"] = (m, Fu, m.initial_state(1))
    cases["elastic identity"] = (m, I3.copy(), m.initial_state(1))
    print()
    for name, (mm, F, st) in cases.items():
        err, h = fd_error(mm, F, st)
        print(f"F07 {name}: worst rel {err:.2e} (h {h:g})")
        assert err <= 1e-6, name


# --------------------------------------------------------------------------------------------------------- F08
def test_F08_rigid_rotation_no_plasticity():
    m = lin()
    axis = np.array([0.3, -0.5, 0.8])
    thetas = np.linspace(0, 2 * math.pi, 65)[1:]
    F0 = np.diag([1.0005, 0.9998, 0.9999]) + 2e-4 * np.outer([1, 0, 0], [0, 1, 0])
    out0, st = step(m, F0, m.initial_state(1))
    assert out0.diagnostics["plastic"][0] == 0.0
    tau0, eT = out0.diagnostics["kirchhoff"][0], 0.0
    for t in thetas:
        R = rot(axis, t)
        out, st = step(m, R @ F0, st)
        eT = max(eT, float(np.linalg.norm(out.diagnostics["kirchhoff"][0] - R @ tau0 @ R.T) / np.linalg.norm(tau0)))
        assert st["p"][0] == 0.0
    F1 = np.diag([1.02, 0.993, 0.99]) + 0.01 * np.outer([0, 0, 1], [1, 0, 0])
    _, st = step(m, F1, m.initial_state(1))
    p1, Fp1 = float(st["p"][0]), st["Fp"][0].copy()
    assert p1 > 0
    for t in thetas:
        _, st = step(m, rot(axis, t) @ F1, st)
    dp, dF = abs(float(st["p"][0]) - p1), float(np.linalg.norm(st["Fp"][0] - Fp1))
    print(f"\nF08 elastic tau rotation {eT:.2e}; plastic start p {p1:.5f}: |dp| {dp:.2e}, |dFp| {dF:.2e}")
    assert eT <= 1e-11
    assert dp <= 1e-14 and dF <= 1e-12


# --------------------------------------------------------------------------------------------------------- F09
def work_balance(N: int) -> tuple[float, float]:
    m = lin()
    ey = SY / (3 * G)
    es = np.concatenate([[0.0], np.linspace(ey, 0.1, N + 1)])
    Fs = [np.diag([math.exp(e), math.exp(-e / 2), math.exp(-e / 2)]) for e in es]
    st, P_prev, W, D, dmin = m.initial_state(1), np.zeros((3, 3)), 0.0, 0.0, math.inf
    for F_prev, F in zip(Fs[:-1], Fs[1:]):
        out, st = step(m, F, st)
        W += float(np.einsum("ij,ij->", 0.5 * (P_prev + out.stress[0]), F - F_prev))
        D += float(out.dissipation[0])
        dmin = min(dmin, float(out.dissipation[0]))
        P_prev = out.stress[0]
    psi = float(out.energy[0])
    return abs(W - psi - D) / W, dmin


def test_F09_dissipation_and_energy_balance_first_order():
    errs, dmins = {}, []
    for N in (50, 100, 200, 400):
        errs[N], d = work_balance(N)
        dmins.append(d)
    ratios = [errs[N] / errs[2 * N] for N in (50, 100, 200)]
    print(f"\nF09 e(N) {errs}, ratios {ratios}, D_min {min(dmins):.3e}")
    assert min(dmins) >= 0.0
    assert all(1.6 <= r <= 2.4 for r in ratios)


# --------------------------------------------------------------------------------------------------------- F10
def test_F10_restart_failure_batch_refusals():
    m = voce()
    Fs = random_path(20)
    _, s20, _, npl, _ = run_path(m, Fs, check=False)
    assert npl > 0
    _, s10, _, _, _ = run_path(m, Fs[:10], check=False)
    restart = {k: v.copy() for k, v in s10[-1].items()}
    _, s1010, _, _, _ = run_path(m, Fs[10:], st=restart, check=False)
    assert all(np.array_equal(s20[-1][k], s1010[-1][k]) for k in ("Fp", "p"))
    st = s10[-1]
    snap = {k: v.copy() for k, v in st.items()}
    for bad in (np.diag([-1.0, 1.0, 1.0]), np.full((3, 3), np.nan)):
        with pytest.raises(InadmissibleState):
            m.update(bad[None], st)
        assert all(np.array_equal(st[k], snap[k]) for k in st)
    Fb = np.stack(Fs[:6])
    stb = {"Fp": np.stack([s["Fp"][0] for s in s20[:6]]), "p": np.concatenate([s["p"] for s in s20[:6]])}
    ob = m.update(Fb, stb, MaterialRequest(energy=True, tangent=True))
    eb = 0.0
    for i in range(6):
        oi = m.update(Fb[i:i + 1], {k: v[i:i + 1] for k, v in stb.items()}, MaterialRequest(energy=True, tangent=True))
        for a, b in ((ob.stress[i], oi.stress[0]), (ob.tangent[i], oi.tangent[0]),
                     (ob.trial_state["Fp"][i], oi.trial_state["Fp"][0])):
            eb = max(eb, float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)))
    print(f"\nF10 batch vs single worst rel {eb:.2e}; plastic steps {npl}/20")
    assert eb <= 1e-12
    with pytest.raises(InadmissibleState):
        m.update(np.zeros((1, 3)), m.initial_state(1))
    with pytest.raises(InadmissibleState):
        m.update(I3[None], {"Fp": np.diag([-1.0, 1.0, 1.0])[None], "p": np.zeros(1)})
    with pytest.raises(InadmissibleState):
        m.update(I3[None], {"Fp": I3[None].copy(), "p": np.array([-1e-3])})
    assert m.name == "finite_j2_hencky" and m.state_fields == ("Fp", "p")
