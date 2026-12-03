"""ASM D1: isotropic scalar damage with crack-band regularization (preregistration
docs/foundations/prereg/ASM_D1_damage.md; check IDs D01–D11)."""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest

from toporlogy.core.constitutive import (InadmissibleState, Kinematics, MaterialRequest, TimeStep,
                                         drive_material_point)
from toporlogy.core.damage import IsotropicDamage, crack_band_width
from toporlogy.fem.mesh.history import HistoryProblem
from toporlogy.fem.mesh.mesh import box

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203-d1:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


E0, NU = 30e9, 0.2
K0, G0 = E0 / (3 * (1 - 2 * NU)), E0 / (2 * (1 + NU))
S0, GF, HMP, KRES = 3e6, 100.0, 0.05, 1e-6
EPS0 = S0 / E0
EPSF = 2 * GF / (HMP * S0)
VA = np.array([0, 1, 2, 1, 0, 0])
VB = np.array([0, 1, 2, 2, 2, 1])
EYE = np.eye(3)
REQ = MaterialRequest(energy=True, tangent=True)
REQ_NT = MaterialRequest(energy=True, tangent=False)
LAM = K0 - 2 * G0 / 3


def model(**kw) -> IsotropicDamage:
    args = dict(K=K0, G=G0, tensile_strength=S0, fracture_energy=GF, band_width=HMP, residual_stiffness=KRES)
    args.update(kw)
    return IsotropicDamage(**args)


def t_of_v(e6):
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


def elastic(eps):
    return LAM * np.trace(eps, axis1=-2, axis2=-1)[..., None, None] * EYE + 2 * G0 * eps


def ce6():
    one = np.array([1.0, 1, 1, 0, 0, 0])
    return K0 * np.outer(one, one) + 2 * G0 * (np.diag([1.0, 1, 1, 0.5, 0.5, 0.5]) - np.outer(one, one) / 3)


def env(e):
    e = np.asarray(e, float)
    soft = S0 * (EPSF - e) / (EPSF - EPS0)
    return np.where(e <= EPS0, E0 * e, np.maximum(np.where(e < EPSF, soft, 0.0), KRES * E0 * e))


def uniaxial_strain_path(m, exx):
    e = np.zeros((len(exx), 6))
    e[:, 0] = exx
    return drive_material_point(m, e, np.zeros_like(e), np.array([True] + [False] * 5), tol=1e-12 * S0)


def sym(A):
    return 0.5 * (A + np.swapaxes(A, -1, -2))


def with_eigs(lams):
    """Random symmetric tensors with the given principal values (n, 3)."""
    Q, _ = np.linalg.qr(RNG.normal(size=(len(lams), 3, 3)))
    return np.einsum("nia,na,nja->nij", Q, np.asarray(lams, float), Q)


def walk(m, path, state=None, req=REQ):
    st = m.initial_state(len(path[0])) if state is None else state
    out = []
    for e in path:
        u = m.update(e, st, req)
        out.append((u, st, e))
        st = u.trial_state
    return out


def fd_tangent(m, eps, committed, h):
    C = np.zeros((6, 6))
    for a in range(6):
        d = np.zeros(6)
        d[a] = h
        dt = t_of_v(d)[None]
        sp = m.update(eps + dt, committed, REQ_NT).stress[0][VA, VB]
        sm = m.update(eps - dt, committed, REQ_NT).stress[0][VA, VB]
        C[:, a] = (sp - sm) / (2 * h)
    return C


# ======================================================================================================== tests
def test_d01_below_threshold_is_elastic() -> None:
    m = model()
    lams = RNG.uniform(-3, 1, size=(20, 3)) * EPS0 * 0.5
    eps = with_eigs(lams)
    u = m.update(eps, m.initial_state(20), REQ)
    assert np.all(np.sqrt(np.sum(np.maximum(lams, 0) ** 2, axis=1)) < EPS0)
    es, ec = rel(u.stress, elastic(eps)), rel(u.tangent, np.broadcast_to(ce6(), (20, 6, 6)))
    print(f"D01 stress {es:.2e} tangent {ec:.2e}")
    assert es <= 1e-14 and ec <= 1e-14
    assert np.all(u.trial_state["damage"] == 0.0)


def test_d02_unload_compress_reload_secant_no_healing() -> None:
    m = model()
    a = np.linspace(0, 0.5 * EPSF, 41)[1:]
    b = np.linspace(0.5 * EPSF, 0, 21)[1:]
    c = np.linspace(0, -3 * EPS0, 11)[1:]
    d = np.linspace(-3 * EPS0, 0.5 * EPSF, 31)[1:]
    e = np.linspace(0.5 * EPSF, 0.8 * EPSF, 11)[1:]
    exx = np.concatenate([a, b, c, d, e])
    mp = uniaxial_strain_path(m, exx)
    i1 = len(a) - 1
    d1 = float(np.asarray(mp.states[i1]["damage"]).reshape(-1)[0])
    k1 = float(np.asarray(mp.states[i1]["kappa"]).reshape(-1)[0])
    seg = slice(i1 + 1, i1 + len(b) + len(c) + len(d))
    sec = exx[seg] <= k1 + 0.0
    err_sec = float(np.max(np.abs(mp.stress[seg][sec, 0] - (1 - d1) * E0 * exx[seg][sec])))
    unchanged = all(float(np.asarray(s["damage"]).reshape(-1)[0]) == d1
                    and float(np.asarray(s["kappa"]).reshape(-1)[0]) == k1
                    for s, x in zip(mp.states[seg], exx[seg], strict=True) if x < k1)
    err_end = abs(mp.stress[-1, 0] - float(env(0.8 * EPSF)))
    print(f"D02 d1={d1:.6f} secant {err_sec / S0:.2e} sigma0; end {err_end / S0:.2e} sigma0; unchanged {unchanged}")
    assert unchanged
    assert err_sec <= 1e-10 * S0 and err_end <= 1e-10 * S0


def test_d03_uniaxial_envelope() -> None:
    m = model()
    exx = np.linspace(0, 1.2 * EPSF, 61)[1:]
    mp = uniaxial_strain_path(m, exx)
    err = float(np.max(np.abs(mp.stress[:, 0] - env(exx))))
    print(f"D03 {err / S0:.2e} sigma0")
    assert err <= 1e-10 * S0


def _bar_case(nx: int, kres: float = KRES, nsteps: int = 700, u_end: float = 7e-5, weak: float = 0.99,
              K: float = K0, G: float = G0, tol: float = 1e-10):
    L = 0.2
    mesh = box(nx, 1, 1, L, 1.0, 1.0)
    P = mesh.points
    xs = np.flatnonzero(np.isclose(P[:, 0], 0.0))
    sup = sorted([3 * n for n in xs] + [3 * n + 1 for n in np.flatnonzero(np.isclose(P[:, 1], 0.0))]
                 + [3 * n + 2 for n in np.flatnonzero(np.isclose(P[:, 2], 0.0))])
    right = np.flatnonzero(np.isclose(P[:, 0], L))
    hp0 = HistoryProblem(mesh, model(band_width=L / nx, residual_stiffness=kres, K=K, G=G))
    ne, nq = hp0.ne, hp0.nq
    s0 = np.full(ne * nq, S0)
    s0[:nq] = weak * S0
    m = model(tensile_strength=s0, band_width=L / nx, residual_stiffness=kres, K=K, G=G)
    hp = HistoryProblem(mesh, m)
    dofs = np.concatenate([np.array(sup), 3 * right])
    o = np.argsort(dofs)
    sd = dofs[o]
    is_right = np.isin(sd, 3 * right)
    us = np.linspace(0, u_end, nsteps + 1)
    F = [0.0]
    tp = 0.0
    for k, u in enumerate(us[1:], start=1):
        vals = np.concatenate([np.zeros(len(sup)), np.full(len(right), u)])[o]
        r = hp.step(TimeStep(tp, 1.0), prescribed=(sd, vals), tol=tol)
        F.append(float(r.reactions[is_right].sum()))
        tp = float(k)
    F = np.array(F)
    return us, F, np.trapezoid(F, us)


@pytest.mark.xfail(strict=True, reason="test design (ASM_D1 Result): with nu = 0.2 the softening element and its elastic "
                   "neighbours contract differently, so the bar is not piecewise uniform; and HistoryProblem's first "
                   "iterate puts the whole increment du on the end element (strain spike du/h = 2-4% of eps0), above the "
                   "1% strength margin, so a strong element damages inside an iterate and Newton oscillates; post hoc "
                   "variant below")
def test_d04_d08a_bar_fracture_work_and_mesh() -> None:
    A, L = 1.0, 0.2
    out = {}
    for nx in (1, 2, 4, 8):
        us, F, W = _bar_case(nx)
        pre = us <= 0.99 * EPS0 * L * (1 - 1e-9)
        out[nx] = (W, float(F.max()), rel(F[pre], E0 * A * us[pre] / L))
    _, _, W4k = _bar_case(4, kres=1e-4)
    for nx, (W, Fmax, epre) in out.items():
        print(f"D08 nx={nx}: W={W:.6f} J rel {abs(W - GF * A) / (GF * A):.2e}; peak rel "
              f"{abs(Fmax - 0.99 * S0 * A) / (0.99 * S0 * A):.2e}; pre-peak {epre:.2e}")
    print(f"D04 residual stiffness: W(k=1e-4) - W(k=1e-6) at nx=4 = {W4k - out[4][0]:.4e} J")
    for nx, (W, Fmax, epre) in out.items():
        assert abs(W - GF * A) <= 1e-2 * GF * A
        assert epre <= 1e-10
    assert abs(out[4][1] - 0.99 * S0 * A) <= 1e-6 * 0.99 * S0 * A


def test_d04_d08a_posthoc_zero_poisson_ten_percent_weak() -> None:
    """Post hoc (written after the first run, ASM_D1 Result): nu = 0 (K = E/3, G = E/2: lateral strains vanish, the
    bar is exactly piecewise uniform) and a weak element at 0.9 sigma0 (margin 10% > the first-iterate spike du/h <=
    4% of eps0 for nx <= 8); u_end = 8e-5 > u_f = 2Gf/sigma0_w = 7.41e-5, 800 steps (du = 1e-7 as before).
    Thresholds unchanged: work within 1e-2 of Gf A, peak 1e-6, pre-peak 1e-10. Second post hoc change (after run 2):
    Newton tolerance 1e-8 instead of 1e-10 (run 2 stopped at the full-separation step u = 7.41e-5 with residual
    2.1e-9 N, at the round-off floor of the elastic force terms while the internal force is at the residual-stiffness
    level ~20 N, so the relative criterion 1e-10 |f_int| was unattainable); a solver setting, not a check threshold."""
    A, L, w = 1.0, 0.2, 0.9
    out = {}
    for nx in (1, 2, 4, 8):
        us, F, W = _bar_case(nx, nsteps=800, u_end=8e-5, weak=w, K=E0 / 3, G=E0 / 2, tol=1e-8)
        pre = us <= w * EPS0 * L * (1 - 1e-9)
        out[nx] = (W, float(F.max()), rel(F[pre], E0 * A * us[pre] / L))
    _, _, W4k = _bar_case(4, kres=1e-4, nsteps=800, u_end=8e-5, weak=w, K=E0 / 3, G=E0 / 2, tol=1e-8)
    for nx, (W, Fmax, epre) in out.items():
        print(f"D08 post hoc nx={nx}: W={W:.6f} J rel {abs(W - GF * A) / (GF * A):.2e}; peak rel "
              f"{abs(Fmax - w * S0 * A) / (w * S0 * A):.2e}; pre-peak {epre:.2e}")
    print(f"D04 post hoc residual stiffness: W(k=1e-4) - W(k=1e-6) at nx=4 = {W4k - out[4][0]:.4e} J")
    for nx, (W, Fmax, epre) in out.items():
        assert abs(W - GF * A) <= 1e-2 * GF * A
        assert epre <= 1e-10
    assert abs(out[4][1] - w * S0 * A) <= 1e-6 * w * S0 * A


def test_d05a_compressive_principal_strains() -> None:
    m = model()
    lams = -RNG.uniform(0, 5, size=(10, 3)) * EPS0
    eps = with_eigs(lams)
    u = m.update(eps, m.initial_state(10), REQ)
    k1 = np.full(10, 0.5 * EPSF)
    d1 = m.damage_of(k1, np.full(10, EPS0), np.full(10, EPSF))[0]
    st = {"kappa": k1, "damage": d1}
    u2 = m.update(eps, st, REQ)
    e1, e2 = rel(u.stress, elastic(eps)), rel(u2.stress, (1 - d1)[:, None, None] * elastic(eps))
    print(f"D05a virgin {e1:.2e} damaged (d1 = {d1[0]:.4f}) {e2:.2e}")
    assert np.all(u.trial_state["damage"] == 0.0) and np.array_equal(u2.trial_state["damage"], d1)
    assert e1 <= 1e-14 and e2 <= 1e-14


def test_d05b_uniaxial_compression_onset() -> None:
    m = model()
    onset = EPS0 / (math.sqrt(2.0) * NU)

    def d_at(f):
        mp = uniaxial_strain_path(m, np.array([-0.5 * onset, -f * onset]))
        return float(np.asarray(mp.states[-1]["damage"]).reshape(-1)[0])

    below, above = d_at(1 - 1e-9), d_at(1 + 1e-9)
    print(f"D05b d below {below:.3e} above {above:.3e}")
    assert below == 0.0 and above > 0.0


def test_d06a_tangent_vs_fd() -> None:
    m = model()
    worst = {"loading": 0.0, "unloading": 0.0}
    n_ok = {"loading": 0, "unloading": 0}
    while min(n_ok.values()) < 4:
        lam = RNG.uniform(-1.0, 1.0, size=3) * 1.5 * EPSF
        if np.min(np.abs(lam)) < 1e-5 or np.max(lam) <= 0:
            continue
        eps = with_eigs(lam[None])
        et = float(np.sqrt(np.sum(np.maximum(lam, 0) ** 2)))
        if not (EPS0 + 1e-5 < et < EPSF - 1e-5):
            continue
        kind = "loading" if n_ok["loading"] < 4 else "unloading"
        kn = et - 2e-5 if kind == "loading" else et + 2e-4
        dn = min(float(m.damage_of(np.array([kn]), np.array([EPS0]), np.array([EPSF]))[0][0]), 1 - KRES)
        st = {"kappa": np.array([kn]), "damage": np.array([dn])}
        C = m.update(eps, st, REQ).tangent[0]
        worst[kind] = max(worst[kind], min(rel(fd_tangent(m, eps, st, h), C) for h in (1e-7, 1e-8, 1e-9, 1e-10)))
        n_ok[kind] += 1
    print(f"D06a loading {worst['loading']:.2e} unloading {worst['unloading']:.2e}")
    assert worst["loading"] <= 1e-6 and worst["unloading"] <= 1e-6


def test_d06b_one_sided_at_onset() -> None:
    m = model()
    eps = with_eigs(np.array([[0.4 * EPSF, -0.1 * EPSF, 0.2 * EPSF]]))
    u1 = m.update(eps, m.initial_state(1), REQ)
    u2 = m.update(eps, u1.trial_state, REQ)
    d = float(u1.trial_state["damage"][0])
    e0 = np.diag([EPS0, -0.3 * EPS0, -0.2 * EPS0])[None]               # diagonal: principal values exact
    u3 = m.update(e0, m.initial_state(1), REQ)
    et3 = float(u3.diagnostics["equivalent_strain"][0])
    ok2 = np.array_equal(u2.tangent[0], (1 - d) * m.Ce6)
    ok3 = np.array_equal(u3.tangent[0], (1.0 - 0.0) * m.Ce6)
    print(f"D06b reload secant {ok2}; onset elastic {ok3} (eps~ == eps0: {et3 == EPS0})")
    assert et3 == EPS0
    assert ok2 and ok3


def _energy(m, steps):
    worst_id, dmin = 0.0, np.inf
    psi_prev = np.zeros(len(steps[0][2]))
    eps_prev = np.zeros_like(steps[0][2])
    d_prev = np.zeros(len(steps[0][2]))
    for u, _st, e in steps:
        D = u.dissipation
        dmin = min(dmin, float(D.min()))
        de = e - eps_prev
        d1 = u.trial_state["damage"]
        rhs = (d_prev - d1) * np.einsum("nij,nij->n", elastic(e), de) + 0.5 * (1 - d_prev) * np.einsum(
            "nij,nij->n", elastic(de), de)
        w = np.einsum("nij,nij->n", u.stress, de)
        lhs = w - (u.energy - psi_prev) - D
        scale = np.maximum.reduce([np.abs(w), np.abs(psi_prev), np.abs(u.energy), np.abs(D)])
        worst_id = max(worst_id, float(np.max(np.abs(lhs - rhs) / scale)))
        psi_prev, eps_prev, d_prev = u.energy, e, d1
    return dmin, worst_id


def test_d07a_dissipation_and_identity() -> None:
    m = model()
    inc = sym(RNG.normal(size=(40, 4, 3, 3)))
    inc *= 0.08 * EPSF / np.sqrt(np.einsum("knij,knij->kn", inc, inc))[..., None, None]
    path = list(np.cumsum(inc, axis=0) + 0.3 * EPSF * EYE)
    dmin, ident = _energy(m, walk(m, path))
    exx = np.linspace(0, 1.2 * EPSF, 61)[1:]
    mp = uniaxial_strain_path(m, exx)
    print(f"D07a min D {dmin:.3e}; identity {ident:.2e}; uniaxial min D {mp.dissipation.min():.3e}")
    assert dmin >= 0.0 and float(np.min(mp.dissipation)) >= 0.0
    assert ident <= 1e-10


def _balance(N: int) -> float:
    m = model()
    exx = np.linspace(0, 1.2 * EPSF, N + 1)
    mp = uniaxial_strain_path(m, exx[1:])
    sig = np.concatenate([[0.0], mp.stress[:, 0]])
    W = float(np.trapezoid(sig, exx))
    return abs(W - float(mp.energy[-1]) - float(mp.dissipation.sum())) / (GF / HMP)


def test_d07b_cumulative_balance_first_order() -> None:
    e1, e2 = _balance(1000), _balance(2000)
    print(f"D07b e1000={e1:.4e} e2000={e2:.4e} N*e2000={2000 * e2:.4f} ratio={e1 / e2:.4f} (predicted 3.3603)")
    assert 3.2 <= 2000 * e2 <= 3.5
    assert 1.9 <= e1 / e2 <= 2.1


def test_d08b_crack_band_width() -> None:
    cube = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    sheared = cube.copy()
    sheared[:, 0] += 0.5 * sheared[:, 2]
    got = [crack_band_width(cube, [1, 0, 0]), crack_band_width(cube, [1, 1, 0]), crack_band_width(cube, [1, 1, 1]),
           crack_band_width(sheared, [1, 0, 0])]
    ref = [1.0, math.sqrt(2.0), math.sqrt(3.0), 1.5]
    err = max(abs(g - r) for g, r in zip(got, ref, strict=True))
    print(f"D08b {err:.2e}")
    assert err <= 1e-15
    with pytest.raises(ValueError):
        crack_band_width(cube, [0, 0, 0])


def test_d10_refusals() -> None:
    lch = E0 * GF / S0 ** 2
    for kw in [dict(band_width=2 * lch * 1.0001), dict(tensile_strength=0.0), dict(fracture_energy=0.0),
               dict(band_width=0.0), dict(residual_stiffness=0.0), dict(residual_stiffness=1.0), dict(K=0.0),
               dict(G=-1.0)]:
        with pytest.raises(ValueError):
            model(**kw)
    m = model(tensile_strength=np.full(3, S0))
    with pytest.raises(ValueError):
        m.update(np.zeros((4, 3, 3)), m.initial_state(4), REQ)
    m = model()
    eps = np.zeros((1, 3, 3))
    for st in [{"kappa": np.zeros(1), "damage": np.ones(1)}, {"kappa": -np.ones(1), "damage": np.zeros(1)}]:
        with pytest.raises(InadmissibleState):
            m.update(eps, st, REQ)
    with pytest.raises(InadmissibleState):
        m.update(np.full((1, 3, 3), np.nan), m.initial_state(1), REQ)
    with pytest.raises(ValueError):
        m.evaluate(Kinematics(np.zeros((1, 2, 2)), "small", plane="stress"), None, m.initial_state(1), REQ)


def test_d11_batch_plane_strain_units_per_point() -> None:
    m = model()
    inc = sym(RNG.normal(size=(12, 8, 3, 3)))
    inc *= 0.15 * EPSF / np.sqrt(np.einsum("knij,knij->kn", inc, inc))[..., None, None]
    path = list(np.cumsum(inc, axis=0) + 0.2 * EPSF * EYE)
    wb = walk(m, path)
    eb = 0.0
    for i in range(8):
        wi = walk(m, [e[i:i + 1] for e in path])
        eb = max(eb, max(rel(ub.stress[i:i + 1], ui.stress) for (ub, _, _), (ui, _, _) in zip(wb, wi, strict=True)))
    assert any(np.any(u.trial_state["damage"] > 0) for u, _, _ in wb)
    _, st0, _ = wb[5]
    e2 = sym(RNG.normal(size=(8, 2, 2))) * 0.5 * EPSF
    e3 = np.zeros((8, 3, 3))
    e3[:, :2, :2] = e2
    r = m.evaluate(Kinematics(e2, "small", plane="strain"), None, st0, REQ)
    u = m.update(e3, st0, REQ)
    S_ref = np.stack([u.stress[:, 0, 0], u.stress[:, 1, 1], u.stress[:, 0, 1]], axis=1)
    eps2 = max(rel(r.stress, S_ref), rel(r.diagnostics["sigma_zz"], u.stress[:, 2, 2]),
               rel(r.tangent, u.tangent[:, [0, 1, 5]][:, :, [0, 1, 5]]))
    s = 1e-6
    mu = IsotropicDamage(K0 * s, G0 * s, S0 * s, GF * s, HMP, KRES)
    wu = walk(mu, path)
    eu = max(max(rel(uu.stress, s * ua.stress), rel(uu.trial_state["kappa"], ua.trial_state["kappa"]))
             for (ua, _, _), (uu, _, _) in zip(wb, wu, strict=True))
    eu = max(eu, max(rel(uu.trial_state["damage"], ua.trial_state["damage"])
                     for (ua, _, _), (uu, _, _) in zip(wb, wu, strict=True) if np.any(ua.trial_state["damage"] > 0)))
    mp = model(tensile_strength=np.full(8, S0), band_width=np.full(8, HMP))
    wp = walk(mp, path)
    same = all(np.array_equal(ua.stress, up.stress) and np.array_equal(ua.tangent, up.tangent)
               for (ua, _, _), (up, _, _) in zip(wb, wp, strict=True))
    print(f"D11 batch {eb:.2e} plane strain {eps2:.2e} units {eu:.2e} per-point bitwise {same}")
    assert eb <= 1e-13 and eps2 <= 1e-14 and eu <= 1e-12 and same
