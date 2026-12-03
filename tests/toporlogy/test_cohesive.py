"""ASM Z1: bilinear mixed-mode cohesive law (preregistration docs/foundations/prereg/ASM_Z1_cohesive.md; check IDs
Z01–Z09b)."""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest

from toporlogy.core.cohesive import CohesiveLaw
from toporlogy.core.constitutive import InadmissibleState

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203-z1:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


K0, N0, S0, GI, GII, ETA = 1e14, 30e6, 60e6, 280.0, 790.0, 2.0


def law(**kw) -> CohesiveLaw:
    a = dict(penalty=K0, normal_strength=N0, shear_strength=S0, G_Ic=GI, G_IIc=GII, eta=ETA)
    a.update(kw)
    return CohesiveLaw(**a)


def rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def walk(m, path, state=None):
    st = m.initial_state(len(path[0])) if state is None else state
    out = []
    for d in path:
        u = m.update(d, st)
        out.append((u, st, d))
        st = u.trial_state
    return out


def bk(B):
    return GI + (GII - GI) * B ** ETA


def lam0(c):
    return 1.0 / (K0 * math.sqrt((max(c[0], 0) / N0) ** 2 + (c[1] / S0) ** 2 + (c[2] / S0) ** 2))


def proportional(m, c, n_soft=2000):
    """Work and mode-I work along δ = λc to 1.1 λ_f, grid containing λ₀ and λ_f."""
    c = np.asarray(c, float)
    l0 = lam0(c)
    lf = 2 * bk(c[1] ** 2 + c[2] ** 2) / (K0 * l0)
    lams = np.concatenate([np.linspace(0, l0, 51), np.linspace(l0, lf, n_soft + 1)[1:], np.linspace(lf, 1.1 * lf, 51)[1:]])
    path = [(lv * c)[None] for lv in lams[1:]]
    steps = walk(m, path)
    t = np.vstack([[0, 0, 0]] + [u.traction for u, _, _ in steps])
    dl = np.vstack([[0, 0, 0]] + [p for p in path])
    W = float(np.sum(0.5 * (t[1:] + t[:-1]) * np.diff(dl, axis=0)))
    Wn = float(np.sum(0.5 * (t[1:, 0] + t[:-1, 0]) * np.diff(dl[:, 0])))
    return W, Wn, l0, lf, steps, lams


# ======================================================================================================== tests
def test_z01_pure_modes_peak_and_work() -> None:
    m = law()
    worst_pk, worst_w, tail = 0.0, 0.0, 0.0
    for e, s, g in ((np.array([1.0, 0, 0]), N0, GI), (np.array([0, 1.0, 0]), S0, GII), (np.array([0, 0, 1.0]), S0, GII)):
        W, _, l0, lf, steps, lams = proportional(m, e)
        u0 = m.update((l0 * e)[None], m.initial_state(1))
        worst_pk = max(worst_pk, abs(float(u0.traction[0] @ e) - s) / s)
        worst_w = max(worst_w, abs(W - g) / g)
        tail = max(tail, float(np.max(np.abs(steps[-1][0].traction))))
    print(f"Z01 peak {worst_pk:.2e} work {worst_w:.2e} traction beyond lambda_f {tail:.1e}")
    assert worst_pk <= 1e-12 and worst_w <= 1e-10 and tail == 0.0


def test_z02_unload_reload() -> None:
    m = law()
    worst, unchanged = 0.0, True
    for c in (np.array([1.0, 0, 0]), np.array([math.cos(math.pi / 4), math.sin(math.pi / 4), 0])):
        l0 = lam0(c)
        lf = 2 * bk(c[1] ** 2) / (K0 * l0)
        lm = 0.5 * (l0 + lf)
        lams = np.concatenate([np.linspace(0, lm, 41)[1:], np.linspace(lm, 0, 21)[1:], np.linspace(0, lm, 21)[1:],
                               np.linspace(lm, 0.8 * lf, 11)[1:]])
        steps = walk(m, [(lv * c)[None] for lv in lams])
        i1 = 39
        d1 = float(steps[i1][0].trial_state["damage"][0])
        k1 = float(steps[i1][0].trial_state["kappa"][0])
        for (u, _, dl), lv in zip(steps[i1 + 1:i1 + 41], lams[i1 + 1:i1 + 41], strict=True):
            worst = max(worst, rel(u.traction, (1 - d1) * K0 * dl) if lv > 0 else 0.0)
            if lv < k1:
                unchanged &= float(u.trial_state["damage"][0]) == d1 and float(u.trial_state["kappa"][0]) == k1
        lv = 0.8 * lf
        ref = K0 * l0 * (lf - lv) / (lf - l0)
        worst = max(worst, abs(float(np.linalg.norm(steps[-1][0].traction)) - ref) / ref)
    print(f"Z02 secant/rejoin {worst:.2e}; unchanged {unchanged}")
    assert unchanged and worst <= 1e-12


def test_z03_compression() -> None:
    m = law()
    dn = -RNG.uniform(1e-7, 1e-5, size=5)
    ds = RNG.uniform(-1e-7, 1e-7, size=5)
    dl = np.stack([dn, ds, np.zeros(5)], axis=1)
    u = m.update(dl, m.initial_state(5))
    e1 = rel(u.traction, K0 * dl)
    W, _, l0, lf, steps, _ = proportional(m, np.array([1.0, 0, 0]))
    st = {k: np.repeat(v, 5) for k, v in walk(m, [np.array([[0.4 * (l0 + lf), 0, 0]])])[-1][0].trial_state.items()}
    d1 = st["damage"][0]
    u2 = m.update(dl, st)
    ref = np.stack([K0 * dn, (1 - d1) * K0 * ds, np.zeros(5)], axis=1)
    e2 = rel(u2.traction, ref)
    print(f"Z03 virgin {e1:.2e} damaged (d1 = {d1:.4f}) {e2:.2e}")
    assert np.all(u.trial_state["damage"] == 0) and np.all(u2.trial_state["damage"] == d1)
    assert e1 <= 1e-14 and e2 <= 1e-14


def test_z04_proportional_mixed_mode_and_negative_control() -> None:
    m = law()
    worst_f, worst_w, worst_s = 0.0, 0.0, 0.0
    cs = [np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0.0]) for a in (15, 30, 45, 60, 75)]
    s45 = math.sin(math.pi / 4)
    cs.append(np.array([math.cos(math.pi / 4), s45 / math.sqrt(2), s45 / math.sqrt(2)]))
    W45 = None
    for c in cs:
        W, Wn, l0, lf, _, _ = proportional(m, c)
        t0 = m.update((l0 * c)[None], m.initial_state(1)).traction[0]
        F = (t0[0] / N0) ** 2 + (t0[1] / S0) ** 2 + (t0[2] / S0) ** 2
        B = c[1] ** 2 + c[2] ** 2
        worst_f = max(worst_f, abs(F - 1))
        worst_w = max(worst_w, abs(W - bk(B)) / bk(B))
        worst_s = max(worst_s, abs(Wn / W - c[0] ** 2))
        if c[2] == 0 and abs(c[0] - math.cos(math.pi / 4)) < 1e-15:
            W45 = W
    neg = abs(W45 - 0.5 * (GI + GII)) / W45
    print(f"Z04 initiation {worst_f:.2e} work {worst_w:.2e} mode-I share {worst_s:.2e}; Z04n {neg:.3e}")
    assert worst_f <= 1e-12 and worst_w <= 1e-10 and worst_s <= 1e-10
    assert neg > 1e-2


def test_z05_nonproportional_admissible() -> None:
    m = law()
    inc = RNG.normal(size=(40, 4, 3)) * 2e-6
    inc[:, :, 0] += 0.5e-6
    path = list(np.cumsum(inc, axis=0))
    steps = walk(m, path)
    dmin = min(float(u.dissipation.min()) for u, _, _ in steps)
    mono = all(np.all(u.trial_state["damage"] >= st["damage"]) for u, st, _ in steps)
    drift = max(float(u.diagnostics["mode_mix_drift"].max()) for u, _, _ in steps)
    print(f"Z05 min D {dmin:.3e} monotone {mono} max mode-mix drift {drift:.3f} (declared, not verified)")
    assert dmin >= 0.0 and mono


def _fd(m, dl, st, h):
    C = np.zeros((3, 3))
    for a in range(3):
        e = np.zeros(3)
        e[a] = h
        C[:, a] = (m.update((dl + e)[None], st).traction[0] - m.update((dl - e)[None], st).traction[0]) / (2 * h)
    return C


def test_z06_tangent() -> None:
    m = law()
    c = np.array([0.6, 0.64, 0.48])
    l0 = lam0(c)
    lf = 2 * bk(c[1] ** 2 + c[2] ** 2) / (K0 * l0)
    st1 = walk(m, [(0.4 * (l0 + lf) * c)[None]])[-1][0].trial_state
    cases = {"loading": (0.5 * (l0 + lf) * c, st1), "unloading": (0.3 * (l0 + lf) * c, st1),
             "compression+shear": (np.array([-2e-6, 1e-6, -0.5e-6]), st1)}
    worst, sym = {}, True
    for k, (dl, st) in cases.items():
        C = m.update(dl[None], st).tangent[0]
        sym &= np.array_equal(C, C.T)
        worst[k] = min(rel(_fd(m, dl, st, h), C) for h in (1e-11, 1e-12, 1e-13, 1e-14))
    dl1 = 0.4 * (l0 + lf) * c
    d1 = float(st1["damage"][0])
    C1 = m.update(dl1[None], st1).tangent[0]
    one_sided = np.array_equal(C1, np.diag([(1 - d1) * K0] * 3))
    print(f"Z06 {', '.join(f'{k} {v:.2e}' for k, v in worst.items())}; symmetric {sym}; secant at kappa {one_sided}")
    assert max(worst.values()) <= 1e-6 and sym and one_sided


def test_z07e_energy_identity() -> None:
    m = law()
    c = np.array([0.8, 0.6, 0.0])
    l0 = lam0(c)
    lf = 2 * bk(0.36) / (K0 * l0)
    lams = np.concatenate([np.linspace(0, 0.6 * lf, 16)[1:], np.linspace(0.6 * lf, 0.1 * lf, 6)[1:],
                           np.linspace(0.1 * lf, 0.9 * lf, 11)[1:]])
    rot = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    path = [((lv * c) @ rot + np.array([0, 0, 1e-7 * k]))[None] for k, lv in enumerate(lams)]
    steps = walk(m, path)
    worst = 0.0
    psi_p, dl_p, d_p = 0.0, np.zeros(3), 0.0
    for u, _, dl in steps:
        dd = dl[0] - dl_p
        d1 = float(u.trial_state["damage"][0])
        w = float(u.traction[0] @ dd)
        lhs = w - (float(u.energy[0]) - psi_p) - float(u.dissipation[0])
        rhs = (d_p - d1) * K0 * float(dl[0] @ dd) + 0.5 * (1 - d_p) * K0 * float(dd @ dd)
        scale = max(abs(w), abs(psi_p), abs(float(u.energy[0])), abs(float(u.dissipation[0])))
        worst = max(worst, abs(lhs - rhs) / scale)
        psi_p, dl_p, d_p = float(u.energy[0]), dl[0], d1
    print(f"Z07e {worst:.2e}")
    assert worst <= 1e-10


def test_z08r_refusals() -> None:
    for kw in [dict(penalty=1e9), dict(penalty=0.0), dict(normal_strength=-1.0), dict(shear_strength=0.0),
               dict(tear_strength=0.0), dict(G_Ic=0.0), dict(G_IIc=-1.0), dict(eta=0.0),
               dict(residual_stiffness=1.0), dict(residual_stiffness=-0.1)]:
        with pytest.raises(ValueError):
            law(**kw)
    m = law()
    z = np.zeros((1, 3))
    bad = [dict(m.initial_state(1), damage=np.full(1, 1.5)),
           dict(m.initial_state(1), lambda0=np.full(1, 1e-6), lambdaf=np.full(1, 1e-7)),
           dict(m.initial_state(1), kappa=np.full(1, -1.0))]
    for st in bad:
        with pytest.raises(InadmissibleState):
            m.update(z, st)
    for d in (np.full((1, 3), np.nan), np.zeros((1, 2))):
        with pytest.raises(InadmissibleState):
            m.update(d, m.initial_state(1))


def test_z09b_batch_and_units() -> None:
    m = law()
    inc = RNG.normal(size=(20, 8, 3)) * 2e-6
    inc[:, :, 0] += 0.5e-6
    path = list(np.cumsum(inc, axis=0))
    wb = walk(m, path)
    eb = 0.0
    for i in range(8):
        wi = walk(m, [p[i:i + 1] for p in path])
        eb = max(eb, max(rel(ub.traction[i:i + 1] + 0.0, ui.traction) if np.any(ui.traction) else 0.0
                         for (ub, _, _), (ui, _, _) in zip(wb, wi, strict=True)))
    s = 1e-6
    mu = CohesiveLaw(K0 * s, N0 * s, S0 * s, GI * s, GII * s, ETA)
    wu = walk(mu, path)
    eu = max(rel(uu.traction, s * ua.traction) for (ua, _, _), (uu, _, _) in zip(wb, wu, strict=True)
             if np.any(ua.traction))
    eu = max(eu, max(rel(uu.trial_state["damage"], ua.trial_state["damage"])
                     for (ua, _, _), (uu, _, _) in zip(wb, wu, strict=True) if np.any(ua.trial_state["damage"] > 0)))
    print(f"Z09b batch {eb:.2e} units {eu:.2e}")
    assert eb <= 1e-13 and eu <= 1e-12
