"""ASM L1: uniaxial fatigue life and analytic Paris growth (preregistration docs/foundations/prereg/ASM_L1_fatigue.md;
check IDs L01a–L08b)."""
from __future__ import annotations

import itertools
import math
import zlib

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from toporlogy.core import fatigue as fa

try:                                     # optional oracle: aerokit is gitignored, absent from a clean checkout
    from aerokit.structures import fatigue as ak
except ImportError:
    ak = None  # type: ignore[assignment]
ORACLE = "aerokit" if ak is not None else "aerokit not installed, oracle not checked:"

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203-l1:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


E, SF, B, EF, C = 200e9, 900e6, -0.09, 0.35, -0.6
SU = 1000e6
A0, Y, DS, KC = 1e-3, 1.12, 100e6, 50e6
PARIS = {3.0: 1e-29, 4.0: 1e-38, 2.0: 1e-22}


def entries(r: fa.RainflowCount) -> list[tuple]:
    return [(float(a), float(b), float(c), int(s), int(e))
            for a, b, c, s, e in zip(r.range, r.mean, r.count, r.start_index, r.end_index, strict=True)]


# ======================================================================================================== L01
def test_l01a_hand_histories() -> None:
    cases = {
        "A": ([0, 4, 1, 3, 0], [0, 1, 2, 3, 4], [(2, 2, 1, 2, 3), (4, 2, .5, 0, 1), (4, 2, .5, 1, 4)], [1, 4]),
        "B": ([0, 2, 2, 2, -1, 1, 1, 0], [0, 1, 4, 5, 7],
              [(2, 1, .5, 0, 1), (3, .5, .5, 1, 4), (2, 0, .5, 4, 5), (1, .5, .5, 5, 7)], [1, 4, 5, 7]),
        "C": ([0, 1, 2, 1], [0, 2, 3], [(2, 1, .5, 0, 2), (1, 1.5, .5, 2, 3)], [0, 2, 3]),
        "D": ([3, 3, 3], [0], [], [0]),
        "E": ([1, 5], [0, 1], [(4, 3, .5, 0, 1)], [0, 1]),
    }
    for k, (h, tp, ent, res) in cases.items():
        r = fa.rainflow(h)
        assert list(fa.turning_points(h)) == tp, k
        assert entries(r) == [tuple(float(v) if i < 3 else v for i, v in enumerate(e)) for e in ent], k
        assert list(r.residual) == res, k
    rB = fa.rainflow(cases["B"][0])
    assert list(rB.ratio) == [0.0, -0.5, -1.0, 0.0]
    rF = fa.rainflow([-2, 1, -3, 5, -1, 3, -4, 4, -2])
    per: dict[float, float] = {}
    for rg, n in zip(rF.range, rF.count, strict=True):
        per[float(rg)] = per.get(float(rg), 0.0) + float(n)
    print(f"L01a F per range {dict(sorted(per.items()))}, total {rF.cycles}, residual {list(rF.residual)}")
    assert per == {3.0: 0.5, 4.0: 1.5, 6.0: 0.5, 8.0: 1.0, 9.0: 0.5} and rF.cycles == 4.0
    assert list(rF.residual) == [3, 6, 7, 8]


def _histories():
    hs = [RNG.integers(-5, 6, size=int(RNG.integers(2, 61))).astype(float) for _ in range(300)]
    hs += [RNG.normal(size=int(RNG.integers(2, 61))) * 100.0 for _ in range(100)]
    return hs


def test_l01b_invariants() -> None:
    bad = 0
    for h in _histories():
        r = fa.rainflow(h)
        ntp = len(fa.turning_points(h))
        ok = r.cycles == 0.5 * (ntp - 1)
        if len(r.range):
            ok &= bool(np.all(r.range <= h.max() - h.min()))
            ok &= bool(np.any(r.range == h.max() - h.min()))
            ok &= bool(np.array_equal(np.abs(h[r.end_index] - h[r.start_index]), r.range))
            ok &= bool(np.array_equal(0.5 * (h[r.start_index] + h[r.end_index]), r.mean))
            hi = np.maximum(h[r.start_index], h[r.end_index])
            lo = np.minimum(h[r.start_index], h[r.end_index])
            nz = hi != 0.0
            ok &= bool(np.array_equal(r.ratio[nz], lo[nz] / hi[nz]) and np.all(np.isnan(r.ratio[~nz])))
        else:
            ok &= h.max() == h.min()
        bad += not ok
    print(f"L01b violations {bad} of 400")
    assert bad == 0


def test_l01c_oracle_aerokit() -> None:
    pytest.importorskip("aerokit.structures.fatigue", reason="optional oracle (aerokit is not part of this repository)")
    assert ak is not None
    bad = 0
    for h in _histories():
        r = fa.rainflow(h)
        mine = sorted(zip(r.range.tolist(), r.mean.tolist(), r.count.tolist(), strict=True))
        theirs = sorted(ak.rainflow(h.tolist()))
        tp_ok = h[fa.turning_points(h)].tolist() == ak.turn_points(h.tolist()) or h.max() == h.min()
        bad += (mine != theirs) or not tp_ok
    print(f"L01c mismatches vs aerokit {bad} of 400")
    assert bad == 0


def test_l01d_times() -> None:
    h = RNG.normal(size=40)
    t = np.cumsum(RNG.uniform(0.1, 1.0, size=40))
    r = fa.rainflow(h, times=t)
    assert np.array_equal(r.start_time, t[r.start_index]) and np.array_equal(r.end_time, t[r.end_index])
    t2 = t.copy()
    t2[5] = t2[4]
    with pytest.raises(ValueError):
        fa.rainflow(h, times=t2)


# ======================================================================================================== L02–L04
def test_l02a_basquin() -> None:
    sa = np.geomspace(1e-3, 0.99, 40) * SF
    life = fa.basquin_life(sa, SF, B)
    e1 = float(np.max(np.abs(fa.basquin_amplitude(life.cycles, SF, B) / sa - 1)))
    e2 = 0.0
    if ak is not None:
        ref = np.array([ak.basquin_life(s, SF, B) for s in sa])
        e2 = float(np.max(np.abs(life.cycles / ref - 1)))
    print(f"L02a round trip {e1:.2e} {ORACLE} {e2:.2e}")
    assert e1 <= 1e-14 and e2 <= 1e-13


def test_l02b_strain_life_and_swt() -> None:
    ea = np.geomspace(2.5e-4, 0.3, 30)
    life = fa.strain_life(ea, E, SF, B, EF, C)
    e1 = float(np.max(np.abs(fa.strain_life_amplitude(life.reversals, E, SF, B, EF, C) / ea - 1)))
    e2 = 0.0
    if ak is not None:
        ref = np.array([ak.coffin_manson_life(x, E, SF, B, EF, C) for x in ea])
        e2 = float(np.max(np.abs(life.cycles / ref - 1)))
    e3 = e4 = 0.0
    for smax in (200e6, 600e6):
        ls = fa.strain_life(ea, E, SF, B, EF, C, sigma_max=smax, method="swt")
        ok = ~np.isnan(ls.reversals)
        e3 = max(e3, float(np.max(np.abs(fa.swt_parameter(ls.reversals[ok], E, SF, B, EF, C) / (smax * ea[ok]) - 1))))
        if ak is not None:
            rs = np.array([ak.coffin_manson_life(x, E, SF, B, EF, C, smax, "swt") for x in ea[ok]])
            e4 = max(e4, float(np.max(np.abs(ls.cycles[ok] / rs - 1))))
    print(f"L02b curve {e1:.2e} {ORACLE} {e2:.2e}; SWT curve {e3:.2e} {ORACLE} {e4:.2e}")
    assert e1 <= 1e-12 and e2 <= 1e-10 and e3 <= 1e-12 and e4 <= 1e-10


def test_l02c_bracket_and_status() -> None:
    lo = fa.strain_life(0.5, E, SF, B, EF, C)
    hi = fa.strain_life(1e-4, E, SF, B, EF, C)
    assert np.isnan(lo.reversals[0]) and lo.status[0] == "outside_bracket_low"
    assert np.isnan(hi.reversals[0]) and hi.status[0] == "outside_bracket_high"
    ea = np.array([0.2, 3e-3, 3e-4])
    cal = fa.strain_life(ea, E, SF, B, EF, C, calibrated_reversals=(1e2, 1e7))
    unc = fa.strain_life(ea, E, SF, B, EF, C)
    exp = ["calibrated" if 1e2 <= r <= 1e7 else "extrapolated" for r in cal.reversals]
    print(f"L02c reversals {cal.reversals}, status {list(cal.status)}")
    assert list(cal.status) == exp and set(cal.status) == {"calibrated", "extrapolated"}
    assert list(unc.status) == ["uncalibrated"] * 3


def test_l03_cycle_reversal_factor() -> None:
    sa = np.geomspace(0.05, 0.9, 10) * SF
    life = fa.basquin_life(sa, SF, B)
    assert np.array_equal(life.cycles, 0.5 * life.reversals)
    wrong = SF * life.cycles ** B
    neg = float(np.min(np.abs(wrong / sa - 1)))
    print(f"L03 negative control |ratio - 1| = {neg:.4f} (2^b - 1 = {2 ** -B - 1:.4f})")
    assert neg > 0.05


def test_l04_mean_stress() -> None:
    sa = np.array([100e6, 250e6, 400e6])
    g0 = fa.goodman_amplitude(sa, 0.0, SU, compressive_mean="formula")
    gz = fa.goodman_amplitude(sa, -300e6, SU, compressive_mean="zero")
    gf = fa.goodman_amplitude(sa, -300e6, SU, compressive_mean="formula")
    assert np.array_equal(g0, sa) and np.array_equal(gz, sa)
    e1 = float(np.max(np.abs(gf / (sa / (1 + 0.3)) - 1)))
    with pytest.raises(ValueError):
        fa.goodman_amplitude(sa, SU, SU, compressive_mean="zero")
    with pytest.raises(TypeError):
        fa.goodman_amplitude(sa, 0.0, SU)  # type: ignore[call-arg]
    e2 = 0.0 if ak is None else max(abs(float(fa.goodman_amplitude(s, m, SU, compressive_mean="zero")) /
                                        ak.equivalent_fully_reversed(s, m, "goodman", Sut=SU) - 1)
                                    for s in sa for m in (0.0, 200e6, 500e6))
    s0 = fa.swt_amplitude(sa, 0.0)
    e3 = float(np.max(np.abs(s0 / sa - 1)))
    with pytest.raises(ValueError):
        fa.swt_amplitude(100e6, -100e6)
    e4 = 0.0 if ak is None else max(abs(float(fa.swt_amplitude(s, m)) / ak.equivalent_fully_reversed(s, m, "swt") - 1)
                                    for s in sa for m in (-50e6, 0.0, 200e6))
    unc, cor, eq = fa.stress_life(sa, 0.0, SF, B, "goodman", SU, "zero")
    unc2, cor2, eq2 = fa.stress_life(sa, 200e6, SF, B, "swt")
    print(f"L04 Goodman formula {e1:.2e} {ORACLE} {e2:.2e}; SWT {e3:.2e} {ORACLE} {e4:.2e}; "
          f"corrected/uncorrected life at 200 MPa (SWT) {cor2.cycles / unc2.cycles}")
    assert e1 <= 1e-15 and e2 <= 1e-15 and e3 <= 1e-15 and e4 <= 1e-15
    assert np.array_equal(unc.cycles, cor.cycles) and np.all(cor2.cycles < unc2.cycles)


def test_l04e_endurance() -> None:
    sa = np.array([150e6, 200e6, 350e6])
    life = fa.basquin_life(sa, SF, B, calibrated_reversals=(1e2, 1e7), endurance_amplitude=200e6)
    assert np.all(np.isinf(life.cycles[:2])) and list(life.status[:2]) == ["below_endurance_limit"] * 2
    free = fa.basquin_life(sa, SF, B, calibrated_reversals=(1e2, 1e7))
    print(f"L04e without endurance: reversals {free.reversals}, status {list(free.status)}")
    assert np.all(np.isfinite(free.cycles)) and free.status[0] == "extrapolated"


def test_l05_miner() -> None:
    n = np.array([1000.0, 2000.0, 500.0])
    N = np.array([1e4, 1e5, 2e3])
    D = fa.miner_damage(n, N)
    perm = max(abs(fa.miner_damage(n[list(p)], N[list(p)]) - D) / D for p in itertools.permutations(range(3)))
    assert fa.miner_damage([1.0, 5.0], [10.0, np.inf]) == 0.1
    with pytest.raises(ValueError):
        fa.miner_damage([-1.0], [10.0])
    h = RNG.normal(size=200) * 150e6
    r = fa.rainflow(h)
    pos = r.amplitude > 0
    Dm = fa.miner_damage(r.count[pos], fa.basquin_life(r.amplitude[pos], SF, B).cycles)
    ea_ = 0.0
    if ak is not None:
        Da = ak.miner_damage([(a, c) for a, c in zip(r.amplitude, r.count, strict=True)],
                             lambda s: ak.basquin_life(s, SF, B))
        ea_ = abs(Dm / Da - 1)
    print(f"L05 D = {D!r} (0.37), permutation {perm:.2e}, pipeline {Dm:.6e} vs {ORACLE} {ea_:.2e}")
    assert abs(D / 0.37 - 1) <= 1e-15 and perm <= 1e-15 and ea_ <= 1e-12


# ======================================================================================================== L07–L08
def test_l07_paris_closed_form() -> None:
    worst_ode, worst_rt = 0.0, 0.0
    for m, Cm in PARIS.items():
        ev = fa.paris_life(A0, Cm, m, Y, DS, DS, fracture_toughness=KC)
        Ns = np.linspace(0.1, 0.9, 5) * ev.cycles
        a = fa.paris_crack_length(Ns, A0, Cm, m, Y, DS)
        sol = solve_ivp(lambda N, x: [Cm * (Y * DS * math.sqrt(math.pi * x[0])) ** m], (0.0, Ns[-1]), [A0],
                        method="DOP853", t_eval=Ns, rtol=1e-13, atol=1e-20)
        worst_ode = max(worst_ode, float(np.max(np.abs(a / sol.y[0] - 1))))
        worst_rt = max(worst_rt, float(np.max(np.abs(fa.paris_cycles(A0, a, Cm, m, Y, DS) / Ns - 1))))
        print(f"L07 m = {m:g}: life to K_c {ev.cycles:.6g} cycles, a_c {ev.a:.5g} m")
    N2 = 0.5 * fa.paris_life(A0, PARIS[2.0], 2.0, Y, DS, DS, fracture_toughness=KC).cycles
    a2 = float(fa.paris_crack_length(N2, A0, PARIS[2.0], 2.0, Y, DS))
    cont = max(abs(float(fa.paris_crack_length(N2, A0, PARIS[2.0], 2.0 + s, Y, DS)) / a2 - 1) for s in (1e-6, -1e-6))
    print(f"L07 ODE {worst_ode:.2e} round trip {worst_rt:.2e} continuity at m = 2 {cont:.2e}")
    assert worst_ode <= 1e-8 and worst_rt <= 1e-10 and cont <= 1e-3


def test_l08_events_and_refusals() -> None:
    m, Cm = 3.0, PARIS[3.0]
    ev = fa.paris_life(A0, Cm, m, Y, DS, DS, fracture_toughness=KC)
    ac = (KC / (Y * DS)) ** 2 / math.pi
    e1 = max(abs(ev.a / ac - 1), abs(ev.K_max / KC - 1))
    assert ev.event == "fracture_toughness" and ev.cycles == float(fa.paris_cycles(A0, ac, Cm, m, Y, DS))
    eg = fa.paris_life(A0, Cm, m, Y, DS, DS, fracture_toughness=KC, a_limit=0.5 * ac)
    assert eg.event == "geometry_limit" and eg.a == 0.5 * ac
    e0 = fa.paris_life(0.1, Cm, m, Y, DS, DS, fracture_toughness=KC)
    assert e0.cycles == 0.0 and e0.K_max >= KC
    a = fa.paris_crack_length(np.linspace(0, ev.cycles, 200), A0, Cm, m, Y, DS)
    assert np.all(np.diff(a) > 0)
    C4 = PARIS[4.0]
    Nstar = A0 ** -1 / (C4 * (Y * DS * math.sqrt(math.pi)) ** 4)
    assert np.isinf(fa.paris_crack_length(1.01 * Nstar, A0, C4, 4.0, Y, DS))
    print(f"L08 a_c / K_c {e1:.2e}; m = 4 blow-up N* = {Nstar:.4g}")
    assert e1 <= 1e-14
    for args in [(0.0, Cm, m, Y, DS), (A0, 0.0, m, Y, DS), (A0, Cm, 0.0, Y, DS), (A0, Cm, m, 0.0, DS),
                 (A0, Cm, m, Y, -DS)]:
        with pytest.raises(ValueError):
            fa.paris_crack_length(1.0, *args)
    with pytest.raises(ValueError):
        fa.paris_life(A0, Cm, m, Y, DS, DS)
    with pytest.raises(ValueError):
        fa.paris_life(A0, Cm, m, Y, DS, DS, a_limit=A0)
    with pytest.raises(ValueError):
        fa.paris_cycles(A0, 0.5 * A0, Cm, m, Y, DS)
    with pytest.raises(ValueError):
        fa.paris_crack_length(-1.0, A0, Cm, m, Y, DS)


def test_l08b_energy_release_and_units() -> None:
    K = np.array([10e6, 30e6])
    e1 = float(np.max(np.abs(fa.energy_release_rate(K, 70e9) / (K ** 2 / 70e9) - 1)))
    e2 = float(np.max(np.abs(fa.energy_release_rate(K, 70e9, 0.33, "strain") / (K ** 2 * (1 - 0.33 ** 2) / 70e9) - 1)))
    m, Cm = 3.0, PARIS[3.0]
    N = np.linspace(0, 5e5, 6)
    aSI = fa.paris_crack_length(N, A0, Cm, m, Y, DS)
    aMPa = fa.paris_crack_length(N, A0, Cm * 1e6 ** m, m, Y, DS / 1e6)
    e3 = float(np.max(np.abs(aMPa / aSI - 1)))
    sa = np.array([200e6, 400e6])
    e4 = float(np.max(np.abs(fa.basquin_life(sa / 1e6, SF / 1e6, B).cycles / fa.basquin_life(sa, SF, B).cycles - 1)))
    print(f"L08b G stress {e1:.2e} strain {e2:.2e}; units Paris {e3:.2e} Basquin {e4:.2e}")
    assert e1 <= 1e-15 and e2 <= 1e-15 and e3 <= 1e-12 and e4 <= 1e-12
