"""ASM D2d: finite-strain GTN (Hencky exponential map) with nucleation and coalescence passed through to GTN
(preregistration docs/foundations/prereg/ASM_D2d_finite_gtn_nucleation_coalescence.md; check IDs DE01–DE05, DE06 is
the regression run of the GTN test files)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm

from toporlogy.core.constitutive import MaterialRequest
from toporlogy.core.finite_plasticity import FiniteGTNHencky
from toporlogy.core.porous_plasticity import GTN

E, NU = 200e9, 0.3
KB, GS = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
S0, HL = 300e6, 1e9
Q1, Q2, Q3 = 1.5, 1.0, 2.25
FLS = 1.0 / 1.5
TOL = 1e-14
REQ = MaterialRequest(tangent=True, energy=True)
EYE = np.eye(3)
NUC = (0.02, 0.01, 0.005)                      # (f_N, eps_N, s_N), synthetic
COA = (0.04, 0.3)                              # (f_c, f_F), synthetic


def fgtn(f0, nucleation=NUC, coalescence=COA):
    return FiniteGTNHencky(KB, GS, S0, Q1, Q2, Q3, f0, hardening=HL, local_tol=TOL, nucleation=nucleation,
                           coalescence=coalescence)


def sgtn(f0, nucleation=NUC, coalescence=COA):
    return GTN(KB, GS, S0, Q1, Q2, Q3, f0, hardening=HL, local_tol=TOL, nucleation=nucleation,
               coalescence=coalescence)


def rot(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    W = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return expm(angle * W)


def lin_path(waypoints, sub):
    out = []
    for a, b in zip(waypoints[:-1], waypoints[1:], strict=True):
        out += [a + (b - a) * (k / sub) for k in range(1, sub + 1)]
    return out


def run(model, Fs, state=None):
    state = state if state is not None else model.initial_state(1)
    ups, states = [], [state]
    for F in Fs:
        u = model.update(np.asarray(F)[None], state, REQ)
        state = {k: np.array(v) for k, v in u.trial_state.items()}
        ups.append(u)
        states.append(state)
    return ups, states


def fstar(f):
    fc, fF = COA
    return f if f <= fc else fc + (FLS - fc) / (fF - fc) * (f - fc)


def nucleated(e, en):
    fN, eN, sN = NUC
    return 0.5 * fN * (math.erf((e - eN) / (sN * math.sqrt(2))) - math.erf((en - eN) / (sN * math.sqrt(2))))


F1W = np.diag([1.08, 0.97, 0.97])
F2W = F1W @ (EYE + 0.15 * np.outer([1, 0, 0], [0, 1, 0]))
F3W = rot([1, 2, 3], 0.5) @ np.diag([0.95, 1.03, 1.02])
NONPROP = lin_path([EYE, F1W, F2W, F3W], 30)


# --------------------------------------------------------------------------------------------------------- DE01
XF_ABS = pytest.mark.xfail(strict=True, reason="ASM D2d run 1, pre-registered check failed (test design): the bitwise "
                           "claim ignored that with nucleation f = 0 is not absorbing (ASM D2c module notes); on this "
                           "path the porosity collapses at step 73, the growth-only model flushes it to 0 while the "
                           "inactive-nucleation model keeps f of 1e-38 to 1e-27, and P then differs by up to 1.0e-13 "
                           "relative; steps 1-72 are bitwise equal; post hoc DE01b")


@pytest.mark.parametrize("case", ["coalescence_above_path",
                                  pytest.param("nucleation_far_beyond_path", marks=XF_ABS)])
def test_DE01_inactive_options_reproduce_the_growth_only_finite_model_bitwise(case):
    f0 = 0.02
    ext = fgtn(f0, None, (0.5, 0.6)) if case.startswith("coal") else fgtn(f0, (0.04, 10.0, 0.01), None)
    ua, sa = run(ext, NONPROP)
    ub, sb = run(fgtn(f0, None, None), NONPROP)
    same = (all(np.array_equal(a.stress, b.stress) and np.array_equal(a.tangent, b.tangent)
                for a, b in zip(ua, ub, strict=True))
            and all(np.array_equal(a[k], b[k]) for a, b in zip(sa, sb, strict=True) for k in a))
    npl = int(sum(u.diagnostics["plastic"][0] for u in ub))
    fmax = max(float(s["porosity"][0]) for s in sb)
    print(f"\nDE01 {case}: {len(NONPROP)} steps, {npl} plastic, max f {fmax:.5f}; P, tangent and state bitwise equal to "
          f"the growth-only FiniteGTNHencky: {same}")
    assert npl > 0 and same and fmax < 0.5


def test_DE01b_post_hoc_inactive_nucleation_bitwise_until_the_porosity_collapses():
    """Post hoc (ASM D2d run 1): nucleation centred at eps_N = 10 against the growth-only model on NONPROP: bitwise
    equal while the reference committed porosity is at least 1e-20; after the collapse (absorbing f = 0 in the
    reference, not absorbing with nucleation) |P - P_ref| / max|P| <= 1e-10 and f <= 1e-20. The post hoc thresholds were
    set after the diagnosis of run 1 (steps 1-72 bitwise, then up to 1.0e-13)."""
    ua, sa = run(fgtn(0.02, (0.04, 10.0, 0.01), None), NONPROP)
    ub, sb = run(fgtn(0.02, None, None), NONPROP)
    pm = max(float(np.abs(u.stress).max()) for u in ub)
    before = after = 0
    same = True
    e_P = f_after = 0.0
    for k, (a, b) in enumerate(zip(ua, ub, strict=True)):
        if float(sb[k]["porosity"][0]) >= 1e-20 and float(sb[k + 1]["porosity"][0]) > 0.0:
            before += 1
            same = same and np.array_equal(a.stress, b.stress) and np.array_equal(a.tangent, b.tangent) and all(
                np.array_equal(sa[k + 1][key], sb[k + 1][key]) for key in sa[k + 1])
        else:
            after += 1
            e_P = max(e_P, float(np.abs(a.stress - b.stress).max()) / pm)
            f_after = max(f_after, float(sa[k + 1]["porosity"][0]))
    print(f"\nDE01b {before} steps before the porosity collapse bitwise equal: {same}; {after} steps after: |P - P_ref| / "
          f"max|P| {e_P:.1e}, max f {f_after:.1e}")
    assert before > 0 and after > 0 and same and e_P <= 1e-10 and f_after <= 1e-20


# --------------------------------------------------------------------------------------------------------- DE02
def test_DE02_coaxial_path_equals_small_strain_gtn_with_nucleation_and_coalescence():
    f0 = 0.02
    W = [np.zeros(3), np.array([0.02, -0.005, -0.005]), np.array([0.04, 0.01, 0.0]), np.array([-0.01, 0.0, 0.005])]
    logs = lin_path(W, 30)
    ug, sg = run(fgtn(f0), [np.diag(np.exp(e)) for e in logs])
    us_, ss_ = run(sgtn(f0), [np.diag(e) for e in logs])
    sm = max(float(np.abs(u.stress).max()) for u in us_)
    e_t = max(float(np.abs(a.diagnostics["kirchhoff"] - b.stress).max()) for a, b in zip(ug, us_, strict=True)) / sm
    e_f = max(abs(float(a["porosity"][0] - b["porosity"][0])) for a, b in zip(sg, ss_, strict=True))
    e_a = max(abs(float(a["p"][0] - b["alpha"][0])) for a, b in zip(sg, ss_, strict=True)) / float(ss_[-1]["alpha"][0])
    npl = int(sum(u.diagnostics["plastic"][0] for u in ug))
    fs = [float(s["porosity"][0]) for s in sg]
    nuc = nucleated(float(sg[-1]["p"][0]), 0.0)
    print(f"\nDE02 coaxial log-strain path, {len(logs)} steps, {npl} plastic: Kirchhoff vs small-strain sigma {e_t:.1e}; "
          f"porosity {e_f:.1e}; ebar {e_a:.1e}; f range [{min(fs):.6f}, {max(fs):.6f}], nucleated in total {nuc:.5f}")
    assert npl > 0 and e_t <= 1e-10 and e_f <= 1e-12 and e_a <= 1e-10 and max(fs) > COA[0] and nuc > 1e-3


# --------------------------------------------------------------------------------------------------------- DE03
def test_DE03_superposed_rotation_objectivity():
    m = fgtn(0.02)
    Qs = [rot([0.3, -1.0, 0.5], 0.03 * k) for k in range(1, len(NONPROP) + 1)]
    ua, sa = run(m, NONPROP)
    ub, sb = run(m, [Q @ F for Q, F in zip(Qs, NONPROP, strict=True)])
    pm = max(float(np.abs(u.stress).max()) for u in ua)
    e_P = max(float(np.abs(Q @ a.stress[0] - b.stress[0]).max()) for Q, a, b in zip(Qs, ua, ub, strict=True)) / pm
    e_s = max(max(float(np.abs(a[k] - b[k]).max()) for k in ("Fp", "porosity")) for a, b in zip(sa, sb, strict=True))
    e_p = max(abs(float(a["p"][0] - b["p"][0])) for a, b in zip(sa, sb, strict=True)) / float(sa[-1]["p"][0])
    print(f"\nDE03 superposed rotation (up to {0.03 * len(NONPROP):.1f} rad): P - Q P {e_P:.1e}; Fp and porosity "
          f"{e_s:.1e}; p {e_p:.1e}; f end {float(sa[-1]['porosity'][0]):.6f}")
    assert e_P <= 1e-12 and e_s <= 1e-12 and e_p <= 1e-12


# --------------------------------------------------------------------------------------------------------- DE04
def fd_A(m, F, st, h=1e-7):
    A = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for L in range(3):
            d = np.zeros((3, 3))
            d[k, L] = h
            A[:, :, k, L] = (m.update((F + d)[None], st, REQ).stress[0]
                             - m.update((F - d)[None], st, REQ).stress[0]) / (2 * h)
    return A


@pytest.mark.parametrize("f0", [0.02, 0.05])
def test_DE04_tangent_against_finite_differences(f0):
    m = fgtn(f0)
    Fs = NONPROP[:60]
    _, sts = run(m, Fs[:-1])
    u = m.update(Fs[-1][None], sts[-1], REQ)
    A = u.tangent[0]
    e = float(np.abs(A - fd_A(m, Fs[-1], sts[-1])).max() / np.abs(A).max())
    f, p = float(u.trial_state["porosity"][0]), float(u.trial_state["p"][0])
    print(f"\nDE04 f0 = {f0}: plastic {u.diagnostics['plastic'][0]:.0f}, f {f:.6f}, p {p:.5f}; |A - A_fd| / max|A| {e:.1e}")
    assert u.diagnostics["plastic"][0] == 1.0 and e <= 1e-6


# --------------------------------------------------------------------------------------------------------- DE05
def test_DE05_consistency_volume_change_and_porosity_identity():
    m = fgtn(0.02)
    ups, sts = run(m, NONPROP)
    e_phi = e_det = e_mass = 0.0
    neg = npl = 0
    for u, s0_, s1 in zip(ups, sts[:-1], sts[1:], strict=True):
        if u.diagnostics["plastic"][0] == 0.0:
            continue
        npl += 1
        tau = u.diagnostics["kirchhoff"][0]
        f, fn = float(s1["porosity"][0]), float(s0_["porosity"][0])
        eb, ebn = float(s1["p"][0]), float(s0_["p"][0])
        fs = fstar(f)
        sf = S0 + HL * eb
        sm = float(np.trace(tau)) / 3
        sd = tau - sm * EYE
        q = math.sqrt(1.5 * float(np.sum(sd * sd)))
        e_phi = max(e_phi, abs((q / sf) ** 2 + 2 * Q1 * fs * math.cosh(1.5 * Q2 * sm / sf) - (1 + Q3 * fs * fs)))
        a = float(u.diagnostics["delta_ev"][0])
        e_det = max(e_det, abs(float(np.linalg.det(s1["Fp"][0]) / np.linalg.det(s0_["Fp"][0])) / math.exp(a) - 1.0))
        e_mass = max(e_mass, abs(f - fn - (1 - f) * a - nucleated(eb, ebn)))
        wp = sm * a + q * float(u.diagnostics["delta_eq"][0])
        neg += int(eb < ebn) + int(wp < 0.0)
    fmax = max(float(s["porosity"][0]) for s in sts)
    print(f"\nDE05 {len(ups)} steps, {npl} plastic: max |Phi(tau, f*)| {e_phi:.1e}; det Fp ratio vs exp(delta e_v) "
          f"{e_det:.1e}; porosity identity with nucleation {e_mass:.1e}; negative delta ebar or plastic work {neg}; max f "
          f"{fmax:.6f}")
    assert npl > 0 and e_phi <= 1e-12 and e_det <= 1e-12 and e_mass <= 1e-12 and neg == 0
