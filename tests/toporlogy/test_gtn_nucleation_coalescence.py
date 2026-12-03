"""ASM D2c: GTN with strain-controlled nucleation and coalescence (effective porosity f*) at a material point
(preregistration docs/foundations/prereg/ASM_D2c_gtn_nucleation_coalescence.md; check IDs DN01–DN07, DN08 is the
regression run of test_gtn.py and test_finite_gtn.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from toporlogy.core.constitutive import MaterialRequest
from toporlogy.core.porous_plasticity import GTN

E, NU = 200e9, 0.3
KB, GS = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
S0, HL = 300e6, 1e9
Q1, Q2, Q3 = 1.5, 1.0, 2.25
FLS = 1.0 / 1.5                                # f_lim* for q3 = q1^2
REQ = MaterialRequest(tangent=True, energy=True)
TOL = 1e-14
EYE = np.eye(3)
VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
NUC = (0.04, 0.004, 0.002)                     # (f_N, eps_N, s_N), synthetic
COA = (0.03, 0.2)                              # (f_c, f_F), synthetic
KAP = (FLS - COA[0]) / (COA[1] - COA[0])


def sym(d=(0.0, 0.0, 0.0), xy=0.0, xz=0.0, yz=0.0) -> np.ndarray:
    e = np.diag(np.asarray(d, float))
    e[0, 1] = e[1, 0] = xy
    e[0, 2] = e[2, 0] = xz
    e[1, 2] = e[2, 1] = yz
    return e


def path(waypoints, sub: int) -> list[np.ndarray]:
    out = []
    for a, b in zip(waypoints[:-1], waypoints[1:], strict=True):
        out += [a + (b - a) * (k / sub) for k in range(1, sub + 1)]
    return out


def run(model, strains, state=None):
    state = state if state is not None else model.initial_state(1)
    ups, states = [], [state]
    for eps in strains:
        u = model.update(eps[None], state, REQ)
        state = {k: np.array(v) for k, v in u.trial_state.items()}
        ups.append(u)
        states.append(state)
    return ups, states


def gtn(f0, H=HL, nucleation=None, coalescence=None):
    return GTN(KB, GS, S0, Q1, Q2, Q3, f0, hardening=H, local_tol=TOL, nucleation=nucleation, coalescence=coalescence)


def fstar(f, coa=COA):
    fc, fF = coa
    return f if f <= fc else fc + (FLS - fc) / (fF - fc) * (f - fc)


def nucleated(e, en, nuc=NUC):
    fN, eN, sN = nuc
    return 0.5 * fN * (math.erf((e - eN) / (sN * math.sqrt(2))) - math.erf((en - eN) / (sN * math.sqrt(2))))


def S_of(fs):
    return 2 * S0 / (3 * Q2) * math.acosh((1 + Q3 * fs * fs) / (2 * Q1 * fs))


def dS_of(fs):
    u = (1 + Q3 * fs * fs) / (2 * Q1 * fs)
    return 2 * S0 / (3 * Q2) * ((Q3 * fs * fs - 1) / (2 * Q1 * fs * fs)) / math.sqrt(u * u - 1)


W_MIXED = [sym(), sym((6e-3, 3e-3, 3e-3)), sym((6e-3, 3e-3, 3e-3), xy=4e-3), sym((2e-3, 1e-3, 1e-3), xy=2e-3),
           sym((-6e-3, -3e-3, -3e-3), xz=2e-3)]
MIXED01 = [sym(), sym((4e-3, -1e-3, -1e-3)), sym((4e-3, -1e-3, -1e-3), xy=3e-3),
           sym((-2e-3, 1e-3, 0.5e-3), xz=1e-3)]


def identities(g, ups, sts, nuc, coa):
    """Max |Phi|, normality, mass and work identities, sign violations, changed elastic steps, f range."""
    e_phi = perp_max = dep_max = e_mass = e_work = 0.0
    neg = changed = nplast = 0
    fmin, fmax = 1.0, 0.0
    for u, s0_, s1 in zip(ups, sts[:-1], sts[1:], strict=True):
        f, fn = float(s1["porosity"][0]), float(s0_["porosity"][0])
        eb, ebn = float(s1["alpha"][0]), float(s0_["alpha"][0])
        fmin, fmax = min(fmin, f), max(fmax, f)
        dep = s1["plastic_strain"][0] - s0_["plastic_strain"][0]
        if u.diagnostics["plastic"][0] == 0.0:
            changed += int(not (np.array_equal(s1["plastic_strain"], s0_["plastic_strain"]) and f == fn and eb == ebn))
            continue
        nplast += 1
        fs = fstar(f, coa) if coa else f
        sig = u.stress[0]
        sf = S0 + HL * eb
        sm = np.trace(sig) / 3.0
        s = sig - sm * EYE
        q = math.sqrt(1.5 * float(np.sum(s * s)))
        ph = (q / sf) ** 2 + 2 * Q1 * fs * math.cosh(1.5 * Q2 * sm / sf) - (1 + Q3 * fs * fs)
        e_phi = max(e_phi, abs(ph))
        gm = 3 * Q1 * Q2 * fs * math.sinh(1.5 * Q2 * sm / sf) / sf
        grad = gm / 3 * EYE + (2 * q / sf ** 2) * 1.5 * s / q
        perp = dep - float(np.sum(dep * grad)) / float(np.sum(grad * grad)) * grad
        perp_max = max(perp_max, float(np.linalg.norm(perp)))
        dep_max = max(dep_max, float(np.linalg.norm(dep)))
        dn = nucleated(eb, ebn, nuc) if nuc else 0.0
        e_mass = max(e_mass, abs(f - fn - (1 - f) * float(np.trace(dep)) - dn))
        wp = float(np.sum(sig * dep))
        e_work = max(e_work, abs((1 - f) * sf * (eb - ebn) - wp) / S0)
        neg += int(eb - ebn < 0.0) + int(wp < 0.0)
    return e_phi, perp_max / dep_max, e_mass, e_work, neg, changed, nplast, fmin, fmax


# --------------------------------------------------------------------------------------------------------- DN01
@pytest.mark.parametrize("case", ["coalescence_above_path", "nucleation_far_beyond_path"])
def test_DN01_inactive_extensions_reproduce_the_growth_only_model_bitwise(case):
    f0 = 0.02
    ext = gtn(f0, coalescence=(0.5, 0.6)) if case.startswith("coal") else gtn(f0, nucleation=(0.04, 10.0, 0.01))
    ref = gtn(f0)
    ue, se = run(ext, path(W_MIXED, 30))
    ur, sr = run(ref, path(W_MIXED, 30))
    same_s = all(np.array_equal(a.stress, b.stress) for a, b in zip(ue, ur, strict=True))
    same_c = all(np.array_equal(a.tangent, b.tangent) for a, b in zip(ue, ur, strict=True))
    same_st = all(np.array_equal(a[k], b[k]) for a, b in zip(se, sr, strict=True) for k in a)
    nplast = int(sum(u.diagnostics["plastic"][0] for u in ur))
    fmax = max(float(s["porosity"][0]) for s in sr)
    print(f"\nDN01 {case}: {len(ur)} steps, {nplast} plastic, max f {fmax:.5f}; stress, tangent and state bitwise equal to "
          f"the growth-only model: {same_s}, {same_c}, {same_st}; f_lim {ext.f_lim}")
    assert nplast > 0 and same_s and same_c and same_st
    if case.startswith("coal"):
        assert fmax < 0.5 and ext.f_lim == 0.6


# --------------------------------------------------------------------------------------------------------- DN02
@pytest.mark.parametrize("f0", [0.01, 0.0])
def test_DN02_pure_shear_nucleation_against_quadrature(f0):
    nuc = (0.04, 0.006, 0.003)
    g = gtn(f0, nucleation=nuc)
    G_END = 0.03
    errs, ebs = [], []
    sm_max = e_nuc = e_phi = 0.0
    for N in (100, 200, 400):
        gam = np.linspace(0.0, G_END, N + 1)[1:]
        ups, sts = run(g, [sym(xy=v / 2) for v in gam])
        for u, s in zip(ups, sts[1:], strict=True):
            sm_max = max(sm_max, abs(float(u.diagnostics["mean_stress"][0])) / S0)
            eb, f = float(s["alpha"][0]), float(s["porosity"][0])
            e_nuc = max(e_nuc, abs(f - f0 - nucleated(eb, 0.0, nuc)))
            if u.diagnostics["plastic"][0] == 1.0:
                e_phi = max(e_phi, abs(float(u.diagnostics["yield_residual"][0])))
        eb = float(sts[-1]["alpha"][0])
        eq = 2.0 * float(sts[-1]["plastic_strain"][0][0, 1]) / math.sqrt(3.0)

        def rate(t):
            ff = f0 + nucleated(t, 0.0, nuc)
            return (1 - ff) / math.sqrt(1 - 2 * Q1 * ff + Q3 * ff * ff)

        ref = quad(rate, 0.0, eb, epsabs=1e-16, epsrel=1e-13, limit=200)[0]
        errs.append(abs(eq - ref) / ref)
        ebs.append(eb)
    o1, o2 = math.log2(errs[0] / errs[1]), math.log2(errs[1] / errs[2])
    f_end = f0 + nucleated(ebs[-1], 0.0, nuc)
    print(f"\nDN02 f0 = {f0}: gamma 0 -> {G_END} in N = 100, 200, 400: ebar end {ebs[-1]:.5f}, f end {f_end:.5f}; max "
          f"|sigma_m| / sigma_0 {sm_max:.1e}; max |f - f0 - nucleated(ebar)| {e_nuc:.1e}; max |Phi| {e_phi:.1e}; "
          f"eps_q against the quadrature {errs[0]:.3e}, {errs[1]:.3e}, {errs[2]:.3e}, orders {o1:.3f}, {o2:.3f}")
    assert sm_max <= 1e-10 and e_nuc <= 1e-14 and e_phi <= 1e-12 and f_end > f0 + 0.01
    assert 0.8 <= o1 <= 1.2 and 0.8 <= o2 <= 1.2 and errs[2] <= 1e-2


# --------------------------------------------------------------------------------------------------------- DN03
def test_DN03_hydrostatic_coalescence_branch_against_the_scalar_ode():
    f0 = 0.04
    g = gtn(f0, H=0.0, coalescence=COA)
    sy = S_of(fstar(f0))
    ey = sy / KB
    lo = g.update(sym([(1 - 1e-9) * ey / 3] * 3)[None], g.initial_state(1), REQ)
    hi = g.update(sym([(1 + 1e-9) * ey / 3] * 3)[None], g.initial_state(1), REQ)
    e_on = abs(float(hi.diagnostics["mean_stress"][0]) - sy) / sy
    DE = 0.02
    sol = solve_ivp(lambda t, y: [(1 - y[0]) * KB / (KB + dS_of(fstar(y[0])) * KAP * (1 - y[0]))], (ey, ey + DE),
                    [f0], method="DOP853", rtol=1e-13, atol=1e-15)
    f_ref = float(sol.y[0, -1])
    errs, e_S, devs = [], 0.0, 0.0
    for N in (200, 400, 800):
        st = {k: np.array(v) for k, v in g.update(sym([ey / 3] * 3)[None], g.initial_state(1), REQ).trial_state.items()}
        ups, sts = run(g, [sym([(ey + DE * k / N) / 3] * 3) for k in range(1, N + 1)], st)
        errs.append(abs(float(sts[-1]["porosity"][0]) - f_ref) / (f_ref - f0))
        for u, s in zip(ups, sts[1:], strict=True):
            sm = float(u.diagnostics["mean_stress"][0])
            e_S = max(e_S, abs(sm - S_of(fstar(float(s["porosity"][0])))) / sm)
            devs = max(devs, float(np.abs(u.stress[0] - np.trace(u.stress[0]) / 3 * EYE).max()) / S0)
    o1, o2 = math.log2(errs[0] / errs[1]), math.log2(errs[1] / errs[2])
    print(f"\nDN03 f0 = {f0} > f_c = {COA[0]} (kappa {KAP:.4f}), f*(f0) {fstar(f0):.5f}: onset Sigma_m,y {sy / 1e6:.3f} MPa, "
          f"plastic below {lo.diagnostics['plastic'][0]:.0f}, above {hi.diagnostics['plastic'][0]:.0f}, error {e_on:.1e}; "
          f"ODE f(eps_v,y + {DE}) {f_ref:.8f}; errors in f - f0 {errs[0]:.3e}, {errs[1]:.3e}, {errs[2]:.3e}, orders "
          f"{o1:.3f}, {o2:.3f}; max |sigma_m - S(f*)| / sigma_m {e_S:.1e}; max |dev sigma| / sigma_0 {devs:.1e}")
    assert lo.diagnostics["plastic"][0] == 0.0 and hi.diagnostics["plastic"][0] == 1.0 and e_on <= 1e-8
    assert 0.8 <= o1 <= 1.2 and 0.8 <= o2 <= 1.2 and errs[2] <= 1e-2 and e_S <= 1e-10 and devs <= 1e-12


def test_DN03b_hydrostatic_path_crossing_f_c():
    f0 = 0.02
    g = gtn(f0, H=0.0, coalescence=COA)
    ey = S_of(f0) / KB
    DE, N = 0.03, 400
    fc = COA[0]

    def rhs(t, y):
        k = KAP if y[0] > fc else 1.0
        return [(1 - y[0]) * KB / (KB + dS_of(fstar(y[0])) * k * (1 - y[0]))]

    hit = lambda t, y: y[0] - fc                                                       # noqa: E731
    hit.terminal = True
    s1 = solve_ivp(rhs, (ey, ey + DE), [f0], method="DOP853", rtol=1e-13, atol=1e-15, events=hit)
    t1 = float(s1.t_events[0][0])
    s2 = solve_ivp(rhs, (t1, ey + DE), [fc * (1 + 1e-15)], method="DOP853", rtol=1e-13, atol=1e-15)
    f_ref = float(s2.y[0, -1])
    st = {k: np.array(v) for k, v in g.update(sym([ey / 3] * 3)[None], g.initial_state(1), REQ).trial_state.items()}
    ups, sts = run(g, [sym([(ey + DE * k / N) / 3] * 3) for k in range(1, N + 1)], st)
    e_S = devs = 0.0
    for u, s in zip(ups, sts[1:], strict=True):
        sm = float(u.diagnostics["mean_stress"][0])
        e_S = max(e_S, abs(sm - S_of(fstar(float(s["porosity"][0])))) / sm)
        devs = max(devs, float(np.abs(u.stress[0] - np.trace(u.stress[0]) / 3 * EYE).max()) / S0)
    f_end = float(sts[-1]["porosity"][0])
    err = abs(f_end - f_ref) / (f_ref - f0)
    print(f"\nDN03b f0 = {f0} crossing f_c = {fc} at eps_v {t1:.5e} (ODE): N = {N}, f end {f_end:.6f}, ODE {f_ref:.6f}, "
          f"error {err:.2e} of f - f0; max |sigma_m - S(f*)| / sigma_m {e_S:.1e}; max |dev sigma| / sigma_0 {devs:.1e}")
    assert f_end > fc and err <= 1e-2 and e_S <= 1e-10 and devs <= 1e-12


# --------------------------------------------------------------------------------------------------------- DN04
def test_DN04_identities_on_a_mixed_path_with_nucleation_and_coalescence():
    f0 = 0.02
    g = gtn(f0, nucleation=NUC, coalescence=COA)
    ups, sts = run(g, path(W_MIXED, 30))
    e_phi, e_norm, e_mass, e_work, neg, changed, nplast, fmin, fmax = identities(g, ups, sts, NUC, COA)
    n_coal = sum(int(float(s["porosity"][0]) > COA[0]) for s in sts)
    print(f"\nDN04 {len(ups)} steps, {nplast} plastic: max |Phi(f*)| {e_phi:.1e}; normality {e_norm:.1e}; mass identity "
          f"with nucleation {e_mass:.1e}; work identity {e_work:.1e}; negative delta ebar or plastic work {neg}; elastic "
          f"steps with a changed state {changed}; f range [{fmin:.6f}, {fmax:.6f}], {n_coal} states above f_c; ebar end "
          f"{float(sts[-1]['alpha'][0]):.5f}")
    assert nplast > 0 and e_phi <= 1e-12 and e_norm <= 1e-9 and e_mass <= 1e-12 and e_work <= 1e-12
    assert neg == 0 and changed == 0 and fmin >= 0.0 and fmax < COA[1] and n_coal > 0


# --------------------------------------------------------------------------------------------------------- DN05
def fd_tangent(g, eps, state, h=1e-7):
    C = np.zeros((6, 6))
    for j, (a, b) in enumerate(VOIGT):
        d = np.zeros((3, 3))
        if a == b:
            d[a, a] = h
        else:
            d[a, b] = d[b, a] = h / 2
        sp = g.update((eps + d)[None], state, REQ).stress[0]
        sn = g.update((eps - d)[None], state, REQ).stress[0]
        ds = (sp - sn) / (2 * h)
        C[:, j] = [ds[i, k] for i, k in VOIGT]
    return C


TRIAX = path([sym(), sym((5e-3, 2.5e-3, 2.5e-3)), sym((5e-3, 2.5e-3, 2.5e-3), xy=3e-3)], 20)


XF_ZERO = pytest.mark.xfail(strict=True, reason="ASM D2c run 2, pre-registered check failed: at the first plastic step "
                            "from f = 0 on the triaxial path (sigma_m*/q* = 4.33) the local solve raises "
                            "ReturnMappingFailure; a solution exists far from the start (f 0 -> 0.0224, ebar 0 -> 9.0e-3 "
                            "in one step, found by a multi-start search) but the primary Newton stalls and the homotopy "
                            "folds at lambda = 0.443; post hoc DN05b checks the tangent for nucleation from zero on the "
                            "DN06 path")


@pytest.mark.parametrize("case", ["nucleation", "coalescence", pytest.param("nucleation_from_zero", marks=XF_ZERO),
                                  "coalescence_hydrostatic"])
def test_DN05_algorithmic_tangent_against_finite_differences(case):
    if case == "nucleation":
        g = gtn(0.01, nucleation=(0.04, 0.003, 0.002))
        strains = TRIAX
    elif case == "coalescence":
        g = gtn(0.04, coalescence=COA)
        strains = TRIAX
    elif case == "nucleation_from_zero":
        g = gtn(0.0, nucleation=(0.02, 0.003, 0.002))
        strains = TRIAX
    else:
        g = gtn(0.04, coalescence=COA)
        ey = S_of(fstar(0.04)) / KB
        strains = [sym([v / 3] * 3) for v in np.linspace(0, ey + 0.01, 21)[1:]]
    _, sts = run(g, strains[:-1])
    st = sts[-1]
    u = g.update(strains[-1][None], st, REQ)
    C = u.tangent[0]
    e = float(np.abs(C - fd_tangent(g, strains[-1], st)).max() / np.abs(C).max())
    f, eb = float(u.trial_state["porosity"][0]), float(u.trial_state["alpha"][0])
    print(f"\nDN05 {case}: plastic {u.diagnostics['plastic'][0]:.0f}, f {f:.6f}, ebar {eb:.5f}; |C - C_fd| / max|C| {e:.1e}")
    assert u.diagnostics["plastic"][0] == 1.0 and e <= 1e-6
    if case.startswith("coal"):
        assert f > COA[0]


def test_DN05b_post_hoc_tangent_for_nucleation_from_zero_on_the_dn06_path():
    """Post hoc (ASM D2c run 2): DN05 nucleation_from_zero failed in the local solve at triaxiality 4.33; this checks
    the tangent for nucleation from f0 = 0 (NUC) at step 60 of the DN06 path (middle of the shear leg); threshold as
    DN05."""
    g = gtn(0.0, nucleation=NUC)
    strains = path(MIXED01, 40)[:60]
    _, sts = run(g, strains[:-1])
    st = sts[-1]
    u = g.update(strains[-1][None], st, REQ)
    C = u.tangent[0]
    e = float(np.abs(C - fd_tangent(g, strains[-1], st)).max() / np.abs(C).max())
    f, eb = float(u.trial_state["porosity"][0]), float(u.trial_state["alpha"][0])
    print(f"\nDN05b nucleation from f0 = 0, DN06 path step 60: plastic {u.diagnostics['plastic'][0]:.0f}, f {f:.6f}, "
          f"ebar {eb:.5f}; |C - C_fd| / max|C| {e:.1e}")
    assert u.diagnostics["plastic"][0] == 1.0 and f > 0.0 and e <= 1e-6


# --------------------------------------------------------------------------------------------------------- DN06
def test_DN06_nucleation_from_zero_porosity_on_a_non_proportional_path():
    g = gtn(0.0, nucleation=NUC)
    ups, sts = run(g, path(MIXED01, 40))
    e_phi, e_norm, e_mass, e_work, neg, changed, nplast, fmin, fmax = identities(g, ups, sts, NUC, None)
    first = next(i for i, u in enumerate(ups) if u.diagnostics["plastic"][0] == 1.0)
    f_before = max(float(s["porosity"][0]) for s in sts[:first + 1])
    f_first = float(sts[first + 1]["porosity"][0])
    print(f"\nDN06 f0 = 0 with nucleation, {len(ups)} steps, {nplast} plastic (first at step {first + 1}): max f before "
          f"{f_before:.1e}, f after the first plastic step {f_first:.3e}, f range [{fmin:.6f}, {fmax:.6f}]; max |Phi| "
          f"{e_phi:.1e}; normality {e_norm:.1e}; mass {e_mass:.1e}; work {e_work:.1e}; violations {neg}; changed "
          f"elastic steps {changed}")
    assert f_before == 0.0 and f_first > 0.0 and fmin >= 0.0
    assert e_phi <= 1e-12 and e_norm <= 1e-9 and e_mass <= 1e-12 and e_work <= 1e-12 and neg == 0 and changed == 0


# --------------------------------------------------------------------------------------------------------- DN07
def test_DN07_effective_porosity_bounds_rollback_and_refusals():
    g = gtn(0.02, nucleation=NUC, coalescence=COA)
    fs = g.effective_porosity(np.array([0.0, 0.01, COA[0], 0.1, COA[1]]))
    e_fs = abs(float(fs[4]) - FLS)
    st = {k: np.array(v) for k, v in g.update(sym((6e-3, 3e-3, 3e-3))[None], g.initial_state(1), REQ).trial_state.items()}
    keep = {k: v.copy() for k, v in st.items()}
    g.update(sym((8e-3, 4e-3, 4e-3), xy=2e-3)[None], st, REQ)
    unchanged = all(np.array_equal(keep[k], st[k]) for k in st)
    dn = g.nucleated(np.array([0.004, 1.0]), np.array([-1.0, 0.004]))
    print(f"\nDN07 f*(0, 0.01, f_c, 0.1, f_F) = {np.array2string(fs, precision=6)}; |f*(f_F) - f_lim*| {e_fs:.1e}; kappa "
          f"{g.kappa:.6f}; f_lim {g.f_lim}; nucleated(-inf -> eps_N) {float(dn[0]):.6f}, (eps_N -> inf) {float(dn[1]):.6f}; "
          f"committed state unchanged {unchanged}")
    assert fs[0] == 0.0 and fs[1] == 0.01 and fs[2] == COA[0] and abs(float(fs[3]) - (COA[0] + KAP * 0.07)) <= 1e-15
    assert e_fs <= 1e-15 and g.f_lim == COA[1] and unchanged
    assert abs(float(dn[0]) - 0.02) <= 1e-15 and abs(float(dn[1]) - 0.02) <= 1e-15
    bad = dict(st)
    for fbad in (COA[1], 0.3):
        bad["porosity"] = np.array([fbad])
        with pytest.raises(ValueError):
            g.update(sym((1e-3, 0, 0))[None], bad, REQ)
    for kw in ({"nucleation": (0.0, 0.1, 0.05)}, {"nucleation": (0.04, 0.1, 0.0)},
               {"nucleation": (0.04, float("nan"), 0.05)}, {"coalescence": (0.0, 0.2)},
               {"coalescence": (0.7, 0.8)}, {"coalescence": (0.1, 0.1)}, {"coalescence": (0.1, 1.2)},
               {"coalescence": (0.03, 0.2), "porosity": 0.2}):
        args = {"K": KB, "G": GS, "yield_stress": S0, "q1": Q1, "q2": Q2, "q3": Q3, "porosity": 0.01, "hardening": HL}
        args.update(kw)
        with pytest.raises(ValueError):
            GTN(**args)
