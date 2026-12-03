"""ASM D2 slice: GTN porous plasticity at a material point, no nucleation or coalescence (preregistration
docs/foundations/prereg/ASM_D2_gtn.md; check IDs DG01–DG06)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from toporlogy.core.constitutive import MaterialRequest
from toporlogy.core.cyclic_plasticity import Hill48
from toporlogy.core.porous_plasticity import GTN, porosity_limit

E, NU = 200e9, 0.3
KB, GS = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
S0, HL = 300e6, 1e9
Q1, Q2, Q3 = 1.5, 1.0, 2.25
REQ = MaterialRequest(tangent=True, energy=True)
TOL = 1e-14                                    # local tolerance of the tests (preregistration)
EYE = np.eye(3)
VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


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


def gtn(f0, H=HL):
    return GTN(KB, GS, S0, Q1, Q2, Q3, f0, hardening=H, local_tol=TOL)


def phi(sig, f, ebar, H=HL):
    sf = S0 + H * ebar
    sm = np.trace(sig) / 3.0
    s = sig - sm * EYE
    q = math.sqrt(1.5 * float(np.sum(s * s)))
    return (q / sf) ** 2 + 2 * Q1 * f * math.cosh(1.5 * Q2 * sm / sf) - (1 + Q3 * f * f), sm, q, s, sf


MIXED = [sym(), sym((4e-3, -1e-3, -1e-3)), sym((4e-3, -1e-3, -1e-3), xy=3e-3), sym((-2e-3, 1e-3, 0.5e-3), xz=1e-3)]


# --------------------------------------------------------------------------------------------------------- DG01
def test_DG01_zero_porosity_is_von_mises_with_linear_hardening():
    g = gtn(0.0)
    h = Hill48(KB, GS, S0, (0.5, 0.5, 0.5, 1.5, 1.5, 1.5), hardening=HL)
    strains = path(MIXED, 40)
    ug, sg = run(g, strains)
    uh, sh = run(h, strains)
    smax = max(float(np.abs(u.stress).max()) for u in uh)
    e_s = max(float(np.abs(a.stress - b.stress).max()) for a, b in zip(ug, uh, strict=True)) / smax
    e_p = max(float(np.abs(a["plastic_strain"] - b["plastic_strain"]).max()) for a, b in zip(sg, sh, strict=True))
    pmax = max(float(np.abs(s["plastic_strain"]).max()) for s in sh)
    e_a = max(abs(float(a["alpha"][0] - b["alpha"][0])) for a, b in zip(sg, sh, strict=True)) / float(sh[-1]["alpha"][0])
    cmax = float(np.abs(uh[0].tangent).max())
    e_c = max(float(np.abs(a.tangent - b.tangent).max()) for a, b in zip(ug, uh, strict=True)) / cmax
    f_max = max(float(np.abs(s["porosity"]).max()) for s in sg)
    ev = max(float(np.abs(u.diagnostics["delta_ev"]).max()) for u in ug)
    nplast = int(sum(u.diagnostics["plastic"][0] for u in ug))
    print(f"\nDG01 f0 = 0 against Hill48 (von Mises coefficients), {len(strains)} steps, {nplast} plastic: stress "
          f"{e_s:.1e}, plastic strain {e_p / pmax:.1e}, alpha {e_a:.1e}, tangent {e_c:.1e}; max f {f_max:.1e}, max "
          f"|delta e_v| {ev:.1e}")
    assert nplast > 0 and e_s <= 1e-10 and e_p <= 1e-10 * pmax and e_a <= 1e-10 and e_c <= 1e-8
    assert f_max == 0.0 and ev == 0.0


# --------------------------------------------------------------------------------------------------------- DG02
def S_of(f):
    return 2 * S0 / (3 * Q2) * math.acosh((1 + Q3 * f * f) / (2 * Q1 * f))


def dS_of(f):
    u = (1 + Q3 * f * f) / (2 * Q1 * f)
    return 2 * S0 / (3 * Q2) * ((Q3 * f * f - 1) / (2 * Q1 * f * f)) / math.sqrt(u * u - 1)


def test_DG02_hydrostatic_onset_and_porosity_growth_against_the_scalar_ode():
    f0 = 0.01
    g = gtn(f0, H=0.0)
    sy = S_of(f0)
    ey = sy / KB
    lo = g.update(sym([(1 - 1e-9) * ey / 3] * 3)[None], g.initial_state(1), REQ)
    hi = g.update(sym([(1 + 1e-9) * ey / 3] * 3)[None], g.initial_state(1), REQ)
    e_on = abs(float(hi.diagnostics["mean_stress"][0]) - sy) / sy
    DE = 0.02
    sol = solve_ivp(lambda t, y: [(1 - y[0]) * KB / (KB + dS_of(y[0]) * (1 - y[0]))], (ey, ey + DE), [f0],
                    method="DOP853", rtol=1e-13, atol=1e-15)
    f_ref = float(sol.y[0, -1])
    errs, devs = [], []
    for N in (200, 400, 800):
        st = g.initial_state(1)
        st = {k: np.array(v) for k, v in g.update(sym([ey / 3] * 3)[None], st, REQ).trial_state.items()}
        ups, sts = run(g, [sym([(ey + DE * k / N) / 3] * 3) for k in range(1, N + 1)], st)
        f_end = float(sts[-1]["porosity"][0])
        sm_end = float(ups[-1].diagnostics["mean_stress"][0])
        errs.append(abs(f_end - f_ref) / (f_ref - f0))
        devs.append(max(float(np.abs(u.stress[0] - np.trace(u.stress[0]) / 3 * EYE).max()) for u in ups) / S0)
        if N == 800:
            e_S = abs(sm_end - S_of(f_end)) / sm_end
    o1, o2 = math.log2(errs[0] / errs[1]), math.log2(errs[1] / errs[2])
    print(f"\nDG02 onset Sigma_m,y {sy / 1e6:.3f} MPa (eps_v {ey:.4e}): plastic below {lo.diagnostics['plastic'][0]:.0f}, "
          f"above {hi.diagnostics['plastic'][0]:.0f}, |sigma_m - Sigma_y| / Sigma_y {e_on:.1e}; ODE f(eps_v,y + 0.02) "
          f"{f_ref:.8f}; errors in f - f0 (N 200, 400, 800) {errs[0]:.3e}, {errs[1]:.3e}, {errs[2]:.3e}, orders "
          f"{o1:.3f}, {o2:.3f}; sigma_m - S(f) at N = 800 {e_S:.1e}; max |dev sigma| / sigma_0 {max(devs):.1e}")
    assert lo.diagnostics["plastic"][0] == 0.0 and hi.diagnostics["plastic"][0] == 1.0 and e_on <= 1e-8
    assert 0.8 <= o1 <= 1.2 and 0.8 <= o2 <= 1.2 and errs[2] <= 1e-2 and e_S <= 1e-10 and max(devs) <= 1e-12


# --------------------------------------------------------------------------------------------------------- DG03
def test_DG03_pure_shear_onset_and_hardening_against_closed_form():
    f0 = 0.05
    g = gtn(f0)
    c = math.sqrt(1 - 2 * Q1 * f0 + Q3 * f0 * f0)
    k = c / (1 - f0)
    gy = c * S0 / (math.sqrt(3) * GS)
    lo = g.update(sym(xy=(1 - 1e-9) * gy / 2)[None], g.initial_state(1), REQ)
    gam = np.linspace(0.0, 1e-2, 51)[1:]
    ups, sts = run(g, [sym(xy=v / 2) for v in gam])
    e_q = e_t = e_e = 0.0
    sm_max = df_max = 0.0
    for v, u, s in zip(gam, ups, sts[1:], strict=True):
        sm_max = max(sm_max, abs(float(u.diagnostics["mean_stress"][0])) / S0)
        df_max = max(df_max, abs(float(s["porosity"][0]) - f0))
        if v <= gy:
            q_ex, eb_ex = math.sqrt(3) * GS * v, 0.0
        else:
            eq = (math.sqrt(3) * GS * v - c * S0) / (3 * GS + c * HL * k)
            q_ex, eb_ex = math.sqrt(3) * GS * v - 3 * GS * eq, k * eq
        q = float(u.diagnostics["equivalent_stress"][0])
        e_q = max(e_q, abs(q - q_ex) / q_ex)
        e_t = max(e_t, abs(float(u.stress[0, 0, 1]) - q_ex / math.sqrt(3)) / q_ex)
        if eb_ex > 0:
            e_e = max(e_e, abs(float(s["alpha"][0]) - eb_ex) / eb_ex)
    print(f"\nDG03 shear onset gamma_y {gy:.4e} (q_y / sigma_0 = {c:.4f}): plastic just below "
          f"{lo.diagnostics['plastic'][0]:.0f}; 50 steps to gamma 1e-2: q {e_q:.1e}, sigma_xy {e_t:.1e}, ebar {e_e:.1e} "
          f"against the closed form; max |sigma_m| / sigma_0 {sm_max:.1e}; max |f - f0| {df_max:.1e}")
    assert lo.diagnostics["plastic"][0] == 0.0 and e_q <= 1e-10 and e_t <= 1e-10 and e_e <= 1e-10
    assert sm_max <= 1e-10 and df_max <= 1e-14


# --------------------------------------------------------------------------------------------------------- DG04
def test_DG04_consistency_normality_mass_and_work_identities_on_a_mixed_path():
    f0 = 0.02
    g = gtn(f0)
    W = [sym(), sym((6e-3, 3e-3, 3e-3)), sym((6e-3, 3e-3, 3e-3), xy=4e-3), sym((2e-3, 1e-3, 1e-3), xy=2e-3),
         sym((-6e-3, -3e-3, -3e-3), xz=2e-3)]
    ups, sts = run(g, path(W, 30))
    e_phi = perp_max = dep_max = e_mass = e_work = 0.0
    neg = 0
    elastic_changed = 0
    nplast = 0
    fmin, fmax = 1.0, 0.0
    for u, s0_, s1 in zip(ups, sts[:-1], sts[1:], strict=True):
        f, fn = float(s1["porosity"][0]), float(s0_["porosity"][0])
        eb, ebn = float(s1["alpha"][0]), float(s0_["alpha"][0])
        fmin, fmax = min(fmin, f), max(fmax, f)
        dep = s1["plastic_strain"][0] - s0_["plastic_strain"][0]
        if u.diagnostics["plastic"][0] == 0.0:
            elastic_changed += int(not (np.array_equal(s1["plastic_strain"], s0_["plastic_strain"])
                                        and f == fn and eb == ebn))
            continue
        nplast += 1
        ph, sm, q, s, sf = phi(u.stress[0], f, eb)
        e_phi = max(e_phi, abs(ph))
        sf_ = sf
        gm = 3 * Q1 * Q2 * f * math.sinh(1.5 * Q2 * sm / sf_) / sf_
        grad = gm / 3 * EYE + (2 * q / sf_ ** 2) * 1.5 * s / q
        perp = dep - float(np.sum(dep * grad)) / float(np.sum(grad * grad)) * grad
        perp_max = max(perp_max, float(np.linalg.norm(perp)))
        dep_max = max(dep_max, float(np.linalg.norm(dep)))
        e_mass = max(e_mass, abs((1 - f) * (1 + np.trace(dep)) - (1 - fn)))
        wp = float(np.sum(u.stress[0] * dep))
        e_work = max(e_work, abs((1 - f) * sf * (eb - ebn) - wp) / S0)
        neg += int(eb - ebn < 0.0) + int(wp < 0.0)
    e_norm = perp_max / dep_max
    print(f"\nDG04 {len(ups)} steps, {nplast} plastic: max |Phi| {e_phi:.1e}; normality (max component of delta eps_p "
          f"normal to dPhi/dsigma / max |delta eps_p|) {e_norm:.1e}; mass identity {e_mass:.1e}; work identity {e_work:.1e}; "
          f"negative delta ebar or plastic work {neg}; elastic steps with a changed state {elastic_changed}; f range "
          f"[{fmin:.6f}, {fmax:.6f}] (f0 {f0})")
    assert nplast > 0 and e_phi <= 1e-12 and e_norm <= 1e-9 and e_mass <= 1e-12 and e_work <= 1e-12
    assert neg == 0 and elastic_changed == 0 and fmin >= 0.0 and fmax < g.f_lim


# --------------------------------------------------------------------------------------------------------- DG05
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


@pytest.mark.parametrize("case", ["triaxial_shear_f0.01", "triaxial_shear_f0.05", "hydrostatic_f0.01", "elastic"])
def test_DG05_algorithmic_tangent_against_finite_differences(case):
    if case.startswith("triaxial"):
        f0 = float(case.split("f0")[1])
        g = gtn(f0)
        W = [sym(), sym((5e-3, 2.5e-3, 2.5e-3)), sym((5e-3, 2.5e-3, 2.5e-3), xy=3e-3)]
        strains = path(W, 20)
    elif case.startswith("hydro"):
        g = gtn(0.01)
        ey = S_of(0.01) / KB
        strains = [sym([v / 3] * 3) for v in np.linspace(0, ey + 0.01, 21)[1:]]
    else:
        g = gtn(0.01)
        strains = [sym((1e-4, 0.0, 0.0), xy=1e-4)]
    _, sts = run(g, strains[:-1])
    st = sts[-1]
    u = g.update(strains[-1][None], st, REQ)
    C = u.tangent[0]
    Cfd = fd_tangent(g, strains[-1], st)
    e = float(np.abs(C - Cfd).max() / np.abs(C).max())
    asym = float(np.abs(C - C.T).max() / np.abs(C).max())
    print(f"\nDG05 {case}: plastic {u.diagnostics['plastic'][0]:.0f}, f {float(u.trial_state['porosity'][0]):.6f}; "
          f"|C - C_fd| / max|C| {e:.1e}; asymmetry {asym:.1e}")
    if case == "elastic":
        assert u.diagnostics["plastic"][0] == 0.0 and np.array_equal(C, g.Ce6)
    else:
        assert u.diagnostics["plastic"][0] == 1.0
    assert e <= 1e-6


# --------------------------------------------------------------------------------------------------------- DG06
def test_DG06_rollback_bounds_energy_and_refusals():
    g = gtn(0.02)
    st = g.initial_state(1)
    st = {k: np.array(v) for k, v in g.update(sym((6e-3, 3e-3, 3e-3))[None], st, REQ).trial_state.items()}
    keep = {k: v.copy() for k, v in st.items()}
    g.update(sym((8e-3, 4e-3, 4e-3), xy=2e-3)[None], st, REQ)
    unchanged = all(np.array_equal(keep[k], st[k]) for k in st)
    lims = (porosity_limit(1.5, 0.0), porosity_limit(1.5, 2.25), porosity_limit(1.0, 2.0), porosity_limit(1.0, 1.0))
    g0 = gtn(0.02, H=0.0)
    u0 = g0.update(sym((6e-3, 3e-3, 3e-3))[None], g0.initial_state(1), REQ)
    uh = g.update(sym((6e-3, 3e-3, 3e-3))[None], g.initial_state(1), REQ)
    print(f"\nDG06 committed state unchanged by update {unchanged}; f_lim (q1, q3) = (1.5, 0) {lims[0]:.6f}, (1.5, 2.25) "
          f"{lims[1]:.6f}, (1, 2) {lims[2]:.6f}, (1, 1) {lims[3]:.6f}; H = 0 dissipation {float(u0.dissipation[0]):.4e} "
          f"J/m^3 = plastic work {float(u0.diagnostics['plastic_work'][0]):.4e}; H > 0 energy/dissipation "
          f"{uh.energy}, {uh.dissipation}")
    assert unchanged and abs(lims[0] - 1 / 3) <= 1e-15 and abs(lims[1] - 1 / 1.5) <= 1e-15 and lims[2] == 1.0
    assert lims[3] == 1.0
    assert u0.dissipation is not None and u0.dissipation[0] > 0.0 and u0.dissipation[0] == u0.diagnostics["plastic_work"][0]
    assert uh.energy is None and uh.dissipation is None
    bad = dict(st)
    for fbad in (-1e-3, 0.67, 0.9):
        bad["porosity"] = np.array([fbad])
        with pytest.raises(ValueError):
            g.update(sym((1e-3, 0, 0))[None], bad, REQ)
    for kw in ({"q1": 0.0}, {"q2": -1.0}, {"q3": -0.1}, {"porosity": -0.01}, {"porosity": 0.7}, {"hardening": -1.0},
               {"K": 0.0}):
        args = {"K": KB, "G": GS, "yield_stress": S0, "q1": Q1, "q2": Q2, "q3": Q3, "porosity": 0.01, "hardening": HL}
        args.update(kw)
        with pytest.raises(ValueError):
            GTN(**args)
