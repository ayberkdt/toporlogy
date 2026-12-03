"""ASM D2f: last-resort multi-start search of the GTN local solve (preregistration
docs/foundations/prereg/ASM_D2f_gtn_search.md; check IDs DS01–DS02, DS03 is the regression run)."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import root

from toporlogy.core.constitutive import MaterialRequest
from toporlogy.core.porous_plasticity import GTN

E, NU = 200e9, 0.3
KB, GS = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
S0, HL = 300e6, 1e9
Q1, Q2, Q3 = 1.5, 1.0, 2.25
REQ = MaterialRequest(tangent=True, energy=True)
EYE = np.eye(3)
NUC0 = (0.02, 0.003, 0.002)                    # the ASM D2c DN05 nucleation_from_zero case


def model():
    return GTN(KB, GS, S0, Q1, Q2, Q3, 0.0, hardening=HL, local_tol=1e-14, nucleation=NUC0)


def triax(k):
    """Step k (1-based) of the DN05 triaxial path, leg 1: (5e-3, 2.5e-3, 2.5e-3) in 20 steps."""
    return np.diag([5e-3, 2.5e-3, 2.5e-3]) * (k / 20)


def nucleated(e, en):
    fN, eN, sN = NUC0
    return 0.5 * fN * (math.erf((e - eN) / (sN * math.sqrt(2))) - math.erf((en - eN) / (sN * math.sqrt(2))))


def first_plastic(g):
    st = g.initial_state(1)
    for k in range(1, 21):
        u = g.update(triax(k)[None], st, REQ)
        if u.diagnostics["plastic"][0] == 1.0:
            return k, st, u
        st = {kk: np.array(v) for kk, v in u.trial_state.items()}
    raise AssertionError("no plastic step")


# --------------------------------------------------------------------------------------------------------- DS01
def test_DS01_search_solves_the_dn05_step_with_the_identities():
    g = model()
    k, st, u = first_plastic(g)
    s1 = u.trial_state
    f, eb = float(s1["porosity"][0]), float(s1["alpha"][0])
    dep = s1["plastic_strain"][0] - st["plastic_strain"][0]
    sig = u.stress[0]
    sf = S0 + HL * eb
    sm = float(np.trace(sig)) / 3
    s = sig - sm * EYE
    q = math.sqrt(1.5 * float(np.sum(s * s)))
    ph = (q / sf) ** 2 + 2 * Q1 * f * math.cosh(1.5 * Q2 * sm / sf) - (1 + Q3 * f * f)
    gm = 3 * Q1 * Q2 * f * math.sinh(1.5 * Q2 * sm / sf) / sf
    grad = gm / 3 * EYE + (2 * q / sf ** 2) * 1.5 * s / q
    perp = dep - float(np.sum(dep * grad)) / float(np.sum(grad * grad)) * grad
    e_norm = float(np.linalg.norm(perp)) / float(np.linalg.norm(dep))
    e_mass = abs(f - 0.0 - (1 - f) * float(np.trace(dep)) - nucleated(eb, 0.0))
    e_work = abs((1 - f) * sf * eb - float(np.sum(sig * dep))) / S0
    # independent start (the root reported by the ASM D2c run 2 diagnosis), same equations
    ee = triax(k)
    tre = float(np.trace(ee))
    sm_t = np.array([KB * tre])
    dev = 2 * GS * (ee - tre / 3 * EYE)
    q_t = np.array([math.sqrt(1.5 * float(np.sum(dev * dev)))])
    args = (sm_t, q_t, np.array([0.0]), np.array([0.0]), np.array([False]))

    def fun(z):
        return g._system4(z[None], *args, jac=False)[0][0]

    ind = root(fun, [0.0038559793, 0.0010668107, 0.0224078438, 0.0090326154], method="hybr", options={"xtol": 1e-15})
    x = np.array([float(u.diagnostics["delta_ev"][0]), float(u.diagnostics["delta_eq"][0]), f, eb])
    e_ind = float(np.abs(x - ind.x).max() / np.abs(ind.x).max())
    print(f"\nDS01 first plastic step {k} of the DN05 path (sigma_m*/q* {float(sm_t[0] / q_t[0]):.2f}): fallback_solve "
          f"{u.diagnostics['fallback_solve'][0]:.0f}; f {f:.6f}, ebar {eb:.6f}; |Phi| {abs(ph):.1e}; normality "
          f"{e_norm:.1e}; mass {e_mass:.1e}; work {e_work:.1e}; against the independent hybr root {e_ind:.1e} "
          f"(residual there {float(np.abs(fun(ind.x)).max()):.1e})")
    assert u.diagnostics["fallback_solve"][0] == 3.0
    assert abs(ph) <= 1e-12 and e_norm <= 1e-9 and e_mass <= 1e-12 and e_work <= 1e-12 and e_ind <= 1e-10


# --------------------------------------------------------------------------------------------------------- DS02
def test_DS02_batch_with_an_easy_and_a_hard_point_equals_single_point_updates():
    g = model()
    k, st_hard, _ = first_plastic(g)
    eps_easy = np.diag([4e-3, -1e-3, -1e-3]) * (16 / 40)
    eps = np.stack([eps_easy, triax(k)])
    st0 = g.initial_state(1)
    st = {kk: np.concatenate([st0[kk], st_hard[kk]]) for kk in st0}
    ub = g.update(eps, st, REQ)
    ue = g.update(eps[:1], st0, REQ)
    uh = g.update(eps[1:], st_hard, REQ)
    same = (np.array_equal(ub.stress[0], ue.stress[0]) and np.array_equal(ub.stress[1], uh.stress[0])
            and np.array_equal(ub.tangent[0], ue.tangent[0]) and np.array_equal(ub.tangent[1], uh.tangent[0])
            and all(np.array_equal(ub.trial_state[kk][0], ue.trial_state[kk][0])
                    and np.array_equal(ub.trial_state[kk][1], uh.trial_state[kk][0]) for kk in st0))
    codes = ub.diagnostics["fallback_solve"]
    print(f"\nDS02 batch [easy, hard]: plastic {ub.diagnostics['plastic']}, fallback_solve {codes}; single-point codes "
          f"{ue.diagnostics['fallback_solve'][0]:.0f}, {uh.diagnostics['fallback_solve'][0]:.0f}; stress, tangent and "
          f"state bitwise equal to the single-point updates: {same}")
    assert ub.diagnostics["plastic"][0] == 1.0 and codes[0] == 0.0 and codes[1] == 3.0 and same
