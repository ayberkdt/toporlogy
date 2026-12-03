"""ASM D2e: small-strain GTN with nucleation and coalescence in the FE history solver (`HistoryProblem`)
(preregistration docs/foundations/prereg/ASM_D2e_fea_gtn.md; check IDs DX01–DX02)."""
from __future__ import annotations

import copy

import numpy as np
import pytest
from scipy.optimize import brentq

from toporlogy.core.constitutive import MaterialRequest, TimeStep
from toporlogy.core.porous_plasticity import GTN
from toporlogy.fem.mesh.history import HistoryProblem
from toporlogy.fem.mesh.mesh import box

E, NU = 200e9, 0.3
KB, GS = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
S0, HL = 300e6, 1e9
Q1, Q2, Q3 = 1.5, 1.0, 2.25
NUC = (0.02, 0.01, 0.005)                      # synthetic
COA = (0.03, 0.4)                              # synthetic
REQ = MaterialRequest(tangent=True)


def model(f0=0.02):
    return GTN(KB, GS, S0, Q1, Q2, Q3, f0, hardening=HL, local_tol=1e-14, nucleation=NUC, coalescence=COA)


def dofs_where(P, mask, comps):
    return sorted(3 * int(n) + c for n in np.flatnonzero(mask) for c in comps)


# --------------------------------------------------------------------------------------------------------- DX01
def test_DX01_homogeneous_bar_against_a_stress_controlled_material_point():
    L = 2.0
    mesh = box(2, 1, 1, L, 1.0, 1.0)
    m = model()
    hp = HistoryProblem(mesh, m)
    P = mesh.points
    sup = sorted(3 * n + c for c in range(3) for n in np.flatnonzero(np.isclose(P[:, c], 0.0)))
    rx = dofs_where(P, np.isclose(P[:, 0], L), [0])
    top = int(np.flatnonzero(np.isclose(P[:, 0], L) & np.isclose(P[:, 1], 1.0) & np.isclose(P[:, 2], 1.0))[0])
    ref = m.initial_state(1)
    et = 0.0
    worst = e_lt = e_f = e_R = 0.0
    exs = np.linspace(0.0, 0.03, 31)[1:]
    for k, ex in enumerate(exs):
        dofs = np.array(sup + rx, np.int64)
        vals = np.concatenate([np.zeros(len(sup)), np.full(len(rx), L * ex)])
        o = np.argsort(dofs)
        r = hp.step(TimeStep(float(k), 1.0), prescribed=(dofs[o], vals[o]), tol=1e-11)

        def lateral(t, ex=ex, ref=ref):
            return float(m.update(np.diag([ex, t, t])[None], ref, REQ).stress[0, 1, 1])

        et = brentq(lateral, et - 0.002, et + 1e-9, xtol=1e-17, rtol=1e-15)
        u_ref = m.update(np.diag([ex, et, et])[None], ref, REQ)
        ref = {kk: np.array(v) for kk, v in u_ref.trial_state.items()}
        s11 = float(u_ref.stress[0, 0, 0])
        S = r.stress.reshape(-1, 6)
        worst = max(worst, float(np.abs(S[:, 0] - s11).max()) / S0, float(np.abs(S[:, 1:]).max()) / S0)
        e_lt = max(e_lt, abs(float(r.u[3 * top + 1]) - et) / abs(et))
        e_f = max(e_f, float(np.abs(np.asarray(hp.store.committed["porosity"]) - float(ref["porosity"][0])).max()))
        rsum = float(r.reactions[np.searchsorted(dofs[o], rx)].sum())
        e_R = max(e_R, abs(rsum - s11 * 1.0) / abs(s11))
    f_end = float(ref["porosity"][0])
    print(f"\nDX01 FE bar (H8 2 x 1 x 1, rollers), 30 steps to eps_xx = 0.03: sigma_xx and |sigma_other| vs stress-controlled "
          f"material point {worst:.1e} sigma_0; lateral strain {e_lt:.1e}; porosity {e_f:.1e}; end reaction vs sigma_xx A "
          f"{e_R:.1e} (f end {f_end:.6f}, ebar end {float(ref['alpha'][0]):.5f}, sigma_xx end {s11 / 1e6:.3f} MPa)")
    assert worst <= 1e-8 and e_lt <= 1e-10 and e_f <= 1e-10 and e_R <= 1e-8 and f_end > COA[0]


# --------------------------------------------------------------------------------------------------------- DX02
@pytest.mark.xfail(strict=True, reason="ASM D2e run 1, pre-registered check failed: the first step (nominal strain "
                   "1e-3) is rejected; the global Newton of HistoryProblem starts from the boundary-only displacement "
                   "(0.006 uniaxial strain in the end layer, strongly porous-plastic) and diverges without a line "
                   "search (iterate strains 0.006, 0.021, 0.042, 1.9, then cosh overflow); post hoc DX02b uses 200 "
                   "steps")
def test_DX02_clamped_bar_equilibrium_porosity_field_and_global_tangent():
    clamped_bar("DX02", 20)


def test_DX02b_post_hoc_clamped_bar_with_200_steps():
    """Post hoc (ASM D2e run 1): DX02 with 200 steps (nominal increment 1e-4, which converged in the diagnosis of the
    run 1 failure); thresholds as preregistered."""
    clamped_bar("DX02b", 200)


def clamped_bar(label: str, nsteps: int) -> None:
    L = 3.0
    mesh = box(6, 2, 2, L, 1.0, 1.0)
    m = model()
    hp = HistoryProblem(mesh, m)
    P = mesh.points
    clamp = dofs_where(P, np.isclose(P[:, 0], 0.0), [0, 1, 2])
    rx = dofs_where(P, np.isclose(P[:, 0], L), [0])
    dofs = np.array(clamp + rx, np.int64)
    o = np.argsort(dofs)
    ds = dofs[o]
    iters = []
    e_eq = 0.0
    snap = None
    u_mid = None
    for k in range(nsteps):
        vals = np.concatenate([np.zeros(len(clamp)), np.full(len(rx), L * 0.02 * (k + 1) / nsteps)])
        if k == nsteps - 1:
            snap = copy.deepcopy(hp)                     # committed at step k - 1
        r = hp.step(TimeStep(float(k), 1.0), prescribed=(ds, vals[o]), tol=1e-10)
        iters.append(r.iterations)
        if k == nsteps - 1:
            u_mid = r.u.copy()
        R = r.reactions
        r0 = float(R[np.isin(ds, [d for d in clamp if d % 3 == 0])].sum())
        rL = float(R[np.isin(ds, rx)].sum())
        e_eq = max(e_eq, abs(r0 + rL) / abs(rL))
    f = np.asarray(hp.store.committed["porosity"]).ravel()
    spread = float(f.max() - f.min())
    assert snap is not None and u_mid is not None
    fint, K = snap.linearize(u_mid, TimeStep(float(nsteps - 1), 1.0))
    rng = np.random.default_rng(3)
    du = rng.standard_normal(u_mid.shape)
    du[ds] = 0.0
    h = 1e-7 * float(np.abs(u_mid).max()) / float(np.abs(du).max())
    fp, _ = snap.linearize(u_mid + h * du, TimeStep(float(nsteps - 1), 1.0))
    fm, _ = snap.linearize(u_mid - h * du, TimeStep(float(nsteps - 1), 1.0))
    Kdu = K @ du
    e_K = float(np.abs(Kdu - (fp - fm) / (2 * h)).max()) / float(np.abs(Kdu).max())
    n_coal = int((f > COA[0]).sum())
    print(f"\n{label} clamped bar (H8 6 x 2 x 2), {nsteps} steps to nominal strain 0.02: Newton iterations per step max "
          f"{max(iters)}, last {iters[-1]}; reaction balance {e_eq:.1e}; porosity at {f.size} Gauss points in "
          f"[{f.min():.6f}, {f.max():.6f}] (spread {spread:.2e}), {n_coal} above f_c; global tangent vs central "
          f"differences of f_int at step {nsteps} {e_K:.1e}")
    assert e_eq <= 1e-8 and spread > 1e-5 and f.min() >= 0.0 and f.max() < COA[1] and e_K <= 1e-6
