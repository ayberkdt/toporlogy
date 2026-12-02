"""Imperfection sensitivity and the post-buckling path (solvers/imperfection.py).

Pre-registered in docs/olcumler/burkulma_kusur_onkayit.md (IM0-IM7) before the first run; thresholds and settings
there. Model A is the asymmetric two-DOF model of test_bifurcation.py (closed form in the record), the FE column the
4 x 80 Q4 SVK column of the same file.
"""
from __future__ import annotations

import math
from functools import cache
from typing import Any

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from test_bifurcation import Polynomial, _column
from toporlogy.fem.buckling import LinearBuckling
from toporlogy.fem.elastic import Elasticity
from toporlogy.solvers.continuation import ArcLengthSettings, TangentSpectrum, arc_length, full_tangent
from toporlogy.solvers.imperfection import (ImperfectProblem, first_limit_point, imperfection_load,
                                            imperfection_study, mode_amplitude, southwell)

CF = ArcLengthSettings(ds=0.01, rtol=1e-12, eta_tol=0.0, max_steps=500)
DENSE = TangentSpectrum("dense")
SPARSE = TangentSpectrum(method="sparse", k=6)
AMPLITUDES = (-1e-4, -1e-3, -1e-2)
A_COLUMN = 0.01


def _lam_max_closed(a: float) -> float:
    A = abs(a)
    u = (3 * A - math.sqrt(9 * A * A + 6 * A)) / 3
    return (u + 1.5 * u * u) / (u - A)


@cache
def _model_a(a: float) -> Any:
    prob = Polynomial()
    phi = np.array([1.0, 0.0])
    if a < 0:
        return imperfection_study(prob, phi, prob.lam_c, a, CF, DENSE, stop=lambda x, lam: abs(x[0]) > 0.5)
    return imperfection_study(prob, phi, prob.lam_c, a, CF, DENSE, lam_stop=1.2)


@cache
def _column80() -> tuple[Any, ...]:
    d, nl, prob, _lam, ds, _top = _column(80)
    X = d.node_coords()
    fixed = d.dofs(np.flatnonzero(X[:, 1] == 0))
    top = np.flatnonzero(np.isclose(X[:, 1], 80))
    w = np.where(np.isclose(X[top, 0], 0) | np.isclose(X[top, 0], 4), 0.5, 1.0)
    F = np.zeros(d.ndof)
    F[2 * top + 1] = -w / w.sum()
    E = np.ones(d.n_active)
    m = Elasticity(d, fixed, 0.0)
    U = m.solve_numpy(E, F[:, None])
    mu, modes = LinearBuckling(m).modes(E, E, U[:, 0], 4)
    return prob, modes[nl.free, 0], 1.0 / float(mu[0]), ds


@cache
def _column_path() -> Any:
    prob, phi, lam_lin, ds = _column80()
    st = ArcLengthSettings(ds=ds, ds_max=40 * ds, max_steps=1000)
    ph = phi / np.abs(phi).max()

    def stop(x: np.ndarray, lam: float) -> bool:
        return lam >= 1.005 * lam_lin or float(ph @ x) / float(ph @ ph) >= 20.0

    return imperfection_study(prob, phi, lam_lin, A_COLUMN, st, SPARSE, stop=stop)


# ------------------------------------------------------------------------------------------------- IM0
def test_im0_zero_imperfection_is_transparent() -> None:
    prob = Polynomial()
    stop = lambda x, lam: lam >= 1.2  # noqa: E731
    a = arc_length(prob, np.zeros(2), 0.0, CF, stop, spectrum=DENSE)
    b = arc_length(ImperfectProblem(prob, np.zeros(2)), np.zeros(2), 0.0, CF, stop, spectrum=DENSE)
    assert len(a.points) == len(b.points)
    for p, q in zip(a.points, b.points, strict=True):
        assert p.lam == q.lam and np.array_equal(p.x, q.x) and p.index == q.index


# ------------------------------------------------------------------------------------------------- IM1
def test_im1_linear_response_of_the_imperfection_is_the_scaled_mode() -> None:
    prob, phi, lam_lin, _ds = _column80()
    q = imperfection_load(prob, phi, A_COLUMN, lam_lin)
    K0 = full_tangent(prob.linearize(np.zeros(len(q)), 0.0).matrix)
    u = spla.spsolve(K0.tocsc(), q)
    target = (A_COLUMN / lam_lin) * phi / np.abs(phi).max()
    rel = float(np.linalg.norm(u - target) / np.linalg.norm(target))
    print(f"IM1: rel {rel:.2e}")
    assert rel <= 1e-12


# ------------------------------------------------------------------------------------------------- IM2, IM3
@pytest.mark.parametrize("a", AMPLITUDES)
def test_im2_model_a_limit_load_matches_the_closed_form(a: float) -> None:
    r = _model_a(a)
    assert r.limit is not None and r.limit.kind == "limit"
    exact = _lam_max_closed(a)
    rel = abs(r.limit.lam / exact - 1)
    print(f"IM2 a={a:g}: located {r.limit.lam:.12f}, closed {exact:.12f}, rel {rel:.2e}, knockdown {r.knockdown:.6f}")
    assert rel <= 1e-8


def test_im3_knockdown_follows_the_square_root_law() -> None:
    lam = [_model_a(a).limit.lam for a in AMPLITUDES]
    slope = float(np.polyfit(np.log(np.abs(AMPLITUDES)), np.log(1 - np.array(lam)), 1)[0])
    print(f"IM3: exponent {slope:.4f}")
    assert 0.45 <= slope <= 0.55


# ------------------------------------------------------------------------------------------------- IM4, IM5
def test_im4_southwell_estimates_the_column_critical_load() -> None:
    _prob, _phi, lam_lin, _ds = _column80()
    r = _column_path()
    fit = southwell(r.path.lam, r.delta, (0.5 * lam_lin, 0.95 * lam_lin))
    e_lam, e_a = abs(fit.lam_cr / lam_lin - 1), abs(fit.amplitude / A_COLUMN - 1)
    print(f"IM4: {fit.n} points, lam_S/lam_lin - 1 = {fit.lam_cr / lam_lin - 1:+.3e}, a_S/a - 1 = "
          f"{fit.amplitude / A_COLUMN - 1:+.3e}, r2 {fit.r2:.8f}")
    assert e_lam <= 1e-2 and e_a <= 0.1


def test_im5_stable_paths_have_no_limit_point() -> None:
    _prob, _phi, lam_lin, _ds = _column80()
    r = _column_path()
    end = r.path.points[-1]
    print(f"IM5 column: {len(r.path.points)} points, end lam/lam_lin {end.lam / lam_lin:.5f}, end delta "
          f"{r.delta[-1]:.4f}, limit {r.limit}")
    assert end.lam >= 1.005 * lam_lin and r.delta[-1] < 20.0
    assert r.limit is None
    assert np.all(np.diff(r.delta) > 0)
    ra = _model_a(1e-3)
    print(f"IM5 model A a=+1e-3: end lam {ra.path.points[-1].lam:.5f}, limit {ra.limit}")
    assert ra.path.points[-1].lam >= 1.2 and ra.limit is None


# ------------------------------------------------------------------------------------------------- IM6, IM7
def test_im6_contract_errors() -> None:
    prob = Polynomial()
    phi = np.array([1.0, 0.0])
    for a in (0.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="amplitude"):
            imperfection_load(prob, phi, a, 1.0)
    for lc in (0.0, -1.0):
        with pytest.raises(ValueError, match="lam_cr"):
            imperfection_load(prob, phi, 1e-3, lc)
    with pytest.raises(ValueError, match="zero"):
        imperfection_load(prob, np.zeros(2), 1e-3, 1.0)
    with pytest.raises(ValueError, match="shape"):
        imperfection_load(prob, np.ones(3), 1e-3, 1.0)
    with pytest.raises(ValueError, match="shape"):
        ImperfectProblem(prob, np.ones(3))
    with pytest.raises(ValueError, match="at least 3"):
        southwell(np.array([0.5, 0.6, 2.0]), np.array([0.1, 0.2, 0.3]), (0.4, 0.7))


def test_im7_path_dependent_problem_is_refused() -> None:
    prob = Polynomial()
    path = _model_a(-1e-3).path
    stored = Polynomial()
    stored.store = object()                                    # a committed material state, as in J2 plasticity
    imp = ImperfectProblem(stored, imperfection_load(prob, np.array([1.0, 0.0]), -1e-3, 1.0))
    with pytest.raises(ValueError, match="path-dependent"):
        first_limit_point(imp, path, DENSE)


def test_mode_amplitude_of_the_model_a_path_is_u() -> None:
    r = _model_a(-1e-3)
    assert np.array_equal(r.delta, mode_amplitude(r.path, np.array([2.0, 0.0])))
    assert np.allclose(r.delta, r.path.component(0), rtol=0, atol=0)
