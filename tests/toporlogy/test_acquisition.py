"""Acquisition functions and the improvement loop: records A1-A6 of ``docs/olcumler/kesif_onkayit.md``.

Every function is SYNTHETIC (Branin and toy fronts); seeds are fixed.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from toporlogy.optimization import acquisition as acq
from toporlogy.optimization import exploration as E

BRANIN_MIN = 0.397887


def branin(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return (x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10


SPACE = E.DesignSpace((E.DesignVariable("x1", -5, 10), E.DesignVariable("x2", 0, 15)))


def branin_eval(points: list[dict[str, float]], fidelity: str) -> list[dict]:
    return [{"outputs": {"f": float(branin(p["x1"], p["x2"])), "g": p["x1"] + p["x2"]}} for p in points]


# ------------------------------------------------------------------------------------------------------- A1
def test_a1a_log_ei_against_the_closed_form() -> None:
    sd, best = 1.7, 0.0
    z = np.linspace(-5, 5, 101)
    mu = best - z * sd
    ref = sd * (z * norm.cdf(z) + norm.pdf(z))
    got = acq.expected_improvement(mu, sd, best)
    assert np.max(np.abs(got - ref) / ref) <= 1e-12


@pytest.mark.parametrize(("z", "tol"), [(-10.0, 1e-4), (-20.0, 1e-6), (-40.0, 1e-6)])
def test_a1b_log_ei_far_in_the_tail(z: float, tol: float) -> None:
    got = acq.log_expected_improvement([-z], 1.0, 0.0)[0]
    series = 1 - 3 / z**2 + 15 / z**4 - 105 / z**6
    ref = norm.logpdf(z) - np.log(z * z) + np.log(series)
    assert np.isfinite(got)
    assert abs(got - ref) <= tol


# ------------------------------------------------------------------------------------------------------- A2
def test_a2_probability_of_feasibility_and_constrained_ei() -> None:
    rng = np.random.default_rng(0)
    mu, sd, up = rng.normal(size=(50, 3)), rng.uniform(0.1, 2.0, (50, 3)), np.array([0.2, -0.5, 1.0])
    ref = norm.logcdf((up - mu) / sd).sum(1)
    got = acq.log_probability_of_feasibility(mu, sd, up)
    assert np.max(np.abs(got - ref) / np.abs(ref)) <= 1e-12
    m0, s0 = rng.normal(size=50), rng.uniform(0.1, 1.0, 50)
    none = acq.log_constrained_expected_improvement(m0, s0, None, mu, sd, up)
    assert np.array_equal(none, got)
    both = acq.log_constrained_expected_improvement(m0, s0, 0.1, mu, sd, up)
    assert np.max(np.abs(both - (acq.log_expected_improvement(m0, s0, 0.1) + ref))) <= 1e-12 * np.abs(both).max()


# ------------------------------------------------------------------------------------------------------- A3
def ego_gap(seed: int) -> float:
    r = E.explore(SPACE, branin_eval, budget=30, objectives=[E.Objective("f")], n_initial=10, batch=1,
                  candidates=0, seed=seed, sensitivity=False)
    return min(e.outputs["f"] for e in r.evaluations) - BRANIN_MIN


def lhs_gap(seed: int) -> float:
    V = SPACE.values(SPACE.maximin_lhs(30, seed))
    return float(branin(V[:, 0], V[:, 1]).min()) - BRANIN_MIN


def test_a3_ego_on_branin() -> None:
    gaps = [ego_gap(s) for s in range(5)]
    assert gaps[0] <= 0.05
    assert np.median(gaps) < np.median([lhs_gap(s) for s in range(5)])


# ------------------------------------------------------------------------------------------------------- A4
def test_a4_constrained_ego() -> None:
    r = E.explore(SPACE, branin_eval, budget=35, objectives=[E.Objective("f")],
                  requirements=[E.Requirement("g", lower=10.0)], n_initial=10, batch=1, candidates=0,
                  sensitivity=False)
    best = min(e.outputs["f"] for e in r.evaluations if e.outputs["g"] >= 10.0)
    x1, x2 = np.meshgrid(np.linspace(-5, 10, 400), np.linspace(0, 15, 400))
    f = branin(x1, x2)
    grid_min = f[x1 + x2 >= 10].min()
    assert best - grid_min <= 0.02 * np.ptp(f)


# ------------------------------------------------------------------------------------------------------- A5
def test_a5_kriging_believer_batch() -> None:
    kw = dict(objectives=[E.Objective("f")], n_initial=10, candidates=0, sensitivity=False, seed=3)
    seq = E.explore(SPACE, branin_eval, budget=11, batch=1, **kw)
    bat = E.explore(SPACE, branin_eval, budget=14, batch=4, **kw)
    first_seq = [e.unit for e in seq.evaluations if e.wave == 1]
    batch = np.array([e.unit for e in bat.evaluations if e.wave == 1])
    assert len(batch) == 4
    assert np.array_equal(first_seq[0], batch[0])
    d = np.sqrt(((batch[:, None, :] - batch[None, :, :]) ** 2).sum(-1)) + np.eye(4)
    assert d.min() > 1e-3


# ------------------------------------------------------------------------------------------------------- A6
FRONT = np.array([[0.1, 0.9], [0.3, 0.5], [0.6, 0.3], [0.9, 0.05], [0.5, 0.6]])   # the last point is dominated
REF = np.array([1.0, 1.0])


def test_a6a_hypervolume_against_grid_counting() -> None:
    g = (np.arange(2000) + 0.5) / 2000
    gx, gy = np.meshgrid(g, g)
    dominated = np.zeros_like(gx, bool)
    for p in FRONT:
        dominated |= (gx >= p[0]) & (gy >= p[1])
    ref = dominated.mean()
    assert abs(acq.hypervolume_2d(FRONT, REF) - ref) <= 1e-3 * ref


def test_a6b_ehvi_without_uncertainty_is_the_improvement() -> None:
    Y = np.array([[0.2, 0.4], [0.7, 0.1], [0.95, 0.95], [0.4, 0.2]])
    hvi = np.array([acq.hypervolume_2d(np.vstack([FRONT, y]), REF) - acq.hypervolume_2d(FRONT, REF) for y in Y])
    assert np.allclose(acq.hypervolume_improvement_2d(Y, FRONT, REF), hvi, rtol=1e-12, atol=1e-15)
    got = acq.expected_hypervolume_improvement(Y, np.full_like(Y, 1e-12), FRONT, REF, n=4096)
    # relative 1e-8; the dominated third point has improvement 0, compared with an absolute 1e-14
    assert np.allclose(got, hvi, rtol=1e-8, atol=1e-14)


def test_a6c_ehvi_quasi_monte_carlo_against_plain_monte_carlo() -> None:
    mu, sd = np.array([[0.35, 0.35]]), np.array([[0.15, 0.2]])
    qmc_val = acq.expected_hypervolume_improvement(mu, sd, FRONT, REF, n=4096)[0]
    rng = np.random.default_rng(11)
    Y = mu[0] + sd[0] * rng.standard_normal((200_000, 2))
    v = acq.hypervolume_improvement_2d(Y, FRONT, REF)
    se = v.std(ddof=1) / np.sqrt(len(v))
    assert abs(qmc_val - v.mean()) <= 4 * se
