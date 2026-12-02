"""Acquisition functions and the improvement loop: records A1-A6 of ``docs/olcumler/kesif_onkayit.md``.

Every function is SYNTHETIC (Branin and toy fronts); seeds are fixed.
"""
from __future__ import annotations

import mpmath
import numpy as np
import pytest
from scipy.stats import norm

from toporlogy.optimization import acquisition as acq
from toporlogy.optimization import design_space as DS
from toporlogy.optimization import exploration as E
from toporlogy.optimization import history_matching as HM

BRANIN_MIN = 0.397887


def branin(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return (x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10


SPACE = DS.DesignSpace((DS.DesignVariable("x1", -5, 10), DS.DesignVariable("x2", 0, 15)))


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
                  requirements=[HM.Requirement("g", lower=10.0)], n_initial=10, batch=1, candidates=0,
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


# ================================================================ kesif_saglamlik_onkayit.md: H3-H6, F2
def brute_force_hypervolume(P: np.ndarray, ref: np.ndarray) -> float:
    """Area dominated by the points within the reference box: sum over the cells of the coordinate grid."""
    P = P[(P[:, 0] < ref[0]) & (P[:, 1] < ref[1])]
    xs = np.unique(np.append(P[:, 0], ref[0]))
    ys = np.unique(np.append(P[:, 1], ref[1]))
    area = 0.0
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            if ((P[:, 0] <= xs[i]) & (P[:, 1] <= ys[j])).any():
                area += (xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j])
    return area


def dominated(p: np.ndarray, P: np.ndarray) -> bool:
    """Some row of P is no worse in both objectives and better in one."""
    return bool((((p >= P).all(1)) & ((p > P).any(1))).any())


def random_front(rng: np.random.Generator) -> np.ndarray:
    n = int(rng.integers(1, 25))
    return rng.random((n, 2)) if rng.random() < 0.5 else rng.integers(0, 6, (n, 2)) / 5.0   # grids: ties, repeats


# ------------------------------------------------------------------------------------------------------- H3
def test_h3_pareto_front_and_hypervolume_against_brute_force() -> None:
    rng = np.random.default_rng(2026)
    for _ in range(300):
        P = random_front(rng)
        ref = np.array([1.0, 1.0]) + rng.random(2) * 0.2 - 0.1
        front = acq.pareto_front_2d(P)
        mask = acq.pareto_mask_2d(P)
        assert np.array_equal(front, np.unique(P[mask], axis=0))
        assert len(np.unique(front, axis=0)) == len(front)                        # no repeats
        for p in front:
            assert not dominated(p, P)
        for i in np.flatnonzero(~mask):                                            # dominated or a repeat
            assert dominated(P[i], P) or any((P[i] == q).all() for q in P[mask])
        want = brute_force_hypervolume(P, ref)
        got = acq.hypervolume_2d(P, ref)
        assert abs(got - want) <= 1e-12 * want if want else got == 0.0


def test_pareto_mask_keeps_the_first_of_repeats_and_handles_empty() -> None:
    P = np.array([[0.5, 0.5], [0.2, 0.9], [0.5, 0.5], [0.6, 0.6], [0.2, 0.9]])
    assert acq.pareto_mask_2d(P).tolist() == [True, True, False, False, False]
    assert acq.pareto_mask_2d(np.zeros((0, 2))).tolist() == []
    assert acq.pareto_front_2d([]).shape == (0, 2)
    assert acq.pareto_front_2d([0.3, 0.4]).tolist() == [[0.3, 0.4]]               # one point given flat
    assert acq.hypervolume_2d([[2.0, 2.0]], [1.0, 1.0]) == 0.0                   # outside the reference box


# ------------------------------------------------------------------------------------------------------- H4
def test_h4_improvement_is_the_hypervolume_difference() -> None:
    rng = np.random.default_rng(7)
    for _ in range(300):
        F = random_front(rng)
        ref = np.array([1.05, 1.05])
        Y = rng.random((5, 2)) * 1.2 - 0.05
        got = acq.hypervolume_improvement_2d(Y, F, ref)
        want = [acq.hypervolume_2d(np.vstack([F, y]), ref) - acq.hypervolume_2d(F, ref) for y in Y]
        assert np.max(np.abs(got - want)) <= 1e-12
    assert acq.hypervolume_improvement_2d([[0.5, 0.5]], np.zeros((0, 2)), [1.0, 1.0])[0] == pytest.approx(0.25)


# ------------------------------------------------------------------------------------------------------- H5
def h5_points() -> np.ndarray:
    z = np.concatenate([-np.logspace(-4, 6, 1000), np.logspace(-4, np.log10(50.0), 1000), [0.0]])
    edges = []
    for e in (-1.0, -1e3):
        edges += [e, np.nextafter(e, -np.inf), np.nextafter(e, np.inf), e * (1 + 1e-9), e * (1 - 1e-9)]
    return np.concatenate([z, edges])


def h5_errors() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mpmath.mp.dps = 50                                     # mpmath comes with torch (through sympy)
    z = h5_points()
    ref = np.array([float(mpmath.log(mpmath.mpf(v) * mpmath.ncdf(v) + mpmath.npdf(v))) for v in z])
    got = acq.log_expected_improvement(-z, 1.0, 0.0)              # sd = 1, best = 0: log EI = log h(z)
    return z, got, ref


@pytest.mark.xfail(strict=True, reason=(
    "H5 failed on the first run (2026-12-02): absolute error of log h above 1e-9 from z = -4.2e3 on (largest "
    "6.1e-5 at z = -1e6), where |log h| = z^2/2 > 9e6 and one unit in the last place of a double exceeds 1e-9 "
    "(representation, not the method); threshold not changed"))
def test_h5_log_h_against_mpmath() -> None:
    z, got, ref = h5_errors()
    assert np.max(np.abs(got - ref)) <= 1e-9


def test_h5b_log_h_relative_error_against_mpmath() -> None:
    """POST HOC (added after H5 failed): over the same points the relative error of log h is within 1e-13
    (measured 2.0e-14) and the absolute error within 1e-9 where |log h| < 1e6 (measured 1.7e-10)."""
    z, got, ref = h5_errors()
    err = np.abs(got - ref)
    assert np.max((err / np.abs(ref))[np.abs(ref) > 1e-3]) <= 1e-13
    assert np.max(err[np.abs(ref) < 1e6]) <= 1e-9


# ------------------------------------------------------------------------------------------------------- H6
def h6_pairs() -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(13)
    n = 20_000
    mu = np.sort(rng.uniform(-60, 10, (n, 2)), axis=1)              # mu[:, 0] <= mu[:, 1]
    sd = 10.0 ** rng.uniform(-3, 1, n)
    s = np.sort(10.0 ** rng.uniform(-3, 1, (n, 2)), axis=1)          # s[:, 0] <= s[:, 1]
    m = rng.uniform(-60, 10, n)
    return mu, sd, s, m


def test_h6a_expected_improvement_falls_with_the_mean() -> None:
    mu, sd, _, _ = h6_pairs()
    assert (acq.log_expected_improvement(mu[:, 0], sd, 0.0) >= acq.log_expected_improvement(mu[:, 1], sd, 0.0)).all()


@pytest.mark.xfail(strict=True, reason=(
    "H6 (sd part) failed on the first run (2026-12-02): 3769 of 20000 pairs have log EI(sd1) > log EI(sd2) for "
    "sd1 < sd2, all with z > 7.5 where EI = best - mu up to e^(-z^2/2) and the true difference is below one unit "
    "in the last place (largest violation 1.8e-15 in log EI); threshold not changed"))
def test_h6b_expected_improvement_grows_with_the_spread() -> None:
    _, _, s, m = h6_pairs()
    assert (acq.log_expected_improvement(m, s[:, 0], 0.0) <= acq.log_expected_improvement(m, s[:, 1], 0.0)).all()


def test_h6c_spread_violations_are_rounding() -> None:
    """POST HOC (added after H6b failed): every violation is below ε (|log sd1| + |log sd2| + |log EI1| +
    |log EI2|), the rounding of the sum log sd + log h (measured: at most 0.65 of it)."""
    _, _, s, m = h6_pairs()
    a = acq.log_expected_improvement(m, s[:, 0], 0.0)
    b = acq.log_expected_improvement(m, s[:, 1], 0.0)
    scale = np.abs(np.log(s[:, 0])) + np.abs(np.log(s[:, 1])) + np.abs(a) + np.abs(b)
    assert (a - b <= np.finfo(float).eps * scale).all()


def test_log_ei_without_spread_is_the_gap() -> None:
    got = acq.log_expected_improvement([1.0, 3.0, 2.0], [0.0, 0.0, 1.0], 2.0)
    assert got[0] == 0.0 and got[1] == -np.inf and np.isfinite(got[2])


# ------------------------------------------------------------------------------------------------------- F2
NAN = float("nan")


@pytest.mark.parametrize(("call", "message"), [
    (lambda: acq.log_expected_improvement([NAN], 1.0, 0.0), "finite means"),
    (lambda: acq.log_expected_improvement([0.0], NAN, 0.0), "finite"),
    (lambda: acq.log_expected_improvement([0.0], -1.0, 0.0), "non-negative"),
    (lambda: acq.log_expected_improvement([0.0], 1.0, NAN), "finite best"),
    (lambda: acq.log_probability_of_feasibility([NAN], [1.0], [0.0]), "finite mu"),
    (lambda: acq.log_probability_of_feasibility([0.0], [NAN], [0.0]), "finite sd"),
    (lambda: acq.log_probability_of_feasibility([0.0], [-1.0], [0.0]), "sd >= 0"),
    (lambda: acq.log_probability_of_feasibility([0.0], [1.0], [NAN]), "not NaN"),
    (lambda: acq.log_probability_of_feasibility(np.zeros((3, 2)), np.ones((3, 1)), [0.0, 0.0]), "one shape"),
    (lambda: acq.log_probability_of_feasibility(np.zeros((3, 2)), np.ones((3, 2)), [0.0]), "length k"),
    (lambda: acq.log_probability_of_feasibility(np.zeros((3, 2, 1)), np.ones((3, 2, 1)), [0.0]), "one shape"),
    (lambda: acq.log_constrained_expected_improvement([0.0], [1.0], None), "nothing to maximise"),
    (lambda: acq.hypervolume_2d([[0.1, NAN]], [1.0, 1.0]), "finite"),
    (lambda: acq.hypervolume_2d([[0.1, 0.2]], [1.0, NAN]), "ref"),
    (lambda: acq.hypervolume_2d([[0.1, 0.2]], [1.0, 1.0, 1.0]), "ref"),
    (lambda: acq.hypervolume_2d(np.zeros((2, 3)), [1.0, 1.0]), r"\(n, 2\)"),
    (lambda: acq.hypervolume_2d(np.zeros(3), [1.0, 1.0]), r"\(n, 2\)"),
    (lambda: acq.hypervolume_2d(np.zeros((1, 2, 2)), [1.0, 1.0]), r"\(n, 2\)"),
    (lambda: acq.hypervolume_improvement_2d([[NAN, 0.0]], [[0.5, 0.5]], [1.0, 1.0]), "Y must be finite"),
    (lambda: acq.hypervolume_improvement_2d([[0.2, 0.0]], [[0.5, NAN]], [1.0, 1.0]), "front must be finite"),
    (lambda: acq.expected_hypervolume_improvement([[NAN, 0.0]], [[0.1, 0.1]], FRONT, REF), "mu must be finite"),
    (lambda: acq.expected_hypervolume_improvement([[0.2, 0.2]], [[-0.1, 0.1]], FRONT, REF), "sd >= 0"),
    (lambda: acq.expected_hypervolume_improvement([[0.2, 0.2]], np.ones((2, 2)), FRONT, REF), "one shape"),
    (lambda: acq.expected_hypervolume_improvement([[0.2, 0.2]], [[0.1, 0.1]], FRONT, [1.0, NAN]), "ref"),
    (lambda: acq.expected_hypervolume_improvement([[0.2, 0.2]], [[0.1, 0.1]], FRONT, REF, n=100), "power of two"),
    (lambda: acq.expected_hypervolume_improvement([[0.2, 0.2]], [[0.1, 0.1]], FRONT, REF, n=0), "power of two"),
])
def test_f2_acquisition_refusals(call, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()


def test_probability_of_feasibility_with_infinite_bounds_and_no_spread() -> None:
    got = acq.log_probability_of_feasibility([[0.0, 5.0], [2.0, 1.0]], [[0.0, 1.0], [0.0, 0.0]], [np.inf, 1.0])
    assert got[0] == pytest.approx(norm.logcdf(-4.0)) and got[1] == 0.0
    assert acq.log_probability_of_feasibility([3.0], [0.0], [1.0])[0] == -np.inf
