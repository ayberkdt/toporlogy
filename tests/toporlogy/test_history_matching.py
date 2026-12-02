"""Requirements, implausibility and region summaries: records H7 and F3 (goal part) of
``docs/olcumler/kesif_saglamlik_onkayit.md``, plus the remaining behaviour of
:mod:`toporlogy.optimization.history_matching` (K1: every branch). N5 (the implausibility formula of the first
pre-registration) stays in ``test_exploration.py``.

Inputs are synthetic; hypothesis is derandomised.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.stats import norm

from toporlogy.optimization import design_space as DS
from toporlogy.optimization import history_matching as HM

H = settings(max_examples=300, derandomize=True, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def formula(m: np.ndarray, s: np.ndarray, r: HM.Requirement) -> np.ndarray:
    """I = max(0, μ − upper, lower − μ) / √(sd² + δ²), written out (module notes)."""
    up = np.inf if r.upper is None else r.upper
    lo = -np.inf if r.lower is None else r.lower
    return np.maximum.reduce([np.zeros_like(m), m - up, lo - m]) / np.sqrt(s**2 + r.discrepancy**2)


@st.composite
def requirement_cases(draw: st.DrawFn) -> tuple[HM.Requirement, np.ndarray, np.ndarray]:
    which = draw(st.sampled_from(["upper", "lower", "band"]))
    a = draw(st.floats(-100, 100))
    b = a + draw(st.floats(0.0, 50))
    delta = draw(st.floats(0.0, 5.0))
    r = HM.Requirement("y", lower=None if which == "upper" else a, upper=None if which == "lower" else b,
                       discrepancy=delta)
    seed = draw(st.integers(0, 10_000))
    rng = np.random.default_rng(seed)
    return r, rng.normal(a, 30, 25), rng.uniform(0.01, 10, 25)


# ------------------------------------------------------------------------------------------------------- H7
def moved_case(case: tuple, a: float, b: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(I, I after y → a·y + b with bounds, sd and δ moved alike, the rounding bound of the moved excess / den)."""
    r, m, s = case
    imp = HM.implausibility({"y": m}, {"y": s}, [r])
    t = HM.Requirement("y", None if r.lower is None else a * r.lower + b, None if r.upper is None else a * r.upper + b,
                       a * r.discrepancy)
    moved = HM.implausibility({"y": a * m + b}, {"y": a * s}, [t])
    limit = max(abs(v) for v in (r.lower, r.upper) if v is not None)
    eps = np.finfo(float).eps
    rounding = 8 * eps * (np.abs(a * m) + a * limit + 2 * abs(b)) / (a * np.sqrt(s**2 + r.discrepancy**2))
    return imp, moved, rounding


@H
@given(requirement_cases())
def test_h7a_implausibility_formula_and_monotone_in_sd(case: tuple) -> None:
    r, m, s = case
    imp = HM.implausibility({"y": m}, {"y": s}, [r])
    assert np.allclose(imp, formula(m, s, r), rtol=1e-12, atol=0)
    wider = HM.implausibility({"y": m}, {"y": s * 1.5}, [r])
    assert (wider <= imp).all()


@pytest.mark.xfail(strict=True, reason=(
    "H7 (affine part) failed on the first run (2026-12-02): y -> 0.01 y + 512 moves I by more than 1e-12 relative; "
    "(a y + b) - (a u + b) cancels about ulp(512) = 1.1e-13 of an excess of order 1e-2 (floating-point "
    "arithmetic, not the formula); threshold not changed"))
@H
@given(requirement_cases(), st.floats(0.01, 100), st.floats(-1e3, 1e3))
def test_h7b_implausibility_is_affine_invariant(case: tuple, a: float, b: float) -> None:
    imp, moved, _ = moved_case(case, a, b)
    assert np.allclose(moved, imp, rtol=1e-12, atol=0)


@H
@given(requirement_cases(), st.floats(0.01, 100), st.floats(-1e3, 1e3))
def test_h7c_affine_invariance_within_the_rounding_of_the_shift(case: tuple, a: float, b: float) -> None:
    """POST HOC (added after H7b failed): the difference is within 8 ε (|a μ| + a |limit| + 2 |b|) / (a sd_total),
    the rounding of the moved excess, plus 1e-12 relative."""
    imp, moved, rounding = moved_case(case, a, b)
    assert (np.abs(moved - imp) <= rounding + 1e-12 * imp).all()


def test_implausibility_takes_the_largest_requirement_and_handles_zero_spread() -> None:
    m, s = np.array([0.0, 5.0, 2.0]), np.array([0.0, 0.0, 1.0])
    r1 = HM.Requirement("y", upper=1.0)
    r2 = HM.Requirement("z", lower=-1.0)
    imp = HM.implausibility({"y": m, "z": -m}, {"y": s, "z": s}, [r1, r2])
    assert imp[0] == 0.0                                       # inside, no spread: never implausible
    assert imp[1] == math.inf                                  # outside, no spread: certainly out
    assert imp[2] == pytest.approx(1.0)                        # y above by 1, z below by 1, sd 1
    imp_z = HM.implausibility({"z": np.array([-4.0])}, {"z": np.array([1.0])}, [r2])
    assert imp_z[0] == pytest.approx(3.0)


def test_log_probability_met_is_the_sum_over_bounds() -> None:
    m, s = np.array([0.0, 1.0]), np.array([1.0, 2.0])
    r = HM.Requirement("y", lower=-1.0, upper=0.5, discrepancy=0.5)
    tot = np.sqrt(s**2 + 0.25)
    want = norm.logcdf((0.5 - m) / tot) + norm.logcdf((m + 1.0) / tot)
    assert np.allclose(HM.log_probability_met({"y": m}, {"y": s}, [r]), want, rtol=1e-13)


def test_misclassification_is_largest_where_the_side_is_uncertain() -> None:
    m = np.array([1.0, 3.0, -2.0])
    s = np.array([0.5, 0.5, 0.5])
    r = HM.Requirement("y", lower=-2.0, upper=1.0)
    p = HM.misclassification_probability({"y": m}, {"y": s}, [r])
    assert p[0] == pytest.approx(0.5) and p[2] == pytest.approx(0.5)
    assert p[1] == pytest.approx(norm.cdf(-4.0))
    two = HM.misclassification_probability({"y": m, "z": m}, {"y": s, "z": s}, [HM.Requirement("y", upper=10.0),
                                                                                HM.Requirement("z", lower=3.0)])
    assert two[1] == pytest.approx(0.5)


def test_misclassification_tail_against_mpmath() -> None:
    """POST HOC (kesif_saglamlik.md, finding 3): min(p, 1 − p) lost the tail to the cancellation of 1 − p and the
    narrowing score went flat at log 1e-300 from |z| ≈ 8. The probability is now Φ(−|z|) and its log comes from
    log Φ: against mpmath (50 digits) for |z| up to 1e4 on both sides of a bound, relative 1e-13 in the log and in the
    probability where it is a normal double; strictly ordered where the old form was flat."""
    import mpmath
    mpmath.mp.dps = 50
    z = np.concatenate([np.linspace(0.0, 40.0, 401), np.logspace(np.log10(40.0), 4, 200)[1:]])   # 40 once
    r = HM.Requirement("y", upper=0.0)
    for side in (1.0, -1.0):                                     # mean above and below the bound
        m = side * z
        logp = HM.log_misclassification_probability({"y": m}, {"y": np.ones_like(z)}, [r])
        p = HM.misclassification_probability({"y": m}, {"y": np.ones_like(z)}, [r])
        want = np.array([float(mpmath.log(mpmath.ncdf(-mpmath.mpf(v)))) for v in z])
        assert np.max(np.abs(logp - want) / np.abs(want).clip(1e-300)) <= 1e-13
        normal = p > np.finfo(float).tiny
        assert np.max(np.abs(np.log(p[normal]) - want[normal]) / np.abs(want[normal]).clip(1e-300)) <= 1e-13
        assert (np.diff(logp) < 0).all()                          # ordered all the way, 8 < |z| < 37 included


def test_misclassification_with_zero_spread() -> None:
    r = HM.Requirement("y", lower=0.0, upper=1.0)
    m, s = np.array([0.0, 0.5, 2.0]), np.zeros(3)
    assert HM.misclassification_probability({"y": m}, {"y": s}, [r]).tolist() == [0.5, 0.0, 0.0]
    assert HM.log_misclassification_probability({"y": m}, {"y": s}, [r]).tolist() == [math.log(0.5), -math.inf,
                                                                                     -math.inf]


# ------------------------------------------------------------------------------------------------------- F3
@pytest.mark.parametrize(("kwargs", "message"), [
    ({"output": ""}, "output name"),
    ({"output": "y"}, "lower or an upper"),
    ({"output": "y", "lower": 2.0, "upper": 1.0}, "lower <= upper"),
    ({"output": "y", "upper": math.inf}, "finite"),
    ({"output": "y", "lower": math.nan}, "finite"),
    ({"output": "y", "upper": 1.0, "discrepancy": -0.1}, "discrepancy >= 0"),
    ({"output": "y", "upper": 1.0, "discrepancy": math.inf}, "discrepancy >= 0"),
])
def test_f3_requirement_refusals(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        HM.Requirement(**kwargs)


@pytest.mark.parametrize("fn", [HM.implausibility, HM.log_probability_met, HM.misclassification_probability,
                                HM.log_misclassification_probability])
def test_f3_prediction_refusals(fn) -> None:
    r = HM.Requirement("y", upper=1.0)
    ok = np.zeros(3)
    with pytest.raises(ValueError, match="no requirements"):
        fn({"y": ok}, {"y": ok}, [])
    with pytest.raises(ValueError, match="no prediction for the output 'y'"):
        fn({"z": ok}, {"z": ok}, [r])
    with pytest.raises(ValueError, match="of one shape"):
        fn({"y": ok}, {"y": np.zeros(2)}, [r])
    with pytest.raises(ValueError, match="non-negative"):
        fn({"y": ok}, {"y": -np.ones(3)}, [r])
    with pytest.raises(ValueError, match="finite"):
        fn({"y": np.array([0.0, np.nan, 0.0])}, {"y": ok}, [r])


def test_requirement_met_describe_bounds() -> None:
    band = HM.Requirement("y", lower=1.0, upper=2.0)
    assert band.met(1.0) and band.met(2.0) and not band.met(2.5) and not band.met(0.5)
    assert band.describe() == "1 <= y <= 2"
    assert HM.Requirement("y", upper=3.0).describe() == "y <= 3"
    assert HM.Requirement("y", lower=-1.0).describe() == "y >= -1"
    assert band.bounds() == [(1.0, 2.0), (-1.0, -1.0)]


# ------------------------------------------------------------------------------------------------------- regions
SPACE = DS.DesignSpace((DS.DesignVariable("a", 0.0, 10.0), DS.DesignVariable("b", -1.0, 1.0)))


def test_region_summaries() -> None:
    U = np.array([[0.0, 0.2], [0.004, 0.3], [0.2, 0.45]])
    assert HM.region_box(SPACE, U) == {"a": [0.0, 2.0], "b": [-0.6, -0.1]}
    assert HM.box_share(U) == pytest.approx(0.2 * 0.25)
    assert HM.range_edges(SPACE, U) == [["a", "lower"]]
    assert HM.range_edges(SPACE, np.array([[0.7, 0.995], [0.8, 0.9]])) == [["b", "upper"]]
    assert HM.range_edges(SPACE, np.array([[0.0, 0.0], [0.9, 0.6]])) == []      # spans >= EDGE_SPAN: not cut
    assert HM.range_edges(SPACE, np.array([[0.0, 0.0]])) == [["a", "lower"], ["b", "lower"]]
    assert HM.range_edges(SPACE, np.array([[1.0, 1.0]])) == [["a", "upper"], ["b", "upper"]]
    assert HM.range_edges(SPACE, np.array([[0.5, 0.5]]), margin=0.5) == [["a", "lower"], ["a", "upper"],
                                                                      ["b", "lower"], ["b", "upper"]]
    assert HM.box_share(U[:1]) == 0.0
    empty = np.zeros((0, 2))
    assert HM.region_box(SPACE, empty) == {} and HM.box_share(empty) == 0.0 and HM.range_edges(SPACE, empty) == []
