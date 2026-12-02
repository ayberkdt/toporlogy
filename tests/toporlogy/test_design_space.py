"""Design spaces: records H1, H2 and F3 (space part) of ``docs/olcumler/kesif_saglamlik_onkayit.md``, plus the
remaining behaviour of :mod:`toporlogy.optimization.design_space` (K1: every branch).

Inputs are synthetic; hypothesis is derandomised, so every run sees the same examples.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from toporlogy.optimization import design_space as DS

H = settings(max_examples=300, derandomize=True, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@st.composite
def variables(draw: st.DrawFn) -> DS.DesignVariable:
    kind = draw(st.sampled_from(["linear", "log", "integer"]))
    if kind == "integer":
        lo = draw(st.integers(-50, 50))
        return DS.DesignVariable("v", lo, lo + draw(st.integers(1, 60)), "integer")
    if kind == "log":
        lo = draw(st.floats(1e-3, 1e2))
        return DS.DesignVariable("v", lo, lo * draw(st.floats(1.01, 1e3)), log=True)
    lo = draw(st.floats(-1e3, 1e3))
    return DS.DesignVariable("v", lo, lo + draw(st.floats(1e-3, 1e3)))


# ------------------------------------------------------------------------------------------------------- H1
@H
@given(variables(), st.floats(0.0, 1.0))
def test_h1_values_lie_on_the_grid_and_round_trip(v: DS.DesignVariable, u: float) -> None:
    x = float(v.value(u))
    assert v.lower <= x <= v.upper
    assert float(v.value(v.unit(x))) == x
    if v.kind == "integer":
        assert x == round(x)
    elif not v.log:
        step = (v.upper - v.lower) / DS.RESOLUTION
        k = round((x - v.lower) / step)
        assert 0 <= k <= DS.RESOLUTION
        assert x == float(np.clip(np.round(v.lower + k * step, 12), v.lower, v.upper))


# ------------------------------------------------------------------------------------------------------- H2
def brute_force_next(U: np.ndarray, chosen: list[int]) -> tuple[float, list[int]]:
    """Largest smallest distance to the chosen rows, and every row reaching it."""
    d = [min(math.dist(U[i], U[j]) for j in chosen) for i in range(len(U))]
    best = max(d)
    return best, [i for i in range(len(U)) if d[i] == best]


@H
@given(st.integers(0, 10_000), st.integers(1, 30), st.integers(1, 4), st.integers(1, 12))
def test_h2_select_diverse_is_the_greedy_maximin(seed: int, n: int, d: int, k: int) -> None:
    rng = np.random.default_rng(seed)
    U = rng.random((n, d))
    if n > 3:                                    # some exact duplicates: the selection must stop at them
        U[rng.integers(0, n, n // 3)] = U[0]
    first = int(rng.integers(0, n))
    sel = DS.select_diverse(U, k, first)
    assert sel[0] == first
    assert len(set(sel)) == len(sel) <= k
    for m in range(1, len(sel)):
        best, arg = brute_force_next(U, sel[:m])
        assert best > DS.SAME_POINT
        assert sel[m] == arg[0]
    if len(sel) < min(k, n):                     # stopped early: everything left coincides with a chosen row
        assert brute_force_next(U, sel)[0] <= DS.SAME_POINT


def test_h2_select_diverse_continues_from_given_indices() -> None:
    U = np.random.default_rng(3).random((40, 2))
    a = DS.select_diverse(U, 6, 5)
    assert DS.select_diverse(U, 9, chosen=a)[:6] == a
    assert DS.select_diverse(U, 9, chosen=a) == DS.select_diverse(U, 9, 5)


def test_select_diverse_edge_cases() -> None:
    U = np.random.default_rng(1).random((5, 2))
    assert DS.select_diverse(U, 0) == []
    assert DS.select_diverse(np.zeros((0, 2)), 3) == []
    assert DS.select_diverse(U, 9) == DS.select_diverse(U, 5)
    with pytest.raises(ValueError, match="out of range"):
        DS.select_diverse(U, 2, 7)
    with pytest.raises(ValueError, match="out of range"):
        DS.select_diverse(U, 2, chosen=[-1])
    with pytest.raises(ValueError, match=r"\(n, d\)"):
        DS.select_diverse(U[0], 2)


# ------------------------------------------------------------------------------------------------------- F3
@pytest.mark.parametrize(("args", "message"), [
    (("", 0.0, 1.0), "non-empty name"),
    ((3, 0.0, 1.0), "non-empty name"),
    (("x", 0.0, 1.0, "discrete"), "kind is one of"),
    (("x", 1.0, 0.0), "lower < upper"),
    (("x", 1.0, 1.0), "lower < upper"),
    (("x", 0.0, math.inf), "finite range"),
    (("x", math.nan, 1.0), "finite range"),
    (("x", 0.0, 1.0, "continuous", True), "logarithmic scale needs lower > 0"),
    (("x", -1.0, 1.0, "continuous", True), "logarithmic scale needs lower > 0"),
    (("x", 0.5, 3.0, "integer"), "integer bounds"),
    (("x", 0.0, 3.5, "integer"), "integer bounds"),
])
def test_f3_design_variable_refusals(args: tuple, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DS.DesignVariable(*args)


def test_f3_design_space_refusals() -> None:
    x = DS.DesignVariable("x", 0.0, 1.0)
    with pytest.raises(ValueError, match="at least one"):
        DS.DesignSpace(())
    with pytest.raises(ValueError, match="unique"):
        DS.DesignSpace((x, DS.DesignVariable("x", 2.0, 3.0)))
    with pytest.raises(ValueError, match="DesignVariable objects"):
        DS.DesignSpace((x, ("y", 0.0, 1.0)))  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------------- rest
SPACE = DS.DesignSpace((DS.DesignVariable("a", 0.0, 2.0), DS.DesignVariable("n", 1, 4, "integer"),
                        DS.DesignVariable("e", 1e-3, 1e1, log=True)))


def test_space_maps_and_dicts() -> None:
    assert SPACE.dim == 3 and SPACE.names == ("a", "n", "e")
    U = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.6, 0.5]])
    V = SPACE.values(U)
    assert V[0].tolist() == [0.0, 1.0, 1e-3] and V[1].tolist() == [2.0, 4.0, 10.0]
    assert V[2, 2] == 0.1                                       # log-uniform midpoint, 5 significant digits
    rows = SPACE.as_dicts(U)
    assert isinstance(rows[2]["n"], int) and rows[2]["n"] == 3 and isinstance(rows[2]["a"], float)
    assert np.array_equal(SPACE.values(SPACE.snap(U)), V)
    assert SPACE.values(U[2]).shape == (1, 3)                   # one point given flat


def test_space_extrapolates_and_clips() -> None:
    x = DS.DesignVariable("x", 0.0, 1.0)
    assert float(x.unit(2.0)) == 2.0                            # values outside the range: outside [0, 1]
    assert float(x.value(1.7)) == 1.0 and float(x.value(-0.2)) == 0.0


@pytest.mark.parametrize(("method", "arg", "message"), [
    ("values", np.zeros((2, 2)), r"\(n, 3\)"),
    ("values", np.zeros(4), r"\(n, 3\)"),
    ("values", np.zeros((1, 1, 3)), r"\(n, 3\)"),
    ("values", np.array([[0.0, np.nan, 0.0]]), "finite"),
    ("unit", np.array([[0.0, 1.0, 0.0]]), "must be positive"),
    ("unit", np.array([[0.0, 1.0, -1.0]]), "must be positive"),
])
def test_space_refuses_bad_points(method: str, arg: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        getattr(SPACE, method)(arg)


def test_maximin_lhs_and_pool() -> None:
    U = SPACE.maximin_lhs(12, seed=4)
    assert U.shape == (12, 3)
    assert np.array_equal(SPACE.snap(U), U)
    a, b = SPACE.maximin_lhs(12, seed=4), SPACE.maximin_lhs(12, seed=4, tries=1)
    assert np.array_equal(SPACE.maximin_lhs(12, seed=4), a)
    D = lambda P: min(math.dist(p, q) for i, p in enumerate(P) for q in P[i + 1:])  # noqa: E731
    assert D(a) >= D(b)                                         # the best of 64 is at least the first one
    one = DS.DesignSpace((DS.DesignVariable("n", 0, 2, "integer"),))
    assert len(one.maximin_lhs(9, seed=1)) == 3                 # integer duplicates kept once
    assert len(one.maximin_lhs(1, seed=1)) == 1
    P = SPACE.pool(64, seed=2)
    assert P.shape == (64, 3) and np.array_equal(SPACE.snap(P), P)
    for bad in ((0,), (12,)):
        with pytest.raises(ValueError, match="power of two"):
            SPACE.pool(*bad, seed=0)
    with pytest.raises(ValueError, match="n >= 1"):
        SPACE.maximin_lhs(0)
    with pytest.raises(ValueError, match="tries >= 1"):
        SPACE.maximin_lhs(5, tries=0)
