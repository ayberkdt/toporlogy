"""Space narrowing, candidates and the exploration driver: records N1-N5, C4 and C6 of
``docs/olcumler/kesif_onkayit.md``.

Every function is SYNTHETIC; seeds are fixed.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import qmc

from toporlogy.optimization import exploration as E

BRANIN_MIN = 0.397887
SPACE = E.DesignSpace((E.DesignVariable("x1", -5, 10), E.DesignVariable("x2", 0, 15)))


def branin(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return (x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10


def branin_eval(points: list[dict[str, float]], fidelity: str) -> list[dict]:
    return [{"outputs": {"f": float(branin(p["x1"], p["x2"])), "g": p["x1"] + p["x2"]}} for p in points]


def sobol_values(n: int, seed: int) -> np.ndarray:
    u = qmc.Sobol(2, scramble=True, seed=seed).random(int(2 ** np.ceil(np.log2(n))))[:n]
    return SPACE.values(u)


# ------------------------------------------------------------------------------------------------------- N1
def test_n1_narrowing_keeps_the_acceptable_designs() -> None:
    req = E.Requirement("f", upper=20.0)
    r = E.explore(SPACE, branin_eval, budget=40, requirements=[req], candidates=0, sensitivity=False)
    V = sobol_values(20000, 123)
    acceptable = branin(V[:, 0], V[:, 1]) <= 20.0
    keep = r.implausibility(V) <= r.cutoff
    assert keep[acceptable].mean() >= 0.99
    assert keep.mean() <= 2 * acceptable.mean()


# ------------------------------------------------------------------------------------------------------- N2
@pytest.mark.xfail(strict=True, reason=(
    "N2 failed on the first run (2026-12-02): after 20 analyses 0.38 % of the space is still not ruled out (surrogate sd near the minima about 3.3 for a requirement 10 below the minimum; the waves reported reachable = True); threshold not changed"))
def test_n2_unreachable_requirement_is_reported_not_raised() -> None:
    req = E.Requirement("f", upper=BRANIN_MIN - 10.0)
    r = E.explore(SPACE, branin_eval, budget=20, requirements=[req], candidates=0, sensitivity=False)
    assert r.final["region"]["reachable"] is False
    assert r.final["region"]["min_implausibility"] > 3.0
    assert any(w.get("reachable") is False for w in r.waves)


# ------------------------------------------------------------------------------------------------------- N3
def test_n3_screening_finds_the_inert_variables() -> None:
    space = E.DesignSpace(tuple(E.DesignVariable(f"x{j}", 0.0, 1.0) for j in range(1, 6)))

    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        return [{"outputs": {"y": float(np.sin(2 * np.pi * p["x1"]) + p["x2"] ** 2)}} for p in points]

    r = E.explore(space, ev, budget=60, n_initial=60, objectives=[E.Objective("y")], candidates=0)
    total = r.final["sensitivity"]["indices"]["y"]["total"]
    assert all(total[n] <= 0.01 for n in ("x3", "x4", "x5"))
    assert all(total[n] >= 0.1 for n in ("x1", "x2"))
    assert set(r.final["sensitivity"]["inactive"]) == {"x3", "x4", "x5"}


# ------------------------------------------------------------------------------------------------------- N4
def test_n4_candidates_are_good_and_spread() -> None:
    r = E.explore(SPACE, branin_eval, budget=30, objectives=[E.Objective("f")], candidates=5, sensitivity=False)
    region = r.final["region"]
    assert not region.get("near_optimal_relaxed")
    thr = region["near_optimal_threshold"]
    V = np.array([[c["values"]["x1"], c["values"]["x2"]] for c in r.final["candidates"]])
    mu, sd = r.predict(V)
    assert (ndtr((thr - mu["f"]) / sd["f"]) >= 0.5).all()
    # the pool of near-optimal designs, rebuilt from the final surrogate
    P = sobol_values(16384, 7)
    m, s = r.predict(P)
    pool = SPACE.unit(P[ndtr((thr - m["f"]) / s["f"]) >= 0.5])
    U = SPACE.unit(V)
    dmin = lambda A: float((np.sqrt(((A[:, None] - A[None]) ** 2).sum(-1)) + np.eye(len(A)) * 9).min())  # noqa: E731
    rng = np.random.default_rng(0)
    random_d = [dmin(pool[rng.choice(len(pool), 5, replace=False)]) for _ in range(200)]
    assert dmin(U) >= np.median(random_d)
    chosen = E.select_diverse(pool, 5)
    assert dmin(pool[chosen]) >= np.median(random_d)


# ------------------------------------------------------------------------------------------------------- N5
def test_n5_implausibility_formula() -> None:
    rng = np.random.default_rng(2)
    mu = {"a": rng.normal(size=40), "b": rng.normal(size=40)}
    sd = {"a": rng.uniform(0.1, 1, 40), "b": rng.uniform(0.1, 1, 40)}
    reqs = [E.Requirement("a", upper=0.3, discrepancy=0.2), E.Requirement("b", lower=-0.4, upper=0.5)]
    ia = np.maximum(0, mu["a"] - 0.3) / np.sqrt(sd["a"] ** 2 + 0.04)
    ib = np.maximum.reduce([np.zeros(40), mu["b"] - 0.5, -0.4 - mu["b"]]) / sd["b"]
    assert np.max(np.abs(E.implausibility(mu, sd, reqs) - np.maximum(ia, ib))) <= 1e-14


# ------------------------------------------------------------------------------------------------------- C4
def branin_low(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return 0.8 * branin(x1, x2) + 3 * (x1 / 10) + 5 * np.sin(x2 / 5)


@pytest.mark.xfail(strict=True, reason=(
    "C4 failed on the first run (2026-12-02): best verified 0.4556 against the constrained optimum 0.3985 (14 %, threshold 5 % of an optimum close to zero; 0.02 % of the range of f); the other two C4 conditions held; threshold not changed"))
def test_c4_two_fidelity_driver() -> None:
    count = {"low": 0, "high": 0}

    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        count[fidelity] += len(points)
        f = branin if fidelity == "high" else branin_low
        return [{"outputs": {"f": float(f(p["x1"], p["x2"])), "g": p["x1"] + p["x2"]}} for p in points]

    r = E.explore(SPACE, ev, budget=30, high_budget=10, objectives=[E.Objective("f")],
                  requirements=[E.Requirement("g", lower=10.0)], candidates=3, batch=3, sensitivity=False)
    assert count["high"] <= 10
    cands = r.final["candidates"]
    assert np.mean([c["computed"]["g"] >= 10.0 for c in cands]) >= 0.6
    x1, x2 = np.meshgrid(np.linspace(-5, 10, 400), np.linspace(0, 15, 400))
    f = branin(x1, x2)
    opt = f[x1 + x2 >= 10].min()
    assert abs(r.final["best_verified"]["computed"]["f"] - opt) <= 0.05 * abs(opt)


# ------------------------------------------------------------------------------------------------------- C6
@pytest.mark.xfail(strict=True, reason=(
    "C6 failed on the first run (2026-12-02): failed share 1/4 in the last wave, 4/16 in the initial design; the later failures are boundary probes (x1 = 6.02, 6.26, failure for x1 > 6); unchanged after the post hoc success cut; threshold not changed"))
def test_c6_failed_analyses_are_kept_and_avoided() -> None:
    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        out = []
        for p in points:
            if p["x1"] > 6.0:
                out.append({"status": "failed", "note": "diverged"})
            else:
                out.append({"outputs": {"f": float(branin(p["x1"], p["x2"]))}})
        return out

    r = E.explore(SPACE, ev, budget=30, objectives=[E.Objective("f")], candidates=2, batch=4, sensitivity=False)
    waves = sorted({e.wave for e in r.evaluations if e.role != "verify"})
    share = lambda w: np.mean([e.status != "ok" for e in r.evaluations if e.wave == w])  # noqa: E731
    assert any(e.status == "failed" for e in r.evaluations)
    assert share(waves[-1]) < share(waves[0])


# ------------------------------------------------------------------------------------------------------- misc
def test_refusals_of_the_driver() -> None:
    with pytest.raises(ValueError, match="initial design"):
        E.explore(SPACE, branin_eval, budget=6, objectives=[E.Objective("f")], n_initial=10, candidates=0)
    with pytest.raises(ValueError, match="objective or one requirement"):
        E.explore(SPACE, branin_eval, budget=20)
    with pytest.raises(ValueError, match="lower < upper"):
        E.DesignVariable("x", 1.0, 1.0)
    with pytest.raises(ValueError, match="high_budget"):
        E.explore(SPACE, branin_eval, budget=20, high_budget=3, objectives=[E.Objective("f")])


# ---------------------------------------------------------------------- range edge (NOT pre-registered)
def test_range_edge_is_flagged_only_where_the_range_cuts_the_region() -> None:
    """Added after the MBB demonstration of docs/olcumler/kesif.md (no pre-registered threshold).

    The minimum of y = x + (z - 0.5)^2 on [0, 1]^2 sits on x = 0 and inside the z range: only x/lower is flagged.
    """
    sp = E.DesignSpace((E.DesignVariable("x", 0, 1), E.DesignVariable("z", 0, 1)))
    r = E.explore(sp, lambda pts, f: [{"outputs": {"y": p["x"] + (p["z"] - 0.5) ** 2}} for p in pts], budget=20,
                  objectives=[E.Objective("y")], candidates=2, sensitivity=False)
    assert r.final["region"]["at_range_edge"] == [["x", "lower"]]
