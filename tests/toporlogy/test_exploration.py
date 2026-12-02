"""Space narrowing, candidates and the exploration driver: records N1-N5, C4 and C6 of
``docs/olcumler/kesif_onkayit.md``.

Every function is SYNTHETIC; seeds are fixed.
"""
from __future__ import annotations

import json
import math
import zlib

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import qmc

from toporlogy.optimization import design_space as DS
from toporlogy.optimization import exploration as E
from toporlogy.optimization import history_matching as HM

BRANIN_MIN = 0.397887
SPACE = DS.DesignSpace((DS.DesignVariable("x1", -5, 10), DS.DesignVariable("x2", 0, 15)))


def branin(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return (x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10


def branin_eval(points: list[dict[str, float]], fidelity: str) -> list[dict]:
    return [{"outputs": {"f": float(branin(p["x1"], p["x2"])), "g": p["x1"] + p["x2"]}} for p in points]


def sobol_values(n: int, seed: int) -> np.ndarray:
    u = qmc.Sobol(2, scramble=True, seed=seed).random(int(2 ** np.ceil(np.log2(n))))[:n]
    return SPACE.values(u)


# ------------------------------------------------------------------------------------------------------- N1
def test_n1_narrowing_keeps_the_acceptable_designs() -> None:
    req = HM.Requirement("f", upper=20.0)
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
    req = HM.Requirement("f", upper=BRANIN_MIN - 10.0)
    r = E.explore(SPACE, branin_eval, budget=20, requirements=[req], candidates=0, sensitivity=False)
    assert r.final["region"]["reachable"] is False
    assert r.final["region"]["min_implausibility"] > 3.0
    assert any(w.get("reachable") is False for w in r.waves)


# ------------------------------------------------------------------------------------------------------- N3
def test_n3_screening_finds_the_inert_variables() -> None:
    space = DS.DesignSpace(tuple(DS.DesignVariable(f"x{j}", 0.0, 1.0) for j in range(1, 6)))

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
    chosen = DS.select_diverse(pool, 5)
    assert dmin(pool[chosen]) >= np.median(random_d)


# ------------------------------------------------------------------------------------------------------- N5
def test_n5_implausibility_formula() -> None:
    rng = np.random.default_rng(2)
    mu = {"a": rng.normal(size=40), "b": rng.normal(size=40)}
    sd = {"a": rng.uniform(0.1, 1, 40), "b": rng.uniform(0.1, 1, 40)}
    reqs = [HM.Requirement("a", upper=0.3, discrepancy=0.2), HM.Requirement("b", lower=-0.4, upper=0.5)]
    ia = np.maximum(0, mu["a"] - 0.3) / np.sqrt(sd["a"] ** 2 + 0.04)
    ib = np.maximum.reduce([np.zeros(40), mu["b"] - 0.5, -0.4 - mu["b"]]) / sd["b"]
    assert np.max(np.abs(HM.implausibility(mu, sd, reqs) - np.maximum(ia, ib))) <= 1e-14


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
                  requirements=[HM.Requirement("g", lower=10.0)], candidates=3, batch=3, sensitivity=False)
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
        DS.DesignVariable("x", 1.0, 1.0)
    with pytest.raises(ValueError, match="high_budget"):
        E.explore(SPACE, branin_eval, budget=20, high_budget=3, objectives=[E.Objective("f")])


# ---------------------------------------------------------------------- range edge (NOT pre-registered)
def test_range_edge_is_flagged_only_where_the_range_cuts_the_region() -> None:
    """Added after the MBB demonstration of docs/olcumler/kesif.md (no pre-registered threshold).

    The minimum of y = x + (z - 0.5)^2 on [0, 1]^2 sits on x = 0 and inside the z range: only x/lower is flagged.
    """
    sp = DS.DesignSpace((DS.DesignVariable("x", 0, 1), DS.DesignVariable("z", 0, 1)))
    r = E.explore(sp, lambda pts, f: [{"outputs": {"y": p["x"] + (p["z"] - 0.5) ** 2}} for p in pts], budget=20,
                  objectives=[E.Objective("y")], candidates=2, sensitivity=False)
    assert r.final["region"]["at_range_edge"] == [["x", "lower"]]


# ================================================================ kesif_saglamlik_onkayit.md: F3-F5, L1t-L3t, L5t
class Counting:
    """An evaluator that counts the points it is given and returns Branin f and g = x1 + x2."""

    def __init__(self) -> None:
        self.points = 0

    def __call__(self, points: list[dict[str, float]], fidelity: str) -> list[dict]:
        self.points += len(points)
        return branin_eval(points, fidelity)


F = [E.Objective("f")]


# ------------------------------------------------------------------------------------------------------- F3
def test_f3_objective_refusals() -> None:
    with pytest.raises(ValueError, match="output name"):
        E.Objective("")
    with pytest.raises(ValueError, match="sense is 'min' or 'max'"):
        E.Objective("f", "minimise")


# ------------------------------------------------------------------------------------------------------- F4
@pytest.mark.parametrize(("kwargs", "message"), [
    ({"kernel": "cubic"}, "kernel 'cubic'"),
    ({"n_starts": 0}, "n_starts"),
    ({"near_optimal": 0.0}, "near_optimal"),
    ({"near_optimal": -0.1}, "near_optimal"),
    ({"near_optimal": float("inf")}, "near_optimal"),
    ({"min_separation": 1.0}, "min_separation"),
    ({"min_separation": -0.01}, "min_separation"),
    ({"high_budget": -1}, "high_budget"),
    ({"high_budget": 5}, "high_budget >= candidates"),
    ({"cutoff": float("inf")}, "cutoff"),
    ({"cutoff": float("nan")}, "cutoff"),
    ({"cutoff": 0.0}, "cutoff"),
    ({"objectives": [E.Objective("f"), E.Objective("f", "max")]}, "different outputs"),
    ({"objectives": [E.Objective("f"), E.Objective("g"), E.Objective("h")]}, "at most two objectives"),
    ({"objectives": ["f"]}, "Objective objects"),
    ({"requirements": [("g", 10.0)]}, "Requirement objects"),
    ({"objectives": []}, "objective or one requirement"),
    ({"pool_size": 0}, "pool_size"),
    ({"pool_size": 1000}, "power of two"),
    ({"budget": 0}, "budget"),
    ({"budget": 2.5}, "budget"),
    ({"batch": 0}, "batch"),
    ({"candidates": -1}, "candidates"),
    ({"n_initial": 4.5}, "n_initial"),
    ({"n_initial": 3}, "initial design"),
    ({"n_initial": 40}, "initial design"),
])
def test_f4_argument_errors_come_before_any_analysis(kwargs: dict, message: str) -> None:
    ev = Counting()
    args = {"budget": 20, "objectives": F, "candidates": 2} | kwargs
    with pytest.raises(ValueError, match=message):
        E.explore(SPACE, ev, **args)
    assert ev.points == 0


def test_f4_space_and_evaluator_types() -> None:
    with pytest.raises(ValueError, match="space: a DesignSpace"):
        E.explore((DS.DesignVariable("x", 0, 1),), Counting(), budget=10, objectives=F)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="evaluate: a callable"):
        E.explore(SPACE, None, budget=10, objectives=F)  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------------- F5
@pytest.mark.parametrize(("reply", "message"), [
    (lambda pts: branin_eval(pts, "high")[:-1], "the evaluator returned .* outcomes for"),
    (lambda pts: [("f", 1.0) for _ in pts], "the evaluator returned tuple for point 0"),
    (lambda pts: None, "the evaluator returned NoneType"),
    (lambda pts: [{"outputs": [1.0]} for _ in pts], "the evaluator returned outputs of type list"),
    (lambda pts: [{"outputs": {"f": "large"}} for _ in pts], "the evaluator returned a non-numeric output"),
])
def test_f5_evaluator_contract(reply, message: str) -> None:
    with pytest.raises(RuntimeError, match=message):
        E.explore(SPACE, lambda pts, fid: reply(pts), budget=12, objectives=F, candidates=0)


def test_evaluator_records_missing_outputs_and_statuses() -> None:
    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        out = []
        for i, p in enumerate(points):
            if p["x1"] > 7:
                out.append({"outputs": {"f": None}, "note": "solver stopped"})       # missing: failed by the driver
            elif p["x1"] < -4:
                out.append({"status": "diverged", "note": "diverged", "seconds": 2.5, "source": "cluster"})
            else:
                out.append({"outputs": {"f": float(branin(p["x1"], p["x2"])), "extra": 1}})
        return out

    r = E.explore(SPACE, ev, budget=24, objectives=F, candidates=2, sensitivity=False, seed=3)
    missing = [e for e in r.evaluations if e.note.startswith("missing")]
    assert missing and all(e.status == E.FAILED for e in missing)
    assert missing[0].note == "missing or non-finite output(s): f"
    div = [e for e in r.evaluations if e.status == "diverged"]
    assert div and div[0].note == "diverged" and div[0].seconds == 2.5 and div[0].source == "cluster"
    assert r.final["counts"]["failed"] == len(missing) + len(div)


# ------------------------------------------------------------------------------------------------------- L1t, L5t
def test_l1t_l5t_constant_requirement_output() -> None:
    """Every analysis meets "v <= 1e-3" with v = 0 exactly (a constraint never violated): the exploration completes,
    and a verified v equal to its prediction with sd 0 has standardised error 0 (L5)."""
    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        return [{"outputs": {"f": float(branin(p["x1"], p["x2"])), "v": 0.0}} for p in points]

    r = E.explore(SPACE, ev, budget=24, objectives=F, requirements=[HM.Requirement("v", upper=1e-3)], candidates=2,
                  seed=2)
    assert r.stopped is None and "stopped" not in r.final
    assert r.final["region"]["nroy_fraction"] == 1.0
    cands = r.final["candidates"]
    assert len(cands) == 2
    for c in cands:
        assert c["predicted"]["v"] == {"mean": 0.0, "sd": 0.0}
        assert c["standardised_error"]["v"] == 0.0
    assert r.final["sensitivity"]["indices"]["v"] == {"error": r.final["sensitivity"]["indices"]["v"]["error"]}
    assert r.final["exploration"]["diagnostics"]["v"]["q2"] == 1.0


def test_l5t_standardised_error_without_spread() -> None:
    assert E._standardised_error(1.0, 1.0, 0.0) == 0.0
    assert E._standardised_error(2.0, 1.0, 0.0) == math.inf
    assert E._standardised_error(0.0, 1.0, 0.0) == -math.inf
    assert E._standardised_error(3.0, 1.0, 0.5) == 4.0


# ------------------------------------------------------------------------------------------------------- L2t, L3t
def test_l2t_too_few_successes_stop_with_the_record() -> None:
    calls = []

    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        calls.extend(points)
        return [{"status": "failed", "note": "mesh error"} for _ in points]

    r = E.explore(SPACE, ev, budget=14, objectives=F, candidates=2)
    assert r.stopped is not None and "0 successful analyses of 12" in r.stopped and "d + 3 = 5" in r.stopped
    assert len(r.evaluations) == len(calls) == 12
    assert r.final["counts"] == {"low": 0, "high": 12, "cache": 0, "failed": 12}
    assert r.surrogates is None and "region" not in r.final
    with pytest.raises(RuntimeError, match="stopped early"):
        r.predict([[0.0, 0.0]])
    assert json.loads(r.to_json())["final"]["stopped"] == r.stopped


def test_l3t_failed_bridge_stops_with_the_record() -> None:
    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        if fidelity == "high":
            return [{"status": "failed", "note": "licence"} for _ in points]
        return branin_eval(points, fidelity)

    r = E.explore(SPACE, ev, budget=16, high_budget=6, objectives=F, candidates=2, sensitivity=False)
    assert r.stopped is not None and "co-Kriging needs 4" in r.stopped
    assert r.count("low") == 16 and r.count("high") == 4
    assert "exploration" in r.final and "bridge" not in r.final


def test_two_fidelities_with_an_output_the_cheap_analysis_cannot_see() -> None:
    """A requirement output that is the same constant at every bridge point is modelled on the expensive data
    alone (rho reported as None) instead of failing the co-Kriging."""
    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        hi = fidelity == "high"
        return [{"outputs": {"f": float(branin(p["x1"], p["x2"])) + (0.0 if hi else 2.0),
                             "v": (p["x1"] / 10 if hi else 0.0)}} for p in points]

    r = E.explore(SPACE, ev, budget=16, high_budget=7, objectives=F, requirements=[HM.Requirement("v", upper=0.5)],
                  candidates=2, sensitivity=False, batch=2)
    b = r.final["bridge"]
    assert b["expensive_only"] == ["v"] and b["rho"]["v"] is None and isinstance(b["rho"]["f"], float)
    assert r.stopped is None


# ------------------------------------------------------------------------------------------------------- driver branches
def test_unreachable_requirement_stops_the_waves_and_reports() -> None:
    r = E.explore(SPACE, branin_eval, budget=30, objectives=F, requirements=[HM.Requirement("f", upper=-100.0)],
                  candidates=2, sensitivity=False, seed=1)
    flags = [w["reachable"] for w in r.waves]
    assert flags[-2:] == [False, False] and [e.role for e in r.evaluations].count("probe") >= 1
    assert r.final["region"]["reachable"] is False and r.final["candidates"] == []
    assert "best_verified" not in r.final and r.final["region"]["min_implausibility"] > 3


def test_exhausted_integer_space_ends_the_waves() -> None:
    sp = DS.DesignSpace((DS.DesignVariable("n", 0, 6, "integer"),))
    r = E.explore(sp, lambda pts, f: [{"outputs": {"y": (p["n"] - 2) ** 2}} for p in pts], budget=14,
                  objectives=[E.Objective("y")], candidates=1, sensitivity=False)
    runs = [e for e in r.evaluations if e.role != "verify"]
    assert len({e.values["n"] for e in runs}) == len(runs) == 7          # every value once, then nothing to choose
    assert r.waves[-1]["chosen"] == 0
    assert r.final["best_verified"]["values"] == {"n": 2}
    head, rows = r.table()
    assert head[:7] == ["index", "wave", "role", "fidelity", "status", "source", "n"] and len(rows) == 8


def test_requirements_only_and_maximisation() -> None:
    r = E.explore(SPACE, branin_eval, budget=20, requirements=[HM.Requirement("f", 5.0, 40.0)], candidates=2,
                  sensitivity=False, seed=4)
    assert all(role == "narrow" for w in r.waves for role in w.get("roles", []))
    assert "best_verified" not in r.final and r.final["candidates"]
    m = E.explore(SPACE, branin_eval, budget=20, objectives=[E.Objective("g", "max")], candidates=1,
                  sensitivity=False, seed=4)
    assert m.final["best_verified"]["computed"]["g"] >= 20.0
    with pytest.raises(ValueError, match="no requirements"):
        m.implausibility([[0.0, 0.0]])
    assert r.implausibility([[2.5, 2.5]]).shape == (1,)


def test_verified_candidates_that_fail_or_miss() -> None:
    """Candidates whose verification run fails, and verified candidates that miss the requirement."""
    seen = {"n": 0}

    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        seen["n"] += len(points)
        rows = branin_eval(points, fidelity)
        if seen["n"] > 18:                                     # the verification runs
            rows = [{"status": "failed", "note": "late"}] + [
                {"outputs": {"f": r["outputs"]["f"], "g": 0.0}} for r in rows[1:]]
        return rows

    r = E.explore(SPACE, ev, budget=21, objectives=F, requirements=[HM.Requirement("g", lower=10.0)], candidates=3,
                  sensitivity=False, seed=5)
    cands = r.final["candidates"]
    assert cands[0]["status"] == "failed" and "standardised_error" not in cands[0]
    assert all(not c["meets_requirements"] for c in cands[1:])
    assert "best_verified" not in r.final


def test_hidden_constraint_with_mostly_failing_analyses() -> None:
    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        out = []
        for p in points:
            if zlib.crc32(repr((p["x1"], p["x2"])).encode()) % 10 < 7:        # 70 % fail, scattered
                out.append({"status": "failed"})
            else:
                out.append({"outputs": {"f": float(branin(p["x1"], p["x2"]))}})
        return out

    r = E.explore(SPACE, ev, budget=30, objectives=F, candidates=1, batch=3, sensitivity=False, seed=3)
    cuts = [w["success_cut"] for w in r.waves if "success_cut" in w]
    assert cuts and any(c == 1.0 for c in cuts)               # nowhere likely to succeed: no point excluded
    assert r.surrogates.success is not None


def test_no_feasible_observation_yet() -> None:
    r = E.explore(SPACE, branin_eval, budget=16, objectives=F,
                  requirements=[HM.Requirement("g", lower=24.6, discrepancy=1.0)], candidates=2, sensitivity=False,
                  seed=8)
    assert r.waves[0]["best_feasible_observed"] is None
    assert r.final["region"]["reachable"] and "near_optimal_threshold" in r.final["region"]


def test_two_objectives_record_a_front() -> None:
    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        return [{"outputs": {"a": (p["x1"] + 5) / 15, "b": 1 - ((p["x1"] + 5) / 15) ** 0.5 + p["x2"] / 150}}
                for p in points]

    r = E.explore(SPACE, ev, budget=20, objectives=[E.Objective("a"), E.Objective("b")],
                  requirements=[HM.Requirement("a", upper=2.0)], candidates=3, high_budget=0, sensitivity=False)
    a = [c["computed"]["a"] for c in r.final["candidates"]]
    assert len(a) == 3 and len(set(a)) == 3
    assert "best_verified" not in r.final


def test_json_default_and_record_helpers() -> None:
    assert E._json_default(np.float32(1.5)) == 1.5
    assert E._json_default(np.arange(2)) == [0, 1]
    assert E._json_default({1, 2}) == repr({1, 2})
    assert E._near(np.zeros((3, 2)), np.zeros((0, 2)), 0.5).tolist() == [False] * 3


def test_refine_returns_the_pool_point_when_no_cloud_point_qualifies() -> None:
    r = E.explore(SPACE, branin_eval, budget=14, objectives=F, candidates=0, sensitivity=False)
    ex = E._Explorer(SPACE, branin_eval, E._Goals(tuple(F), (), 3.0), E._Settings("matern52", 0, 2, 64, 0.5), None)
    u0 = np.array([0.5, 0.5])
    taken = DS.DesignSpace(SPACE.variables).pool(64, 1)                # every cloud point within 0.5 of one of these
    assert np.array_equal(ex.refine(r.surrogates, u0, 0.0, "improve", r.evaluations, taken), u0)


# ------------------------------------------------------------------- K1 additions (POST HOC: added after the first
# coverage measurement, kesif_saglamlik_kapsama_ilk.txt, found these paths unexercised)
class FixedPrediction:
    """Stands in for the surrogates: the same mean and standard deviation for an output at every point."""

    def __init__(self, mean: dict[str, float], sd: dict[str, float]) -> None:
        self.mean, self.sd = mean, sd

    def predict(self, U: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        return ({k: np.full(len(U), v) for k, v in self.mean.items()},
                {k: np.full(len(U), v) for k, v in self.sd.items()})


@pytest.mark.parametrize("objectives", [(E.Objective("f"),), (E.Objective("f"), E.Objective("h"))])
def test_final_region_when_no_design_is_likely_to_meet_the_requirements(objectives: tuple) -> None:
    """g ≤ 0 with g predicted 1 ± 0.5: I = 2 ≤ 3 keeps every point in NROY, but P(met) = Φ(−2) < 0.5 everywhere, so
    there is no near-optimal point and no candidate (and, with no run yet, no best feasible value)."""
    goals = E._Goals(objectives, (HM.Requirement("g", upper=0.0),), 3.0)
    S = FixedPrediction({"f": 1.0, "h": 2.0, "g": 1.0}, {"f": 0.1, "h": 0.1, "g": 0.5})
    pool = np.random.default_rng(0).random((64, 2))
    region, cands = E._final_region(SPACE, goals, S, [], 0.02, 3, pool)
    assert region["reachable"] is True and region["nroy_fraction"] == 1.0
    assert region["near_optimal_fraction"] == 0.0 and region["near_optimal_box"] == {}
    assert cands.shape == (0, 2)


def test_two_fidelities_with_requirements_only() -> None:
    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        shift = 0.0 if fidelity == "high" else 1.5
        return [{"outputs": {"f": float(branin(p["x1"], p["x2"])) + shift}} for p in points]

    r = E.explore(SPACE, ev, budget=16, high_budget=6, objectives=[], requirements=[HM.Requirement("f", upper=30.0)],
                  candidates=2, batch=2, sensitivity=False)
    assert r.stopped is None
    assert [e.fidelity for e in r.evaluations].count("high") >= E.BRIDGE_MIN_HIGH
    assert isinstance(r.final["bridge"]["rho"]["f"], float)


# ------------------------------------------------------------------- M1 additions (POST HOC: mutants that survived
# the first mutation run, kesif_saglamlik_mutasyon_ilk.txt)
def test_nroy_keeps_exactly_the_points_within_the_cutoff() -> None:
    """Mutant 21 (I <= cutoff/3) survived: I = 2 and I = 4 against the cutoff 3, and the cutoff moved to 2."""
    req = (HM.Requirement("g", upper=0.0),)
    U = np.zeros((3, 2))
    S = FixedPrediction({"g": 1.0}, {"g": 0.5})                               # I = 2
    assert E._Goals(F, req, 3.0).nroy(S, U)[1].tolist() == [True] * 3
    assert E._Goals(F, req, 1.9).nroy(S, U)[1].tolist() == [False] * 3
    far = FixedPrediction({"g": 2.0}, {"g": 0.5})                             # I = 4
    imp, mask = E._Goals(F, req, 3.0).nroy(far, U)
    assert imp.tolist() == [4.0] * 3 and not mask.any()


def test_no_new_run_where_failure_is_more_likely(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutant 24 (cut at P = 0.05) survived. The success model is replaced by a fixed one, P(success) = 0.2 for
    u1 > 0.5 and 1 elsewhere, once the first analysis has failed: every wave point, refined ones included, lies at
    u1 <= 0.5, and each wave reports the share of the pool it cut."""
    def log_success(self: E._Surrogates, U: np.ndarray) -> np.ndarray:
        if self.success is None:
            return np.zeros(len(U))
        return np.where(U[:, 0] > 0.5, math.log(0.2), 0.0)

    monkeypatch.setattr(E._Surrogates, "log_success", log_success)
    count = [0]

    def ev(points: list[dict[str, float]], fidelity: str) -> list[dict]:
        out = []
        for p in points:
            count[0] += 1
            out.append({"outputs": {"f": math.nan if count[0] == 1 else float(branin(p["x1"], p["x2"]))}})
        return out

    r = E.explore(SPACE, ev, budget=24, objectives=F, candidates=1, batch=4, sensitivity=False)
    picks = [e for e in r.evaluations if e.role in ("improve", "narrow")]
    cuts = [w["success_cut"] for w in r.waves if "success_cut" in w]
    assert len(picks) >= 4 and all(e.unit[0] <= 0.5 for e in picks)
    assert cuts and all(0.3 < c < 0.7 for c in cuts)


def test_refinement_keeps_the_success_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST HOC, found while writing the test above: the local refinement searched its cloud without the success cut
    of the wave. A score that grows with u1 pulls the cloud across u1 = 0.5, where P(success) = 0.2; the refined
    point must stay at u1 <= 0.5 (without the fix it went to u1 > 0.5)."""
    class Success:
        success = True

        def log_success(self, U: np.ndarray) -> np.ndarray:
            return np.where(U[:, 0] > 0.5, math.log(0.2), 0.0)

    ex = E._Explorer(SPACE, branin_eval, E._Goals(tuple(F), (), 3.0), E._Settings("matern52", 0, 2, 64, 0.0), None)
    monkeypatch.setattr(ex, "score", lambda role, S, U, ev: U[:, 0])
    u0 = np.array([0.49, 0.5])
    u = ex.refine(Success(), u0, 0.49, "improve", [], np.zeros((0, 2)))
    assert 0.49 < u[0] <= 0.5
