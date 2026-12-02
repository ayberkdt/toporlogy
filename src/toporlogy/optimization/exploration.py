"""Preliminary-design exploration: explore a few-parameter design space with as few analyses as possible, narrow
it to the region that can still meet the requirements, and hand a small, diverse set of verified candidates to the
final analyses.

Three stages (``docs/olcumler/kesif_onkayit.md`` §0.1):

1. **Explore** (cheap analyses, e.g. a coarse mesh). A maximin Latin hypercube of ``n_initial`` points (default
   10·d, the rule of thumb of [Loeppky2009]), then waves of ``batch`` points. In every wave a Gaussian process is
   fitted to each output (:mod:`toporlogy.optimization.surrogate`) and the space is cut to the region not ruled out
   yet by the requirements (NROY, :mod:`toporlogy.optimization.history_matching`). New points are chosen inside
   NROY only: half by improvement (constrained log expected improvement, or expected hypervolume improvement for
   two objectives; :mod:`toporlogy.optimization.acquisition`), half where it is most uncertain on which side of a
   requirement a design lies (misclassification probability), so that the NROY boundary sharpens. A batch is chosen
   by the Kriging believer ([Ginsbourger2010]: every model conditioned on its own mean at the points already
   picked, hyperparameters fixed).
2. **Bridge** (two fidelities only). A nested subset of the explored points inside NROY is run with the expensive
   analysis; a recursive co-Kriging corrects the cheap surrogate and NROY is recomputed with it.
3. **Final.** From NROY ∩ near-optimal region (P(objective ≤ best + tol) ≥ 0.5 and P(requirements met) ≥ 0.5,
   tol = ``near_optimal`` × max(|best|, standard deviation of the observed objective); if that holds for fewer than
   ``candidates`` pool points, the admissible points of lowest predicted mean, flagged ``near_optimal_relaxed``),
   ``candidates`` designs far from each other are chosen and **run**; predicted and computed values are compared
   (standardised error). Only a computed value is ever reported as a result.

Fractions and boxes are estimated on a scrambled Sobol pool (standard error reported).

A failed analysis (exception or non-finite output) is kept in the record as ``status = "failed"``; it never enters
an output surrogate, but once failures exist a Gaussian process on the 0/1 success indicator gives a heuristic
probability of success (a hidden constraint in the sense of [GramacyLee2011]; not a calibrated classifier): points
where it is below 0.5 are not chosen (unless that leaves none), and it multiplies every acquisition.

When too few analyses succeed to fit a surrogate (fewer than d + 3 explored, fewer than 4 expensive bridge runs)
the exploration stops: :func:`explore` returns the record of every analysis run with ``final["stopped"]`` saying
why, instead of raising and losing it.

Sensitivity: Sobol indices of the surrogate means over the full space (:func:`toporlogy.optimization.uq.sobol_indices`,
reused; [Saltelli2010]); variables with total index below :data:`INACTIVE_TOTAL_INDEX` for every modelled output are
listed as candidates to freeze. The indices are those of the surrogate mean, not of the analysis.

Verification: ``tests/toporlogy/test_exploration.py`` (records N1-N5, C4, C6 of ``docs/olcumler/kesif_onkayit.md``;
F4, F5, L1t-L3t, L5t of ``kesif_saglamlik_onkayit.md``). Sources: ``docs/olcumler/kesif_kaynakca.md``.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import log_ndtr, ndtr

from toporlogy.optimization import acquisition as acq
from toporlogy.optimization import uq
from toporlogy.optimization.design_space import MIN_SEPARATION, DesignSpace, select_diverse
from toporlogy.optimization.history_matching import (
    DEFAULT_CUTOFF,
    Requirement,
    box_share,
    implausibility,
    log_misclassification_probability,
    log_probability_met,
    range_edges,
    region_box,
)
from toporlogy.optimization.surrogate import KERNELS, CoKriging, GaussianProcess

__all__ = ["Objective", "ExplorationRun", "ExplorationResult", "explore", "FIDELITIES", "INACTIVE_TOTAL_INDEX",
           "SUCCESS", "FAILED"]

FIDELITIES = ("low", "high")
INACTIVE_TOTAL_INDEX = 0.01
SUCCESS = "ok"
FAILED = "failed"
#: a point is "likely" (to succeed, to be near-optimal, to meet the requirements) above this probability
LIKELY = 0.5
#: expensive successes a co-Kriging needs (a GP with the two-column trend (1, f_lo) needs p + 2 points)
BRIDGE_MIN_HIGH = 4
#: points of the scrambled Sobol sample of the expected hypervolume improvement
EHVI_SAMPLES = 256
#: the hypervolume reference point lies this share of the observed range beyond the worst observed value
REFERENCE_MARGIN = 0.1
#: local search around the best pool point: this many normal steps of this standard deviation (unit coordinates)
REFINE_POINTS = 128
REFINE_STEP = 0.03
#: a verified value further than this many predicted standard deviations from the prediction is a surrogate miss
MISS_Z = 3.0
#: the final region is estimated on at least this many pool points
FINAL_POOL_MIN = 4096
TINY = 1e-300
#: floor of a log score: keeps a point with zero spread (log 0 = −inf) comparable instead of excluded
LOWEST = -np.finfo(float).max


class _Stop(Exception):
    """Too few successful analyses to go on; the message goes to ``final["stopped"]``."""


# ================================================================================================ goals
@dataclass(frozen=True)
class Objective:
    """An output to minimise (``sense="min"``) or maximise (``"max"``)."""

    output: str
    sense: str = "min"

    def __post_init__(self) -> None:
        """Refuse invalid fields: ValueError at the first one."""
        if not isinstance(self.output, str) or not self.output:
            raise ValueError("an objective needs an output name")
        if self.sense not in ("min", "max"):
            raise ValueError(f"{self.output}: sense is 'min' or 'max'")

    @property
    def sign(self) -> float:
        """+1 for a minimised output, -1 for a maximised one (internally every objective is minimised)."""
        return 1.0 if self.sense == "min" else -1.0


# ================================================================================================ records
@dataclass
class ExplorationRun:
    """One analysis: unit point, variable values, fidelity, outputs (empty when failed), status, wave, source
    ("run" / "cache" / any string the evaluator gives), seconds and a free note (e.g. the run folder)."""

    unit: np.ndarray
    values: dict[str, float]
    fidelity: str
    outputs: dict[str, float]
    status: str
    wave: int
    role: str
    source: str = "run"
    seconds: float = 0.0
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        """The fields as plain JSON values."""
        return {"values": self.values, "fidelity": self.fidelity, "outputs": self.outputs, "status": self.status,
                "wave": self.wave, "role": self.role, "source": self.source, "seconds": self.seconds,
                "note": self.note}


@dataclass
class ExplorationResult:
    """Record of an exploration: every evaluation, the wave summaries, the final region, candidates and verification
    (``final``), and the final surrogates for :meth:`predict` (not serialised)."""

    space: DesignSpace
    objectives: tuple[Objective, ...]
    requirements: tuple[Requirement, ...]
    evaluations: list[ExplorationRun] = field(default_factory=list)
    waves: list[dict[str, Any]] = field(default_factory=list)
    final: dict[str, Any] = field(default_factory=dict)

    surrogates: Any = None              # the final surrogates (not serialised)
    cutoff: float = DEFAULT_CUTOFF

    @property
    def stopped(self) -> str | None:
        """Why the exploration stopped early (too few successful analyses), None when it completed."""
        return self.final.get("stopped")

    def predict(self, values: Any) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Final-surrogate means and standard deviations at variable values (n, d): approximations, not results."""
        if self.surrogates is None:
            raise RuntimeError("no surrogate in this record (stopped early, or rebuilt from JSON)")
        mu, sd = self.surrogates.predict(self.space.unit(values))
        return mu, sd

    def implausibility(self, values: Any) -> np.ndarray:
        """Largest implausibility over the requirements at variable values (n, d), from the final surrogates."""
        if not self.requirements:
            raise ValueError("no requirements")
        mu, sd = self.predict(values)
        return implausibility(mu, sd, self.requirements)

    def count(self, fidelity: str | None = None, source: str | None = None) -> int:
        """Number of evaluations, optionally of one fidelity and/or one source (run, cache, ...)."""
        return sum(1 for e in self.evaluations if (fidelity is None or e.fidelity == fidelity)
                   and (source is None or e.source == source))

    def as_dict(self) -> dict[str, Any]:
        """Variables, goals, evaluations, waves and the final record as plain JSON values."""
        return {"variables": [vars(v) for v in self.space.variables],
                "objectives": [vars(o) for o in self.objectives],
                "requirements": [vars(r) for r in self.requirements],
                "evaluations": [e.as_dict() for e in self.evaluations], "waves": self.waves, "final": self.final}

    def to_json(self) -> str:
        """The record as JSON text (:meth:`as_dict`)."""
        return json.dumps(self.as_dict(), indent=1, default=_json_default)

    def table(self) -> tuple[list[str], list[list[Any]]]:
        """Header and rows of every evaluation (variables, outputs, status) for a CSV file."""
        outs = sorted({k for e in self.evaluations for k in e.outputs})
        head = ["index", "wave", "role", "fidelity", "status", "source", *self.space.names, *outs, "seconds", "note"]
        rows = [[i, e.wave, e.role, e.fidelity, e.status, e.source, *[e.values[n] for n in self.space.names],
                 *[e.outputs.get(o, "") for o in outs], round(e.seconds, 3), e.note]
                for i, e in enumerate(self.evaluations, 1)]
        return head, rows


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return repr(o)


# ================================================================================================ models
@dataclass(frozen=True)
class _Surrogates:
    """One surrogate per output (GP on unit coordinates, or co-Kriging) plus the optional success model."""

    models: dict[str, Any]
    success: GaussianProcess | None = None

    @classmethod
    def fit(cls, ev: Sequence[ExplorationRun], names: Sequence[str], d: int, kernel: str, seed: int, n_starts: int
            ) -> _Surrogates:
        ok = [e for e in ev if e.status == SUCCESS]
        if len(ok) < d + 3:
            raise _Stop(f"{len(ok)} successful analyses of {len(ev)}: a surrogate of {d} variable"
                        f"{'' if d == 1 else 's'} needs d + 3 = {d + 3}")
        bounds = np.array([[0.0, 1.0]] * d)
        U = np.array([e.unit for e in ok]).reshape(-1, d)
        models = {name: GaussianProcess.fit(U, np.array([e.outputs[name] for e in ok], float), bounds,
                                            kernel=kernel, n_starts=n_starts, seed=seed + 17 * k)
                  for k, name in enumerate(names)}
        success = None
        if len(ok) < len(ev):
            Ua = np.array([e.unit for e in ev]).reshape(-1, d)
            ind = np.array([1.0 if e.status == SUCCESS else 0.0 for e in ev])
            success = GaussianProcess.fit(Ua, ind, bounds, kernel=kernel, n_starts=max(2, n_starts // 2),
                                          seed=seed + 7)
        return cls(models, success)

    def predict(self, U: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        mu, sd = {}, {}
        for k, m in self.models.items():
            mu[k], sd[k] = m.predict(U)
        return mu, sd

    def log_success(self, U: np.ndarray) -> np.ndarray:
        """log P(success) of the success model (0 without failures)."""
        if self.success is None:
            return np.zeros(len(U))
        m, s = self.success.predict(U)
        return log_ndtr((m - 0.5) / np.maximum(s, 1e-12))

    def believe(self, u: np.ndarray) -> _Surrogates:
        """Kriging believer: every GP conditioned on its own mean at u."""
        models = {}
        for k, m in self.models.items():
            mean, _ = m.predict(u[None, :])
            models[k] = m.condition(u[None, :], mean)
        succ = None
        if self.success is not None:
            mean, _ = self.success.predict(u[None, :])
            succ = self.success.condition(u[None, :], mean)
        return _Surrogates(models, succ)

    def diagnostics(self) -> dict[str, dict[str, Any]]:
        return {k: m.diagnostics().as_dict() for k, m in self.models.items()}


@dataclass(frozen=True)
class _Goals:
    """Objectives and requirements, and what follows from them on observations and predictions."""

    objectives: tuple[Objective, ...]
    requirements: tuple[Requirement, ...]
    cutoff: float

    @property
    def outputs(self) -> list[str]:
        """Every output that must be modelled, objectives first, each once."""
        return list(dict.fromkeys([o.output for o in self.objectives] + [r.output for r in self.requirements]))

    def signed(self, mu: Mapping[str, np.ndarray]) -> list[np.ndarray]:
        return [o.sign * mu[o.output] for o in self.objectives]

    def feasible(self, e: ExplorationRun) -> bool:
        return e.status == SUCCESS and all(r.met(e.outputs[r.output]) for r in self.requirements)

    def best_feasible(self, ev: Sequence[ExplorationRun]) -> float | None:
        """Best signed observed value of the (single) objective among successful runs meeting every requirement."""
        if len(self.objectives) != 1:
            return None
        o = self.objectives[0]
        vals = [o.sign * e.outputs[o.output] for e in ev if self.feasible(e)]
        return min(vals) if vals else None

    def observed_front(self, ev: Sequence[ExplorationRun]) -> np.ndarray:
        F = [[o.sign * e.outputs[o.output] for o in self.objectives] for e in ev if self.feasible(e)]
        return np.array(F, float).reshape(-1, 2)

    def reference_point(self, ev: Sequence[ExplorationRun]) -> np.ndarray:
        """Hypervolume reference of two objectives: beyond the worst observed signed objectives."""
        F = np.array([[o.sign * e.outputs[o.output] for o in self.objectives] for e in ev if e.status == SUCCESS])
        span = F.max(0) - F.min(0)
        return F.max(0) + REFERENCE_MARGIN * np.where(span > 0, span, 1.0)

    def nroy(self, S: Any, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(implausibility, NROY mask) on the points; without requirements everything is NROY."""
        if not self.requirements:
            return np.zeros(len(U)), np.ones(len(U), bool)
        mu, sd = S.predict(U)
        imp = implausibility(mu, sd, self.requirements)
        return imp, imp <= self.cutoff

    def log_met(self, mu: Mapping[str, np.ndarray], sd: Mapping[str, np.ndarray], n: int) -> np.ndarray:
        """log P(every requirement met) (0 without requirements)."""
        return log_probability_met(mu, sd, self.requirements) if self.requirements else np.zeros(n)


# ================================================================================================ scores
def _improvement_score(goals: _Goals, S: _Surrogates, U: np.ndarray, ev: Sequence[ExplorationRun], seed: int
                       ) -> np.ndarray:
    """log of the improvement acquisition × P(requirements met) × P(success) at the unit points U. ``ev`` holds the
    d + 3 or more successful runs a surrogate needs, so without requirements a feasible observation exists."""
    mu, sd = S.predict(U)
    lpof = goals.log_met(mu, sd, len(U))
    if len(goals.objectives) == 1:
        o = goals.objectives[0]
        best = goals.best_feasible(ev)
        if best is None:                                     # nothing feasible yet: search for feasibility
            score = lpof
        else:
            score = acq.log_expected_improvement(o.sign * mu[o.output], sd[o.output], best) + lpof
    else:
        M = np.column_stack(goals.signed(mu))
        Sd = np.column_stack([sd[o.output] for o in goals.objectives])
        ehvi = acq.expected_hypervolume_improvement(M, Sd, goals.observed_front(ev), goals.reference_point(ev),
                                                    n=EHVI_SAMPLES, seed=seed)
        score = np.log(np.maximum(ehvi, TINY)) + lpof
    return score + S.log_success(U)


def _uncertainty_score(goals: _Goals, S: _Surrogates, U: np.ndarray) -> np.ndarray:
    """log of the misclassification probability (or, without requirements, of the summed relative standard
    deviation) × P(success)."""
    mu, sd = S.predict(U)
    if goals.requirements:
        base = np.maximum(log_misclassification_probability(mu, sd, goals.requirements), LOWEST)
    else:
        base = np.log(np.maximum(sum(sd[n] / max(S.models[n].y_std, TINY) for n in S.models), TINY))
    return base + S.log_success(U)


def _likely_to_succeed(S: Any, U: np.ndarray) -> np.ndarray:
    """Points where the success model gives P(success) >= :data:`LIKELY` (every point without failures)."""
    return np.asarray(S.log_success(U) >= math.log(LIKELY))


def _near(points: np.ndarray, taken: np.ndarray, separation: float) -> np.ndarray:
    """Points closer than ``separation`` (largest unit-coordinate difference) to one of ``taken``."""
    if len(taken) == 0:
        return np.zeros(len(points), bool)
    return np.abs(points[:, None, :] - taken[None, :, :]).max(-1).min(1) < separation


# ================================================================================================ final region
def _final_region(space: DesignSpace, goals: _Goals, S: Any, ev: Sequence[ExplorationRun], near_optimal: float,
                  k: int, pool: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """The record of the final region on the pool and up to k diverse candidate unit points (module notes)."""
    imp, mask = goals.nroy(S, pool)
    mu, sd = S.predict(pool)
    frac = float(mask.mean())
    region: dict[str, Any] = {"nroy_fraction": frac, "nroy_se": math.sqrt(frac * (1 - frac) / len(pool)),
                              "nroy_box": region_box(space, pool[mask]), "nroy_box_share": box_share(pool[mask]),
                              "reachable": bool(mask.any())}
    if not mask.any():
        region["min_implausibility"] = float(imp.min())
        return region, np.zeros((0, space.dim))
    good = mask.copy()
    if goals.requirements:
        good &= goals.log_met(mu, sd, len(pool)) >= math.log(LIKELY)
    first: int | None = None
    if len(goals.objectives) == 1:
        good, first = _near_optimal_set(goals, mu, sd, ev, mask, good, near_optimal, k, region)
    elif len(goals.objectives) == 2:
        good, first = _pareto_set(goals, mu, good)
    region["near_optimal_fraction"] = float(good.mean())
    region["near_optimal_box"] = region_box(space, pool[good])
    region["at_range_edge"] = range_edges(space, pool[good])
    if not good.any():
        return region, np.zeros((0, space.dim))
    P = pool[good]
    sel = select_diverse(P, k, None if first is None else int(np.flatnonzero(np.flatnonzero(good) == first)[0]))
    return region, P[sel]


def _near_optimal_set(goals: _Goals, mu: dict[str, np.ndarray], sd: dict[str, np.ndarray],
                      ev: Sequence[ExplorationRun], mask: np.ndarray, good: np.ndarray, near_optimal: float, k: int,
                      region: dict[str, Any]) -> tuple[np.ndarray, int | None]:
    """One objective: the admissible points (``good``) likely within the tolerance of the best value, or the k of
    lowest mean when fewer are; and the index of the best of them. Records the threshold in ``region``."""
    o = goals.objectives[0]
    m = o.sign * mu[o.output]
    best = goals.best_feasible(ev)
    if best is None:
        best = float(np.min(np.where(good if good.any() else mask, m, np.inf)))
    obs = np.array([o.sign * e.outputs[o.output] for e in ev if e.status == SUCCESS])
    tol = near_optimal * max(abs(best), float(obs.std()) if len(obs) > 1 else 0.0, 1e-12)
    p_good = ndtr((best + tol - m) / np.maximum(sd[o.output], TINY))
    region["near_optimal_threshold"] = o.sign * (best + tol)
    admissible = good
    good = good & (p_good >= LIKELY)
    if good.sum() < k and admissible.any():              # too few: the k admissible points of lowest mean
        region["near_optimal_relaxed"] = True
        idx = np.flatnonzero(admissible)
        good = np.zeros(len(m), bool)
        good[idx[np.argsort(m[idx])[:k]]] = True
    return good, (int(np.argmin(np.where(good, m, np.inf))) if good.any() else None)


def _pareto_set(goals: _Goals, mu: dict[str, np.ndarray], good: np.ndarray) -> tuple[np.ndarray, int | None]:
    """Two objectives: the admissible points (``good``) on the predicted Pareto front, and the first of them."""
    idx = np.flatnonzero(good)
    if len(idx):
        nd = np.zeros(len(good), bool)
        nd[idx[acq.pareto_mask_2d(np.column_stack(goals.signed(mu))[idx])]] = True
        good = good & nd
    return good, (int(np.flatnonzero(good)[0]) if good.any() else None)


def _standardised_error(computed: float, mean: float, sd: float) -> float:
    """(computed − mean) / sd; with sd = 0, 0 for an exact prediction and ±inf otherwise."""
    if sd > 0:
        return (computed - mean) / sd
    return 0.0 if computed == mean else math.copysign(math.inf, computed - mean)


def _sensitivity(space: DesignSpace, S: Any, seed: int, n_base: int = 512) -> dict[str, Any]:
    names = space.names
    unit = uq.ParameterSpace(tuple(uq.Parameter.uniform(f"u{j}", 0.0, 1.0) for j in range(len(names))))
    out: dict[str, Any] = {}
    for k, m in S.models.items():
        def model(p: dict[str, float], m: Any = m) -> float:
            return float(m.predict(np.array([[p[f"u{j}"] for j in range(len(names))]]))[0][0])
        try:
            si = uq.sobol_indices(model, unit, n_base, seed=seed)
        except ValueError as e:                     # constant surrogate mean: indices undefined
            out[k] = {"error": str(e)}
            continue
        out[k] = {"first": dict(zip(names, map(float, si.first), strict=True)),
                  "total": dict(zip(names, map(float, si.total), strict=True))}
    totals = [v["total"] for v in out.values() if "total" in v]
    inactive = [n for n in names if totals and all(t[n] < INACTIVE_TOTAL_INDEX for t in totals)]
    return {"indices": out, "inactive": inactive, "note": "Sobol indices of the surrogate means, not of the analysis"}


# ================================================================================================ the driver
Evaluator = Callable[[list[dict[str, float]], str], Sequence[Mapping[str, Any]]]


@dataclass(frozen=True)
class _Settings:
    kernel: str
    seed: int
    n_starts: int
    pool_size: int
    min_separation: float


class _Explorer:
    """Runs analyses through the evaluator, keeps the record and chooses the points of a wave."""

    def __init__(self, space: DesignSpace, evaluate: Evaluator, goals: _Goals, settings: _Settings,
                 callback: Callable[[dict[str, Any]], None] | None) -> None:
        self.space, self.evaluate_fn, self.goals, self.settings = space, evaluate, goals, settings
        self.callback = callback
        self.result = ExplorationResult(space, goals.objectives, goals.requirements, cutoff=goals.cutoff)
        self.outputs = goals.outputs

    # ---------------------------------------------------------------------------------------------- running
    def run(self, U: np.ndarray, fidelity: str, wave: int, role: str) -> list[ExplorationRun]:
        pts = self.space.as_dicts(U)
        returned = self.evaluate_fn(pts, fidelity)
        try:
            outs = list(returned)
        except TypeError:
            raise RuntimeError(f"the evaluator returned {type(returned).__name__}: one mapping per point is "
                               "expected") from None
        if len(outs) != len(pts):
            raise RuntimeError(f"the evaluator returned {len(outs)} outcomes for {len(pts)} points")
        new = [self._record(u, p, o, i, fidelity, wave, role)
               for i, (u, p, o) in enumerate(zip(U, pts, outs, strict=True))]
        self.result.evaluations.extend(new)
        return new

    def _record(self, u: np.ndarray, p: dict[str, float], o: Any, i: int, fidelity: str, wave: int, role: str
                ) -> ExplorationRun:
        if not isinstance(o, Mapping):
            raise RuntimeError(f"the evaluator returned {type(o).__name__} for point {i}: one mapping per point is "
                               "expected")
        raw = o.get("outputs", {})
        if not isinstance(raw, Mapping):
            raise RuntimeError(f"the evaluator returned outputs of type {type(raw).__name__} for point {i}: a "
                               "mapping of output names to numbers is expected")
        try:
            vals = {str(k): float(v) for k, v in raw.items() if v is not None}
        except (TypeError, ValueError) as err:
            raise RuntimeError(f"the evaluator returned a non-numeric output for point {i}: {err}") from None
        status = str(o.get("status", SUCCESS))
        missing = [n for n in self.outputs if n not in vals or not math.isfinite(vals[n])]
        if status == SUCCESS and missing:
            status = FAILED
            note = f"missing or non-finite output(s): {', '.join(missing)}"
        else:
            note = str(o.get("note", ""))
        return ExplorationRun(np.asarray(u, float), p, fidelity, vals, status, wave, role,
                              str(o.get("source", "run")), float(o.get("seconds", 0.0)), note)

    def of(self, fidelity: str) -> list[ExplorationRun]:
        return [e for e in self.result.evaluations if e.fidelity == fidelity]

    def stage(self, name: str, evaluations: int, wave: int) -> None:
        """Tell the callback that a surrogate fit starts (it takes seconds); not stored in the record."""
        if self.callback is not None:
            self.callback({"stage": name, "evaluations": evaluations, "wave": wave})

    def report(self, info: dict[str, Any]) -> None:
        self.result.waves.append(info)
        if self.callback is not None:
            self.callback(info)

    def fit(self, ev: Sequence[ExplorationRun], seed: int) -> _Surrogates:
        st = self.settings
        return _Surrogates.fit(ev, self.outputs, self.space.dim, st.kernel, seed, st.n_starts)

    # ---------------------------------------------------------------------------------------------- one wave
    def score(self, role: str, S: _Surrogates, U: np.ndarray, ev: Sequence[ExplorationRun]) -> np.ndarray:
        if role == "improve":
            return _improvement_score(self.goals, S, U, ev, self.settings.seed)
        return _uncertainty_score(self.goals, S, U)

    def wave(self, fidelity: str, wave: int, q: int) -> bool:
        """Fit, narrow, choose and run q points. False when the requirements look unreachable twice in a row or no
        new point can be chosen (every candidate already run)."""
        st, goals = self.settings, self.goals
        ev = self.of(fidelity)
        self.stage("wave", len(ev), wave)
        S = self.fit(ev, st.seed + wave)
        pool = self.space.pool(st.pool_size, st.seed + 1000 + wave)
        imp, mask = goals.nroy(S, pool)
        frac = float(mask.mean())
        info: dict[str, Any] = {"wave": wave, "fidelity": fidelity, "n_ok": sum(e.status == SUCCESS for e in ev),
                                "n_failed": sum(e.status != SUCCESS for e in ev),
                                "nroy_fraction": frac, "nroy_se": math.sqrt(frac * (1 - frac) / len(pool)),
                                "nroy_box": region_box(self.space, pool[mask]), "diagnostics": S.diagnostics()}
        best = goals.best_feasible(ev)
        info["best_feasible_observed"] = None if best is None else goals.objectives[0].sign * best
        if not mask.any():
            j = int(np.argmin(imp))
            info["reachable"] = False
            info["min_implausibility"] = float(imp[j])
            stop = bool(self.result.waves and self.result.waves[-1].get("reachable") is False)
            info["chosen"] = 0 if stop else 1
            self.report(info)
            if stop:
                return False
            self.run(pool[j:j + 1], fidelity, wave, "probe")      # test the surrogate where it is least sure it fails
            return True
        info["reachable"] = True
        cand = pool[mask]
        if S.success is not None:                # a hidden constraint: no new run where failure is more likely
            likely = _likely_to_succeed(S, cand)
            info["success_cut"] = float(1.0 - likely.mean())
            if likely.any():
                cand = cand[likely]
        U_done = np.array([e.unit for e in ev]).reshape(-1, self.space.dim)
        q_opt = (q + 1) // 2 if goals.objectives else 0
        picks: list[np.ndarray] = []
        roles: list[str] = []
        Sb = S
        for k in range(q):
            role = "improve" if k < q_opt else "narrow"
            taken = np.vstack([U_done, *picks])
            score = np.where(_near(cand, taken, st.min_separation), -np.inf, self.score(role, Sb, cand, ev))
            if not np.isfinite(score).any():
                break
            j = int(np.argmax(score))
            u = self.refine(Sb, cand[j], float(score[j]), role, ev, taken)
            picks.append(u)
            roles.append(role)
            Sb = Sb.believe(u)
        info["chosen"] = len(picks)
        info["roles"] = roles
        self.report(info)
        for u, role in zip(picks, roles, strict=True):
            self.run(u[None, :], fidelity, wave, role)
        return bool(picks)

    def refine(self, S: _Surrogates, u0: np.ndarray, s0: float, role: str, ev: Sequence[ExplorationRun],
               taken: np.ndarray) -> np.ndarray:
        """Local cloud search around the best pool point (derivative free; keeps snapping and the NROY cut)."""
        rng = np.random.default_rng(self.settings.seed + len(ev))
        cloud = self.space.snap(np.clip(u0 + rng.normal(0.0, REFINE_STEP, (REFINE_POINTS, self.space.dim)), 0.0,
                                        1.0))
        _, mask = self.goals.nroy(S, cloud)
        mask &= ~_near(cloud, taken, self.settings.min_separation)
        likely = _likely_to_succeed(S, cloud)
        if likely.any():                         # the success cut of the wave holds for the refined point too
            mask &= likely
        cloud = cloud[mask]
        if len(cloud) == 0:
            return u0
        score = self.score(role, S, cloud, ev)
        j = int(np.argmax(score))
        return cloud[j] if score[j] > s0 else u0

    # ---------------------------------------------------------------------------------------------- final
    def verify(self, S: Any, U: np.ndarray, fidelity: str, wave: int) -> list[dict[str, Any]]:
        if len(U) == 0:
            return []
        mu, sd = S.predict(U)
        ev = self.run(U, fidelity, wave, "verify")
        rows = []
        for i, e in enumerate(ev):
            pred = {n: {"mean": float(mu[n][i]), "sd": float(sd[n][i])} for n in mu}
            row: dict[str, Any] = {"values": e.values, "status": e.status, "predicted": pred, "computed": e.outputs,
                                   "source": e.source, "note": e.note}
            if e.status == SUCCESS:
                z = {n: _standardised_error(e.outputs[n], pred[n]["mean"], pred[n]["sd"]) for n in pred}
                row["standardised_error"] = z
                row["surrogate_miss"] = [n for n, v in z.items() if abs(v) > MISS_Z]
                row["meets_requirements"] = all(r.met(e.outputs[r.output]) for r in self.goals.requirements)
            rows.append(row)
        return rows


def _check_inputs(space: DesignSpace, evaluate: Evaluator, objectives: tuple[Objective, ...],
                  requirements: tuple[Requirement, ...], budget: int, n_initial: int | None, batch: int,
                  candidates: int, high_budget: int, cutoff: float, near_optimal: float, kernel: str, n_starts: int,
                  pool_size: int, min_separation: float) -> None:
    """Every argument error of :func:`explore`, raised before the first analysis runs."""
    _check_problem(space, evaluate, objectives, requirements)
    _check_counts(budget, n_initial, batch, candidates, high_budget, n_starts, pool_size)
    _check_settings(cutoff, near_optimal, min_separation, kernel, high_budget, candidates)


def _check_problem(space: DesignSpace, evaluate: Evaluator, objectives: tuple[Objective, ...],
                   requirements: tuple[Requirement, ...]) -> None:
    """The design space, the evaluator and the goals."""
    if not isinstance(space, DesignSpace):
        raise ValueError("space: a DesignSpace")
    if not callable(evaluate):
        raise ValueError("evaluate: a callable evaluate(points, fidelity)")
    if not all(isinstance(o, Objective) for o in objectives) or not all(isinstance(r, Requirement)
                                                                        for r in requirements):
        raise ValueError("objectives: Objective objects; requirements: Requirement objects")
    if len(objectives) > 2:
        raise ValueError("at most two objectives")
    if len({o.output for o in objectives}) != len(objectives):
        raise ValueError("the objectives must be different outputs")
    if not objectives and not requirements:
        raise ValueError("give at least one objective or one requirement")


def _is_integer(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _check_counts(budget: int, n_initial: int | None, batch: int, candidates: int, high_budget: int, n_starts: int,
                  pool_size: int) -> None:
    """The integer arguments."""
    for name, v, least in (("budget", budget, 1), ("batch", batch, 1), ("candidates", candidates, 0),
                           ("high_budget", high_budget, 0), ("n_starts", n_starts, 1), ("pool_size", pool_size, 1)):
        if not _is_integer(v) or v < least:
            raise ValueError(f"{name}: an integer >= {least}")
    if n_initial is not None and not _is_integer(n_initial):
        raise ValueError("n_initial: an integer or None")
    if pool_size & (pool_size - 1):
        raise ValueError("pool_size: a power of two")


def _check_settings(cutoff: float, near_optimal: float, min_separation: float, kernel: str, high_budget: int,
                    candidates: int) -> None:
    """The real-valued settings, the kernel, and the expensive budget against the co-Kriging minimum."""
    if not (math.isfinite(cutoff) and cutoff > 0):
        raise ValueError("cutoff: a finite number > 0")
    if not (math.isfinite(near_optimal) and near_optimal > 0):
        raise ValueError("near_optimal: a finite number > 0")
    if not (math.isfinite(min_separation) and 0 <= min_separation < 1):
        raise ValueError("min_separation: in [0, 1) (largest unit-coordinate difference)")
    if kernel not in KERNELS:
        raise ValueError(f"kernel {kernel!r}: one of {KERNELS}")
    if 0 < high_budget < candidates + BRIDGE_MIN_HIGH:
        raise ValueError(f"high_budget >= candidates + {BRIDGE_MIN_HIGH} = {candidates + BRIDGE_MIN_HIGH} "
                         f"(co-Kriging needs {BRIDGE_MIN_HIGH} expensive points)")


def _initial_size(d: int, explore_budget: int, n_initial: int | None) -> int:
    n0 = n_initial if n_initial is not None else min(max(10 * d, d + 3), max(d + 3, (3 * explore_budget) // 5))
    if n0 < d + 3 or n0 > explore_budget:
        raise ValueError(f"the initial design ({n0} points) needs d + 3 = {d + 3} <= n_initial <= the exploration "
                         f"budget ({explore_budget})")
    return n0


def _explore_stage(ex: _Explorer, fid: str, n0: int, explore_budget: int, batch: int) -> int:
    """Initial design and waves until the exploration budget is spent; returns the last wave number."""
    space, seed, d = ex.space, ex.settings.seed, ex.space.dim
    ex.run(space.maximin_lhs(n0, seed), fid, 0, "initial")
    wave = 0
    while len(ex.of(fid)) < explore_budget:
        if sum(e.status == SUCCESS for e in ex.of(fid)) < d + 3:        # too many failures: more initial points
            more = space.maximin_lhs(d + 3, seed + 31 * (wave + 1))
            ex.run(more[: explore_budget - len(ex.of(fid))], fid, wave + 1, "initial")
            wave += 1
            continue
        wave += 1
        if not ex.wave(fid, wave, min(batch, explore_budget - len(ex.of(fid)))):
            break
    return wave


def _bridge_stage(ex: _Explorer, S_lo: _Surrogates, ev_lo: Sequence[ExplorationRun], n_b: int, wave: int
                  ) -> tuple[_Surrogates, dict[str, Any]]:
    """Run a diverse nested subset of the explored points expensively; co-Kriging per output."""
    st, goals, d = ex.settings, ex.goals, ex.space.dim
    _, mask = goals.nroy(S_lo, np.array([e.unit for e in ev_lo]))
    ok = np.array([e.status == SUCCESS for e in ev_lo])
    U_ok = np.array([e.unit for e in ev_lo])[ok]
    inside = mask[ok]
    pref = np.flatnonzero(inside) if inside.any() else np.arange(len(U_ok))
    start = 0
    if len(goals.objectives) == 1:
        o = goals.objectives[0]
        vals = np.array([o.sign * e.outputs[o.output] for e, k in zip(ev_lo, ok, strict=True) if k])
        start = int(np.argmin(vals[pref]))
    order = [int(pref[i]) for i in select_diverse(U_ok[pref], n_b, start)]
    order = select_diverse(U_ok, n_b, chosen=order)              # complete outside NROY if it has too few
    ex.run(U_ok[order], "high", wave + 1, "bridge")
    hi = [e for e in ex.of("high") if e.status == SUCCESS]
    if len(hi) < BRIDGE_MIN_HIGH:
        raise _Stop(f"{len(hi)} successful expensive analyses of {len(ex.of('high'))}: co-Kriging needs "
                    f"{BRIDGE_MIN_HIGH}")
    lo_ok = [e for e in ev_lo if e.status == SUCCESS]
    ex.stage("bridge", len(lo_ok) + len(hi), wave + 1)
    X_lo = np.array([e.unit for e in lo_ok])
    X_hi = np.array([e.unit for e in hi]).reshape(-1, d)
    b = np.array([[0.0, 1.0]] * d)
    cheap = {tuple(e.unit): e.outputs for e in lo_ok}            # bridge points are explored points, bit for bit
    models: dict[str, Any] = {}
    rho: dict[str, float | None] = {}
    single: list[str] = []
    for k, name in enumerate(ex.outputs):
        y_lo = np.array([e.outputs[name] for e in lo_ok])
        y_hi = [e.outputs[name] for e in hi]
        if np.ptp([cheap[tuple(h.unit)][name] for h in hi]) == 0:  # ρ not identifiable: expensive data alone
            models[name] = GaussianProcess.fit(X_hi, y_hi, b, kernel=st.kernel, n_starts=st.n_starts,
                                               seed=st.seed + 700 + 13 * k)
            rho[name] = None
            single.append(name)
            continue
        models[name] = CoKriging.fit(X_lo, y_lo, X_hi, y_hi, b, kernel=st.kernel, n_starts=st.n_starts,
                                     seed=st.seed + 700 + 13 * k)
        rho[name] = models[name].rho
    record: dict[str, Any] = {"evaluations": len(hi), "rho": rho,
                              "diagnostics": {k: m.diagnostics().as_dict() for k, m in models.items()}}
    if single:
        record["expensive_only"] = single
    return _Surrogates(models, S_lo.success), record


def explore(space: DesignSpace, evaluate: Evaluator, *, budget: int, objectives: Sequence[Objective] = (),
            requirements: Sequence[Requirement] = (), n_initial: int | None = None, batch: int = 4,
            candidates: int = 3, high_budget: int = 0, cutoff: float = DEFAULT_CUTOFF, near_optimal: float = 0.02,
            kernel: str = "matern52", seed: int = 0, n_starts: int = 6, pool_size: int = 2048,
            sensitivity: bool = True, min_separation: float = MIN_SEPARATION,
            callback: Callable[[dict[str, Any]], None] | None = None) -> ExplorationResult:
    """Run the three stages (module notes) and return the record.

    ``evaluate(points, fidelity)`` gets a list of ``{variable name: value}`` and "low" or "high" and returns one
    mapping per point: ``{"outputs": {name: value}, "status": "ok" | anything else, "source": ..., "seconds": ...,
    "note": ...}``. With ``high_budget = 0`` (one fidelity) every analysis is "high": ``budget`` covers the
    exploration and the ``candidates`` verification runs. With ``high_budget > 0`` the exploration uses ``budget``
    cheap ("low") analyses, the bridge and the verification ``high_budget`` expensive ones (at least
    ``candidates + 4``). ``callback`` gets every wave record (``result.waves``) and, before each surrogate fit, a
    notice ``{"stage": "wave" | "bridge" | "final" | "sensitivity", "evaluations": n, "wave": k}``.
    A new point is never closer than ``min_separation`` (largest unit-coordinate difference) to one already run or
    chosen: for a topology-optimisation result two nearby runs differ mostly by optimiser noise.

    Every argument is checked before the first analysis. If too few analyses succeed to fit a surrogate, the
    returned record has ``final["stopped"]`` (also :attr:`ExplorationResult.stopped`) and no surrogates."""
    objectives, requirements = tuple(objectives), tuple(requirements)
    _check_inputs(space, evaluate, objectives, requirements, budget, n_initial, batch, candidates, high_budget,
                  cutoff, near_optimal, kernel, n_starts, pool_size, min_separation)
    d = space.dim
    two = high_budget > 0
    explore_budget = budget if two else budget - candidates
    n0 = _initial_size(d, explore_budget, n_initial)
    goals = _Goals(objectives, requirements, float(cutoff))
    ex = _Explorer(space, evaluate, goals, _Settings(kernel, seed, n_starts, pool_size, float(min_separation)),
                   callback)
    fid = "low" if two else "high"
    final: dict[str, Any] = {}
    ex.result.final = final
    try:
        wave = _explore_stage(ex, fid, n0, explore_budget, batch)
        ev_lo = ex.of(fid)
        ex.stage("final", len(ev_lo), wave + 1)
        S_lo = ex.fit(ev_lo, seed + 500)
        final["exploration"] = {"fidelity": fid, "evaluations": len(ev_lo), "diagnostics": S_lo.diagnostics()}
        S_final: Any = S_lo
        if two:
            S_final, final["bridge"] = _bridge_stage(ex, S_lo, ev_lo, high_budget - candidates, wave)
            wave += 1
        pool = space.pool(max(4 * pool_size, FINAL_POOL_MIN), seed + 99991)
        region, U_c = _final_region(space, goals, S_final, ex.of("high"), near_optimal, candidates, pool)
        final["region"] = region
        final["candidates"] = ex.verify(S_final, U_c, "high", wave + 1)
        ver = [c for c in final["candidates"] if c["status"] == SUCCESS]
        if len(objectives) == 1 and ver:
            o = objectives[0]
            feas = [c for c in ver if c["meets_requirements"]]
            if feas:
                best = min(feas, key=lambda c: o.sign * c["computed"][o.output])
                final["best_verified"] = {"values": best["values"], "computed": best["computed"]}
        if sensitivity:
            ex.stage("sensitivity", len(ex.result.evaluations), wave + 1)
            final["sensitivity"] = _sensitivity(space, S_final, seed)
        ex.result.surrogates = S_final
    except _Stop as stop:
        final["stopped"] = str(stop)
    final["counts"] = {"low": ex.result.count("low"), "high": ex.result.count("high"),
                       "cache": ex.result.count(source="cache"),
                       "failed": sum(e.status != SUCCESS for e in ex.result.evaluations)}
    return ex.result
