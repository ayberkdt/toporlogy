"""Preliminary-design exploration: explore a few-parameter design space with as few analyses as possible, narrow
it to the region that can still meet the requirements, and hand a small, diverse set of verified candidates to the
final analyses.

Three stages (``docs/olcumler/kesif_onkayit.md`` §0.1):

1. **Explore** (cheap analyses, e.g. a coarse mesh). A maximin Latin hypercube of ``n_initial`` points (default
   10·d, Loeppky et al.), then waves of ``batch`` points. In every wave a Gaussian process is fitted to each output
   (:mod:`toporlogy.optimization.surrogate`), the *implausibility* of every requirement is computed and the space is
   cut to the region not ruled out yet (NROY, history matching: Craig et al. 1996, Vernon et al. 2010). New points
   are chosen inside NROY only: half by improvement (constrained log expected improvement, or expected hypervolume
   improvement for two objectives), half where it is most uncertain on which side of a requirement a design lies
   (misclassification probability), so that the NROY boundary sharpens. A batch is chosen by the Kriging believer.
2. **Bridge** (two fidelities only). A nested subset of the explored points inside NROY is run with the expensive
   analysis; a recursive co-Kriging corrects the cheap surrogate and NROY is recomputed with it.
3. **Final.** From NROY ∩ near-optimal region (P(objective ≤ best + tol) ≥ 0.5 and P(requirements met) ≥ 0.5,
   tol = ``near_optimal`` × max(|best|, standard deviation of the observed objective); if that holds for fewer than
   ``candidates`` pool points, the admissible points of lowest predicted mean, flagged ``near_optimal_relaxed``),
   ``candidates`` designs far from each other are chosen and **run**;
   predicted and computed values are compared (standardised error). Only a computed value is ever reported as a
   result.

Implausibility of a requirement lower ≤ y ≤ upper at x: I(x) = max(0, μ − upper, lower − μ) / √(sd² + δ²) with the
surrogate mean μ, standard deviation sd and the stated model discrepancy δ (output units, default 0). A design is
ruled out when max over requirements I(x) > ``cutoff`` (default 3: Pukelsheim's three-sigma rule bounds the tail of
any unimodal distribution by 4/81). NROY is therefore conservative: a design is kept until the surrogate is confident
that it fails. Fractions and boxes are estimated on a scrambled Sobol pool (standard error reported).

A failed analysis (exception or non-finite output) is kept in the record as ``status = "failed"``; it never enters
an output surrogate, but once failures exist a Gaussian process on the 0/1 success indicator gives a heuristic
probability of success (a hidden constraint; not a calibrated classifier): points where it is below 0.5 are not
chosen (unless that leaves none), and it multiplies every acquisition.

Sensitivity: Sobol indices of the surrogate means over the full space (:func:`toporlogy.optimization.uq.sobol_indices`,
reused); variables with total index below :data:`INACTIVE_TOTAL_INDEX` for every modelled output are listed as
candidates to freeze. The indices are those of the surrogate mean, not of the analysis.

Verification: ``tests/toporlogy/test_exploration.py`` (records N1-N5, C4, C6 of
``docs/olcumler/kesif_onkayit.md``).
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc

from toporlogy.optimization import acquisition as acq
from toporlogy.optimization import uq
from toporlogy.optimization.surrogate import CoKriging, GaussianProcess

__all__ = ["DesignVariable", "DesignSpace", "Requirement", "Objective", "ExplorationRun", "ExplorationResult",
           "explore", "implausibility", "select_diverse", "VARIABLE_KINDS", "FIDELITIES", "INACTIVE_TOTAL_INDEX",
           "DEFAULT_CUTOFF", "RESOLUTION", "MIN_SEPARATION"]

VARIABLE_KINDS = ("continuous", "integer")
FIDELITIES = ("low", "high")
INACTIVE_TOTAL_INDEX = 0.01
#: continuous variables take RESOLUTION + 1 values over their range
RESOLUTION = 10_000
#: two analyses closer than this (largest unit-coordinate difference) are not both chosen: no new information
MIN_SEPARATION = 0.01
DEFAULT_CUTOFF = 3.0
SUCCESS = "ok"
FAILED = "failed"


# ================================================================================================ the space
@dataclass(frozen=True)
class DesignVariable:
    """One design variable: a config path (or any name), its range, ``kind`` "continuous" or "integer" and an
    optional logarithmic scale (positive ranges only)."""

    name: str
    lower: float
    upper: float
    kind: str = "continuous"
    log: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a design variable needs a name")
        if self.kind not in VARIABLE_KINDS:
            raise ValueError(f"{self.name}: kind is one of {VARIABLE_KINDS}")
        if not (math.isfinite(self.lower) and math.isfinite(self.upper) and self.lower < self.upper):
            raise ValueError(f"{self.name}: a finite range with lower < upper")
        if self.log and self.lower <= 0:
            raise ValueError(f"{self.name}: a logarithmic scale needs lower > 0")
        if self.kind == "integer" and (self.lower != round(self.lower) or self.upper != round(self.upper)):
            raise ValueError(f"{self.name}: an integer variable needs integer bounds")

    def value(self, u: np.ndarray) -> np.ndarray:
        """Values of unit coordinates, on the variable's grid: integers; RESOLUTION steps of the range for a linear
        variable; 5 significant digits for a logarithmic one (clean values, and repeated points hit the run cache)."""
        u = np.clip(np.asarray(u, float), 0.0, 1.0)
        if self.kind == "integer":
            n = self.upper - self.lower + 1
            return np.clip(np.floor(self.lower + u * n), self.lower, self.upper)
        if self.log:
            a, b = math.log(self.lower), math.log(self.upper)
            v = np.exp(a + u * (b - a))
            e = np.floor(np.log10(v)) - 4
            return np.clip(np.round(np.round(v / 10.0**e) * 10.0**e, 12), self.lower, self.upper)
        step = (self.upper - self.lower) / RESOLUTION
        return np.round(self.lower + np.round(u * RESOLUTION) * step, 12)

    def unit(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, float)
        if self.kind == "integer":
            return (np.round(v) - self.lower + 0.5) / (self.upper - self.lower + 1)
        if self.log:
            a, b = math.log(self.lower), math.log(self.upper)
            return (np.log(v) - a) / (b - a)
        return (v - self.lower) / (self.upper - self.lower)


@dataclass(frozen=True)
class DesignSpace:
    variables: tuple[DesignVariable, ...]

    def __post_init__(self) -> None:
        vs = tuple(self.variables)
        if not vs:
            raise ValueError("at least one design variable")
        names = [v.name for v in vs]
        if len(set(names)) != len(names):
            raise ValueError(f"design variable names must be unique: {names}")
        object.__setattr__(self, "variables", vs)

    @property
    def dim(self) -> int:
        return len(self.variables)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(v.name for v in self.variables)

    def values(self, U: Any) -> np.ndarray:
        """Unit-cube points (n, d) → variable values (n, d)."""
        u = np.asarray(U, float).reshape(-1, self.dim)
        return np.column_stack([v.value(u[:, j]) for j, v in enumerate(self.variables)])

    def unit(self, V: Any) -> np.ndarray:
        x = np.asarray(V, float).reshape(-1, self.dim)
        return np.column_stack([v.unit(x[:, j]) for j, v in enumerate(self.variables)])

    def snap(self, U: Any) -> np.ndarray:
        """The representable point of each unit point (integers at the centre of their cell)."""
        return self.unit(self.values(U))

    def as_dicts(self, U: Any) -> list[dict[str, float]]:
        out = []
        for row in self.values(U):
            out.append({v.name: (int(x) if v.kind == "integer" else float(x))
                        for v, x in zip(self.variables, row, strict=True)})
        return out

    def maximin_lhs(self, n: int, seed: int = 0, tries: int = 64) -> np.ndarray:
        """Unit points (≤ n, d): the Latin hypercube with the largest smallest pairwise distance among ``tries``
        random ones, snapped; duplicates created by integer variables are removed."""
        if n < 1:
            raise ValueError("n >= 1")
        best, best_d = None, -1.0
        rng = np.random.default_rng(seed)
        for _ in range(tries):
            U = self.snap(qmc.LatinHypercube(self.dim, seed=rng).random(n))
            dmin = _min_distance(U)
            if dmin > best_d:
                best, best_d = U, dmin
        assert best is not None
        return _unique_rows(best)

    def pool(self, n: int, seed: int) -> np.ndarray:
        """Snapped scrambled-Sobol points (n a power of two)."""
        return self.snap(qmc.Sobol(self.dim, scramble=True, seed=seed).random_base2(int(math.log2(n))))


def _min_distance(U: np.ndarray) -> float:
    if len(U) < 2:
        return math.inf
    D = np.sqrt(((U[:, None, :] - U[None, :, :]) ** 2).sum(-1)) + np.eye(len(U)) * 1e9
    return float(D.min())


def _unique_rows(U: np.ndarray) -> np.ndarray:
    keep: list[int] = []
    for i in range(len(U)):
        if all(np.abs(U[i] - U[j]).max() > 1e-12 for j in keep):
            keep.append(i)
    return U[keep]


# ================================================================================================ goals
@dataclass(frozen=True)
class Requirement:
    """lower ≤ output ≤ upper (either bound may be None; both give a target band). ``discrepancy``: standard
    deviation of the model error between this analysis and the truth it stands for (output units)."""

    output: str
    lower: float | None = None
    upper: float | None = None
    discrepancy: float = 0.0

    def __post_init__(self) -> None:
        if self.lower is None and self.upper is None:
            raise ValueError(f"{self.output}: a requirement needs a lower or an upper bound")
        if self.lower is not None and self.upper is not None and not self.lower <= self.upper:
            raise ValueError(f"{self.output}: lower <= upper")
        if not (math.isfinite(self.discrepancy) and self.discrepancy >= 0):
            raise ValueError(f"{self.output}: discrepancy >= 0")

    def met(self, y: float) -> bool:
        return bool((self.lower is None or y >= self.lower) and (self.upper is None or y <= self.upper))

    def describe(self) -> str:
        if self.lower is not None and self.upper is not None:
            return f"{self.lower:g} <= {self.output} <= {self.upper:g}"
        return f"{self.output} <= {self.upper:g}" if self.upper is not None else f"{self.output} >= {self.lower:g}"


@dataclass(frozen=True)
class Objective:
    output: str
    sense: str = "min"

    def __post_init__(self) -> None:
        if self.sense not in ("min", "max"):
            raise ValueError(f"{self.output}: sense is 'min' or 'max'")

    @property
    def sign(self) -> float:
        return 1.0 if self.sense == "min" else -1.0


def implausibility(mu: Mapping[str, np.ndarray], sd: Mapping[str, np.ndarray],
                   requirements: Sequence[Requirement]) -> np.ndarray:
    """max over requirements of max(0, μ − upper, lower − μ) / √(sd² + δ²) (module notes)."""
    if not requirements:
        raise ValueError("no requirements")
    out = None
    for r in requirements:
        m, s = np.asarray(mu[r.output], float), np.asarray(sd[r.output], float)
        excess = np.zeros_like(m)
        if r.upper is not None:
            excess = np.maximum(excess, m - r.upper)
        if r.lower is not None:
            excess = np.maximum(excess, r.lower - m)
        den = np.sqrt(s * s + r.discrepancy**2)
        with np.errstate(divide="ignore", invalid="ignore"):
            imp = np.where(den > 0, excess / np.where(den > 0, den, 1.0), np.where(excess > 0, np.inf, 0.0))
        out = imp if out is None else np.maximum(out, imp)
    assert out is not None
    return out


def _log_pof(mu: Mapping[str, np.ndarray], sd: Mapping[str, np.ndarray], requirements: Sequence[Requirement]
             ) -> np.ndarray:
    """Σ log P(requirement met) with the discrepancy added to the predictive variance."""
    cols_m, cols_s, ups = [], [], []
    for r in requirements:
        s = np.sqrt(np.asarray(sd[r.output]) ** 2 + r.discrepancy**2)
        if r.upper is not None:
            cols_m.append(np.asarray(mu[r.output]))
            cols_s.append(s)
            ups.append(r.upper)
        if r.lower is not None:
            cols_m.append(-np.asarray(mu[r.output]))
            cols_s.append(s)
            ups.append(-r.lower)
    return acq.log_probability_of_feasibility(np.column_stack(cols_m), np.column_stack(cols_s), ups)


def _misclassification(mu: Mapping[str, np.ndarray], sd: Mapping[str, np.ndarray],
                       requirements: Sequence[Requirement]) -> np.ndarray:
    """max over requirement bounds of min(P(met), P(not met)): large where the side of a bound is uncertain."""
    out = None
    for r in requirements:
        s = np.maximum(np.sqrt(np.asarray(sd[r.output]) ** 2 + r.discrepancy**2), 1e-300)
        m = np.asarray(mu[r.output])
        for bound in (r.upper, r.lower):
            if bound is None:
                continue
            p = ndtr((bound - m) / s)
            v = np.minimum(p, 1 - p)
            out = v if out is None else np.maximum(out, v)
    assert out is not None
    return out


def _extend_diverse(U: np.ndarray, chosen: list[int], k: int) -> list[int]:
    """Add points of U farthest from those already chosen until there are k (or U is exhausted)."""
    out = list(chosen)
    while len(out) < min(k, len(U)):
        dist = np.sqrt(((U[:, None, :] - U[out][None, :, :]) ** 2).sum(-1)).min(1) if out else np.ones(len(U))
        dist[out] = -1.0
        out.append(int(np.argmax(dist)))
    return out


def select_diverse(U: np.ndarray, k: int, first: int | None = None) -> list[int]:
    """Greedy maximin: start at ``first`` (default 0) and add the point farthest from those chosen."""
    if len(U) == 0 or k < 1:
        return []
    chosen = [0 if first is None else int(first)]
    dist = np.sqrt(((U - U[chosen[0]]) ** 2).sum(1))
    while len(chosen) < min(k, len(U)):
        j = int(np.argmax(dist))
        if dist[j] <= 1e-12:
            break
        chosen.append(j)
        dist = np.minimum(dist, np.sqrt(((U - U[j]) ** 2).sum(1)))
    return chosen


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
        return {"values": self.values, "fidelity": self.fidelity, "outputs": self.outputs, "status": self.status,
                "wave": self.wave, "role": self.role, "source": self.source, "seconds": self.seconds,
                "note": self.note}


@dataclass
class ExplorationResult:
    space: DesignSpace
    objectives: tuple[Objective, ...]
    requirements: tuple[Requirement, ...]
    evaluations: list[ExplorationRun] = field(default_factory=list)
    waves: list[dict[str, Any]] = field(default_factory=list)
    final: dict[str, Any] = field(default_factory=dict)

    surrogates: Any = None              # the final surrogates (not serialised)
    cutoff: float = DEFAULT_CUTOFF

    def predict(self, values: Any) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Final-surrogate means and standard deviations at variable values (n, d): approximations, not results."""
        if self.surrogates is None:
            raise RuntimeError("no surrogate in this record (rebuilt from JSON?)")
        mu, sd = self.surrogates.predict(self.space.unit(values))
        return mu, sd

    def implausibility(self, values: Any) -> np.ndarray:
        if not self.requirements:
            raise ValueError("no requirements")
        mu, sd = self.predict(values)
        return implausibility(mu, sd, self.requirements)

    def count(self, fidelity: str | None = None, source: str | None = None) -> int:
        return sum(1 for e in self.evaluations if (fidelity is None or e.fidelity == fidelity)
                   and (source is None or e.source == source))

    def as_dict(self) -> dict[str, Any]:
        return {"variables": [vars(v) for v in self.space.variables],
                "objectives": [vars(o) for o in self.objectives],
                "requirements": [vars(r) for r in self.requirements],
                "evaluations": [e.as_dict() for e in self.evaluations], "waves": self.waves, "final": self.final}

    def to_json(self) -> str:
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


# ================================================================================================ the driver
Evaluator = Callable[[list[dict[str, float]], str], Sequence[Mapping[str, Any]]]


class _Surrogates:
    """One surrogate per output (GP on unit coordinates, or co-Kriging) plus the optional success model."""

    def __init__(self, models: dict[str, Any], success: GaussianProcess | None) -> None:
        self.models, self.success = models, success

    def predict(self, U: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        mu, sd = {}, {}
        for k, m in self.models.items():
            mu[k], sd[k] = m.predict(U)
        return mu, sd

    def log_success(self, U: np.ndarray) -> np.ndarray:
        if self.success is None:
            return np.zeros(len(U))
        m, s = self.success.predict(U)
        from scipy.special import log_ndtr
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


def _fit_models(ev: Sequence[ExplorationRun], names: Sequence[str], d: int, kernel: str, seed: int, n_starts: int
                ) -> _Surrogates:
    ok = [e for e in ev if e.status == SUCCESS]
    bounds = np.array([[0.0, 1.0]] * d)
    U = np.array([e.unit for e in ok]).reshape(-1, d)
    models = {}
    for k, name in enumerate(names):
        y = np.array([e.outputs[name] for e in ok], float)
        models[name] = GaussianProcess.fit(U, y, bounds, kernel=kernel, n_starts=n_starts, seed=seed + 17 * k)
    success = None
    if any(e.status != SUCCESS for e in ev):
        Ua = np.array([e.unit for e in ev]).reshape(-1, d)
        ind = np.array([1.0 if e.status == SUCCESS else 0.0 for e in ev])
        success = GaussianProcess.fit(Ua, ind, bounds, kernel=kernel, n_starts=max(2, n_starts // 2), seed=seed + 7)
    return _Surrogates(models, success)


def _box(space: DesignSpace, U: np.ndarray) -> dict[str, list[float]]:
    if len(U) == 0:
        return {}
    V = space.values(U)
    return {n: [float(V[:, j].min()), float(V[:, j].max())] for j, n in enumerate(space.names)}


def _range_edges(space: DesignSpace, U: np.ndarray, margin: float = MIN_SEPARATION) -> list[list[str]]:
    """Variables whose near-optimal points reach a given limit while spanning less than half of the range.

    Such a region is cut by the range, not by the analysis: the best design may lie beyond the limit.
    """
    if len(U) == 0:
        return []
    lo, hi = U.min(0), U.max(0)
    edges = []
    for j, n in enumerate(space.names):
        if hi[j] - lo[j] >= 0.5:
            continue
        if lo[j] <= margin:
            edges.append([n, "lower"])
        if hi[j] >= 1 - margin:
            edges.append([n, "upper"])
    return edges


def _box_share(space: DesignSpace, U: np.ndarray) -> float:
    """Product over variables of the unit-coordinate extent of the points (1 = nothing narrowed)."""
    if len(U) == 0:
        return 0.0
    return float(np.prod(U.max(0) - U.min(0) + 1e-300))


class _Explorer:
    def __init__(self, space: DesignSpace, evaluate: Evaluator, objectives: tuple[Objective, ...],
                 requirements: tuple[Requirement, ...], cutoff: float, kernel: str, seed: int, n_starts: int,
                 pool_size: int, callback: Callable[[dict[str, Any]], None] | None,
                 min_separation: float = MIN_SEPARATION) -> None:
        self.min_separation = float(min_separation)
        self.space, self.evaluate_fn = space, evaluate
        self.objectives, self.requirements = objectives, requirements
        self.cutoff, self.kernel, self.seed, self.n_starts = cutoff, kernel, seed, n_starts
        self.pool_size, self.callback = pool_size, callback
        self.result = ExplorationResult(space, objectives, requirements)
        self.outputs = list(dict.fromkeys([o.output for o in objectives] + [r.output for r in requirements]))

    # ---------------------------------------------------------------------------------------------- running
    def run(self, U: np.ndarray, fidelity: str, wave: int, role: str) -> list[ExplorationRun]:
        if len(U) == 0:
            return []
        pts = self.space.as_dicts(U)
        outs = list(self.evaluate_fn(pts, fidelity))
        if len(outs) != len(pts):
            raise RuntimeError(f"the evaluator returned {len(outs)} outcomes for {len(pts)} points")
        new = []
        for u, p, o in zip(U, pts, outs, strict=True):
            vals = {k: float(v) for k, v in dict(o.get("outputs", {})).items() if v is not None}
            status = str(o.get("status", SUCCESS))
            missing = [n for n in self.outputs if n not in vals or not math.isfinite(vals[n])]
            if status == SUCCESS and missing:
                status = FAILED
                note = f"missing or non-finite output(s): {', '.join(missing)}"
            else:
                note = str(o.get("note", ""))
            e = ExplorationRun(np.asarray(u, float), p, fidelity, vals, status, wave, role,
                           str(o.get("source", "run")), float(o.get("seconds", 0.0)), note)
            new.append(e)
        self.result.evaluations.extend(new)
        return new

    def of(self, fidelity: str) -> list[ExplorationRun]:
        return [e for e in self.result.evaluations if e.fidelity == fidelity]

    # ---------------------------------------------------------------------------------------------- scores
    def _signed(self, mu: dict[str, np.ndarray]) -> list[np.ndarray]:
        return [o.sign * mu[o.output] for o in self.objectives]

    def best_feasible(self, ev: Sequence[ExplorationRun]) -> float | None:
        """Best signed observed value of the (single) objective among successful runs meeting every requirement."""
        if len(self.objectives) != 1:
            return None
        o = self.objectives[0]
        vals = [o.sign * e.outputs[o.output] for e in ev if e.status == SUCCESS
                and all(r.met(e.outputs[r.output]) for r in self.requirements)]
        return min(vals) if vals else None

    def observed_front(self, ev: Sequence[ExplorationRun]) -> np.ndarray:
        F = [[o.sign * e.outputs[o.output] for o in self.objectives] for e in ev if e.status == SUCCESS
             and all(r.met(e.outputs[r.output]) for r in self.requirements)]
        return np.array(F, float).reshape(-1, 2)

    def improvement_score(self, S: _Surrogates, U: np.ndarray, ev: Sequence[ExplorationRun], ref: np.ndarray | None
                          ) -> np.ndarray:
        mu, sd = S.predict(U)
        lpof = _log_pof(mu, sd, self.requirements) if self.requirements else np.zeros(len(U))
        if len(self.objectives) == 1:
            o = self.objectives[0]
            best = self.best_feasible(ev)
            if best is None:
                score = lpof if self.requirements else acq.log_expected_improvement(
                    o.sign * mu[o.output], sd[o.output], min(o.sign * e.outputs[o.output] for e in ev
                                                            if e.status == SUCCESS))
            else:
                score = acq.log_expected_improvement(o.sign * mu[o.output], sd[o.output], best) + lpof
        else:
            M = np.column_stack(self._signed(mu))
            Sd = np.column_stack([sd[o.output] for o in self.objectives])
            front = self.observed_front(ev)
            assert ref is not None
            ehvi = acq.expected_hypervolume_improvement(M, Sd, front, ref, n=256, seed=self.seed)
            score = np.log(np.maximum(ehvi, 1e-300)) + lpof
        return score + S.log_success(U)

    def uncertainty_score(self, S: _Surrogates, U: np.ndarray) -> np.ndarray:
        mu, sd = S.predict(U)
        if self.requirements:
            base = np.log(np.maximum(_misclassification(mu, sd, self.requirements), 1e-300))
        else:
            base = np.log(np.maximum(sum(sd[n] / max(S.models[n].y_std, 1e-300) for n in S.models), 1e-300))
        return base + S.log_success(U)

    # ---------------------------------------------------------------------------------------------- regions
    def nroy(self, S: Any, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(implausibility, NROY mask) on the points; without requirements everything is NROY."""
        if not self.requirements:
            return np.zeros(len(U)), np.ones(len(U), bool)
        mu, sd = S.predict(U)
        imp = implausibility(mu, sd, self.requirements)
        return imp, imp <= self.cutoff

    def ref_point(self, ev: Sequence[ExplorationRun]) -> np.ndarray | None:
        if len(self.objectives) != 2:
            return None
        F = np.array([[o.sign * e.outputs[o.output] for o in self.objectives] for e in ev if e.status == SUCCESS])
        span = F.max(0) - F.min(0)
        return F.max(0) + 0.1 * np.where(span > 0, span, 1.0)

    # ---------------------------------------------------------------------------------------------- one wave
    def wave(self, fidelity: str, wave: int, q: int) -> bool:
        """Fit, narrow, choose and run q points. False when the requirements look unreachable twice in a row or no
        new point can be chosen (every candidate already run)."""
        ev = self.of(fidelity)
        self.stage("wave", len(ev), wave)
        S = _fit_models(ev, self.outputs, self.space.dim, self.kernel, self.seed + wave, self.n_starts)
        pool = self.space.pool(self.pool_size, self.seed + 1000 + wave)
        imp, mask = self.nroy(S, pool)
        frac = float(mask.mean())
        info: dict[str, Any] = {"wave": wave, "fidelity": fidelity, "n_ok": sum(e.status == SUCCESS for e in ev),
                                "n_failed": sum(e.status != SUCCESS for e in ev),
                                "nroy_fraction": frac, "nroy_se": math.sqrt(frac * (1 - frac) / len(pool)),
                                "nroy_box": _box(self.space, pool[mask]),
                                "diagnostics": {k: m.diagnostics().as_dict() for k, m in S.models.items()}}
        best = self.best_feasible(ev)
        info["best_feasible_observed"] = None if best is None else self.objectives[0].sign * best
        if not mask.any():
            j = int(np.argmin(imp))
            info["reachable"] = False
            info["min_implausibility"] = float(imp[j])
            stop = bool(self.result.waves and self.result.waves[-1].get("reachable") is False)
            info["chosen"] = 0 if stop else 1
            self._report(info)
            if stop:
                return False
            self.run(pool[j:j + 1], fidelity, wave, "probe")      # test the surrogate where it is least sure it fails
            return True
        info["reachable"] = True
        cand = pool[mask]
        if S.success is not None:                # a hidden constraint: no new run where failure is more likely
            likely = S.log_success(cand) >= math.log(0.5)
            info["success_cut"] = float(1.0 - likely.mean())
            if likely.any():
                cand = cand[likely]
        U_done = np.array([e.unit for e in ev]).reshape(-1, self.space.dim)
        q_opt = (q + 1) // 2 if self.objectives else 0
        picks: list[np.ndarray] = []
        roles: list[str] = []
        Sb = S
        ref = self.ref_point(ev)
        for k in range(q):
            role = "improve" if k < q_opt else "narrow"
            score = (self.improvement_score(Sb, cand, ev, ref) if role == "improve"
                     else self.uncertainty_score(Sb, cand))
            taken = np.vstack([U_done, *picks]) if (len(U_done) or picks) else np.zeros((0, self.space.dim))
            if len(taken):
                near = np.abs(cand[:, None, :] - taken[None, :, :]).max(-1).min(1) < self.min_separation
                score = np.where(near, -np.inf, score)
            if not np.isfinite(score).any():
                break
            j = int(np.argmax(score))
            u = self._refine(Sb, cand[j], float(score[j]), role, ev, ref, taken)
            picks.append(u)
            roles.append(role)
            Sb = Sb.believe(u)
        info["chosen"] = len(picks)
        info["roles"] = roles
        self._report(info)
        for u, role in zip(picks, roles, strict=True):
            self.run(u[None, :], fidelity, wave, role)
        return bool(picks)

    def _refine(self, S: _Surrogates, u0: np.ndarray, s0: float, role: str, ev: Sequence[ExplorationRun],
                ref: np.ndarray | None, taken: np.ndarray) -> np.ndarray:
        """Local cloud search around the best pool point (derivative free; keeps snapping and the NROY cut)."""
        rng = np.random.default_rng(self.seed + len(ev))
        cloud = self.space.snap(np.clip(u0 + rng.normal(0.0, 0.03, (128, self.space.dim)), 0.0, 1.0))
        _, mask = self.nroy(S, cloud)
        if len(taken):
            mask &= np.abs(cloud[:, None, :] - taken[None, :, :]).max(-1).min(1) >= self.min_separation
        cloud = cloud[mask]
        if len(cloud) == 0:
            return u0
        score = (self.improvement_score(S, cloud, ev, ref) if role == "improve" else self.uncertainty_score(S, cloud))
        j = int(np.argmax(score))
        return cloud[j] if score[j] > s0 else u0

    def stage(self, name: str, evaluations: int, wave: int) -> None:
        """Tell the callback that a surrogate fit starts (it takes seconds); not stored in the record."""
        if self.callback is not None:
            self.callback({"stage": name, "evaluations": evaluations, "wave": wave})

    def _report(self, info: dict[str, Any]) -> None:
        self.result.waves.append(info)
        if self.callback is not None:
            self.callback(info)

    # ---------------------------------------------------------------------------------------------- final
    def final_region(self, S: Any, ev: Sequence[ExplorationRun], near_optimal: float, k: int
                     ) -> tuple[dict[str, Any], np.ndarray]:
        pool = self.space.pool(max(4 * self.pool_size, 4096), self.seed + 99991)
        imp, mask = self.nroy(S, pool)
        mu, sd = S.predict(pool)
        frac = float(mask.mean())
        region: dict[str, Any] = {"nroy_fraction": frac, "nroy_se": math.sqrt(frac * (1 - frac) / len(pool)),
                                  "nroy_box": _box(self.space, pool[mask]),
                                  "nroy_box_share": _box_share(self.space, pool[mask]),
                                  "reachable": bool(mask.any())}
        if not mask.any():
            region["min_implausibility"] = float(imp.min())
            return region, np.zeros((0, self.space.dim))
        good = mask.copy()
        if self.requirements:
            good &= _log_pof(mu, sd, self.requirements) >= math.log(0.5)
        if len(self.objectives) == 1:
            o = self.objectives[0]
            m = o.sign * mu[o.output]
            best = self.best_feasible(ev)
            if best is None:
                best = float(np.min(np.where(good if good.any() else mask, m, np.inf)))
            obs = np.array([o.sign * e.outputs[o.output] for e in ev if e.status == SUCCESS])
            tol = near_optimal * max(abs(best), float(obs.std()) if len(obs) > 1 else 0.0, 1e-12)
            p_good = ndtr((best + tol - m) / np.maximum(sd[o.output], 1e-300))
            region["near_optimal_threshold"] = o.sign * (best + tol)
            admissible = good.copy()
            good &= p_good >= 0.5
            if good.sum() < k and admissible.any():          # too few: the k admissible points of lowest mean
                region["near_optimal_relaxed"] = True
                idx = np.flatnonzero(admissible)
                good = np.zeros(len(pool), bool)
                good[idx[np.argsort(m[idx])[:k]]] = True
            order_key = np.where(good, m, np.inf)
            first = int(np.argmin(order_key)) if good.any() else None
        elif len(self.objectives) == 2:
            M = np.column_stack(self._signed(mu))
            idx = np.flatnonzero(good)
            if len(idx):
                nd = np.zeros(len(pool), bool)
                F = M[idx]
                order = np.lexsort((F[:, 1], F[:, 0]))
                best2 = math.inf
                for i in order:
                    if F[i, 1] < best2:
                        nd[idx[i]] = True
                        best2 = F[i, 1]
                good &= nd
            first = int(np.flatnonzero(good)[0]) if good.any() else None
        else:
            first = None
        region["near_optimal_fraction"] = float(good.mean())
        region["near_optimal_box"] = _box(self.space, pool[good])
        region["at_range_edge"] = _range_edges(self.space, pool[good])
        if not good.any():
            return region, np.zeros((0, self.space.dim))
        P = pool[good]
        sel = select_diverse(P, k, None if first is None else int(np.flatnonzero(np.flatnonzero(good) == first)[0]))
        return region, P[sel]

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
                z = {n: (e.outputs[n] - pred[n]["mean"]) / pred[n]["sd"] if pred[n]["sd"] > 0 else math.inf
                     for n in pred}
                row["standardised_error"] = z
                row["surrogate_miss"] = [n for n, v in z.items() if abs(v) > 3]
                row["meets_requirements"] = all(r.met(e.outputs[r.output]) for r in self.requirements)
            rows.append(row)
        return rows

    def sensitivity(self, S: Any, n_base: int = 512) -> dict[str, Any]:
        names = self.space.names
        space = uq.ParameterSpace(tuple(uq.Parameter.uniform(f"u{j}", 0.0, 1.0) for j in range(len(names))))
        out: dict[str, Any] = {}
        for k, m in S.models.items():
            def model(p: dict[str, float], m: Any = m) -> float:
                return float(m.predict(np.array([[p[f"u{j}"] for j in range(len(names))]]))[0][0])
            try:
                si = uq.sobol_indices(model, space, n_base, seed=self.seed)
            except ValueError as e:                     # constant surrogate mean: indices undefined
                out[k] = {"error": str(e)}
                continue
            out[k] = {"first": dict(zip(names, map(float, si.first), strict=True)),
                      "total": dict(zip(names, map(float, si.total), strict=True))}
        totals = [v["total"] for v in out.values() if "total" in v]
        inactive = [n for n in names if totals and all(t[n] < INACTIVE_TOTAL_INDEX for t in totals)]
        return {"indices": out, "inactive": inactive, "note": "Sobol indices of the surrogate means, not of the "
                "analysis"}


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
    chosen: for a topology-optimisation result two nearby runs differ mostly by optimiser noise."""
    objectives, requirements = tuple(objectives), tuple(requirements)
    if len(objectives) > 2:
        raise ValueError("at most two objectives")
    if not objectives and not requirements:
        raise ValueError("give at least one objective or one requirement")
    if batch < 1 or candidates < 0 or budget < 1 or not cutoff > 0 or pool_size & (pool_size - 1):
        raise ValueError("batch >= 1, candidates >= 0, budget >= 1, cutoff > 0, pool_size a power of two")
    d = space.dim
    two = high_budget > 0
    if two and high_budget < candidates + 4:
        raise ValueError(f"high_budget >= candidates + 4 = {candidates + 4} (co-Kriging needs 4 expensive points)")
    explore_budget = budget if two else budget - candidates
    n0 = n_initial if n_initial is not None else min(max(10 * d, d + 3), max(d + 3, (3 * explore_budget) // 5))
    if n0 < d + 3 or n0 > explore_budget:
        raise ValueError(f"the initial design ({n0} points) needs d + 3 = {d + 3} <= n_initial <= the exploration "
                         f"budget ({explore_budget})")
    ex = _Explorer(space, evaluate, objectives, requirements, cutoff, kernel, seed, n_starts, pool_size, callback,
                   min_separation)
    fid = "low" if two else "high"

    # 1. explore
    U0 = space.maximin_lhs(n0, seed)
    ex.run(U0, fid, 0, "initial")
    wave = 0
    while len(ex.of(fid)) < explore_budget:
        if sum(e.status == SUCCESS for e in ex.of(fid)) < d + 3:
            more = space.maximin_lhs(d + 3, seed + 31 * (wave + 1))
            ex.run(more[: explore_budget - len(ex.of(fid))], fid, wave + 1, "initial")
            wave += 1
            continue
        wave += 1
        q = min(batch, explore_budget - len(ex.of(fid)))
        if not ex.wave(fid, wave, q):
            break

    # 2. bridge (two fidelities) and the final surrogates
    ev_lo = ex.of(fid)
    ex.stage("final", len(ev_lo), wave + 1)
    S_lo = _fit_models(ev_lo, ex.outputs, d, kernel, seed + 500, n_starts)
    final: dict[str, Any] = {"exploration": {"fidelity": fid, "evaluations": len(ev_lo),
                                             "diagnostics": {k: m.diagnostics().as_dict()
                                                             for k, m in S_lo.models.items()}}}
    S_final: Any = S_lo
    if two:
        _, mask = ex.nroy(S_lo, np.array([e.unit for e in ev_lo]))
        ok = np.array([e.status == SUCCESS for e in ev_lo])
        U_ok = np.array([e.unit for e in ev_lo])[ok]
        inside = mask[ok]
        n_b = high_budget - candidates
        pref = np.flatnonzero(inside) if inside.any() else np.arange(len(U_ok))
        start = 0
        if len(objectives) == 1:
            o = objectives[0]
            vals = np.array([o.sign * e.outputs[o.output] for e, k in zip(ev_lo, ok, strict=True) if k])
            start = int(np.argmin(vals[pref]))
        order = [int(pref[i]) for i in select_diverse(U_ok[pref], n_b, start)]
        order = _extend_diverse(U_ok, order, n_b)
        ex.run(U_ok[order], "high", wave + 1, "bridge")
        hi = [e for e in ex.of("high") if e.status == SUCCESS]
        models = {}
        lo_ok = [e for e in ev_lo if e.status == SUCCESS]
        ex.stage("bridge", len(lo_ok) + len(hi), wave + 1)
        X_lo = np.array([e.unit for e in lo_ok])
        X_hi = np.array([e.unit for e in hi]).reshape(-1, d)
        b = np.array([[0.0, 1.0]] * d)
        for k, name in enumerate(ex.outputs):
            models[name] = CoKriging.fit(X_lo, [e.outputs[name] for e in lo_ok], X_hi,
                                         [e.outputs[name] for e in hi], b, kernel=kernel, n_starts=n_starts,
                                         seed=seed + 700 + 13 * k)
        S_final = _Surrogates(models, S_lo.success)
        final["bridge"] = {"evaluations": len(hi), "rho": {k: m.rho for k, m in models.items()},
                           "diagnostics": {k: m.diagnostics().as_dict() for k, m in models.items()}}
        wave += 1

    # 3. final region, candidates, verification
    region, U_c = ex.final_region(S_final, ex.of("high"), near_optimal, candidates)
    final["region"] = region
    final["candidates"] = ex.verify(S_final, U_c, "high", wave + 1)
    ver = [c for c in final["candidates"] if c["status"] == SUCCESS]
    if objectives and len(objectives) == 1 and ver:
        o = objectives[0]
        feas = [c for c in ver if c["meets_requirements"]]
        if feas:
            best = min(feas, key=lambda c: o.sign * c["computed"][o.output])
            final["best_verified"] = {"values": best["values"], "computed": best["computed"]}
    if sensitivity:
        ex.stage("sensitivity", len(ex.result.evaluations), wave + 1)
        final["sensitivity"] = ex.sensitivity(S_final)
    final["counts"] = {"low": ex.result.count("low"), "high": ex.result.count("high"),
                       "cache": ex.result.count(source="cache"),
                       "failed": sum(e.status != SUCCESS for e in ex.result.evaluations)}
    ex.result.final = final
    ex.result.surrogates = S_final
    ex.result.cutoff = cutoff
    return ex.result
