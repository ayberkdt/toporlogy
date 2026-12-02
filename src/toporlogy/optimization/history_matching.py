"""Requirements on outputs and the region of a design space that can still meet them (history matching).

A :class:`Requirement` states lower ≤ output ≤ upper (either bound may be absent) with a model discrepancy δ: the
standard deviation of the error between this analysis and the truth it stands for (output units).

Given surrogate means μ and standard deviations sd, the *implausibility* of a requirement at x is

    I(x) = max(0, μ − upper, lower − μ) / √(sd² + δ²),

the standardised distance of the prediction from the acceptable band; a design is ruled out when the largest I
over the requirements exceeds a cutoff, and the rest is the region "not ruled out yet" (NROY). This is the
history-matching construction of [Craig1996] and [Vernon2010] for one output at a time (no multivariate
implausibility). The default cutoff 3 follows the three-sigma rule: for any unimodal distribution the probability of
lying more than 3 standard deviations from the mean is at most 4/81 ≈ 0.05 ([Pukelsheim1994]; the paper was not read
and its Crossref record has no abstract, so the bound is marked [H], unverified, in the bibliography). NROY is
therefore conservative: a design is kept until the surrogate is confident that it fails.

:func:`log_probability_met` is Σ log P(requirement met) for independent Gaussian predictions with δ² added to the
variance; :func:`misclassification_probability` is the largest min(P(met), P(not met)) over the bounds, large where
the side of a bound is uncertain. It is evaluated as Φ(−|z|), z = (bound − μ)/s, which equals min(Φ(z), 1 − Φ(z))
without the cancellation of 1 − Φ(z) in the tail; :func:`log_misclassification_probability` is its logarithm through
log Φ, finite and ordered for every finite |z| (the narrowing score of the driver uses it). :func:`region_box`,
:func:`box_share` and :func:`range_edges` summarise a set of unit points (a region estimated on a pool).

Verification: ``tests/toporlogy/test_history_matching.py`` (records N5, H7, F3 of the pre-registrations
``docs/olcumler/kesif_onkayit.md`` and ``kesif_saglamlik_onkayit.md``). Sources: ``docs/olcumler/kesif_kaynakca.md``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import log_ndtr, ndtr

from toporlogy.optimization import acquisition as acq
from toporlogy.optimization.design_space import MIN_SEPARATION, DesignSpace

__all__ = ["Requirement", "implausibility", "log_probability_met", "misclassification_probability",
           "log_misclassification_probability", "region_box", "box_share", "range_edges", "DEFAULT_CUTOFF",
           "EDGE_SPAN"]

DEFAULT_CUTOFF = 3.0
#: a region spanning at least this share of a variable's range is not "cut by the range" at its edge
EDGE_SPAN = 0.5
#: floor of the total standard deviation in the misclassification probability
TINY_SD = 1e-300


@dataclass(frozen=True)
class Requirement:
    """lower ≤ output ≤ upper (either bound may be None; both give a target band). ``discrepancy``: standard
    deviation of the model error between this analysis and the truth it stands for (output units)."""

    output: str
    lower: float | None = None
    upper: float | None = None
    discrepancy: float = 0.0

    def __post_init__(self) -> None:
        """Refuse invalid fields: ValueError at the first one."""
        if not isinstance(self.output, str) or not self.output:
            raise ValueError("a requirement needs an output name")
        if self.lower is None and self.upper is None:
            raise ValueError(f"{self.output}: a requirement needs a lower or an upper bound")
        for b in (self.lower, self.upper):
            if b is not None and not math.isfinite(b):
                raise ValueError(f"{self.output}: bounds must be finite")
        if self.lower is not None and self.upper is not None and not self.lower <= self.upper:
            raise ValueError(f"{self.output}: lower <= upper")
        if not (math.isfinite(self.discrepancy) and self.discrepancy >= 0):
            raise ValueError(f"{self.output}: discrepancy >= 0")

    def met(self, y: float) -> bool:
        """Whether the value y lies within the bounds (bounds included; δ is not used here)."""
        return bool((self.lower is None or y >= self.lower) and (self.upper is None or y <= self.upper))

    def describe(self) -> str:
        """The requirement as text, e.g. ``0.2 <= volume <= 0.4``."""
        if self.lower is not None and self.upper is not None:
            return f"{self.lower:g} <= {self.output} <= {self.upper:g}"
        if self.upper is not None:
            return f"{self.output} <= {self.upper:g}"
        return f"{self.output} >= {self.lower:g}"

    def bounds(self) -> list[tuple[float, float]]:
        """Each bound as (sign, limit) of the form sign · y ≤ limit."""
        out = []
        if self.upper is not None:
            out.append((1.0, self.upper))
        if self.lower is not None:
            out.append((-1.0, -self.lower))
        return out


def _prediction(mu: Mapping[str, Any], sd: Mapping[str, Any], r: Requirement) -> tuple[np.ndarray, np.ndarray]:
    """Mean and total standard deviation √(sd² + δ²) of a requirement's output."""
    if r.output not in mu or r.output not in sd:
        raise ValueError(f"no prediction for the output {r.output!r} of a requirement")
    m, s = np.asarray(mu[r.output], float), np.asarray(sd[r.output], float)
    if m.shape != s.shape or not (np.isfinite(m).all() and np.isfinite(s).all()) or (s < 0).any():
        raise ValueError(f"{r.output}: finite means and non-negative finite standard deviations of one shape")
    return m, np.sqrt(s * s + r.discrepancy**2)


def _requirements(requirements: Sequence[Requirement]) -> Sequence[Requirement]:
    if not requirements:
        raise ValueError("no requirements")
    return requirements


def implausibility(mu: Mapping[str, Any], sd: Mapping[str, Any], requirements: Sequence[Requirement]
                   ) -> np.ndarray:
    """max over requirements of max(0, μ − upper, lower − μ) / √(sd² + δ²) (module notes); a positive excess with a
    zero total standard deviation is infinitely implausible, a zero excess never."""
    out: np.ndarray | None = None
    for r in _requirements(requirements):
        m, s = _prediction(mu, sd, r)
        excess = np.zeros_like(m)
        for sign, limit in r.bounds():
            excess = np.maximum(excess, sign * m - limit)
        with np.errstate(divide="ignore", invalid="ignore"):
            imp = np.where(s > 0, excess / np.where(s > 0, s, 1.0), np.where(excess > 0, np.inf, 0.0))
        out = imp if out is None else np.maximum(out, imp)
    return out  # type: ignore[return-value]


def log_probability_met(mu: Mapping[str, Any], sd: Mapping[str, Any], requirements: Sequence[Requirement]
                        ) -> np.ndarray:
    """Σ over requirement bounds of log P(bound met), the predictions independent Gaussians with δ² added."""
    cols_m, cols_s, limits = [], [], []
    for r in _requirements(requirements):
        m, s = _prediction(mu, sd, r)
        for sign, limit in r.bounds():
            cols_m.append(sign * m)
            cols_s.append(s)
            limits.append(limit)
    return acq.log_probability_of_feasibility(np.column_stack(cols_m), np.column_stack(cols_s), limits)


def _side_distances(mu: Mapping[str, Any], sd: Mapping[str, Any], requirements: Sequence[Requirement]
                    ) -> np.ndarray:
    """|bound − μ| / s for every requirement bound (rows) and point (columns), s floored at :data:`TINY_SD`."""
    rows = []
    for r in _requirements(requirements):
        m, s = _prediction(mu, sd, r)
        s = np.maximum(s, TINY_SD)
        rows += [np.abs(bound - m) / s for bound in (r.upper, r.lower) if bound is not None]
    return np.array(rows)


def misclassification_probability(mu: Mapping[str, Any], sd: Mapping[str, Any],
                                  requirements: Sequence[Requirement]) -> np.ndarray:
    """max over requirement bounds of min(P(Y ≤ bound), P(Y > bound)) = Φ(−|z|) (module notes)."""
    return ndtr(-_side_distances(mu, sd, requirements).min(axis=0))


def log_misclassification_probability(mu: Mapping[str, Any], sd: Mapping[str, Any],
                                      requirements: Sequence[Requirement]) -> np.ndarray:
    """log of :func:`misclassification_probability` through log Φ: no underflow for any finite |z|."""
    return log_ndtr(-_side_distances(mu, sd, requirements).min(axis=0))


def region_box(space: DesignSpace, U: np.ndarray) -> dict[str, list[float]]:
    """Smallest and largest value of every variable over the unit points U ({} for no point)."""
    if len(U) == 0:
        return {}
    V = space.values(U)
    return {n: [float(V[:, j].min()), float(V[:, j].max())] for j, n in enumerate(space.names)}


def box_share(U: np.ndarray) -> float:
    """Product over variables of the unit-coordinate extent of the points (1 = nothing narrowed, 0 = no point)."""
    if len(U) == 0:
        return 0.0
    return float(np.prod(U.max(0) - U.min(0)))


def range_edges(space: DesignSpace, U: np.ndarray, margin: float = MIN_SEPARATION) -> list[list[str]]:
    """``[name, "lower" | "upper"]`` for every variable whose points reach a given limit (within ``margin`` in unit
    coordinates) while spanning less than :data:`EDGE_SPAN` of the range: such a region is cut by the range, not by
    the analysis, and the best design may lie beyond the limit."""
    if len(U) == 0:
        return []
    lo, hi = U.min(0), U.max(0)
    edges = []
    for j, n in enumerate(space.names):
        if hi[j] - lo[j] >= EDGE_SPAN:
            continue
        if lo[j] <= margin:
            edges.append([n, "lower"])
        if hi[j] >= 1 - margin:
            edges.append([n, "upper"])
    return edges
