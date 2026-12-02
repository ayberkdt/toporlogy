"""Design spaces of a few named variables: the unit-cube map, the value grid, space-filling designs and diverse
subsets.

A :class:`DesignVariable` is a name (a config path, or any label), a range, a kind ("continuous" or "integer") and an
optional logarithmic scale. Every algorithm works in the unit cube; :meth:`DesignVariable.value` maps a unit
coordinate to the variable's *grid* so that repeated or nearly repeated points give the same values (and hit a run
cache):

* integer: the cell ``floor(lower + u (upper − lower + 1))``; :meth:`DesignVariable.unit` returns the cell centre;
* continuous, linear: ``lower + k (upper − lower) / RESOLUTION``, k = 0 … RESOLUTION, rounded to 12 decimals;
* continuous, logarithmic: the log-uniform value rounded to 5 significant digits;

and every rounded value is kept inside [lower, upper] (rounding must not leave the range).

:meth:`DesignSpace.maximin_lhs` keeps the Latin hypercube with the largest smallest pairwise distance among several
random ones (the maximin criterion of [MorrisMitchell1995], applied to random Latin hypercubes rather than optimised
by their annealing). :func:`select_diverse` is the greedy maximin (farthest-point) selection.

Verification: ``tests/toporlogy/test_design_space.py`` (records H1, H2, F3 of
``docs/olcumler/kesif_saglamlik_onkayit.md``). Sources: ``docs/olcumler/kesif_kaynakca.md``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import qmc

__all__ = ["DesignVariable", "DesignSpace", "select_diverse", "VARIABLE_KINDS", "RESOLUTION", "MIN_SEPARATION"]

VARIABLE_KINDS = ("continuous", "integer")
#: continuous linear variables take RESOLUTION + 1 values over their range
RESOLUTION = 10_000
#: two analyses closer than this (largest unit-coordinate difference) are not both chosen: no new information
MIN_SEPARATION = 0.01
#: significant digits of a logarithmic variable's values
LOG_DIGITS = 5
#: distance below which two unit points are the same point
SAME_POINT = 1e-12


@dataclass(frozen=True)
class DesignVariable:
    """One design variable: a name, its range, ``kind`` "continuous" or "integer" and an optional logarithmic
    scale (positive ranges only)."""

    name: str
    lower: float
    upper: float
    kind: str = "continuous"
    log: bool = False

    def __post_init__(self) -> None:
        """Refuse invalid fields: ValueError at the first one."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a design variable needs a non-empty name")
        if self.kind not in VARIABLE_KINDS:
            raise ValueError(f"{self.name}: kind is one of {VARIABLE_KINDS}")
        if not (math.isfinite(self.lower) and math.isfinite(self.upper) and self.lower < self.upper):
            raise ValueError(f"{self.name}: a finite range with lower < upper")
        if self.log and self.lower <= 0:
            raise ValueError(f"{self.name}: a logarithmic scale needs lower > 0")
        if self.kind == "integer" and (self.lower != round(self.lower) or self.upper != round(self.upper)):
            raise ValueError(f"{self.name}: an integer variable needs integer bounds")

    def value(self, u: Any) -> np.ndarray:
        """Grid values of unit coordinates (clipped to [0, 1]; module notes)."""
        uc = np.clip(np.asarray(u, float), 0.0, 1.0)
        if self.kind == "integer":
            cells = self.upper - self.lower + 1
            return np.clip(np.floor(self.lower + uc * cells), self.lower, self.upper)
        if self.log:
            a, b = math.log(self.lower), math.log(self.upper)
            v = np.exp(a + uc * (b - a))
            e = np.floor(np.log10(v)) - (LOG_DIGITS - 1)
            return np.clip(np.round(np.round(v / 10.0**e) * 10.0**e, 12), self.lower, self.upper)
        step = (self.upper - self.lower) / RESOLUTION
        return np.clip(np.round(self.lower + np.round(uc * RESOLUTION) * step, 12), self.lower, self.upper)

    def unit(self, v: Any) -> np.ndarray:
        """Unit coordinates of values (outside [0, 1] for values outside the range: extrapolation)."""
        x = np.asarray(v, float)
        if self.kind == "integer":
            return (np.round(x) - self.lower + 0.5) / (self.upper - self.lower + 1)
        if self.log:
            a, b = math.log(self.lower), math.log(self.upper)
            return (np.log(x) - a) / (b - a)
        return (x - self.lower) / (self.upper - self.lower)


@dataclass(frozen=True)
class DesignSpace:
    """An ordered set of uniquely named design variables."""

    variables: tuple[DesignVariable, ...]

    def __post_init__(self) -> None:
        """Refuse invalid fields: ValueError at the first one."""
        vs = tuple(self.variables)
        if not vs:
            raise ValueError("at least one design variable")
        if not all(isinstance(v, DesignVariable) for v in vs):
            raise ValueError("the variables must be DesignVariable objects")
        names = [v.name for v in vs]
        if len(set(names)) != len(names):
            raise ValueError(f"design variable names must be unique: {names}")
        object.__setattr__(self, "variables", vs)

    @property
    def dim(self) -> int:
        """Number of variables."""
        return len(self.variables)

    @property
    def names(self) -> tuple[str, ...]:
        """Variable names in order."""
        return tuple(v.name for v in self.variables)

    def _points(self, P: Any, what: str) -> np.ndarray:
        p = np.asarray(P, float)
        if p.ndim > 2 or p.size % self.dim or (p.ndim == 2 and p.shape[1] != self.dim):
            raise ValueError(f"{what}: (n, {self.dim}) array")
        p = p.reshape(-1, self.dim)
        if not np.isfinite(p).all():
            raise ValueError(f"{what} must be finite")
        return p

    def values(self, U: Any) -> np.ndarray:
        """Unit-cube points (n, d) → grid values (n, d)."""
        u = self._points(U, "unit points")
        return np.column_stack([v.value(u[:, j]) for j, v in enumerate(self.variables)])

    def unit(self, V: Any) -> np.ndarray:
        """Values (n, d) → unit coordinates (n, d)."""
        x = self._points(V, "values")
        for j, v in enumerate(self.variables):
            if v.log and (x[:, j] <= 0).any():
                raise ValueError(f"{v.name}: values of a logarithmic variable must be positive")
        return np.column_stack([v.unit(x[:, j]) for j, v in enumerate(self.variables)])

    def snap(self, U: Any) -> np.ndarray:
        """The representable point of each unit point (integers at the centre of their cell)."""
        return self.unit(self.values(U))

    def as_dicts(self, U: Any) -> list[dict[str, float]]:
        """Grid values of unit points as ``{name: value}`` (int for integer variables)."""
        return [{v.name: (int(x) if v.kind == "integer" else float(x)) for v, x in zip(self.variables, row,
                                                                                      strict=True)}
                for row in self.values(U)]

    def maximin_lhs(self, n: int, seed: int = 0, tries: int = 64) -> np.ndarray:
        """Unit points (≤ n, d): of ``tries`` random snapped Latin hypercubes, the one with the largest smallest
        pairwise distance; points made identical by integer variables are kept once."""
        if n < 1 or tries < 1:
            raise ValueError("n >= 1 and tries >= 1")
        rng = np.random.default_rng(seed)
        designs = (self.snap(qmc.LatinHypercube(self.dim, seed=rng).random(n)) for _ in range(tries))
        best = max(designs, key=_min_distance)            # the first of equal ones
        return _unique_rows(best)

    def pool(self, n: int, seed: int) -> np.ndarray:
        """n snapped scrambled-Sobol points (n a power of two)."""
        if n < 1 or n & (n - 1):
            raise ValueError("the pool size must be a power of two")
        return self.snap(qmc.Sobol(self.dim, scramble=True, seed=seed).random_base2(int(math.log2(n))))


def _min_distance(U: np.ndarray) -> float:
    """Smallest Euclidean distance between two rows (inf for fewer than two)."""
    if len(U) < 2:
        return math.inf
    D = np.sqrt(((U[:, None, :] - U[None, :, :]) ** 2).sum(-1))
    return float(D[np.triu_indices(len(U), 1)].min())


def _unique_rows(U: np.ndarray) -> np.ndarray:
    """Rows of U in order, each kept once (largest coordinate difference ≤ SAME_POINT counts as equal)."""
    keep: list[int] = []
    for i in range(len(U)):
        if all(np.abs(U[i] - U[j]).max() > SAME_POINT for j in keep):
            keep.append(i)
    return U[keep]


def select_diverse(U: Any, k: int, first: int | None = None, *, chosen: Sequence[int] = ()) -> list[int]:
    """Greedy maximin: indices of up to k rows of U, each the farthest (Euclidean) from those already chosen.

    The selection starts from ``chosen`` if given, otherwise from ``first`` (default 0), and stops early when every
    remaining row coincides with a chosen one."""
    P = np.asarray(U, float)
    if P.ndim != 2:
        raise ValueError("U: (n, d) array")
    if len(P) == 0 or k < 1:
        return []
    picked = [int(i) for i in chosen] if len(chosen) else [0 if first is None else int(first)]
    if any(not 0 <= i < len(P) for i in picked):
        raise ValueError("start indices out of range")
    dist = np.min(np.sqrt(((P[:, None, :] - P[picked][None, :, :]) ** 2).sum(-1)), axis=1)
    while len(picked) < min(k, len(P)):
        j = int(np.argmax(dist))
        if dist[j] <= SAME_POINT:
            break
        picked.append(j)
        dist = np.minimum(dist, np.sqrt(((P - P[j]) ** 2).sum(1)))
    return picked
