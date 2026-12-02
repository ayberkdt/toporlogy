"""Imperfection sensitivity of a buckling load: the path of the structure with a small imperfection in the shape of
its buckling mode, its limit load and the Southwell estimate of the critical load.

Linear buckling gives the bifurcation load λ_cr of the perfect structure and its mode φ. A real structure has
imperfections; whether they lower the load it carries depends on the post-buckling path [Koiter 1945]: past a stable
symmetric bifurcation (an Euler column) the imperfect path rises towards λ_cr and beyond, past an asymmetric or an
unstable symmetric one it reaches a limit point below λ_cr. The analysis here follows the imperfect structure with
the non-linear path follower of :mod:`toporlogy.solvers.continuation`.

Imperfection
------------
A load imperfection in the shape of the mode: the extra load vector

    q_imp = (a / λ_cr) · K₀ φ̂,      φ̂ = φ / max|φ|,

applied in proportion with the load (R = f_int(x) − λ (q + q_imp)); K₀ is the tangent at x = 0, λ = 0. Its linear
response at λ is (λ / λ_cr) · a · φ̂, so the amplitude ``a`` is the largest displacement the imperfection alone gives at
the critical load, in the units of x. To first order it acts as a geometric imperfection of amplitude a in the mode
shape (the regular grid has no distorted geometry, so a load imperfection is the form available everywhere).

Readings of the path
--------------------
* ``delta``: the mode amplitude of every point, δ = φ̂ᵀx / φ̂ᵀφ̂.
* :func:`southwell`: near a bifurcation the amplitude grows as δ = a λ / (λ_cr − λ), so δ/λ = δ/λ_cr + a/λ_cr is a
  straight line in δ with slope 1/λ_cr [Southwell 1932]. A least-squares line through the points in a load window
  estimates λ_cr (and a). It is exact for the linear amplification above; the non-linear path departs from it.
* :func:`first_limit_point`: the first located critical point of kind ``limit`` (index change with a load component
  of the critical vector); its λ over λ_cr is the knockdown factor. None when the path has none up to its end (a
  stable symmetric bifurcation).

Branch jumps
------------
With a small imperfection the imperfect path passes close to the complementary path (the one of the opposite
imperfection); an arc-length step larger than their distance jumps onto it, and the "limit point" found is then an
index change between two paths (seen on model A at a = −1e-4 with ds = 0.01: from u = −1e-4, λ = 0.5 to u = +5.9e-4,
λ = 1.2; ``burkulma_kusur_tani.txt``). On the path that starts at x = 0 the mode amplitude keeps the sign of ``a``
(its linear part is a λ / (λ_cr − λ) below λ_cr), so :func:`imperfection_study` treats a change of sign of δ as a jump:
it follows the path again with ds and ds_max divided by 4, up to ``refine`` times, and raises
:class:`~toporlogy.solvers.continuation.ContinuationError` (code ``branch_jump``) when the jump persists. The test is
a necessary condition only: a jump to a path with δ of the same sign is not detected. δ is a Euclidean projection and
also holds the projection of the fundamental path on φ̂; that part is zero when the two are orthogonal (an
antisymmetric mode of a symmetric structure, as the column of the tests), and where it is not, a very small ``a``
can make the test misfire.

Path-dependent problems are refused by the location step (:func:`~toporlogy.solvers.continuation.locate_critical`).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from toporlogy.references import cite
from toporlogy.solvers.continuation import (ArcLengthSettings, ContinuationError, ContinuationPath, CriticalPoint,
                                            CriticalSettings, TangentSpectrum, arc_length, find_critical,
                                            full_tangent, locate_critical)
from toporlogy.solvers.newton import Linearization

__all__ = ["ImperfectProblem", "imperfection_load", "mode_amplitude", "SouthwellFit", "southwell",
           "first_limit_point", "ImperfectionResult", "imperfection_study"]


def _unit_max(phi: np.ndarray) -> np.ndarray:
    p = np.asarray(phi, float)
    m = float(np.abs(p).max()) if p.size else 0.0
    if not np.isfinite(m) or m == 0.0:
        raise ValueError("the mode is zero or not finite")
    return p / m


def imperfection_load(problem: Any, phi: np.ndarray, amplitude: float, lam_cr: float) -> np.ndarray:
    """q_imp = (a / λ_cr) K₀ φ̂ on the unknowns of ``problem`` (module notes)."""
    if not (np.isfinite(amplitude) and amplitude != 0.0):
        raise ValueError(f"amplitude: a finite non-zero number, got {amplitude}")
    if not (np.isfinite(lam_cr) and lam_cr > 0.0):
        raise ValueError(f"lam_cr: a finite positive number, got {lam_cr}")
    ph = _unit_max(phi)
    n = len(np.asarray(problem.load))
    if ph.shape != (n,):
        raise ValueError(f"phi has shape {ph.shape}, the problem has {n} unknowns")
    K0 = full_tangent(problem.linearize(np.zeros(n), 0.0).matrix)
    return (amplitude / lam_cr) * np.asarray(K0 @ ph, float).reshape(-1)


class ImperfectProblem:
    """``problem`` with the extra proportional load ``q_imp``: R' = R − λ q_imp, load q + q_imp; everything else
    (solve, det_sign, commit, a material store) is the wrapped problem's."""

    def __init__(self, problem: Any, q_imp: np.ndarray) -> None:
        q = np.asarray(q_imp, float).reshape(-1)
        if q.shape != np.asarray(problem.load).shape:
            raise ValueError(f"q_imp has shape {q.shape}, the problem's load {np.asarray(problem.load).shape}")
        self.base, self.q_imp = problem, q
        self.load = np.asarray(problem.load, float) + q
        self.conservative = getattr(problem, "conservative", True)

    def linearize(self, x: np.ndarray, lam: float) -> Linearization:
        """The wrapped linearisation with the residual (and the energy, if any) of the extra load."""
        lin = self.base.linearize(x, lam)
        energy = None if lin.energy is None else lin.energy - lam * float(self.q_imp @ np.asarray(x, float))
        return Linearization(lin.residual - lam * self.q_imp, lin.matrix, lin.norm1, energy, lin.aux)

    def solve(self, lin: Linearization, rhs: np.ndarray) -> np.ndarray:
        """The wrapped problem's linear solve."""
        return self.base.solve(lin, rhs)

    def __getattr__(self, name: str) -> Any:
        if name == "base":                       # not set yet (copy, unpickling): no recursion through getattr
            raise AttributeError(name)
        return getattr(self.base, name)


def mode_amplitude(path: ContinuationPath, phi: np.ndarray) -> np.ndarray:
    """δ = φ̂ᵀx / φ̂ᵀφ̂ of every point of ``path``."""
    ph = _unit_max(phi)
    return np.array([float(ph @ p.x) / float(ph @ ph) for p in path.points])


@dataclass(frozen=True)
class SouthwellFit:
    """Least-squares line δ/λ = s δ + c over ``n`` points: ``lam_cr`` = 1/s, ``amplitude`` = c/s, ``r2``."""

    lam_cr: float
    amplitude: float
    r2: float
    n: int


@cite("southwell_1932", note="the plot delta/lambda against delta; textbook form, text not read")
def southwell(lam: np.ndarray, delta: np.ndarray, window: tuple[float, float]) -> SouthwellFit:
    """Southwell estimate from the points with λ in ``window`` = (lo, hi) (module notes); at least 3 points."""
    lam, delta = np.asarray(lam, float), np.asarray(delta, float)
    lo, hi = window
    use = (lam >= lo) & (lam <= hi) & (lam != 0.0)
    if int(use.sum()) < 3:
        raise ValueError(f"southwell: {int(use.sum())} points with lambda in {window}; at least 3 are needed")
    d, y = delta[use], delta[use] / lam[use]
    s, c = np.polyfit(d, y, 1)
    if s == 0.0:
        raise ValueError("southwell: zero slope (the mode amplitude does not grow)")
    r = y - (s * d + c)
    ss = float(((y - y.mean()) ** 2).sum())
    return SouthwellFit(1.0 / s, c / s, 1.0 - float((r ** 2).sum()) / ss if ss > 0 else 1.0, int(use.sum()))


def first_limit_point(problem: Any, path: ContinuationPath, spectrum: TangentSpectrum,
                      settings: CriticalSettings | None = None) -> CriticalPoint | None:
    """The first critical point of kind ``limit`` along ``path`` (located), or None."""
    for i in find_critical(path):
        cp = locate_critical(problem, path, i, spectrum, settings or CriticalSettings())
        if cp.kind == "limit":
            return cp
    return None


@dataclass
class ImperfectionResult:
    """``amplitude`` a, ``lam_cr`` of the perfect structure, the imperfect ``path`` and its ``delta``, the first
    ``limit`` point (or None), ``knockdown`` = λ_limit / λ_cr (or None) and the ``settings`` of the path that was kept
    with the number of ``refinements`` (step divisions by 4 after a branch jump, module notes)."""

    amplitude: float
    lam_cr: float
    path: ContinuationPath
    delta: np.ndarray
    limit: CriticalPoint | None
    knockdown: float | None
    settings: ArcLengthSettings
    refinements: int


def _jumped(delta: np.ndarray, amplitude: float) -> bool:
    return bool(np.any(np.sign(delta[1:]) == -np.sign(amplitude)))


@cite("koiter_1945", note="imperfection sensitivity of the post-buckling path; text not read")
def imperfection_study(problem: Any, phi: np.ndarray, lam_cr: float, amplitude: float, settings: ArcLengthSettings,
                       spectrum: TangentSpectrum | None = None, lam_stop: float = 1.2,
                       stop: Callable[[np.ndarray, float], bool] | None = None, refine: int = 4) -> ImperfectionResult:
    """Follow ``problem`` with the mode imperfection of amplitude ``a`` from x = 0, λ = 0 (arc length) until λ ≥
    ``lam_stop`` · λ_cr, ``stop`` or the end of ``settings``; refine the step after a branch jump (up to ``refine``
    times) and locate the first limit point (module notes)."""
    if not (isinstance(refine, int) and refine >= 0):
        raise ValueError(f"refine: an integer >= 0, got {refine!r}")
    spec = spectrum or TangentSpectrum()
    imp = ImperfectProblem(problem, imperfection_load(problem, phi, amplitude, lam_cr))
    n = len(imp.load)
    until = stop or (lambda x, lam: lam >= lam_stop * lam_cr)
    st = settings
    for k in range(refine + 1):
        if k:
            st = replace(st, ds=st.ds / 4, ds_min=None if st.ds_min is None else st.ds_min / 4,
                         ds_max=None if st.ds_max is None else st.ds_max / 4)
        path = arc_length(imp, np.zeros(n), 0.0, st, until, spectrum=spec)
        delta = mode_amplitude(path, phi)
        if not _jumped(delta, amplitude):
            limit = first_limit_point(imp, path, spec)
            return ImperfectionResult(float(amplitude), float(lam_cr), path, delta, limit,
                                      None if limit is None else limit.lam / lam_cr, st, k)
    raise ContinuationError(f"imperfection_study: the mode amplitude changes sign (a jump to the complementary path) "
                            f"after {refine} step refinements; last ds {st.ds:.3g}", "branch_jump", "sign", path)
