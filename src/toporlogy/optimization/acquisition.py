"""Acquisition functions: where to run the next analysis, given surrogate means and standard deviations.

All objectives are minimised. Inputs are arrays of predictive means ``mu`` and standard deviations ``sd`` (output
units), so any surrogate of :mod:`toporlogy.optimization.surrogate` can feed them.

* :func:`log_expected_improvement`: log E[max(best − Y, 0)], Y ~ N(μ, sd²). EI = sd·h(z), h(z) = zΦ(z) + φ(z),
  z = (best − μ)/sd. Computed in log space so that it stays finite and ordered where EI underflows (z → −∞): direct
  for z > −1, through the scaled complementary error function for −1e3 < z ≤ −1 and from the asymptotic series
  h(z) ≈ φ(z)/z² (1 − 3/z² + 15/z⁴) below (the idea of LogEI, Ament et al. 2023; written from the formulas, not from
  their code). sd = 0 gives log max(best − μ, 0).
* :func:`log_probability_of_feasibility`: Σ log Φ((upper − μ)/sd) over independent constraint models.
* :func:`log_constrained_expected_improvement`: log EI(best feasible) + log PoF; with no feasible observation yet
  only log PoF (search for feasibility first).
* :func:`hypervolume_2d`, :func:`hypervolume_improvement_2d` (exact) and
  :func:`expected_hypervolume_improvement` (two objectives, independent Gaussian predictions, scrambled-Sobol normal
  sample: a quasi-Monte Carlo estimate, deterministic for a seed).

Verification: ``tests/toporlogy/test_acquisition.py`` (records A1-A6 of ``docs/olcumler/kesif_onkayit.md``).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import erfcx, log_ndtr, ndtr
from scipy.stats import norm, qmc

__all__ = ["log_expected_improvement", "expected_improvement", "log_probability_of_feasibility",
           "log_constrained_expected_improvement", "hypervolume_2d", "hypervolume_improvement_2d",
           "expected_hypervolume_improvement", "pareto_front_2d"]

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _log_h(z: np.ndarray) -> np.ndarray:
    """log(zΦ(z) + φ(z)), stable for every finite z."""
    out = np.empty_like(z)
    a = z > -1.0
    za = z[a]
    out[a] = np.log(za * ndtr(za) + np.exp(-0.5 * za * za) * INV_SQRT_2PI)
    b = (~a) & (z > -1e3)
    zb = z[b]
    out[b] = -0.5 * zb * zb + np.log(INV_SQRT_2PI + 0.5 * zb * erfcx(-zb / math.sqrt(2.0)))
    c = ~(a | b)
    zc = z[c]
    w = 1.0 / (zc * zc)
    out[c] = -0.5 * zc * zc - LOG_SQRT_2PI - np.log(zc * zc) + np.log1p(-3.0 * w + 15.0 * w * w)
    return out


def log_expected_improvement(mu: Any, sd: Any, best: float) -> np.ndarray:
    """log EI of minimisation below ``best`` (−inf where improvement is impossible)."""
    m = np.atleast_1d(np.asarray(mu, float))
    s = np.broadcast_to(np.atleast_1d(np.asarray(sd, float)), m.shape)
    if not (np.isfinite(m).all() and np.isfinite(s).all() and (s >= 0).all() and math.isfinite(best)):
        raise ValueError("finite means, non-negative finite standard deviations and a finite best value")
    out = np.full(m.shape, -np.inf)
    pos = s > 0
    z = (best - m[pos]) / s[pos]
    out[pos] = np.log(s[pos]) + _log_h(z)
    gap = best - m[~pos]
    with np.errstate(divide="ignore"):
        out[~pos] = np.where(gap > 0, np.log(np.maximum(gap, 1e-300)), -np.inf)
    return out


def expected_improvement(mu: Any, sd: Any, best: float) -> np.ndarray:
    return np.exp(log_expected_improvement(mu, sd, best))


def log_probability_of_feasibility(mu: Any, sd: Any, upper: Any) -> np.ndarray:
    """Σ_j log P(Y_j ≤ upper_j); ``mu``, ``sd`` (m, k) or (m,) for one constraint, ``upper`` (k,)."""
    m = np.asarray(mu, float)
    s = np.asarray(sd, float)
    if m.ndim == 1:
        m, s = m[:, None], s[:, None]
    u = np.broadcast_to(np.asarray(upper, float).reshape(1, -1), m.shape)
    if m.shape != s.shape or (s < 0).any() or not np.isfinite(m).all():
        raise ValueError("mu and sd of the same shape, sd >= 0")
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s > 0, (u - m) / np.where(s > 0, s, 1.0), np.where(m <= u, np.inf, -np.inf))
    return log_ndtr(z).sum(axis=1)


def log_constrained_expected_improvement(mu: Any, sd: Any, best_feasible: float | None, mu_c: Any = None,
                                         sd_c: Any = None, upper: Any = None) -> np.ndarray:
    """log EI × PoF; ``best_feasible`` None (no feasible observation) gives log PoF alone."""
    lpof = 0.0 if mu_c is None else log_probability_of_feasibility(mu_c, sd_c, upper)
    if best_feasible is None:
        if mu_c is None:
            raise ValueError("no best value and no constraints: nothing to maximise")
        return np.asarray(lpof, float)
    return log_expected_improvement(mu, sd, best_feasible) + lpof


# ================================================================================================ two objectives
def pareto_front_2d(F: Any) -> np.ndarray:
    """Non-dominated rows of F (n, 2), sorted by the first objective (ascending), duplicates removed."""
    P = np.asarray(F, float).reshape(-1, 2)
    if not np.isfinite(P).all():
        raise ValueError("finite objective values")
    if len(P) == 0:
        return P
    order = np.lexsort((P[:, 1], P[:, 0]))
    out, best2 = [], math.inf
    for i in order:
        if P[i, 1] < best2:
            out.append(P[i])
            best2 = P[i, 1]
    return np.array(out)


def hypervolume_2d(F: Any, ref: Any) -> float:
    """Area dominated by the rows of F (n, 2) and bounded by the reference point (minimisation)."""
    r = np.asarray(ref, float)
    P = pareto_front_2d(F)
    P = P[(P[:, 0] < r[0]) & (P[:, 1] < r[1])] if len(P) else P
    if len(P) == 0:
        return 0.0
    right = np.append(P[1:, 0], r[0])
    return float(np.sum((right - P[:, 0]) * (r[1] - P[:, 1])))


def _staircase(front: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intervals [lo, hi) of the first objective and the height s below which a point is not dominated."""
    P = pareto_front_2d(front) if len(front) else np.zeros((0, 2))
    P = P[(P[:, 0] < ref[0]) & (P[:, 1] < ref[1])] if len(P) else P
    lo = np.concatenate([[-np.inf], P[:, 0]])
    hi = np.concatenate([P[:, 0], [ref[0]]])
    s = np.concatenate([[ref[1]], P[:, 1]])
    return lo, hi, s


def hypervolume_improvement_2d(Y: Any, front: Any, ref: Any) -> np.ndarray:
    """Exact hypervolume added by each row of Y (m, 2) on its own to the front (k, 2)."""
    r = np.asarray(ref, float)
    lo, hi, s = _staircase(np.asarray(front, float).reshape(-1, 2), r)
    Yv = np.asarray(Y, float).reshape(-1, 2)
    width = np.clip(np.minimum(hi[None, :], r[0]) - np.maximum(lo[None, :], Yv[:, :1]), 0.0, None)
    height = np.clip(s[None, :] - Yv[:, 1:2], 0.0, None)
    return (width * height).sum(axis=1)


def expected_hypervolume_improvement(mu: Any, sd: Any, front: Any, ref: Any, n: int = 1024, seed: int = 0
                                     ) -> np.ndarray:
    """Quasi-Monte Carlo EHVI for candidates with means ``mu`` (m, 2) and standard deviations ``sd`` (m, 2)."""
    M = np.asarray(mu, float).reshape(-1, 2)
    S = np.asarray(sd, float).reshape(-1, 2)
    if M.shape != S.shape or (S < 0).any():
        raise ValueError("mu and sd: (m, 2), sd >= 0")
    if n & (n - 1):
        raise ValueError("n must be a power of two (scrambled Sobol sample)")
    Z = norm.ppf(np.clip(qmc.Sobol(2, scramble=True, seed=seed).random_base2(int(math.log2(n))), 1e-16,
                         1 - 1e-16))
    r = np.asarray(ref, float)
    lo, hi, s = _staircase(np.asarray(front, float).reshape(-1, 2), r)
    out = np.empty(len(M))
    for i in range(len(M)):
        Y = M[i] + S[i] * Z
        width = np.clip(np.minimum(hi[None, :], r[0]) - np.maximum(lo[None, :], Y[:, :1]), 0.0, None)
        height = np.clip(s[None, :] - Y[:, 1:2], 0.0, None)
        out[i] = float((width * height).sum(axis=1).mean())
    return out
