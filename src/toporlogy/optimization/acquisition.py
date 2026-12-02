"""Acquisition functions: where to run the next analysis, given surrogate means and standard deviations.

All objectives are minimised. Inputs are arrays of predictive means ``mu`` and standard deviations ``sd`` (output
units), so any surrogate of :mod:`toporlogy.optimization.surrogate` can feed them.

* :func:`log_expected_improvement`: log E[max(best − Y, 0)], Y ~ N(μ, sd²): EI = sd·h(z), h(z) = zΦ(z) + φ(z),
  z = (best − μ)/sd ([Jones1998]). Computed in log space so that it stays finite and ordered where EI
  underflows (z → −∞), with the branch structure of [Ament2023] eq. 9: direct for z > −1; through the scaled
  complementary error function, h(z) = e^(−z²/2) (1/√(2π) + z/2 · erfcx(−z/√2)), for −1e3 < z ≤ −1; below −1e3
  the asymptotic series h(z) ≈ φ(z)/z² (1 − 3/z² + 15/z⁴) (Ament et al. keep the leading term only and switch at
  −1/√ε; the series and the switch point are ours and are checked against 50-digit mpmath values, record H5).
  Written from the formulas, not from their code. sd = 0 gives log max(best − μ, 0).
* :func:`log_probability_of_feasibility`: Σ log Φ((upper − μ)/sd) over independent constraint models.
* :func:`log_constrained_expected_improvement`: log EI(best feasible) + log PoF ([Schonlau1998]); with no feasible
  observation yet only log PoF (search for feasibility first).
* :func:`pareto_mask_2d`, :func:`pareto_front_2d`, :func:`hypervolume_2d` (the dominated area of
  [ZitzlerThiele1999]), :func:`hypervolume_improvement_2d` (exact, from the staircase of the front) and
  :func:`expected_hypervolume_improvement` ([Emmerich2006]; two objectives, independent Gaussian predictions,
  scrambled-Sobol normal sample: a quasi-Monte Carlo estimate, deterministic for a seed).

Verification: ``tests/toporlogy/test_acquisition.py`` (records A1-A6 of ``docs/olcumler/kesif_onkayit.md``; H3-H6
and F2 of ``kesif_saglamlik_onkayit.md``). Sources: ``docs/olcumler/kesif_kaynakca.md``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import erfcx, log_ndtr, ndtr
from scipy.stats import norm, qmc

__all__ = ["log_expected_improvement", "expected_improvement", "log_probability_of_feasibility",
           "log_constrained_expected_improvement", "hypervolume_2d", "hypervolume_improvement_2d",
           "expected_hypervolume_improvement", "pareto_front_2d", "pareto_mask_2d"]

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
#: branch points of log h (module notes)
DIRECT_ABOVE = -1.0
SERIES_BELOW = -1e3
#: the normal quantiles of the EHVI sample are taken at probabilities clipped to [QMC_CLIP, 1 − QMC_CLIP]
QMC_CLIP = 1e-16


def _log_h(z: np.ndarray) -> np.ndarray:
    """log(zΦ(z) + φ(z)), stable for every finite z."""
    out = np.empty_like(z)
    a = z > DIRECT_ABOVE
    za = z[a]
    out[a] = np.log(za * ndtr(za) + np.exp(-0.5 * za * za) * INV_SQRT_2PI)
    b = (~a) & (z > SERIES_BELOW)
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
    """EI = exp(log EI); zero where it underflows, so rank with :func:`log_expected_improvement`."""
    return np.exp(log_expected_improvement(mu, sd, best))


def log_probability_of_feasibility(mu: Any, sd: Any, upper: Any) -> np.ndarray:
    """Σ_j log P(Y_j ≤ upper_j); ``mu``, ``sd`` (m, k) or (m,) for one constraint, ``upper`` (k,) (±inf allowed)."""
    m = np.asarray(mu, float)
    s = np.asarray(sd, float)
    if m.ndim == 1:
        m = m[:, None]
    if s.ndim == 1:
        s = s[:, None]
    up = np.asarray(upper, float).reshape(1, -1)
    if m.ndim != 2 or m.shape != s.shape or up.shape[1] != m.shape[1]:
        raise ValueError("mu and sd of one shape (m, k) and upper of length k")
    if not (np.isfinite(m).all() and np.isfinite(s).all()) or (s < 0).any() or np.isnan(up).any():
        raise ValueError("finite mu, finite sd >= 0 and upper bounds that are not NaN")
    u = np.broadcast_to(up, m.shape)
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
def _pairs(F: Any, what: str) -> np.ndarray:
    """F as a finite (n, 2) array; a flat array of even length is read row by row."""
    P = np.asarray(F, float)
    if P.ndim > 2 or P.size % 2 or (P.ndim == 2 and P.shape[1] != 2):
        raise ValueError(f"{what}: an (n, 2) array")
    P = P.reshape(-1, 2)
    if not np.isfinite(P).all():
        raise ValueError(f"{what} must be finite")
    return P


def _reference(ref: Any) -> np.ndarray:
    r = np.asarray(ref, float)
    if r.shape != (2,) or not np.isfinite(r).all():
        raise ValueError("ref: a finite point of two objectives")
    return r


def pareto_mask_2d(F: Any) -> np.ndarray:
    """Mask of the non-dominated rows of F (n, 2) under minimisation; of identical rows only the first is kept."""
    P = _pairs(F, "objective values")
    mask = np.zeros(len(P), bool)
    best2 = math.inf
    for i in np.lexsort((np.arange(len(P)), P[:, 1], P[:, 0])):  # by f1, then f2, then position
        if P[i, 1] < best2:
            mask[i] = True
            best2 = P[i, 1]
    return mask


def pareto_front_2d(F: Any) -> np.ndarray:
    """Non-dominated rows of F (n, 2), sorted by the first objective (ascending), duplicates removed."""
    P = _pairs(F, "objective values")
    front = P[pareto_mask_2d(P)]
    return front[np.argsort(front[:, 0], kind="stable")]


def _front_inside(front: Any, r: np.ndarray) -> np.ndarray:
    P = pareto_front_2d(front)
    return P[(P[:, 0] < r[0]) & (P[:, 1] < r[1])]


def hypervolume_2d(F: Any, ref: Any) -> float:
    """Area dominated by the rows of F (n, 2) and bounded by the reference point (minimisation)."""
    r = _reference(ref)
    P = _front_inside(F, r)
    right = np.append(P[1:, 0], r[0])
    return float(np.sum((right - P[:, 0]) * (r[1] - P[:, 1])))


def _staircase(front: Any, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intervals [lo, hi) of the first objective and the height s below which a point is not dominated."""
    P = _front_inside(front, r)
    lo = np.concatenate([[-np.inf], P[:, 0]])
    hi = np.concatenate([P[:, 0], [r[0]]])
    s = np.concatenate([[r[1]], P[:, 1]])
    return lo, hi, s


def _improvement(Y: np.ndarray, stairs: tuple[np.ndarray, np.ndarray, np.ndarray], r: np.ndarray) -> np.ndarray:
    """Hypervolume added by each row of Y (m, 2) on its own: the area of the steps it dominates."""
    lo, hi, s = stairs
    width = np.clip(np.minimum(hi[None, :], r[0]) - np.maximum(lo[None, :], Y[:, :1]), 0.0, None)
    height = np.clip(s[None, :] - Y[:, 1:2], 0.0, None)
    return (width * height).sum(axis=1)


def hypervolume_improvement_2d(Y: Any, front: Any, ref: Any) -> np.ndarray:
    """Exact hypervolume added by each row of Y (m, 2) on its own to the front (k, 2)."""
    r = _reference(ref)
    return _improvement(_pairs(Y, "Y"), _staircase(_pairs(front, "front"), r), r)


def expected_hypervolume_improvement(mu: Any, sd: Any, front: Any, ref: Any, n: int = 1024, seed: int = 0
                                     ) -> np.ndarray:
    """Quasi-Monte Carlo EHVI for candidates with means ``mu`` (m, 2) and standard deviations ``sd`` (m, 2)."""
    M, S = _pairs(mu, "mu"), _pairs(sd, "sd")
    if M.shape != S.shape or (S < 0).any():
        raise ValueError("mu and sd: (m, 2) arrays of one shape, sd >= 0")
    if n < 1 or n & (n - 1):
        raise ValueError("n must be a power of two (scrambled Sobol sample)")
    q = qmc.Sobol(2, scramble=True, seed=seed).random_base2(int(math.log2(n)))
    Z = norm.ppf(np.clip(q, QMC_CLIP, 1 - QMC_CLIP))
    r = _reference(ref)
    stairs = _staircase(_pairs(front, "front"), r)
    return np.array([float(_improvement(M[i] + S[i] * Z, stairs, r).mean()) for i in range(len(M))])
