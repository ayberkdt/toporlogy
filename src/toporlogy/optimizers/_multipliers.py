"""Several volume-type constraints in OC and SiMPL: multipliers one coordinate at a time.

OC and SiMPL meet one constraint by a scalar search (the OC multiplier, the SiMPL shift). With m constraints the new
design is a function x(μ) of m multipliers μ ≥ 0 (OC: x · sqrt(−∂f/∂x / Σ_j μ_j ∂g_j/∂x), clipped to the move
limits; SiMPL: sigmoid(ψ½ − Σ_j μ_j a_j)); for volume-type constraints (∂g_j/∂x ≥ 0) x(μ) does not increase in any
μ_j, so every g_j(x(μ)) is non-increasing in every μ_k. :func:`gauss_seidel_multipliers` looks for the smallest
μ with g(x(μ)) ≤ 0 by cycling over j: with the others fixed, μ_j is the smallest value with g_j ≤ 0 (0 when
g_j ≤ 0 at μ_j = 0), found by bracketing (halving / doubling from the current value) and bisection to the relative
tolerance; the cycles stop when no μ_j moves by more than that tolerance. This is a nonlinear Gauss–Seidel
iteration (a library choice: no convergence proof is claimed for coupled constraints; for constraints on disjoint
sets of variables one cycle is exact). Unconverged cycles are reported, not hidden.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = ["gauss_seidel_multipliers", "check_volume_like"]


def check_volume_like(dg: np.ndarray, who: str) -> None:
    """ValueError unless every row of ``dg`` is ≥ 0 (to round-off)."""
    scale = max(float(np.abs(dg).max()), 1e-300)
    if float(dg.min()) < -1e-12 * scale:
        raise ValueError(f"{who} with several constraints needs volume-like constraints (dg/dx >= 0 everywhere)")


def gauss_seidel_multipliers(x_of: Callable[[np.ndarray], np.ndarray],
                             constraint_fn: Callable[[np.ndarray], np.ndarray], mu0: np.ndarray, rel_tol: float,
                             max_cycles: int, upper: float = 1e15, who: str = "optimizer"
                             ) -> tuple[np.ndarray, int, bool]:
    """(μ, cycles, converged): the smallest μ ≥ 0 with g(x(μ)) ≤ 0 found coordinate-wise (module notes), starting
    from ``mu0``. ValueError when a constraint cannot be met for μ_j up to ``upper``."""
    mu = np.maximum(np.asarray(mu0, float).copy(), 0.0)
    m = len(mu)

    def g(j: int, t: float) -> float:
        trial = mu.copy()
        trial[j] = t
        return float(np.asarray(constraint_fn(x_of(trial))).reshape(-1)[j])

    for cycle in range(1, max_cycles + 1):
        old = mu.copy()
        for j in range(m):
            if g(j, 0.0) <= 0.0:
                mu[j] = 0.0
                continue
            hi = mu[j] if mu[j] > 0.0 else 1.0
            if g(j, hi) <= 0.0:
                lo = 0.5 * hi
                while g(j, lo) <= 0.0:
                    hi, lo = lo, 0.5 * lo
                    if lo < 1e-300:
                        lo = 0.0
                        break
            else:
                lo = hi
                while True:
                    hi = 2.0 * hi
                    if hi > upper:
                        raise ValueError(f"{who}: constraint {j} cannot be met by lowering the design (is it "
                                         f"volume-like, and is its bound above the volume of the frozen regions?)")
                    if g(j, hi) <= 0.0:
                        break
                    lo = hi
            while hi - lo > rel_tol * hi:
                mid = 0.5 * (lo + hi)
                if g(j, mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            mu[j] = hi
        if np.all(np.abs(mu - old) <= rel_tol * np.maximum(np.maximum(mu, old), 1e-300)):
            return mu, cycle, True
    return mu, max_cycles, False
