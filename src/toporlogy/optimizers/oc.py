"""Optimality-criteria update for one volume-type constraint (top88 lines 70-80; topo3d's OC loop).

``x_new = clip(x · sqrt(−∂f/∂x / (λ ∂g/∂x)), x ± move, [0, 1])`` with λ found by bisection so that the constraint,
evaluated on ``x_new`` through the *nonlinear* chain (``constraint_fn``), is just satisfied. The bisection is the
linear midpoint rule of the legacy voxel driver (regression oracle): λ ∈ [l1, l2] = [0, 1e9], stop when
(l2 − l1)/(l1 + l2) < ``bisection_tol`` (topo3d 1e-4, top88 1e-3), at most ``max_bisect`` halvings.

``dv_scale`` multiplies ∂g/∂x before the ratio. It changes only the λ value the bisection works with (and so the
interval [0, 1e9] in which it searches); the legacy driver's constraint is Σx̄ ≤ V*·n, ours is mean(x̄) ≤ V*, so
``dv_scale = n_active`` reproduces its bisection sequence exactly (regression test).

Several constraints (all volume-like, ∂g_j/∂x ≥ 0, none needing a state solve): ``x_new = clip(x · sqrt(−∂f/∂x /
Σ_j λ_j ∂g_j/∂x), x ± move, [0, 1])`` with the λ_j found coordinate-wise
(:func:`toporlogy.optimizers._multipliers.gauss_seidel_multipliers`, relative tolerance ``bisection_tol``, at most
``max_cycles`` cycles; ``last_cycles``, ``n_unconverged`` report them). One constraint keeps the update above
unchanged. Pre-registered checks: ``docs/olcumler/kullanilabilirlik_onkayit.md`` (KU5).
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from toporlogy.optimizers._multipliers import check_volume_like, gauss_seidel_multipliers
from toporlogy.optimizers.base import Optimizer
from toporlogy.references import cite

__all__ = ["OC"]


@cite("andreassen_2011", note="top88 OC update, lines 70-80")
class OC(Optimizer):
    """Optimality criteria with move limit; volume-like constraints (∂g/∂x ≥ 0) that need no state solve, one or
    several (module notes)."""

    name = "OC"
    max_constraints = None
    needs_constraint_fn = True

    def __init__(self, move: float = 0.2, l1: float = 0.0, l2: float = 1e9, bisection_tol: float = 1e-4,
                 max_bisect: int = 80, dv_scale: float = 1.0, max_cycles: int = 200) -> None:
        if not 0 < move <= 1:
            raise ValueError("0 < move ≤ 1 is required")
        if int(max_cycles) < 1:
            raise ValueError(f"max_cycles >= 1 is required, got {max_cycles}")
        self.move, self.l1, self.l2 = float(move), float(l1), float(l2)
        self.bisection_tol, self.max_bisect, self.dv_scale = float(bisection_tol), int(max_bisect), float(dv_scale)
        self.max_cycles = int(max_cycles)
        self.last_lambda = float("nan")
        self.last_lambdas: np.ndarray | None = None
        self.last_cycles, self.n_unconverged = 0, 0

    def kkt_multipliers(self) -> np.ndarray | None:
        """The update is x * sqrt(-df0 / (lambda * dv_scale * dg)); at an interior stationary point
        -df0 = lambda * dv_scale * dg, so the multiplier of g is lambda * dv_scale (unscaled objective)."""
        if self.last_lambdas is not None:
            return self.last_lambdas * self.dv_scale
        lm = float(self.last_lambda)
        return None if not np.isfinite(lm) else np.array([lm * self.dv_scale])

    def step(self, x: np.ndarray, f0: float, df0: np.ndarray, g: np.ndarray, dg: np.ndarray,
             constraint_fn: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
        dg = np.atleast_2d(dg)
        if constraint_fn is None:
            raise ValueError("OC needs constraint_fn (the bisection evaluates the constraint on x_new)")
        if dg.shape[0] > 1:
            return self._step_several(x, df0, dg, constraint_fn)
        dv = dg[0] * self.dv_scale
        l1, l2 = self.l1, self.l2
        xl, xu = np.maximum(0.0, x - self.move), np.minimum(1.0, x + self.move)
        ratio = np.sqrt(np.maximum(-df0, 0.0) / np.maximum(dv, 1e-30))
        xnew = x
        lm = 0.5 * (l1 + l2)
        for _ in range(self.max_bisect):
            lm = 0.5 * (l1 + l2)
            xnew = np.clip(x * ratio / math.sqrt(lm), xl, xu)
            if float(np.asarray(constraint_fn(xnew)).reshape(-1)[0]) > 0:
                l1 = lm
            else:
                l2 = lm
            if (l2 - l1) / (l1 + l2 + 1e-30) < self.bisection_tol:
                break
        self.last_lambda = lm
        return xnew

    def _step_several(self, x: np.ndarray, df0: np.ndarray, dg: np.ndarray,
                      constraint_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        check_volume_like(dg, "OC")
        dv = dg * self.dv_scale
        xl, xu = np.maximum(0.0, x - self.move), np.minimum(1.0, x + self.move)
        num = np.maximum(-df0, 0.0)

        def x_of(lam: np.ndarray) -> np.ndarray:
            return np.clip(x * np.sqrt(num / np.maximum(lam @ dv, 1e-30)), xl, xu)
        start = self.last_lambdas if self.last_lambdas is not None and len(self.last_lambdas) == len(dv) \
            else np.ones(len(dv))
        lam, cycles, ok = gauss_seidel_multipliers(x_of, constraint_fn, start, self.bisection_tol, self.max_cycles,
                                                   who="OC")
        self.last_lambdas, self.last_cycles = lam, cycles
        self.n_unconverged += 0 if ok else 1
        return x_of(lam)
