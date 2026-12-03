"""Cohesive traction–separation law for interfaces (ASM Z1; preregistration
``docs/foundations/prereg/ASM_Z1_cohesive.md``).

An interface law, not a volume law: input separation δ = [δ_n, δ_s, δ_t] (n, 3) in m (δ_n > 0 opening), output
traction t (n, 3) in Pa, tangent ∂t/∂δ (n, 3, 3) in Pa/m, energy per area ψ and dissipation increment D in J/m². It
does not implement the volume contract of :mod:`toporlogy.core.constitutive` (no ``evaluate``); an interface element
(package Z2) is NOT provided.

:class:`CohesiveLaw` — bilinear law, one penalty stiffness K for the three directions (declared assumption: with a
common K the energy split of a proportional path is G_shear/(G_I + G_shear) = δ_sh²/λ² at every instant):

* effective separation λ = √(⟨δ_n⟩² + δ_s² + δ_t²) (compression does not drive damage), mode mix B = (δ_s² + δ_t²)/λ²;
* initiation, quadratic nominal traction (⟨t_n⟩/N)² + (t_s/S)² + (t_t/T)² = 1 with undamaged t = Kδ: along the current
  unit direction c = δ⁺/λ, λ₀ = 1/(K √((c_n/N)² + (c_s/S)² + (c_t/T)²));
* propagation, Benzeggagh–Kenane G_c = G_Ic + (G_IIc − G_Ic) B^η (G_IIIc = G_IIc assumed); linear softening in λ,
  λ_f = 2G_c/(K λ₀) > λ₀ required (checked for the pure modes at construction, for the mixed mode at onset);
* damage d = λ_f(κ − λ₀)/(κ(λ_f − λ₀)) for λ₀ < κ < λ_f, 1 beyond, capped at 1 − k (residual k, default 0: a fully
  separated interface carries no tension), κ = max λ since the onset step;
* tractions t_n = (1 − d)K⟨δ_n⟩ + K min(δ_n, 0) (frictionless closure: compression penalty, undamaged and not part of
  the fracture work), t_s,t = (1 − d)K δ_s,t.

History rule for a changing mode mix: λ₀, λ_f and B are frozen at the step where damage starts (state
``lambda0``, ``lambdaf``, ``mode_mix0``) and used for the rest of the history. This keeps d non-decreasing and D ≥ 0 on
every path, and reproduces G_c(B) exactly on proportional paths; for non-proportional paths the dissipated energy is
NOT verified against a published variable-mode law (package Z05: declared, the diagnostic ``mode_mix_drift`` reports
|B − B₀|). Pure modes I, II, III are recovered exactly (B = 0 → G_Ic, λ₀ = N/K; B = 1 → G_IIc, λ₀ = S/K or T/K).

Normal tie (``normal_tie=True``, ASM Z11b; ``docs/foundations/prereg/ASM_Z11b_enf_tie.md``): the normal direction is
a linear frictionless tie, t_n = K δ_n in tension and compression, undamaged, and δ_n is left out of λ and B
(λ = √(δ_s² + δ_t²), B = 1), so damage is driven by shear alone. It models crack faces that stay closed (mode II
benchmarks such as the ENF) without the kink of the unilateral closure at δ_n = 0, which stalled Newton in ASM Z11 run 1
(faces at zero gap and zero pressure); it is valid only while the tie tension is negligible, which the caller must
check.

ψ = ½(1 − d)K λ² + ½K min(δ_n, 0)² (½K δ_n² with the normal tie), damage force Y = ½Kλ², D = Y(δ_{n+1})Δd ≥ 0
(backward Euler in d). Tangent: secant (1 − d)K on the opening/shear entries, K on the normal entry in compression
(always with the normal tie), minus K d'(κ) δ⁺⊗δ⁺/λ on loading (d' = λ₀λ_f/((λ_f − λ₀)κ²)); symmetric because K is
common; at λ = κ_n exactly the unloading (secant) side.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from toporlogy.core.constitutive import InadmissibleState

__all__ = ["CohesiveLaw", "CohesiveUpdate"]


@dataclass
class CohesiveUpdate:
    """Result of :meth:`CohesiveLaw.update`: traction (n, 3) [Pa], tangent (n, 3, 3) [Pa/m] or None, trial state,
    diagnostics, energy per area (n,) [J/m²], dissipation increment (n,) [J/m²]."""

    traction: np.ndarray
    tangent: np.ndarray | None
    trial_state: dict[str, np.ndarray]
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)
    energy: np.ndarray | None = None
    dissipation: np.ndarray | None = None


def _pos(name: str, v: Any) -> float:
    x = float(v)
    if not (math.isfinite(x) and x > 0.0):
        raise ValueError(f"CohesiveLaw: {name} must be finite and > 0, got {v!r}")
    return x


class CohesiveLaw:
    """Bilinear mixed-mode cohesive law (module notes). ``penalty`` K [Pa/m]; strengths ``normal_strength`` N,
    ``shear_strength`` S, ``tear_strength`` T (default S) [Pa]; toughness ``G_Ic``, ``G_IIc`` [J/m²]; BK exponent
    ``eta`` > 0; ``residual_stiffness`` k ∈ [0, 1); ``normal_tie`` (default False; module notes, ASM Z11b). State:
    ``kappa``, ``damage``, ``lambda0``, ``lambdaf``, ``mode_mix0`` (n,) (``lambda0`` = 0 before onset)."""

    name = "cohesive_bilinear_bk"
    state_fields: tuple[str, ...] = ("kappa", "damage", "lambda0", "lambdaf", "mode_mix0")

    def __init__(self, penalty: float, normal_strength: float, shear_strength: float, G_Ic: float, G_IIc: float,
                 eta: float, tear_strength: float | None = None, residual_stiffness: float = 0.0,
                 normal_tie: bool = False) -> None:
        self.K = _pos("penalty", penalty)
        self.normal_tie = bool(normal_tie)
        self.N = _pos("normal_strength", normal_strength)
        self.S = _pos("shear_strength", shear_strength)
        self.T = self.S if tear_strength is None else _pos("tear_strength", tear_strength)
        self.GIc, self.GIIc = _pos("G_Ic", G_Ic), _pos("G_IIc", G_IIc)
        self.eta = _pos("eta", eta)
        self.k = float(residual_stiffness)
        if not (math.isfinite(self.k) and 0.0 <= self.k < 1.0):
            raise ValueError("CohesiveLaw: residual_stiffness must be in [0, 1)")
        for nm, s, g in (("mode I", self.N, self.GIc), ("mode II", self.S, self.GIIc), ("mode III", self.T, self.GIIc)):
            l0 = s / self.K
            if not 2.0 * g / s > l0:
                raise ValueError(f"CohesiveLaw: {nm} needs delta_f = 2Gc/strength > delta_0 = strength/K "
                                 f"({2.0 * g / s:.6g} <= {l0:.6g}); raise K or check Gc, strength")

    def initial_state(self, n: int) -> dict[str, np.ndarray]:
        z = np.zeros(n)
        return {"kappa": z.copy(), "damage": z.copy(), "lambda0": z.copy(), "lambdaf": z.copy(),
                "mode_mix0": z.copy()}

    def toughness(self, B: np.ndarray) -> np.ndarray:
        """BK G_c(B), B = G_shear/(G_I + G_shear) ∈ [0, 1]."""
        return self.GIc + (self.GIIc - self.GIc) * np.asarray(B, float) ** self.eta

    def cumulative_dissipation(self, state: dict[str, np.ndarray]) -> np.ndarray:
        """Total dissipated energy per area (n,) [J/m²] of a state, exact for the frozen (λ₀, λ_f) since d depends on
        κ only: D(κ) = ∫ Y dd = ½Kλ₀λ_f (min(κ, κ_c) − λ₀)/(λ_f − λ₀), κ_c where d reaches the cap (= λ_f, D = G_c, for
        k = 0); 0 before onset. The per-step ``dissipation`` of :meth:`update` is the backward-Euler Y(δ_{n+1})Δd (first
        order in the step) and its sum differs from this on coarse steps (added after ASM Z3 run 1)."""
        l0 = np.asarray(state["lambda0"], float)
        lf = np.asarray(state["lambdaf"], float)
        kap = np.asarray(state["kappa"], float)
        out = np.zeros_like(kap)
        on = l0 > 0.0
        if on.any():
            cap = 1.0 - self.k
            kc = l0[on] * lf[on] / (lf[on] - cap * (lf[on] - l0[on]))
            out[on] = 0.5 * self.K * l0[on] * lf[on] * (np.minimum(kap[on], kc) - l0[on]) / (lf[on] - l0[on])
        return out

    def onset_separation(self, c: np.ndarray) -> np.ndarray:
        """λ₀ along unit directions c (n, 3) with c_n ≥ 0 (quadratic nominal-traction initiation)."""
        q = (c[:, 0] / self.N) ** 2 + (c[:, 1] / self.S) ** 2 + (c[:, 2] / self.T) ** 2
        return 1.0 / (self.K * np.sqrt(q))

    def update(self, delta: np.ndarray, committed: dict[str, np.ndarray], request: Any = None) -> CohesiveUpdate:
        """Traction, tangent, trial state at separations ``delta`` (n, 3) from the committed state; ``request`` is
        accepted for symmetry with the volume laws (its ``tangent`` / ``energy`` flags are honoured if present)."""
        want_C = True if request is None else bool(getattr(request, "tangent", True))
        want_E = True if request is None else bool(getattr(request, "energy", True))
        dl = np.asarray(delta, float)
        if dl.ndim != 2 or dl.shape[1] != 3 or not np.all(np.isfinite(dl)):
            raise InadmissibleState(f"{self.name}: separations must be finite (n, 3)")
        n = len(dl)
        kap_n = np.asarray(committed["kappa"], float).reshape(n)
        d_n = np.asarray(committed["damage"], float).reshape(n)
        l0_n = np.asarray(committed["lambda0"], float).reshape(n)
        lf_n = np.asarray(committed["lambdaf"], float).reshape(n)
        B0_n = np.asarray(committed["mode_mix0"], float).reshape(n)
        if not (np.all(np.isfinite(kap_n)) and np.all(kap_n >= 0) and np.all(d_n >= 0) and np.all(d_n <= 1 - self.k)
                and np.all((l0_n == 0) | (lf_n > l0_n))):
            raise InadmissibleState(f"{self.name}: inadmissible committed state")
        dp = dl.copy()
        dp[:, 0] = 0.0 if self.normal_tie else np.maximum(dl[:, 0], 0.0)
        lam = np.sqrt(np.einsum("ni,ni->n", dp, dp))
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.where(lam[:, None] > 0.0, dp / lam[:, None], 0.0)
            B = np.where(lam > 0.0, (dp[:, 1] ** 2 + dp[:, 2] ** 2) / lam ** 2, 0.0)
        started = l0_n > 0.0
        l0 = l0_n.copy()
        lf = lf_n.copy()
        B0 = B0_n.copy()
        fresh = ~started & (lam > 0.0)
        if fresh.any():
            l0c = self.onset_separation(c[fresh])
            onset = lam[fresh] > l0c
            idx = np.flatnonzero(fresh)[onset]
            if len(idx):
                l0s = l0c[onset]
                lfs = 2.0 * self.toughness(B[idx]) / (self.K * l0s)
                if np.any(lfs <= l0s):
                    raise InadmissibleState(f"{self.name}: mixed-mode lambda_f <= lambda_0 at onset (raise K)")
                l0[idx], lf[idx], B0[idx] = l0s, lfs, B[idx]
        kap = np.maximum(kap_n, lam)
        newly = (l0 > 0.0) & ~started
        kap[newly] = lam[newly]                                   # κ counts from the onset step
        active = l0 > 0.0
        d_raw = np.zeros(n)
        dd = np.zeros(n)
        if active.any():
            a = np.flatnonzero(active)
            ka, l0a, lfa = kap[a], l0[a], lf[a]
            soft = (ka > l0a) & (ka < lfa)
            with np.errstate(invalid="ignore", divide="ignore"):
                d_raw[a] = np.where(ka >= lfa, 1.0, np.where(soft, lfa * (ka - l0a) / (ka * (lfa - l0a)), 0.0))
                dd[a] = np.where(soft, l0a * lfa / ((lfa - l0a) * ka ** 2), 0.0)
        cap = 1.0 - self.k
        d = np.maximum(d_n, np.minimum(d_raw, cap))
        loading = active & (lam > kap_n) & (d > d_n) & (d_raw < cap)
        opening = dl[:, 0] > 0.0
        t = (1.0 - d)[:, None] * self.K * dp
        t[:, 0] += self.K * (dl[:, 0] if self.normal_tie else np.minimum(dl[:, 0], 0.0))
        C = None
        if want_C:
            C = np.zeros((n, 3, 3))
            C[:, 0, 0] = np.where(opening & (not self.normal_tie), (1.0 - d) * self.K, self.K)
            C[:, 1, 1] = C[:, 2, 2] = (1.0 - d) * self.K
            if loading.any():
                L = np.flatnonzero(loading)
                outer = dp[L][:, :, None] * dp[L][:, None, :]         # formed first: bitwise symmetric
                C[L] -= (self.K * dd[L] / lam[L])[:, None, None] * outer
        Y = 0.5 * self.K * lam ** 2
        closure = dl[:, 0] if self.normal_tie else np.minimum(dl[:, 0], 0.0)
        energy = (1.0 - d) * Y + 0.5 * self.K * closure ** 2 if want_E else None
        diss = Y * (d - d_n)
        diag = {"damage": d.copy(), "effective_separation": lam, "mode_mix": B, "loading": loading.astype(float),
                "mode_mix_drift": np.where(active, np.abs(B - B0), 0.0)}
        state = {"kappa": kap, "damage": d, "lambda0": l0, "lambdaf": lf, "mode_mix0": B0}
        return CohesiveUpdate(t, C, state, diag, energy, diss)
