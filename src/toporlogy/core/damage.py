"""Isotropic scalar damage with crack-band regularization in physical units (ASM D1; preregistration
``docs/foundations/prereg/ASM_D1_damage.md``).

:class:`IsotropicDamage` implements the small-strain history contract of :mod:`toporlogy.core.constitutive`
(``update(eps (n, 3, 3), committed, request) -> HistoryUpdate``; ``evaluate`` = the shared helper: 3-D and plane
strain, plane stress refused). Tension-positive stress, Voigt [xx, yy, zz, yz, xz, xy], engineering shear strain.
Rate independent (a time step in the request is ignored).

Law. σ = (1 − d) ℂ_e : ε, ψ = (1 − d) ψ₀, ψ₀ = ½ ε:ℂ_e:ε (isotropic ℂ_e from K, G). Equivalent strain
ε̃ = ‖⟨ε⟩₊‖ = √(Σ_a ⟨ε_a⟩₊²) over the principal strains (a Mazars-type tensile measure: in uniaxial stress ε̃ = ε_xx,
so the envelope is exactly the crack-band reference σ = (1 − d) E ε). History κ = max(κ_n, ε̃) (irreversible).
Linear softening in total strain with the triangular total-work convention: ε₀ = σ₀/E, ε_f = 2 G_f/(h σ₀) (G_f = h ∫σ dε
over the full uniaxial curve), ε_f > ε₀ required (h < 2 E G_f/σ₀²). Damage

    d(κ) = 0 (κ ≤ ε₀),  1 − (ε₀/(ε_f − ε₀))(ε_f/κ − 1) (ε₀ < κ < ε_f),  1 (κ ≥ ε_f),

capped at 1 − k (declared residual stiffness k, 0 < k < 1), and never below the committed d (``d_old`` lower bound).
Unloading and reloading below κ follow the secant (1 − d) ℂ_e. Damage force Y = ψ₀ ≥ 0, dissipation increment
D = Y(ε_{n+1}) Δd ≥ 0 (backward Euler in d).

**Declared behaviour (not a tension-only law).** The degradation is isotropic: once d > 0 the compressive stiffness is
reduced as well (no unilateral crack closure), and uniaxial compression damages through the lateral (Poisson)
extension: both lateral principal strains are ν|ε_xx|, so ε̃ = √2 ν|ε_xx| and the onset is at |σ| = σ₀/(√2 ν).
A state whose principal strains are all ≤ 0 never increases d. A spectral
tension/compression split is NOT provided (its uniaxial envelope is not (1 − d)Eε, so the crack-band energy formula
above would not hold without a separate derivation).

Algorithmic tangent: loading (ε̃ > κ_n, ε₀ < ε̃, d below the cap) ℂ = (1 − d) ℂ_e − (ℂ_e:ε) ⊗ d'(κ) ε⁺/ε̃ with ε⁺ the
positive part of ε (the gradient of ε̃, valid also at repeated principal strains), d' = ε₀ ε_f/((ε_f − ε₀) κ²);
otherwise the secant (1 − d) ℂ_e (at ε̃ = κ_n exactly the unloading side is returned). Not symmetric on loading.

Crack band: ``band_width`` h is the length of the element projected on the crack normal (:func:`crack_band_width`, the
max − min of the node projections), not the cube root of the element volume. ``tensile_strength`` and ``band_width``
may be per integration point ((n,) arrays, the order of the points of the caller, e.g. ``HistoryProblem``: element
major), so that an FE model can carry a weakened element. Mesh objectivity is claimed only in the scope of the
preregistration (1-D localization in a bar), not for arbitrary orientation or distortion.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from toporlogy.core.constitutive import (HistoryUpdate, InadmissibleState, Kinematics, MaterialRequest,
                                         MaterialResponse, small_strain_history_evaluate)

__all__ = ["IsotropicDamage", "crack_band_width"]

_DEFAULT_REQUEST = MaterialRequest()
_EYE = np.eye(3)
_ONE6 = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
_IDEV6 = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5]) - np.outer(_ONE6, _ONE6) / 3.0
_VA = np.array([0, 1, 2, 1, 0, 0])
_VB = np.array([0, 1, 2, 2, 2, 1])


def crack_band_width(points: np.ndarray, normal: np.ndarray) -> float:
    """Projected element length along the crack normal: max_i n·x_i − min_i n·x_i, ``points`` (m, 3) the element
    nodes, ``normal`` (3,) any non-zero vector (normalized here)."""
    P = np.asarray(points, float)
    n = np.asarray(normal, float).reshape(3)
    nn = float(np.linalg.norm(n))
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 2 or not np.all(np.isfinite(P)):
        raise ValueError("crack_band_width: points must be (m >= 2, 3) finite coordinates")
    if not (math.isfinite(nn) and nn > 0.0):
        raise ValueError("crack_band_width: the normal must be a finite non-zero vector")
    s = P @ (n / nn)
    return float(s.max() - s.min())


def _pos_array(name: str, v: Any) -> np.ndarray:
    a = np.asarray(v, float)
    if a.ndim > 1 or a.size == 0 or not np.all(np.isfinite(a)) or not np.all(a > 0.0):
        raise ValueError(f"{name} must be a finite positive scalar or (n,) array, got {v!r}")
    return a


class IsotropicDamage:
    """Isotropic scalar damage, linear crack-band softening (module notes).

    ``K``, ``G`` [Pa]; ``tensile_strength`` σ₀ [Pa] and ``band_width`` h [m] (scalars or (n,) per point);
    ``fracture_energy`` G_f [J/m²]; ``residual_stiffness`` k (0 < k < 1, default 1e-6). State: ``kappa`` (n,) history
    of ε̃ (0 initially), ``damage`` (n,)."""

    name = "isotropic_damage"
    kinematics = "small"
    conservative = False
    physical = True
    state_fields: tuple[str, ...] = ("kappa", "damage")

    def __init__(self, K: float, G: float, tensile_strength: Any, fracture_energy: float, band_width: Any,
                 residual_stiffness: float = 1e-6) -> None:
        self.K, self.G = float(K), float(G)
        if not (math.isfinite(self.K) and math.isfinite(self.G) and self.K > 0.0 and self.G > 0.0):
            raise ValueError("IsotropicDamage: K and G must be finite and > 0")
        self.E = 9.0 * self.K * self.G / (3.0 * self.K + self.G)
        self.nu = (3.0 * self.K - 2.0 * self.G) / (2.0 * (3.0 * self.K + self.G))
        self.s0 = _pos_array("tensile_strength", tensile_strength)
        self.h = _pos_array("band_width", band_width)
        self.Gf = float(fracture_energy)
        if not (math.isfinite(self.Gf) and self.Gf > 0.0):
            raise ValueError("IsotropicDamage: fracture_energy must be finite and > 0")
        self.k = float(residual_stiffness)
        if not (math.isfinite(self.k) and 0.0 < self.k < 1.0):
            raise ValueError("IsotropicDamage: residual_stiffness must be in (0, 1)")
        self.eps0 = self.s0 / self.E
        self.epsf = 2.0 * self.Gf / (self.h * self.s0)
        if np.any(self.epsf <= self.eps0):
            lch = self.E * self.Gf / self.s0 ** 2
            raise ValueError("IsotropicDamage: eps_f = 2 Gf/(h s0) must exceed eps_0 = s0/E, i.e. h < 2 E Gf/s0^2 "
                             f"(= {np.min(2.0 * lch):.6g} m); refine the band or check Gf, s0")
        self.Ce6 = self.K * np.outer(_ONE6, _ONE6) + 2.0 * self.G * _IDEV6

    def initial_state(self, n: int) -> dict[str, np.ndarray]:
        return {"kappa": np.zeros(n), "damage": np.zeros(n)}

    def _pp(self, a: np.ndarray, n: int) -> np.ndarray:
        if a.ndim == 0:
            return np.full(n, float(a))
        if a.shape != (n,):
            raise ValueError(f"{self.name}: a per-point parameter has shape {a.shape}, the call has {n} points")
        return a

    def damage_of(self, kappa: np.ndarray, eps0: np.ndarray, epsf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """d(κ) (uncapped, in [0, 1]) and d'(κ) for the given per-point ε₀, ε_f."""
        kap = np.asarray(kappa, float)
        soft = (kap > eps0) & (kap < epsf)
        with np.errstate(divide="ignore", invalid="ignore"):
            d_s = 1.0 - (eps0 / (epsf - eps0)) * (epsf / kap - 1.0)
            dd_s = eps0 * epsf / ((epsf - eps0) * kap ** 2)
        d = np.where(kap >= epsf, 1.0, np.where(soft, d_s, 0.0))
        dd = np.where(soft, dd_s, 0.0)
        return d, dd

    def evaluate(self, kin: Kinematics, params: Mapping[str, Any] | None, committed: Mapping[str, np.ndarray],
                 request: MaterialRequest = _DEFAULT_REQUEST) -> MaterialResponse:
        return small_strain_history_evaluate(self, kin, committed, request)

    def update(self, eps: np.ndarray, committed: Mapping[str, np.ndarray],
               request: MaterialRequest = _DEFAULT_REQUEST) -> HistoryUpdate:
        eps = np.asarray(eps, float)
        n = len(eps)
        kap_n = np.asarray(committed["kappa"], float).reshape(n)
        d_n = np.asarray(committed["damage"], float).reshape(n)
        if not (np.all(np.isfinite(kap_n)) and np.all(kap_n >= 0.0) and np.all(np.isfinite(d_n))
                and np.all(d_n >= 0.0) and np.all(d_n <= 1.0 - self.k)):
            raise InadmissibleState(f"{self.name}: committed kappa must be >= 0 and damage in [0, 1 - k]")
        if not np.all(np.isfinite(eps)):
            raise InadmissibleState(f"{self.name}: non-finite strain")
        eps0, epsf = self._pp(self.eps0, n), self._pp(self.epsf, n)
        lam, V = np.linalg.eigh(eps)
        lp = np.maximum(lam, 0.0)
        eplus = np.einsum("nia,na,nja->nij", V, lp, V)
        et = np.sqrt(np.sum(lp ** 2, axis=1))
        kap = np.maximum(kap_n, et)
        d_raw, dd = self.damage_of(kap, eps0, epsf)
        cap = 1.0 - self.k
        d = np.maximum(d_n, np.minimum(d_raw, cap))
        loading = (et > kap_n) & (et > eps0) & (d_raw < cap) & (d > d_n)
        tr = np.trace(eps, axis1=1, axis2=2)
        sig0 = 2.0 * self.G * eps + ((self.K - 2.0 * self.G / 3.0) * tr)[:, None, None] * _EYE
        sig = (1.0 - d)[:, None, None] * sig0
        psi0 = 0.5 * np.einsum("nij,nij->n", sig0, eps)
        C6 = None
        if request.tangent:
            C6 = (1.0 - d)[:, None, None] * self.Ce6[None]
            if loading.any():
                L = np.flatnonzero(loading)
                g = eplus[L][:, _VA, _VB] / et[L][:, None]               # dε̃/dε, engineering-Voigt row
                C6[L] -= dd[L][:, None, None] * sig0[L][:, _VA, _VB][:, :, None] * g[:, None, :]
        energy = (1.0 - d) * psi0 if request.energy else None
        diss = psi0 * (d - d_n)
        diag = {"damage": d.copy(), "equivalent_strain": et, "loading": loading.astype(float),
                "damage_force": psi0}
        return HistoryUpdate(sig, C6, {"kappa": kap, "damage": d}, diag, energy, diss)
