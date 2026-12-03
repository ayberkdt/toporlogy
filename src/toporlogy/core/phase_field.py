"""Phase-field fracture, material-point part: degradation, crack density functions and the strain-energy split
(ASM P1; preregistration ``docs/foundations/prereg/ASM_P1_phase_field.md``).

Model as specified in the ASM package (file 09, P1; the sources R14–R16 were NOT read in this session). Small strain,
isotropic linear elasticity (Lamé λ, μ), damage d ∈ [0, 1] (0 intact, 1 cracked):

    Π(u, d) = ∫ [g(d) ψ⁺(ε) + ψ⁻(ε) + (Gc/c_w) (w(d)/ℓ + ℓ |∇d|²)] dV − W_ext,   g(d) = k + (1 − k)(1 − d)²,

AT2: w = d², c_w = 2 (= Gc (d²/(2ℓ) + ℓ|∇d|²/2)); AT1: w = d, c_w = 8/3 (c_w = 4 ∫₀¹ √w). Gc [J/m²], ℓ [m], 0 ≤ k < 1.

Splits (``split``):

* ``"spectral"`` — ε = Σ_a ε_a n_a ⊗ n_a, ψ± = λ/2 ⟨tr ε⟩±² + μ Σ_a ⟨ε_a⟩±² (⟨x⟩± = max(±x, 0) with the sign kept:
  ⟨x⟩₋ = min(x, 0)). σ± = λ ⟨tr ε⟩± I + 2μ ε±, ε± = Σ_a ⟨ε_a⟩± n_a ⊗ n_a. Tangent of ε⁺ (derived here): in the
  eigenbasis dε̂⁺_ab = θ_ab dε̂_ab with θ_aa = H(ε_a) and θ_ab = (⟨ε_a⟩₊ − ⟨ε_b⟩₊)/(ε_a − ε_b) for ε_a ≠ ε_b — computed
  by cases (1 when both are positive, 0 when both are ≤ 0, ⟨·⟩₊/(ε_a − ε_b) otherwise, no cancellation), and the
  limit H(ε_a) at repeated eigenvalues; H(0) = 0 (ψ± are C¹, so only the tangent jumps at a sign change). Under
  this split a pure shear strain carries ψ⁺ = ψ⁻ = ψ/2: a fully damaged point keeps half of its shear stiffness
  (documented residual shear behaviour); purely compressive strains (all ε_a ≤ 0) carry ψ⁺ = 0.
* ``"none"`` — ψ⁺ = ψ, ψ⁻ = 0 (isotropic degradation, also in compression; the negative control of the split).

A volumetric–deviatoric split is a separate capability (not implemented). 2-D plane strain embeds ε₃₃ = 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CrackDensity", "SplitEnergy", "crack_density", "degradation", "split_energy"]

_EYE = np.eye(3)


@dataclass(frozen=True)
class CrackDensity:
    """w(d) = d^power (AT1: power 1, AT2: power 2) and the normalisation c_w."""

    name: str
    power: int
    c_w: float

    def w(self, d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """w, w′, w″ at d."""
        d = np.asarray(d, float)
        if self.power == 1:
            return d.copy(), np.ones_like(d), np.zeros_like(d)
        return d * d, 2.0 * d, np.full_like(d, 2.0)


def crack_density(model: str) -> CrackDensity:
    """``"AT1"`` (w = d, c_w = 8/3) or ``"AT2"`` (w = d², c_w = 2)."""
    if model == "AT1":
        return CrackDensity("AT1", 1, 8.0 / 3.0)
    if model == "AT2":
        return CrackDensity("AT2", 2, 2.0)
    raise ValueError(f"crack_density: model must be 'AT1' or 'AT2', got {model!r}")


def degradation(d: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """g = k + (1 − k)(1 − d)², g′, g″ at d (0 ≤ k < 1)."""
    d = np.asarray(d, float)
    a = 1.0 - k
    return k + a * (1.0 - d) ** 2, -2.0 * a * (1.0 - d), np.full_like(d, 2.0 * a)


@dataclass(frozen=True)
class SplitEnergy:
    """ψ± (n,), σ± (n, 3, 3) and, when requested, the tangents D± = ∂σ±/∂ε (n, 3, 3, 3, 3), minor- and
    major-symmetric."""

    psi_plus: np.ndarray
    psi_minus: np.ndarray
    sig_plus: np.ndarray
    sig_minus: np.ndarray
    D_plus: np.ndarray | None
    D_minus: np.ndarray | None


def _iso4(lam: float, mu: float) -> np.ndarray:
    I4s = 0.5 * (np.einsum("ik,jl->ijkl", _EYE, _EYE) + np.einsum("il,jk->ijkl", _EYE, _EYE))
    return lam * np.einsum("ij,kl->ijkl", _EYE, _EYE) + 2.0 * mu * I4s


def _theta_plus(e: np.ndarray) -> np.ndarray:
    """θ_ab of the positive-part function for eigenvalues e (n, 3), by cases (module notes)."""
    a, b = e[:, :, None], e[:, None, :]
    pa, pb = a > 0.0, b > 0.0
    diff = a - b
    with np.errstate(divide="ignore", invalid="ignore"):
        mixed = np.where(pa, a, 0.0) / diff - np.where(pb, b, 0.0) / diff
    th = np.where(pa & pb, 1.0, np.where(~pa & ~pb, 0.0, mixed))
    diag = np.where(e > 0.0, 1.0, 0.0)
    idx = np.arange(3)
    th[:, idx, idx] = diag
    return th


def split_energy(eps: np.ndarray, lam: float, mu: float, split: str = "spectral",
                 tangent: bool = True) -> SplitEnergy:
    """ψ±, σ± (and D±) at small strains ``eps`` (n, 3, 3) (symmetric)."""
    eps = np.asarray(eps, float)
    if eps.ndim != 3 or eps.shape[1:] != (3, 3) or not np.all(np.isfinite(eps)):
        raise ValueError("split_energy: eps must be a finite (n, 3, 3) array")
    eps = 0.5 * (eps + np.swapaxes(eps, 1, 2))
    n = len(eps)
    tr = np.trace(eps, axis1=1, axis2=2)
    if split == "none":
        C4 = _iso4(lam, mu)
        sig = lam * tr[:, None, None] * _EYE + 2.0 * mu * eps
        psi = 0.5 * np.einsum("nij,nij->n", sig, eps)
        zero = np.zeros((n, 3, 3))
        Dp = np.broadcast_to(C4, (n, 3, 3, 3, 3)).copy() if tangent else None
        Dm = np.zeros((n, 3, 3, 3, 3)) if tangent else None
        return SplitEnergy(psi, np.zeros(n), sig, zero, Dp, Dm)
    if split != "spectral":
        raise ValueError(f"split_energy: split must be 'spectral' or 'none', got {split!r}")
    e, Q = np.linalg.eigh(eps)
    ep, em = np.maximum(e, 0.0), np.minimum(e, 0.0)
    trp, trm = np.maximum(tr, 0.0), np.minimum(tr, 0.0)
    psi_p = 0.5 * lam * trp ** 2 + mu * np.sum(ep ** 2, axis=1)
    psi_m = 0.5 * lam * trm ** 2 + mu * np.sum(em ** 2, axis=1)
    eps_p = np.einsum("nia,na,nja->nij", Q, ep, Q)
    eps_m = eps - eps_p
    sig_p = lam * trp[:, None, None] * _EYE + 2.0 * mu * eps_p
    sig_m = lam * trm[:, None, None] * _EYE + 2.0 * mu * eps_m
    Dp = Dm = None
    if tangent:
        th = _theta_plus(e)
        T4 = np.einsum("nab,nia,njb,nka,nlb->nijkl", th, Q, Q, Q, Q)
        T4 = 0.5 * (T4 + np.swapaxes(T4, 3, 4))
        I4s = 0.5 * (np.einsum("ik,jl->ijkl", _EYE, _EYE) + np.einsum("il,jk->ijkl", _EYE, _EYE))
        II = np.einsum("ij,kl->ijkl", _EYE, _EYE)
        hp = (tr > 0.0).astype(float)
        Dp = lam * hp[:, None, None, None, None] * II + 2.0 * mu * T4
        Dm = lam * (1.0 - hp)[:, None, None, None, None] * II + 2.0 * mu * (I4s - T4)
    return SplitEnergy(psi_p, psi_m, sig_p, sig_m, Dp, Dm)
