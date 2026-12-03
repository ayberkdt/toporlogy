"""Physical isotropic and transversely isotropic hyperelastic laws (ASM H1; preregistration
``docs/foundations/prereg/ASM_H1_hyperelastic.md``).

Every law here is a **physical** law: parameters in Pa (or any one declared consistent stress unit), nothing is scaled
by a Young modulus, ``physical = True``. The unit-modulus FE physics refuse such a law (MATERIAL_CONTRACT.md); the
legacy normalized :class:`toporlogy.core.constitutive.NeoHooke` and :class:`SaintVenantKirchhoff` are not touched.

Contract (that of :mod:`toporlogy.core.constitutive` for ``finite`` kinematics): input the displacement gradient
H = F − I; output the second Piola–Kirchhoff stress S (Voigt, physical shear) and ℂ = ∂S/∂E (Voigt, engineering-shear
E), the energy ψ per unit reference volume on request. Other measures follow from :mod:`toporlogy.core.tensor`
(P = F S, σ = F S Fᵀ / J). 3-D and 2-D plane strain (F₃₃ = 1); plane stress is refused (not implemented for these
laws).

Energy split (decoupled, compressible): ψ = ψ_iso(C̄) + U(J) [+ ψ_f(I₄)], C̄ = J^(−2/3) C, Ī₁ = tr C̄,
Ī₂ = ½((tr C̄)² − tr C̄²), U(J) = ½κ (ln J)² (the chosen volumetric option; it is not a polyconvexity statement).
Small-strain limit: shear modulus μ₀, bulk modulus κ (each law states its μ₀).

* :class:`MooneyRivlin`: ψ_iso = C10 (Ī₁ − 3) + C01 (Ī₂ − 3), μ₀ = 2(C10 + C01); admissible C10 > 0, C01 ≥ 0.
* :class:`Ogden`: ψ_iso = Σ_i (2μ_i/α_i²)(λ̄₁^α_i + λ̄₂^α_i + λ̄₃^α_i − 3), μ₀ = Σ μ_i; α_i ≠ 0 and μ_i > 0
  (in this convention each term contributes μ_i to the small-strain shear modulus for either sign of α_i; the other
  common convention Σ (μ_i/α_i)(…) needs μ_i α_i > 0 instead — the two are not mixed). Evaluated as
  Σ c_i (tr C̄^(α_i/2) − 3) with the spectral power and its Fréchet derivative (:mod:`toporlogy.core.spectral`,
  exact at repeated stretches).
* :class:`Gent`: ψ_iso = −(μ J_m / 2) ln(1 − (Ī₁ − 3)/J_m), J_m > 0; μ₀ = μ. Outside the domain Ī₁ − 3 < J_m the
  state is inadmissible (lock-up): :class:`InadmissibleState`, never clipped.
* :class:`ArrudaBoyce`: the five-term expansion ψ_iso = μ Σ_{i=1..5} c_i / N^(i−1) (Ī₁^i − 3^i) with
  c = (1/2, 1/20, 11/1050, 19/7000, 519/673750); the truncated series, not the inverse-Langevin law. μ₀ =
  μ (1 + 3/(5N) + 99/(175N²) + 513/(875N³) + 42039/(67375N⁴)) (derived in the preregistration from
  μ₀ = 2 ∂ψ/∂Ī₁ at Ī₁ = 3).
* :class:`FiberTension`: an isotropic base law plus one tension-only fibre term along the unit reference direction
  a₀, ψ_f = k₁/(2k₂) [exp(k₂ ⟨I₄ − 1⟩₊²) − 1], I₄ = a₀·C a₀ (the **full** C, not C̄); zero for I₄ ≤ 1 (an active
  set; the one-sided second derivative at I₄ = 1 is 0 from below and 2k₁ ∂I₄⊗∂I₄·4 from above — labelled). It is
  not general orthotropic elasticity and not the full HGO model (no dispersion, one family).

Tangents: for ψ(Ī₁, Ī₂, J, I₄), S = 2 Σ_k ψ_k ∂k/∂C and ℂ = 4 [Σ_k ψ_k ∂²k/∂C² + Σ_kl ψ_kl ∂k/∂C ⊗ ∂l/∂C]
with the invariant derivatives written in :func:`_invariant_derivatives` (derivation in the preregistration).
Failures: J ≤ 0 or a non-finite gradient → :class:`InadmissibleState`.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from toporlogy.core import tensor as T
from toporlogy.core.constitutive import (InadmissibleState, Kinematics, MaterialRequest, MaterialResponse)
from toporlogy.core.spectral import spectral_frechet, spectral_function

__all__ = ["MooneyRivlin", "Ogden", "Gent", "ArrudaBoyce", "FiberTension", "ARRUDA_BOYCE_COEFFICIENTS",
           "arruda_boyce_mu0"]

ARRUDA_BOYCE_COEFFICIENTS = (1.0 / 2.0, 1.0 / 20.0, 11.0 / 1050.0, 19.0 / 7000.0, 519.0 / 673750.0)
_DEFAULT_REQUEST = MaterialRequest()
_EYE = np.eye(3)
_VA = np.array([p[0] for p in T.VOIGT_3D])
_VB = np.array([p[1] for p in T.VOIGT_3D])
_IP2 = [0, 1, 5]                                   # in-plane Voigt rows of the 3-D order [xx, yy, zz, yz, xz, xy]


def arruda_boyce_mu0(mu: float, N: float) -> float:
    """Small-strain shear modulus of the five-term Arruda–Boyce energy: μ₀ = 2 ∂ψ/∂Ī₁ at Ī₁ = 3."""
    return 2.0 * mu * sum(c * (i + 1) * 3.0 ** i / N ** i for i, c in enumerate(ARRUDA_BOYCE_COEFFICIENTS))


def _pos(name: str, v: float, strict: bool = True) -> float:
    x = float(v)
    if not (math.isfinite(x) and (x > 0.0 if strict else x >= 0.0)):
        raise ValueError(f"{name} must be finite and {'> 0' if strict else '>= 0'}, got {v!r}")
    return x


def _outer(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return A[:, :, :, None, None] * B[:, None, None, :, :]


def _sym_inv4(Ci: np.ndarray) -> np.ndarray:
    """𝕀_ijkl = ½(Ci_ik Ci_jl + Ci_il Ci_jk) = −∂C⁻¹/∂C."""
    return 0.5 * (np.einsum("nik,njl->nijkl", Ci, Ci) + np.einsum("nil,njk->nijkl", Ci, Ci))


_ISYM = 0.5 * (np.einsum("ik,jl->ijkl", _EYE, _EYE) + np.einsum("il,jk->ijkl", _EYE, _EYE))


def _kinematic_c(kin: Kinematics) -> tuple[np.ndarray, np.ndarray]:
    """C (n, 3, 3) and J (n,) of 3-D or plane-strain kinematics, formed from H without subtracting I."""
    H = kin.grad
    if not np.all(np.isfinite(H)):
        raise InadmissibleState("non-finite displacement gradient")
    if kin.dim == 2:
        H3 = np.zeros((kin.n, 3, 3))
        H3[:, :2, :2] = H
        H = H3
    Jm1 = T.jacobian_minus_one(H)
    J = 1.0 + Jm1
    if not np.all(J > 0.0):
        raise InadmissibleState("det F <= 0")
    C = _EYE + 2.0 * T.green_lagrange(H)
    return C, J


def _invariant_derivatives(C: np.ndarray, J: np.ndarray) -> dict[str, Any]:
    """Ī₁, Ī₂ and first/second derivatives with respect to C of Ī₁, Ī₂, J (4th-order tensors with the first index
    pair the differentiated component)."""
    Ci = np.linalg.inv(C)
    I1 = np.trace(C, axis1=1, axis2=2)
    C2 = C @ C
    I2 = 0.5 * (I1 ** 2 - np.trace(C2, axis1=1, axis2=2))
    w1, w2 = J ** (-2.0 / 3.0), J ** (-4.0 / 3.0)
    b = (slice(None), None, None)
    b4 = (slice(None), None, None, None, None)
    eye = np.broadcast_to(_EYE, C.shape)
    Isym = np.broadcast_to(_ISYM, C.shape[:1] + (3, 3, 3, 3))
    Ic = _sym_inv4(Ci)
    dI1b = w1[b] * (eye - (I1 / 3.0)[b] * Ci)
    X = I1[b] * eye - C - (2.0 / 3.0) * I2[b] * Ci
    dI2b = w2[b] * X
    dJ = 0.5 * J[b] * Ci
    d2I1b = w1[b4] * (-(1.0 / 3.0) * (_outer(eye, Ci) + _outer(Ci, eye)) + (I1 / 9.0)[b4] * _outer(Ci, Ci)
                      + (I1 / 3.0)[b4] * Ic)
    dX = _outer(eye, eye) - Isym - (2.0 / 3.0) * _outer(Ci, I1[b] * eye - C) + (2.0 / 3.0) * I2[b4] * Ic
    d2I2b = w2[b4] * (dX - (2.0 / 3.0) * _outer(X, Ci))
    d2J = J[b4] * (0.25 * _outer(Ci, Ci) - 0.5 * Ic)
    return {"Ci": Ci, "I1b": w1 * I1, "I2b": w2 * I2, "dI1b": dI1b, "dI2b": dI2b, "dJ": dJ,
            "d2I1b": d2I1b, "d2I2b": d2I2b, "d2J": d2J, "Ic": Ic}


class _PhysicalHyperelastic:
    """Shared evaluate of the decoupled laws; a subclass defines ``_iso(I1b, I2b)`` returning
    (ψ, ψ₁, ψ₂, ψ₁₁, ψ₁₂, ψ₂₂) and optionally overrides ``_extra``."""

    kinematics = "finite"
    conservative = True
    physical = True
    state_fields: tuple[str, ...] = ()
    name = "hyperelastic"
    mu0: float
    kappa: float

    def initial_state(self, n: int) -> dict[str, np.ndarray]:
        return {}

    def _iso(self, I1b: np.ndarray, I2b: np.ndarray) -> tuple[np.ndarray, ...]:
        raise NotImplementedError

    def _extra(self, C: np.ndarray, J: np.ndarray, inv: dict[str, Any]
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Additional energy, 2∂/∂C (S part) and 4∂²/∂C² (ℂ part, 4th order) — none by default."""
        n = len(J)
        return np.zeros(n), np.zeros((n, 3, 3)), np.zeros((n, 3, 3, 3, 3)), {}

    def response(self, C: np.ndarray, J: np.ndarray, tangent: bool = True
                 ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, dict[str, np.ndarray]]:
        """S (n, 3, 3), ℂ (n, 3, 3, 3, 3) or None, ψ (n,), diagnostics at C, J."""
        inv = _invariant_derivatives(C, J)
        psi_i, p1, p2, p11, p12, p22 = self._iso(inv["I1b"], inv["I2b"])
        lnJ = np.log(J)
        U, dU, d2U = 0.5 * self.kappa * lnJ ** 2, self.kappa * lnJ / J, self.kappa * (1.0 - lnJ) / J ** 2
        b = (slice(None), None, None)
        b4 = (slice(None), None, None, None, None)
        S = 2.0 * (p1[b] * inv["dI1b"] + p2[b] * inv["dI2b"] + dU[b] * inv["dJ"])
        psi_x, S_x, CC_x, diag = self._extra(C, J, inv)
        S = S + S_x
        CC = None
        if tangent:
            CC = 4.0 * (p1[b4] * inv["d2I1b"] + p2[b4] * inv["d2I2b"] + dU[b4] * inv["d2J"]
                        + p11[b4] * _outer(inv["dI1b"], inv["dI1b"])
                        + p12[b4] * (_outer(inv["dI1b"], inv["dI2b"]) + _outer(inv["dI2b"], inv["dI1b"]))
                        + p22[b4] * _outer(inv["dI2b"], inv["dI2b"])
                        + d2U[b4] * _outer(inv["dJ"], inv["dJ"])) + CC_x
        return S, CC, psi_i + U + psi_x, diag

    def evaluate(self, kin: Kinematics, params: Mapping[str, Any] | None = None,
                 committed: Mapping[str, np.ndarray] | None = None,
                 request: MaterialRequest = _DEFAULT_REQUEST) -> MaterialResponse:
        if kin.measure != "finite":
            raise ValueError(f"{self.name} is a finite-strain model, got {kin.measure} kinematics")
        if kin.dim == 2 and kin.plane != "strain":
            raise ValueError(f"{self.name}: 2-D plane strain only (plane stress is not implemented for this law)")
        C, J = _kinematic_c(kin)
        S3, C4, psi, diag = self.response(C, J, tangent=request.tangent)
        C6 = None if C4 is None else T.tensor_to_stiffness(C4)
        if kin.dim == 2:
            S = np.stack([S3[:, 0, 0], S3[:, 1, 1], S3[:, 0, 1]], axis=1)
            diag = dict(diag, S_zz=S3[:, 2, 2].copy())
            C6 = None if C6 is None else C6[:, _IP2][:, :, _IP2]
        else:
            S = S3[:, _VA, _VB]
        return MaterialResponse(S, C6, psi if request.energy else None, diagnostics=diag)


class MooneyRivlin(_PhysicalHyperelastic):
    """ψ = C10(Ī₁ − 3) + C01(Ī₂ − 3) + ½κ (ln J)²; μ₀ = 2(C10 + C01). C10 > 0, C01 ≥ 0, κ > 0 [Pa]."""

    name = "mooney_rivlin"

    def __init__(self, C10: float, C01: float, kappa: float) -> None:
        self.C10, self.C01 = _pos("C10", C10), _pos("C01", C01, strict=False)
        self.kappa = _pos("kappa", kappa)
        self.mu0 = 2.0 * (self.C10 + self.C01)

    def _iso(self, I1b: np.ndarray, I2b: np.ndarray) -> tuple[np.ndarray, ...]:
        z = np.zeros_like(I1b)
        return (self.C10 * (I1b - 3.0) + self.C01 * (I2b - 3.0), self.C10 + z, self.C01 + z, z, z, z)


class Gent(_PhysicalHyperelastic):
    """ψ = −(μ J_m/2) ln(1 − (Ī₁ − 3)/J_m) + ½κ (ln J)²; μ₀ = μ. Lock-up (Ī₁ − 3 ≥ J_m) raises."""

    name = "gent"

    def __init__(self, mu: float, Jm: float, kappa: float) -> None:
        self.mu, self.Jm, self.kappa = _pos("mu", mu), _pos("Jm", Jm), _pos("kappa", kappa)
        self.mu0 = self.mu

    def _iso(self, I1b: np.ndarray, I2b: np.ndarray) -> tuple[np.ndarray, ...]:
        x = (I1b - 3.0) / self.Jm
        if not np.all(x < 1.0):
            raise InadmissibleState(f"Gent lock-up: (I1bar - 3)/Jm = {float(np.max(x)):.6g} >= 1")
        z = np.zeros_like(I1b)
        g = 1.0 / (1.0 - x)
        psi = -0.5 * self.mu * self.Jm * np.log1p(-x)
        return psi, 0.5 * self.mu * g, z, 0.5 * self.mu * g ** 2 / self.Jm, z, z


class ArrudaBoyce(_PhysicalHyperelastic):
    """Five-term Arruda–Boyce expansion ψ = μ Σ c_i/N^(i−1) (Ī₁^i − 3^i) + ½κ (ln J)² (module notes); N > 0."""

    name = "arruda_boyce"

    def __init__(self, mu: float, N: float, kappa: float) -> None:
        self.mu, self.N, self.kappa = _pos("mu", mu), _pos("N", N), _pos("kappa", kappa)
        self.mu0 = arruda_boyce_mu0(self.mu, self.N)

    def _iso(self, I1b: np.ndarray, I2b: np.ndarray) -> tuple[np.ndarray, ...]:
        z = np.zeros_like(I1b)
        psi, d1, d11 = z.copy(), z.copy(), z.copy()
        for i, c in enumerate(ARRUDA_BOYCE_COEFFICIENTS, start=1):
            a = self.mu * c / self.N ** (i - 1)
            psi = psi + a * (I1b ** i - 3.0 ** i)
            d1 = d1 + a * i * I1b ** (i - 1)
            if i >= 2:
                d11 = d11 + a * i * (i - 1) * I1b ** (i - 2)
        return psi, d1, z, d11, z, z


class Ogden(_PhysicalHyperelastic):
    """ψ = Σ_i (2μ_i/α_i²)(Σ_j λ̄_j^α_i − 3) + ½κ (ln J)²; μ₀ = Σ μ_i; α_i ≠ 0, μ_i > 0 (module notes)."""

    name = "ogden"

    def __init__(self, mu: Sequence[float], alpha: Sequence[float], kappa: float) -> None:
        m, a = [float(v) for v in mu], [float(v) for v in alpha]
        if not m or len(m) != len(a):
            raise ValueError("Ogden: mu and alpha must be non-empty sequences of the same length")
        for mi, ai in zip(m, a, strict=True):
            if not (math.isfinite(mi) and math.isfinite(ai) and ai != 0.0 and mi > 0.0):
                raise ValueError(f"Ogden: each term needs finite alpha != 0 and mu > 0, got mu={mi}, alpha={ai}")
        self.mu, self.alpha = tuple(m), tuple(a)
        self.kappa = _pos("kappa", kappa)
        self.mu0 = float(sum(m))

    def _iso(self, I1b: np.ndarray, I2b: np.ndarray) -> tuple[np.ndarray, ...]:
        z = np.zeros_like(I1b)
        return z, z, z, z, z, z                     # the Ogden part is added in _extra (spectral)

    def _extra(self, C: np.ndarray, J: np.ndarray, inv: dict[str, Any]
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        n = len(J)
        Ci, Ic = inv["Ci"], inv["Ic"]
        b = (slice(None), None, None)
        b4 = (slice(None), None, None, None, None)
        psi, S, CC = np.zeros(n), np.zeros((n, 3, 3)), np.zeros((n, 3, 3, 3, 3))
        basis = []
        for k, l in T.VOIGT_3D:
            Hd = np.zeros((3, 3))
            Hd[k, l] = Hd[l, k] = 0.5 if k != l else 1.0
            basis.append(((k, l), Hd))
        for mi, ai in zip(self.mu, self.alpha, strict=True):
            p = 0.5 * ai
            c = 2.0 * mi / ai ** 2
            Cp = spectral_function(C, "power", p)
            Cp1 = spectral_function(C, "power", p - 1.0)
            t = np.trace(Cp, axis1=1, axis2=2)
            w = J ** (-2.0 * p / 3.0)
            psi = psi + c * (w * t - 3.0)
            dT = (w * p)[b] * (Cp1 - (t / 3.0)[b] * Ci)                # ∂(w t)/∂C
            S = S + 2.0 * c * dT
            D = np.zeros((n, 3, 3, 3, 3))                              # ∂C^(p−1)/∂C, minor symmetric
            for (k, l), Hd in basis:
                Lk = spectral_frechet(C, np.broadcast_to(Hd, C.shape), "power", p - 1.0)
                D[:, :, :, k, l] = Lk
                D[:, :, :, l, k] = Lk
            sec = (w * p)[b4] * (D - (p / 3.0) * (_outer(Cp1, Ci) + _outer(Ci, Cp1))
                                 + (p * t / 9.0)[b4] * _outer(Ci, Ci) + (t / 3.0)[b4] * Ic)
            CC = CC + 4.0 * c * sec
        return psi, S, CC, {}


class FiberTension:
    """Isotropic ``base`` law plus ψ_f = k₁/(2k₂)[exp(k₂⟨I₄ − 1⟩₊²) − 1], I₄ = a₀·C a₀ (module notes); k₁ > 0 [Pa],
    k₂ > 0 [-], ``direction`` a₀ (3,) normalised (a zero vector is refused)."""

    kinematics = "finite"
    conservative = True
    physical = True
    state_fields: tuple[str, ...] = ()
    name = "fiber_tension"

    def __init__(self, base: _PhysicalHyperelastic, k1: float, k2: float, direction: Sequence[float]) -> None:
        if not isinstance(base, _PhysicalHyperelastic):
            raise ValueError("FiberTension: base must be a physical hyperelastic law of this module")
        a = np.asarray(direction, float).reshape(3)
        na = float(np.linalg.norm(a))
        if not (math.isfinite(na) and na > 0.0):
            raise ValueError("FiberTension: direction must be a finite non-zero vector")
        self.base, self.k1, self.k2 = base, _pos("k1", k1), _pos("k2", k2)
        self.a0 = a / na
        self.kappa, self.mu0 = base.kappa, base.mu0

    def initial_state(self, n: int) -> dict[str, np.ndarray]:
        return {}

    def response(self, C: np.ndarray, J: np.ndarray, tangent: bool = True
                 ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, dict[str, np.ndarray]]:
        S, CC, psi, diag = self.base.response(C, J, tangent)
        a = self.a0
        # I₄ − 1 = a₀·(C − I)a₀ = 2 a₀·E a₀: formed without a₀·a₀ (= 1 only to round-off for a normalised a₀),
        # so the reference state gives exactly 0 and the switch is not triggered by rounding (ASM_H1 first run)
        I4m1 = np.einsum("i,nij,j->n", a, C - _EYE, a)
        I4 = 1.0 + I4m1
        x = np.maximum(I4m1, 0.0)
        ex = np.exp(self.k2 * x ** 2)
        A = np.broadcast_to(np.outer(a, a), C.shape)
        psi = psi + self.k1 / (2.0 * self.k2) * (ex - 1.0)
        d1 = self.k1 * x * ex                                    # ∂ψ_f/∂I₄ (0 for I₄ ≤ 1)
        d2 = np.where(I4m1 > 0.0, self.k1 * ex * (1.0 + 2.0 * self.k2 * x ** 2), 0.0)
        S = S + 2.0 * d1[:, None, None] * A
        if CC is not None:
            CC = CC + 4.0 * d2[:, None, None, None, None] * _outer(A, A)
        return S, CC, psi, dict(diag, I4=I4, fiber_active=(I4m1 > 0.0).astype(float))

    def evaluate(self, kin: Kinematics, params: Mapping[str, Any] | None = None,
                 committed: Mapping[str, np.ndarray] | None = None,
                 request: MaterialRequest = _DEFAULT_REQUEST) -> MaterialResponse:
        return _PhysicalHyperelastic.evaluate(self, kin, params, committed, request)  # type: ignore[arg-type]
