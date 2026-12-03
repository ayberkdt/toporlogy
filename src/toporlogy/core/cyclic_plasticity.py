"""Cyclic and anisotropic small-strain plasticity in physical units (ASM C1, C2; preregistration
``docs/foundations/prereg/ASM_C1C2_cyclic_hill.md``): :class:`Chaboche` (von Mises with Armstrong–Frederick
backstresses and Voce isotropic hardening) and :class:`Hill48` (orthotropic quadratic yield, isotropic hardening).

Units are physical (Pa, no Young-modulus scaling, ``physical = True``); both implement the small-strain history
contract of :mod:`toporlogy.core.constitutive` (``update(eps (n, 3, 3), committed, request) -> HistoryUpdate``,
``evaluate`` = the shared helper; 3-D and plane strain, plane stress refused). Tension-positive Cauchy stress, Voigt
order [xx, yy, zz, yz, xz, xy] with engineering-shear strain. Rate independent: a time step in the request is ignored.
Yield tolerance: a point is plastic only if the trial yield value f* exceeds ``local_tol`` σ_y (the tolerance of the
local solve); a rounding-level f*, e.g. at the start of a global iteration from the converged state of a plastic step,
is elastic, so an unloading iteration starts from the elastic, not the elastoplastic, tangent (ASM_C1C2 Result). The
diagnostic ``yield_residual`` is q − σ_y − R at plastic points and f* (≤ ``local_tol`` σ_y) at elastic ones.
Not provided: finite strain, temperature dependence, rate dependence, Ohno–Wang, Barlat, kinematic hardening with
Hill48.

**Chaboche.** ξ = dev σ − Σ X_i, q = √(3/2)‖ξ‖, f = q − (σ_y + R(p)), R(p) = Q(1 − e^(−b p)) (the exact integral of
Ṙ = b(Q − R)ṗ, so R is a function of p, not a separate state), ε̇_p = ṗ (3/2) ξ/q, Ẋ_i = (2/3)C_i ε̇_p − γ_i X_i ṗ.
Backward Euler at the end of the step: X_i = a_i (X_i^n + (2/3)C_i Δε_p), a_i = 1/(1 + γ_i Δp), Δε_p = Δp √(3/2) n̂,
n̂ = ξ/‖ξ‖. Eliminating the unknowns gives ξ ∥ η(Δp) = s* − Σ a_i X_i^n (s* the trial deviator), with
q = √(3/2)‖η‖ − h(Δp) Δp, h = 3G + Σ a_i C_i; Δp solves the scalar equation
g(Δp) = √(3/2)‖η(Δp)‖ − h(Δp)Δp − σ_y − R(p_n + Δp) = 0 (bracketed Newton on [0, f*/(3G)]). The flow direction is
the end-of-step one (η depends on Δp), not the trial direction. Algorithmic tangent (derivation in the
preregistration): ℂ = K 1⊗1 + 2G I_dev − √6 G [n̂⊗d + (Δp/‖η‖)(2G(I_dev − n̂⊗n̂) + (P w)⊗d)], w = Σ γ_i a_i² X_i^n,
P = I − n̂⊗n̂, d = dΔp/dε = −√6 G n̂ / g'(Δp); not symmetric in general. Stored energy ψ = ½ ε_e:σ + Σ (3/(4C_i))
X_i:X_i + Q(p + (e^(−bp) − 1)/b); dissipation increment D = σ:Δε_p − Δψ_h (the discrete energy balance).

**Hill48.** q² = σ:𝕄:σ in the material frame (axes ``rotation`` R: material → global, σ_mat = Rᵀ σ R) with
q² = F(σ22 − σ33)² + G(σ33 − σ11)² + H(σ11 − σ22)² + 2Lσ23² + 2Mσ13² + 2Nσ12²; 𝕄 has a null hydrostatic direction
and must be positive definite on deviators (checked). F = G = H = ½, L = M = N = 3/2 is von Mises. Uniaxial yield
along material axis 1 is σ_y/√(G + H). Associated flow ε̇_p = ṗ 𝕄σ/q (σ:ε̇_p = q ṗ), κ(p) = σ_y + H_lin p +
(σ_∞ − σ_y)(1 − e^(−δp)). Isotropic elasticity: (I + λ𝕄)σ = σ*, λ = 2GΔp/q, solved in the eigenbasis of 𝕄 (Mandel),
g(λ) = q(λ) − κ(p_n + λ q(λ)/(2G)) = 0 by bracketed Newton. Tangent (Mandel) A ℂ_e − c₁ u (ℂ_e u)ᵀ / (c₁ m + c₂ q),
A = (I + λ𝕄)⁻¹, u = A𝕄σ, m = (𝕄σ)ᵀA𝕄σ, c₁ = 1 − κ'λ/(2G), c₂ = κ'q/(2G) (symmetric).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from toporlogy.core import tensor as T
from toporlogy.core.constitutive import (HistoryUpdate, Kinematics, MaterialRequest, MaterialResponse,
                                         ReturnMappingFailure, small_strain_history_evaluate)

__all__ = ["Chaboche", "Hill48", "hill_matrix"]

_DEFAULT_REQUEST = MaterialRequest()
_EYE = np.eye(3)
_SQ32 = math.sqrt(1.5)
_SQ6 = math.sqrt(6.0)
_ONE6 = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
_I6 = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
_IDEV6 = _I6 - np.outer(_ONE6, _ONE6) / 3.0
_ISYM4 = 0.5 * (np.einsum("ik,jl->ijkl", _EYE, _EYE) + np.einsum("il,jk->ijkl", _EYE, _EYE))
_IDEV4 = _ISYM4 - np.einsum("ij,kl->ijkl", _EYE, _EYE) / 3.0


def _pos(name: str, v: float, strict: bool = True) -> float:
    x = float(v)
    if not (math.isfinite(x) and (x > 0.0 if strict else x >= 0.0)):
        raise ValueError(f"{name} must be finite and {'> 0' if strict else '>= 0'}, got {v!r}")
    return x


def _ddot(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...ij->...", A, B)


class _Base:
    kinematics = "small"
    conservative = False
    physical = True

    def __init__(self, K: float, G: float) -> None:
        self.K = _pos("K", K)
        self.G = _pos("G", G)
        self.Ce6 = self.K * np.outer(_ONE6, _ONE6) + 2.0 * self.G * _IDEV6

    def evaluate(self, kin: Kinematics, params: Mapping[str, Any] | None, committed: Mapping[str, np.ndarray],
                 request: MaterialRequest = _DEFAULT_REQUEST) -> MaterialResponse:
        return small_strain_history_evaluate(self, kin, committed, request)


# ===================================================================================================== Chaboche
class Chaboche(_Base):
    """Von Mises plasticity with Armstrong–Frederick backstresses and Voce isotropic hardening (module notes).

    ``K``, ``G``, ``yield_stress`` σ_y > 0 [Pa]; ``C`` (m,) > 0 [Pa] and ``gamma`` (m,) ≥ 0 [-] of the m backstresses
    (m = 0 allowed: isotropic hardening only); ``Q`` ≥ 0 [Pa], ``b`` ≥ 0 [-] (b > 0 needed when Q > 0). State:
    ``plastic_strain`` (n, 3, 3), ``alpha`` = p (n,), ``backstress`` (n, m, 3, 3)."""

    name = "chaboche"

    def __init__(self, K: float, G: float, yield_stress: float, C: Sequence[float] = (),
                 gamma: Sequence[float] = (), Q: float = 0.0, b: float = 0.0, local_tol: float = 1e-12,
                 local_max_iter: int = 60) -> None:
        super().__init__(K, G)
        self.sy = _pos("yield_stress", yield_stress)
        c, g = [float(v) for v in C], [float(v) for v in gamma]
        if len(c) != len(g):
            raise ValueError("Chaboche: C and gamma must have the same length")
        for ci, gi in zip(c, g, strict=True):
            _pos("C_i", ci)
            _pos("gamma_i", gi, strict=False)
        self.C, self.gamma = np.array(c), np.array(g)
        self.Q, self.b = _pos("Q", Q, strict=False), _pos("b", b, strict=False)
        if self.Q > 0.0 and self.b == 0.0:
            raise ValueError("Chaboche: Q > 0 needs b > 0 (R = Q(1 - exp(-b p)))")
        self.local_tol, self.local_max_iter = float(local_tol), int(local_max_iter)
        self.state_fields = ("plastic_strain", "alpha", "backstress")

    @property
    def m(self) -> int:
        return len(self.C)

    def R(self, p: np.ndarray) -> np.ndarray:
        return self.Q * (-np.expm1(-self.b * p)) if self.Q > 0.0 else np.zeros_like(np.asarray(p, float))

    def dR(self, p: np.ndarray) -> np.ndarray:
        return self.Q * self.b * np.exp(-self.b * p) if self.Q > 0.0 else np.zeros_like(np.asarray(p, float))

    def hardening_energy(self, p: np.ndarray, X: np.ndarray) -> np.ndarray:
        e = np.zeros_like(np.asarray(p, float))
        if self.Q > 0.0:
            e = e + self.Q * (p + np.expm1(-self.b * p) / self.b)
        for i in range(self.m):
            e = e + 0.75 / self.C[i] * _ddot(X[:, i], X[:, i])
        return e

    def initial_state(self, n: int) -> dict[str, np.ndarray]:
        return {"plastic_strain": np.zeros((n, 3, 3)), "alpha": np.zeros(n), "backstress": np.zeros((n, self.m, 3, 3))}

    def _g(self, dp: np.ndarray, s_tr: np.ndarray, Xn: np.ndarray, p_n: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """g(Δp), g'(Δp), η, a (n, m) at the points of the arguments."""
        a = 1.0 / (1.0 + self.gamma[None, :] * dp[:, None])
        eta = s_tr - np.einsum("nm,nmij->nij", a, Xn)
        ne = np.sqrt(_ddot(eta, eta))
        h = 3.0 * self.G + a @ self.C
        w = np.einsum("nm,nmij->nij", self.gamma[None, :] * a ** 2, Xn)
        dh = -(a ** 2 * self.gamma[None, :]) @ self.C
        g = _SQ32 * ne - h * dp - self.sy - self.R(p_n + dp)
        with np.errstate(invalid="ignore", divide="ignore"):
            dg = _SQ32 * _ddot(eta, w) / ne - h - dh * dp - self.dR(p_n + dp)
        return g, dg, eta, a

    def update(self, eps: np.ndarray, committed: Mapping[str, np.ndarray],
               request: MaterialRequest = _DEFAULT_REQUEST) -> HistoryUpdate:
        ep_n = np.asarray(committed["plastic_strain"])
        p_n = np.asarray(committed["alpha"])
        Xn = np.asarray(committed["backstress"]).reshape(len(eps), self.m, 3, 3)
        n = len(eps)
        ee = eps - ep_n
        tre = np.trace(ee, axis1=1, axis2=2)
        s_tr = 2.0 * self.G * (ee - (tre / 3.0)[:, None, None] * _EYE)
        xi_tr = s_tr - Xn.sum(axis=1)
        f_tr = _SQ32 * np.sqrt(_ddot(xi_tr, xi_tr)) - self.sy - self.R(p_n)
        plastic = f_tr > self.local_tol * self.sy                  # rounding-level f* is elastic (module notes)
        dp = np.zeros(n)
        its = np.zeros(n)
        nhat = np.zeros((n, 3, 3))
        eta_n = np.zeros(n)
        a_all = np.ones((n, self.m))
        dg_all = np.ones(n)
        if plastic.any():
            P = np.flatnonzero(plastic)
            st, Xp, pp = s_tr[P], Xn[P], p_n[P]
            lo: np.ndarray = np.zeros(len(P))
            hi: np.ndarray = f_tr[P] / (3.0 * self.G)        # g(hi) <= 0 when sqrt(3/2)|X_i| <= C_i/gamma_i
            for _ in range(200):                             # a supplied state may break that bound: expand
                g_hi = self._g(hi, st, Xp, pp)[0]
                if np.all(g_hi <= 0.0):
                    break
                hi = np.where(g_hi <= 0.0, hi, 2.0 * hi)
            x = 0.5 * (lo + hi)
            for k in range(self.local_max_iter + 1):
                g, dg, eta, a = self._g(x, st, Xp, pp)
                if np.all(np.abs(g) <= self.local_tol * self.sy):
                    break
                if k == self.local_max_iter:
                    raise ReturnMappingFailure(f"Chaboche return mapping not converged in {self.local_max_iter} "
                                               "local iterations")
                lo = np.where(g > 0.0, x, lo)
                hi = np.where(g < 0.0, x, hi)
                xn = x - g / dg
                bad = ~np.isfinite(xn) | (xn <= lo) | (xn >= hi)
                x = np.where(bad, 0.5 * (lo + hi), xn)
                its[P] += 1
            g, dg, eta, a = self._g(x, st, Xp, pp)
            ne = np.sqrt(_ddot(eta, eta))
            dp[P], eta_n[P], a_all[P], dg_all[P] = x, ne, a, dg
            nhat[P] = eta / ne[:, None, None]
        dep = (_SQ32 * dp)[:, None, None] * nhat
        ep = ep_n + dep
        p_new = p_n + dp
        sig = s_tr - (2.0 * self.G * _SQ32 * dp)[:, None, None] * nhat + (self.K * tre)[:, None, None] * _EYE
        X = a_all[:, :, None, None] * (Xn + (2.0 / 3.0) * self.C[None, :, None, None] * dep[:, None])
        xi = sig - (np.trace(sig, axis1=1, axis2=2) / 3.0)[:, None, None] * _EYE - X.sum(axis=1)
        q = _SQ32 * np.sqrt(_ddot(xi, xi))
        C6 = None
        if request.tangent:
            C6 = np.broadcast_to(self.Ce6, (n, 6, 6)).copy()
            if plastic.any():
                P = np.flatnonzero(plastic)
                nh = nhat[P]
                d = -(_SQ6 * self.G / dg_all[P])[:, None, None] * nh            # dΔp/dε (tensor, symmetric)
                w = np.einsum("nm,nmij->nij", self.gamma[None, :] * a_all[P] ** 2, Xn[P])
                Pw = w - _ddot(nh, w)[:, None, None] * nh
                outer = lambda A, B: np.einsum("nij,nkl->nijkl", A, B)          # noqa: E731
                C4 = (self.K * np.einsum("ij,kl->ijkl", _EYE, _EYE) + 2.0 * self.G * _IDEV4)[None] \
                    - _SQ6 * self.G * (outer(nh, d) + (dp[P] / eta_n[P])[:, None, None, None, None]
                                       * (2.0 * self.G * (_IDEV4[None] - outer(nh, nh)) + outer(Pw, d)))
                C6[P] = T.tensor_to_stiffness(C4)
        psi_h_n = self.hardening_energy(p_n, Xn)
        psi_h = self.hardening_energy(p_new, X)
        energy = 0.5 * _ddot(sig, eps - ep) + psi_h if request.energy else None
        diss = _ddot(sig, dep) - (psi_h - psi_h_n)
        diag = {"yield_residual": np.where(plastic, q - self.sy - self.R(p_new), f_tr),
                "plastic": plastic.astype(float), "local_iterations": its, "delta_p": dp,
                "plastic_work": _ddot(sig, dep), "isotropic_hardening": self.R(p_new)}
        return HistoryUpdate(sig, C6, {"plastic_strain": ep, "alpha": p_new, "backstress": X}, diag, energy, diss)


# ===================================================================================================== Hill48
def hill_matrix(F: float, G: float, H: float, L: float, M: float, N: float) -> np.ndarray:
    """The Hill48 metric 𝕄 in Mandel form (6, 6), order [11, 22, 33, √2·23, √2·13, √2·12]: q² = σ_mᵀ 𝕄 σ_m."""
    A = np.zeros((6, 6))
    A[:3, :3] = [[G + H, -H, -G], [-H, F + H, -F], [-G, -F, F + G]]
    A[3, 3], A[4, 4], A[5, 5] = L, M, N
    return A


class Hill48(_Base):
    """Hill48 quadratic orthotropic yield with associated flow and isotropic hardening (module notes).

    ``K``, ``G`` [Pa] isotropic elasticity; ``yield_stress`` σ_y [Pa] (the value of q at yield); ``coefficients``
    (F, G, H, L, M, N) dimensionless; ``hardening`` H_lin ≥ 0 [Pa]; optional ``saturation_stress`` σ_∞ ≥ σ_y with
    ``saturation_rate`` δ > 0; ``rotation`` (3, 3) proper rotation, columns = material axes in the global frame.
    State: ``plastic_strain`` (n, 3, 3), ``alpha`` = p (n,)."""

    name = "hill48"
    state_fields: tuple[str, ...] = ("plastic_strain", "alpha")

    def __init__(self, K: float, G: float, yield_stress: float, coefficients: Sequence[float],
                 hardening: float = 0.0, saturation_stress: float | None = None, saturation_rate: float = 0.0,
                 rotation: np.ndarray | None = None, local_tol: float = 1e-12, local_max_iter: int = 60) -> None:
        super().__init__(K, G)
        self.sy = _pos("yield_stress", yield_stress)
        c = [float(v) for v in coefficients]
        if len(c) != 6 or not all(math.isfinite(v) for v in c):
            raise ValueError("Hill48: coefficients (F, G, H, L, M, N) must be 6 finite numbers")
        self.coefficients = tuple(c)
        self.M = hill_matrix(*c)
        w, V = np.linalg.eigh(self.M)
        hyd = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) / math.sqrt(3.0)
        dev_w = np.sort(np.abs(V.T @ hyd))
        null = int(np.argmax(np.abs(V.T @ hyd)))
        others = np.delete(w, null)
        if not (dev_w[-1] > 1.0 - 1e-12 and abs(w[null]) <= 1e-12 * max(1.0, np.abs(w).max())
                and np.all(others > 0.0)):
            raise ValueError("Hill48: the metric must be positive definite on deviators (FG + GH + HF > 0, "
                             f"L, M, N > 0); eigenvalues {w}")
        self.Mw, self.MV = w, V
        self.Mw[null] = 0.0
        self.H = _pos("hardening", hardening, strict=False)
        self.s_inf = None if saturation_stress is None else _pos("saturation_stress", saturation_stress)
        self.delta = float(saturation_rate)
        if self.s_inf is not None and not (self.s_inf >= self.sy and math.isfinite(self.delta) and self.delta > 0):
            raise ValueError("Hill48: saturation_stress >= yield_stress and saturation_rate > 0 are required")
        if self.s_inf is None and self.delta != 0.0:
            raise ValueError("Hill48: saturation_rate given without saturation_stress")
        Rm = np.eye(3) if rotation is None else T.check_rotation(np.asarray(rotation, float))
        self.R = np.asarray(Rm, float)
        self.local_tol, self.local_max_iter = float(local_tol), int(local_max_iter)
        self.Ce_m = self.K * np.outer(_ONE6, _ONE6) + 2.0 * self.G * (np.eye(6) - np.outer(_ONE6, _ONE6) / 3.0)

    def kappa(self, p: np.ndarray) -> np.ndarray:
        k = self.sy + self.H * p
        if self.s_inf is not None:
            k = k + (self.s_inf - self.sy) * (-np.expm1(-self.delta * p))
        return k

    def dkappa(self, p: np.ndarray) -> np.ndarray:
        d = np.full_like(np.asarray(p, float), self.H)
        if self.s_inf is not None:
            d = d + (self.s_inf - self.sy) * self.delta * np.exp(-self.delta * p)
        return d

    def hardening_energy(self, p: np.ndarray) -> np.ndarray:
        e = 0.5 * self.H * p ** 2
        if self.s_inf is not None:
            e = e + (self.s_inf - self.sy) * (p + np.expm1(-self.delta * p) / self.delta)
        return e

    def initial_state(self, n: int) -> dict[str, np.ndarray]:
        return {"plastic_strain": np.zeros((n, 3, 3)), "alpha": np.zeros(n)}

    def yield_value(self, sigma: np.ndarray) -> np.ndarray:
        """q of global Cauchy stresses (n, 3, 3)."""
        sm = T.tensor_to_mandel(np.swapaxes(self.R, 0, 1)[None] @ sigma @ self.R[None])
        return np.sqrt(np.einsum("ni,ij,nj->n", sm, self.M, sm))

    def update(self, eps: np.ndarray, committed: Mapping[str, np.ndarray],
               request: MaterialRequest = _DEFAULT_REQUEST) -> HistoryUpdate:
        ep_n = np.asarray(committed["plastic_strain"])
        p_n = np.asarray(committed["alpha"])
        n = len(eps)
        Rt = self.R.T
        ee = Rt[None] @ (eps - ep_n) @ self.R[None]                         # material frame
        tre = np.trace(ee, axis1=1, axis2=2)
        sig_tr = 2.0 * self.G * ee + ((self.K - 2.0 * self.G / 3.0) * tre)[:, None, None] * _EYE
        st = T.tensor_to_mandel(sig_tr)
        ct = st @ self.MV                                                   # components in the 𝕄 eigenbasis
        q_tr = np.sqrt(np.einsum("ni,i,ni->n", ct, self.Mw, ct))
        f_tr = q_tr - self.kappa(p_n)
        plastic = f_tr > self.local_tol * self.sy                  # rounding-level f* is elastic (module notes)
        lam = np.zeros(n)
        its = np.zeros(n)

        def q_of(lm: np.ndarray, c: np.ndarray) -> np.ndarray:
            return np.sqrt(np.einsum("ni,ni,ni->n", c, self.Mw / (1.0 + lm[:, None] * self.Mw) ** 2, c))

        if plastic.any():
            P = np.flatnonzero(plastic)
            c, pp = ct[P], p_n[P]
            lo: np.ndarray = np.zeros(len(P))
            hi: np.ndarray = np.full(len(P), 1.0 / max(self.Mw.min(initial=np.inf, where=self.Mw > 0), 1e-300))
            for _ in range(200):                                            # bracket: g(hi) < 0
                g_hi = q_of(hi, c) - self.kappa(pp + hi * q_of(hi, c) / (2.0 * self.G))
                if np.all(g_hi < 0.0):
                    break
                hi = np.where(g_hi < 0.0, hi, 2.0 * hi)
            x: np.ndarray = np.zeros(len(P))
            for k in range(self.local_max_iter + 1):
                q = q_of(x, c)
                dq = -np.einsum("ni,ni,ni->n", c, self.Mw ** 2 / (1.0 + x[:, None] * self.Mw) ** 3, c) / q
                pnew = pp + x * q / (2.0 * self.G)
                g = q - self.kappa(pnew)
                if np.all(np.abs(g) <= self.local_tol * self.sy):
                    break
                if k == self.local_max_iter:
                    raise ReturnMappingFailure(f"Hill48 return mapping not converged in {self.local_max_iter} "
                                               "local iterations")
                dg = dq - self.dkappa(pnew) * (q + x * dq) / (2.0 * self.G)
                lo = np.where(g > 0.0, x, lo)
                hi = np.where(g < 0.0, x, hi)
                xn = x - g / dg
                bad = ~np.isfinite(xn) | (xn <= lo) | (xn >= hi)
                x = np.where(bad, 0.5 * (lo + hi), xn)
                its[P] += 1
            lam[P] = x
        cs = ct / (1.0 + lam[:, None] * self.Mw)
        sm = cs @ self.MV.T
        q = np.sqrt(np.einsum("ni,i,ni->n", cs, self.Mw, cs))
        dp = np.where(plastic, lam * q / (2.0 * self.G), 0.0)
        Msig = (cs * self.Mw) @ self.MV.T
        with np.errstate(invalid="ignore", divide="ignore"):
            dep_m = np.where(plastic[:, None], dp[:, None] * Msig / q[:, None], 0.0)
        sig_mat = T.mandel_to_tensor(sm)
        dep_mat = T.mandel_to_tensor(dep_m)
        sig = self.R[None] @ sig_mat @ Rt[None]
        dep = self.R[None] @ dep_mat @ Rt[None]
        ep = ep_n + dep
        p_new = p_n + dp
        C6 = None
        if request.tangent:
            Cm = np.broadcast_to(self.Ce_m, (n, 6, 6)).copy()
            if plastic.any():
                P = np.flatnonzero(plastic)
                lp, qp = lam[P], q[P]
                A = np.einsum("ij,nj,kj->nik", self.MV, 1.0 / (1.0 + lp[:, None] * self.Mw), self.MV)
                u = np.einsum("nij,nj->ni", A, Msig[P])
                m = np.einsum("ni,ni->n", Msig[P], u)
                kp = self.dkappa(p_new[P])
                c1 = 1.0 - kp * lp / (2.0 * self.G)
                c2 = kp * qp / (2.0 * self.G)
                Ceu = u @ self.Ce_m
                Cm[P] = A @ self.Ce_m - (c1 / (c1 * m + c2 * qp))[:, None, None] * u[:, :, None] * Ceu[:, None, :]
            C4 = T.rotate4(T.stiffness_to_tensor(T.mandel_to_stiffness(Cm)), self.R)
            C6 = T.tensor_to_stiffness(C4)
        energy = 0.5 * _ddot(sig, eps - ep) + self.hardening_energy(p_new) if request.energy else None
        diss = _ddot(sig, dep) - (self.hardening_energy(p_new) - self.hardening_energy(p_n))
        diag = {"yield_residual": np.where(plastic, q - self.kappa(p_new), f_tr),
                "plastic": plastic.astype(float), "local_iterations": its, "delta_p": dp,
                "plastic_work": _ddot(sig, dep)}
        return HistoryUpdate(sig, C6, {"plastic_strain": ep, "alpha": p_new}, diag, energy, diss)
