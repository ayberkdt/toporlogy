"""LaRC04 failure criteria for unidirectional fibre-reinforced plies, linear in-plane shear (ASM K1c; preregistration
``docs/foundations/prereg/ASM_K1c_larc04.md``).

Source: S. T. Pinho, C. G. Dávila, P. P. Camanho, L. Iannucci, P. Robinson, *Failure Models and Criteria for FRP Under
In-Plane or Three-Dimensional Stress States Including Shear Non-Linearity*, NASA/TM-2005-213530 (2005), read in this
session: Secs. 3.1–4.2 (pp. 8–39) and the Appendix (pp. 57–64). This is LaRC04 only — NOT LaRC05 and NOT LaRC03.

Scope: the six expressions of Table 6 (p. 58) with the linear shear law τ = G12 γ (β = 0 in Eq. 153), so χ(γ) =
2∫τ dγ = G12 γ² (Eq. 24). Non-linear shear (β ≠ 0, Eqs. 153–166) is NOT implemented. Strength ratios are NOT provided
(the criteria mix linear and quadratic terms, switch modes and rotate the misalignment frame with the load: F(sσ) is not
homogeneous in s). Input: stress tensor (n, 3, 3) [Pa] in ply axes (1 fibre, 2 in-plane transverse, 3 thickness).

Source map (equation → use here):

* Λ⁰₂₂ = Λ⁰₂₃ = 2(1/E22 − ν21²/E11), ν21 = ν12 E22/E11 (Eqs. 25, 133).
* In-situ strengths: thick embedded ply Y_is^T = 1.12√2 Y^T (132), S_is^L = √2 S^L (158); thin ply of thickness t
  Y_is^T = √(8G_Ic/(π t Λ⁰₂₂)) (133), S_is^L = √(8 G12 G_IIc/(π t)) (159); ``ply="unidirectional"`` uses Y^T and S^L
  directly (as the TM does for its unidirectional E-glass/LY556 envelope, Fig. 15 — declared reading).
* g = G_Ic/G_IIc for a thin ply (134), otherwise 1.12² Λ⁰₂₂ (Y^T)²/χ(γ12^u) with χ(γ12^u) = (S^L)²/G12 (135); an
  explicit ``g`` overrides both.
* η^T = −1/tan(2α₀) (136), S^T = Y^C cos α₀ (sin α₀ + cos α₀/tan 2α₀) (137), η^L = η^T S_is^L/S^T unless given (138).
* Fracture-plane tractions (Eq. 65, α ∈ [0, π), period π): σn = (σ22+σ33)/2 + (σ22−σ33)/2 cos 2α + τ23 sin 2α,
  τ^T = −(σ22−σ33)/2 sin 2α + τ23 cos 2α, τ^L = τ12 cos α + τ31 sin α. **Known difference**: the Appendix Eq. 139
  prints an extra (σ22+σ33)/2 term in τ^T; Eq. 65, Eq. 152 and the tensor transformation do not have it; Eq. 65 is used.
* Kinking parameters (linear): φ^c from Eq. 141 (with S^L, X^C, η^L), γ^c = φ^c X^C/G12 (143, small angle; Eq. 93 is
  the non-small-angle form, not used), φ⁰ = φ^c − γ^c (144); no instability check for the linear law (footnote 5).
* Kink plane: tan 2ψ = 2τ23/(σ22 − σ33) (145). The TM states the plane maximises σ2ψ2ψ (p. 37); ``kink_plane=
  "principal"`` (default) takes ψ = ½ atan2(2τ23, σ22 − σ33) and τ2ψ3ψ = 0 (146). ``"in_plane"`` takes ψ = 0 (the TM's
  2-D kinking model, Eqs. 98–101) with τ2ψ3ψ = τ23 kept. Stresses in the ψ frame: Eq. 146.
* Misalignment: γ1m2m = (φ⁰G12 + |τ12ψ|)/(G12 + σ11 − σ2ψ2ψ) − φ⁰ — Eq. 148 written with the ψ-frame stresses of
  Eq. 147 (the Appendix prints τ12, σ22; for ψ = 0 they coincide); denominator ≤ 0 means no solution → instability
  (fibre index ``inf``, status "instability"). φ = sign(τ12ψ)(φ⁰ + γ1m2m) (149), sign(0) = +1. Rotation Eq. 151
  (τ3ψ1m includes + τ2ψ3ψ sin φ, which vanishes for the principal plane).
* #1 (σ22 ≥ 0): (1−g)σ22/Y_is + g(σ22/Y_is)² + (Λ⁰₂₃τ23² + χ(γ12))/χ(γ12is^u), χ(γ12) = τ12²/G12,
  χ(γ12is^u) = (S_is^L)²/G12.
* #2 (σ22 < 0, σ11 ≥ −Y^C): max over α of (τ^T/(S^T − η^Tσn))² + (τ^L/(S_is^L − η^Lσn))².
* #3 (σ11 ≥ 0): σ11/X^T.
* #4 (σ11 < 0, σ2m2m < 0): (τ1m2m/(S_is^L − η^Lσ2m2m))² — Table 6 form; the main text Eq. 108 prints
  |τ1m2m|/(…) without the square (same surface FI = 1, different index value).
* #5 (σ22 < 0, σ11 < −Y^C): #2 in the misalignment frame (Eq. 152) with S_is^L as in Table 6 (main-text Eq. 109
  prints S^L).
* #6 (σ11 < 0, σ2m2m ≥ 0, applied only for σ11 < −X^C/2, p. 38): (1−g)σ2m2m/Y_is + g(σ2m2m/Y_is)² +
  (Λ⁰₂₃τ2m3ψ² + χ(γ1m2m))/χ(γ12is^u) with χ(γ1m2m) = G12 γ1m2m² at the solved γ1m2m (Table 6 symbol, declared
  reading).

Angle search (#2, #5): ``n_angles`` uniform points on [0, π), every local maximum of the periodic sampled function is
refined by bounded Brent on its two neighbouring intervals, the largest value is returned with its angle. A
denominator S − ησn ≤ 0 on a plane gives ``inf`` (friction law outside its range).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize

from toporlogy.references import cite

__all__ = ["LaRC04LinearShear", "LaRC04Result"]


@dataclass
class LaRC04Result:
    """Per-point result. ``fi`` (n, 6): index of LaRC04 #1…#6, NaN where the criterion does not apply; ``matrix``,
    ``fibre``: index of the applicable matrix / fibre criterion (fibre 0 where none applies, ``inf`` on instability);
    ``index`` = max(matrix, fibre); ``mode`` governing criterion number 1…6 (0 when nothing is loaded);
    ``fracture_angle`` α of #2 or #5 [rad] (NaN otherwise); ``kink_plane_angle`` ψ and ``misalignment_angle`` φ [rad]
    (NaN for σ11 ≥ 0 or instability); ``status`` "ok" / "instability"."""

    fi: np.ndarray
    matrix: np.ndarray
    fibre: np.ndarray
    index: np.ndarray
    mode: np.ndarray
    fracture_angle: np.ndarray
    kink_plane_angle: np.ndarray
    misalignment_angle: np.ndarray
    status: np.ndarray


def _pos(name: str, v: Any) -> float:
    x = float(v)
    if not (math.isfinite(x) and x > 0.0):
        raise ValueError(f"LaRC04: {name} must be finite and > 0, got {v!r}")
    return x


@cite("pinho_davila_2005", note="Table 6 (p. 58), Eqs. 25, 65, 132-149, 151-152, 158-159; linear shear only")
class LaRC04LinearShear:
    """LaRC04 with linear in-plane shear (module notes). Elastic constants ``E11``, ``E22``, ``G12`` [Pa], ``nu12``;
    strengths ``XT``, ``XC``, ``YT``, ``YC``, ``SL`` [Pa] (positive magnitudes); ``ply`` "thick" / "thin" /
    "unidirectional" (thin needs ``thickness`` [m], ``G_Ic``, ``G_IIc`` [J/m²]); ``alpha0`` fracture angle in pure
    transverse compression [rad] (TM default 53°); ``eta_L``, ``g`` optional overrides; ``kink_plane`` "principal" /
    "in_plane"; ``n_angles`` coarse angle samples."""

    name = "larc04_linear_shear"

    def __init__(self, E11: float, E22: float, G12: float, nu12: float, XT: float, XC: float, YT: float, YC: float,
                 SL: float, ply: str = "thick", thickness: float | None = None, G_Ic: float | None = None,
                 G_IIc: float | None = None, alpha0: float = math.radians(53.0), eta_L: float | None = None,
                 g: float | None = None, kink_plane: str = "principal", n_angles: int = 180) -> None:
        self.E11, self.E22, self.G12 = _pos("E11", E11), _pos("E22", E22), _pos("G12", G12)
        self.nu12 = float(nu12)
        self.XT, self.XC, self.YT, self.YC, self.SL = (_pos(k, v) for k, v in
                                                       (("XT", XT), ("XC", XC), ("YT", YT), ("YC", YC), ("SL", SL)))
        nu21 = self.nu12 * self.E22 / self.E11
        self.Lambda0 = 2.0 * (1.0 / self.E22 - nu21 ** 2 / self.E11)
        if not (math.isfinite(self.Lambda0) and self.Lambda0 > 0.0):
            raise ValueError("LaRC04: Lambda0 = 2(1/E22 - nu21^2/E11) must be > 0")
        chi_u = self.SL ** 2 / self.G12
        g_ud = 1.12 ** 2 * self.Lambda0 * self.YT ** 2 / chi_u                              # Eq. 135
        if ply == "thick":
            self.Y_is, self.S_is = 1.12 * math.sqrt(2.0) * self.YT, math.sqrt(2.0) * self.SL   # Eqs. 132, 158
            g0 = g_ud
        elif ply == "thin":
            if thickness is None or G_Ic is None or G_IIc is None:
                raise ValueError("LaRC04: a thin ply needs thickness, G_Ic and G_IIc")
            t, gi, gii = _pos("thickness", thickness), _pos("G_Ic", G_Ic), _pos("G_IIc", G_IIc)
            self.Y_is = math.sqrt(8.0 * gi / (math.pi * t * self.Lambda0))                   # Eq. 133
            self.S_is = math.sqrt(8.0 * self.G12 * gii / (math.pi * t))                      # Eq. 159
            g0 = gi / gii                                                                    # Eq. 134
        elif ply == "unidirectional":
            self.Y_is, self.S_is = self.YT, self.SL
            g0 = g_ud
        else:
            raise ValueError("LaRC04: ply must be 'thick', 'thin' or 'unidirectional'")
        self.ply = ply
        self.g = g0 if g is None else float(g)
        if not (math.isfinite(self.g) and self.g >= 0.0):
            raise ValueError("LaRC04: g must be finite and >= 0")
        a0 = float(alpha0)
        if not (math.radians(45.0) < a0 < math.radians(90.0)):
            raise ValueError("LaRC04: alpha0 must lie in (45, 90) degrees (eta_T > 0)")
        self.alpha0 = a0
        self.eta_T = -1.0 / math.tan(2.0 * a0)                                               # Eq. 136
        self.S_T = self.YC * math.cos(a0) * (math.sin(a0) + math.cos(a0) / math.tan(2.0 * a0))   # Eq. 137
        self.eta_L = self.eta_T * self.S_is / self.S_T if eta_L is None else float(eta_L)     # Eq. 138
        if not (math.isfinite(self.eta_L) and self.eta_L >= 0.0):
            raise ValueError("LaRC04: eta_L must be finite and >= 0")
        r = self.SL / self.XC
        disc = 1.0 - 4.0 * (r + self.eta_L) * r
        if disc < 0.0:
            raise ValueError("LaRC04: Eq. 141 has no real phi_c (1 - 4(SL/XC + eta_L)SL/XC < 0)")
        self.phi_c = math.atan((1.0 - math.sqrt(disc)) / (2.0 * (r + self.eta_L)))           # Eq. 141
        self.gamma_c = self.phi_c * self.XC / self.G12                                        # Eq. 143
        self.phi0 = self.phi_c - self.gamma_c                                                 # Eq. 144
        if not self.phi0 > 0.0:
            raise ValueError("LaRC04: initial misalignment phi0 = phi_c - gamma_c must be > 0")
        if kink_plane not in ("principal", "in_plane"):
            raise ValueError("LaRC04: kink_plane must be 'principal' or 'in_plane'")
        self.kink_plane = kink_plane
        if int(n_angles) < 8:
            raise ValueError("LaRC04: n_angles must be >= 8")
        self.n_angles = int(n_angles)

    # ------------------------------------------------------------------ fracture-plane search (#2, #5)
    def plane_index(self, s22: float, s33: float, s23: float, s12: float, s13: float, alpha: Any) -> np.ndarray:
        """(τ^T/(S^T − η^Tσn))² + (τ^L/(S_is^L − η^Lσn))² at angles ``alpha`` (Eq. 65 tractions; ``inf`` where a
        denominator ≤ 0)."""
        a = np.asarray(alpha, float)
        c2, s2 = np.cos(2 * a), np.sin(2 * a)
        sn = 0.5 * (s22 + s33) + 0.5 * (s22 - s33) * c2 + s23 * s2
        tT = -0.5 * (s22 - s33) * s2 + s23 * c2
        tL = s12 * np.cos(a) + s13 * np.sin(a)
        dT = self.S_T - self.eta_T * sn
        dL = self.S_is - self.eta_L * sn
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where((dT > 0) & (dL > 0), (tT / np.where(dT > 0, dT, 1.0)) ** 2
                         + (tL / np.where(dL > 0, dL, 1.0)) ** 2, np.inf)
        return np.asarray(f)

    def plane_search(self, s22: float, s33: float, s23: float, s12: float, s13: float,
                     n_angles: int | None = None) -> tuple[float, float]:
        """Maximum of :meth:`plane_index` over α ∈ [0, π) and its angle (coarse samples + bounded Brent on every
        local maximum)."""
        K = self.n_angles if n_angles is None else int(n_angles)
        h = math.pi / K
        grid = np.arange(K) * h
        f = self.plane_index(s22, s33, s23, s12, s13, grid)
        if np.any(np.isinf(f)):
            k = int(np.flatnonzero(np.isinf(f))[0])
            return math.inf, float(grid[k])
        best_f, best_a = float(f.max()), float(grid[int(f.argmax())])
        peaks = np.flatnonzero((f >= np.roll(f, 1)) & (f >= np.roll(f, -1)))
        for k in peaks:
            res = optimize.minimize_scalar(
                lambda a: -float(self.plane_index(s22, s33, s23, s12, s13, a)),
                bounds=(grid[k] - h, grid[k] + h), method="bounded", options={"xatol": 1e-13})
            val = -float(res.fun)
            if val > best_f:
                best_f, best_a = val, float(res.x) % math.pi
        return best_f, best_a

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, stress: Any) -> LaRC04Result:
        """All six LaRC04 indices at stress tensors ``stress`` (n, 3, 3) in ply axes [Pa]."""
        S = np.asarray(stress, float)
        if S.ndim != 3 or S.shape[1:] != (3, 3) or not np.all(np.isfinite(S)):
            raise ValueError("LaRC04: stress must be a finite (n, 3, 3) array")
        if not np.allclose(S, np.swapaxes(S, 1, 2), rtol=0.0, atol=1e-12 * max(1.0, float(np.abs(S).max()))):
            raise ValueError("LaRC04: stress must be symmetric")
        n = len(S)
        fi = np.full((n, 6), np.nan)
        fibre = np.zeros(n)
        alpha = np.full(n, np.nan)
        psi_out = np.full(n, np.nan)
        phi_out = np.full(n, np.nan)
        status = np.full(n, "ok", dtype=object)
        G, Lam, Yis, Sis, g = self.G12, self.Lambda0, self.Y_is, self.S_is, self.g
        for i in range(n):
            s11, s22, s33 = S[i, 0, 0], S[i, 1, 1], S[i, 2, 2]
            s12, s13, s23 = S[i, 0, 1], S[i, 0, 2], S[i, 1, 2]
            # ---------------- matrix (#1 or #2; #5 needs the misalignment frame)
            if s22 >= 0.0:
                fi[i, 0] = (1 - g) * s22 / Yis + g * (s22 / Yis) ** 2 + (G * Lam * s23 ** 2 + s12 ** 2) / Sis ** 2
            elif s11 >= -self.YC:
                fi[i, 1], alpha[i] = self.plane_search(s22, s33, s23, s12, s13)
            # ---------------- fibre
            if s11 >= 0.0:
                fi[i, 2] = s11 / self.XT
                fibre[i] = fi[i, 2]
                continue
            if self.kink_plane == "principal":
                psi = 0.5 * math.atan2(2.0 * s23, s22 - s33)
            else:
                psi = 0.0
            c2p, s2p = math.cos(2 * psi), math.sin(2 * psi)
            s2s = 0.5 * (s22 + s33) + 0.5 * (s22 - s33) * c2p + s23 * s2p
            s3s = s22 + s33 - s2s
            t12s = s12 * math.cos(psi) + s13 * math.sin(psi)
            t23s = 0.0 if self.kink_plane == "principal" else s23
            t31s = s13 * math.cos(psi) - s12 * math.sin(psi)
            psi_out[i] = psi
            den = G + s11 - s2s
            if den <= 0.0:
                status[i] = "instability"
                fibre[i] = math.inf
                continue
            gam = (self.phi0 * G + abs(t12s)) / den - self.phi0                              # Eq. 148 (ψ frame)
            phi = (1.0 if t12s >= 0.0 else -1.0) * (self.phi0 + gam)                         # Eq. 149
            phi_out[i] = phi
            c2f, s2f = math.cos(2 * phi), math.sin(2 * phi)
            s1m = 0.5 * (s11 + s2s) + 0.5 * (s11 - s2s) * c2f + t12s * s2f                   # Eq. 151
            s2m = s11 + s2s - s1m
            t12m = -0.5 * (s11 - s2s) * s2f + t12s * c2f
            t23m = t23s * math.cos(phi) - t31s * math.sin(phi)
            t31m = t31s * math.cos(phi) + t23s * math.sin(phi)
            if s2m < 0.0:
                fi[i, 3] = (t12m / (Sis - self.eta_L * s2m)) ** 2                              # #4
                fibre[i] = fi[i, 3]
            elif s11 < -0.5 * self.XC:
                fi[i, 5] = ((1 - g) * s2m / Yis + g * (s2m / Yis) ** 2
                            + (G * Lam * t23m ** 2 + G ** 2 * gam ** 2) / Sis ** 2)             # #6
                fibre[i] = fi[i, 5]
            if s22 < 0.0 and s11 < -self.YC:
                fi[i, 4], alpha[i] = self.plane_search(s2m, s3s, t23m, t12m, t31m)            # #5
        matrix = np.where(~np.isnan(fi[:, 0]), fi[:, 0],
                          np.where(~np.isnan(fi[:, 1]), fi[:, 1], np.where(~np.isnan(fi[:, 4]), fi[:, 4], 0.0)))
        index = np.maximum(matrix, fibre)
        filled = np.where(np.isnan(fi), -np.inf, fi)
        mode = np.where(np.all(np.isnan(fi), axis=1) | (index == 0.0), 0, filled.argmax(axis=1) + 1)
        mode = np.where(status == "instability", -1, mode)
        return LaRC04Result(fi, matrix, fibre, index, mode.astype(int), alpha, psi_out, phi_out, status)
