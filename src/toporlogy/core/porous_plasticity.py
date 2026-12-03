"""Porous (Gurson–Tvergaard–Needleman type) small-strain plasticity in physical units (ASM D2 slice; preregistration
``docs/foundations/prereg/ASM_D2_gtn.md``): :class:`GTN`, a material point with porosity growth; optional
strain-controlled nucleation and coalescence through an effective porosity f* (ASM D2c,
``docs/foundations/prereg/ASM_D2c_gtn_nucleation_coalescence.md``).

Units are physical (Pa, ``physical = True``); the model implements the small-strain history contract of
:mod:`toporlogy.core.constitutive` (``update(eps (n, 3, 3), committed, request) -> HistoryUpdate``, ``evaluate`` =
the shared helper; 3-D and plane strain, plane stress refused). Tension-positive Cauchy stress, Voigt order
[xx, yy, zz, yz, xz, xy] with engineering-shear strain. Rate independent.

**Yield function** (the form stated in ASM package file 06; the Gurson 1977 and Tvergaard–Needleman texts were not
read): σ_m = tr σ/3, s = dev σ, q = √(3/2 s:s), σ_f(ε̄) = σ₀ + H ε̄ (matrix flow stress, linear hardening),

    Φ = (q/σ_f)² + 2 q₁ f cosh(3 q₂ σ_m / (2 σ_f)) − (1 + q₃ f²).

With f = 0, Φ = (q/σ_f)² − 1 (von Mises). The surface is non-empty while 1 + q₃f² − 2q₁f > 0: f must stay below
f_lim, the smallest positive root of q₃f² − 2q₁f + 1 (1/(2q₁) if q₃ = 0; 1 if there is no root in (0, 1)).

**Evolution** (derived here). Associated flow Δε_p = Δλ ∂Φ/∂σ = Δε_v 1/3 + Δε_q N, N = (3/2) s/q, with
Δε_v = Δλ Φ_m, Δε_q = Δλ Φ_q, so Δε_v Φ_q − Δε_q Φ_m = 0. Porosity growth from plastic incompressibility of the matrix,
ḟ = (1 − f) tr ε̇_p, backward Euler: f − f_n = (1 − f) Δε_v, i.e. 1 − f = (1 − f_n)/(1 + Δε_v). Matrix equivalent
plastic strain from the equality of macroscopic and matrix plastic work: (1 − f) σ_f Δε̄ = σ:Δε_p = σ_m Δε_v + q Δε_q.

**Return mapping** (backward Euler; the two-scalar elimination is the classical one for isotropic pressure-dependent
models, here derived and not quoted). Isotropic elasticity keeps s ∥ s* (trial deviator), so N = (3/2) s*/q* is
known and σ_m = σ_m* − K Δε_v, q = q* − 3G Δε_q. Primary solve: Newton on x = (Δε_v, Δε_q, f, ε̄) for

    R₁ = σ₀ (Δε_v Φ_q − Δε_q Φ_m),   R₂ = Φ,   R₃ = f − f_n − (1 − f) Δε_v,
    R₄ = ((1 − f) σ_f (ε̄ − ε̄_n) − σ_m Δε_v − q Δε_q)/σ₀,

with an analytic Jacobian, backtracking on max|R| and the bounds 0 ≤ f < f_lim, q ≥ 0, ε̄ ≥ ε̄_n. f = 0 is absorbing
(Φ_m = 0 at f = 0): at points with f_n < 1e-20 the porosity is set to 0 at a plastic step, R₁ → Δε_v and R₃ → f
(mass identity error ≤ 1e-20). At a hydrostatic trial state (q* ≤ 1e-14 σ₀) R₁ → Δε_q. A point is plastic if
Φ* > ``local_tol``.

Fallback (used only when the primary solve fails; diagnostic ``fallback_solve``): the growth law is solved for
Δε_v = (f − f_n)/(1 − f) (f > 0 implies Δε_v > −f_n), Newton on (Δε_q, ε̄) for R₂, R₄, and after every step ln f is
re-solved from R₁ = 0 by a bracketed safeguarded Newton (R₁ at f_n has the sign of −sinh β, and R₁ → −σ₀ f_n Φ_q < 0 as
f → 0, so a compressive point has a root in (0, f_n); a tensile point is bracketed upwards, and no root below f_lim is
a failure); at hydrostatic points ln f takes the Newton step, clipped to |Δ ln f| ≤ 4. Both solve the same equations;
the tangent is always formed from the primary Jacobian at the solution.

Disclosed history (ASM D2b runs 1–2, implementation defects). Run 1: the primary solve alone failed with f_n = 0 (a
roundoff Δε_v ≈ −1e-21 made f negative) and under a mean stress of about −8 GPa (a Newton step put Δε_v below −f_n,
where no f > 0 satisfies the growth law). Run 2 used only the reduced solve (first with Newton in ln f, which overshot
to f ≈ 1e-258 or stalled where the Jacobian is nearly singular in ln f, then with the bracketed re-solve): it fixed
those paths but failed near hydrostatic states, where R₁ hardly depends on ln f. Hence the primary/fallback split.

**Algorithmic tangent** (derived here). With c = −J⁻¹ [∂R/∂σ_m*, ∂R/∂q*] (4 × 2, primary system),
dσ_m* = K 1:dε, dq* = 2G N:dε and dN = (2G/q*)((3/2) I_dev − N⊗N):dε,

    ℂ = K(1 − K c₀₀) 1⊗1 − 2GK c₀₁ 1⊗N − 2GK c₁₀ N⊗1 + ((4G/3)(1 − q/q*) − 4G² c₁₁) N⊗N + 2G (q/q*) I_dev,

not symmetric in general. At a hydrostatic point ℂ = K(1 − K c₀₀) 1⊗1 + 2G r I_dev, r = 1/(1 + 6GΔλ/σ_f²),
Δλ = Δε_v/Φ_m (the response to an infinitesimal shear).

**Energy.** ``energy`` = ½ ε_e:σ and ``dissipation`` = σ:Δε_p when H = 0 (perfectly plastic matrix); with H > 0 the
split of the plastic work into stored and dissipated parts is not derived here, so both are None and the plastic work
is in the diagnostics (``plastic_work``).

**Nucleation and coalescence** (ASM D2c; the forms are the ones usually attributed to Chu and Needleman (1980) and
Tvergaard and Needleman (1984), whose texts were **not read**: they are stated here as model choices, not quotations).
Strain-controlled nucleation with a normal distribution in the matrix strain, rate A(ε̄) = f_N/(s_N √(2π))
exp(−½((ε̄ − ε_N)/s_N)²), so ḟ = (1 − f) tr ε̇_p + A(ε̄) ε̄̇; the step integrates the nucleation part exactly in ε̄,
f − f_n = (1 − f) Δε_v + (f_N/2)(erf(u) − erf(u_n)), u = (ε̄ − ε_N)/(s_N √2), which only changes R₃ (and adds
∂R₃/∂ε̄ = −A). With nucleation f = 0 is not absorbing. Coalescence: Φ uses f* = f for f ≤ f_c and
f* = f_c + κ(f − f_c) above, κ = (f_lim* − f_c)/(f_F − f_c), where f_lim* is the collapse porosity of Φ in f*
(:func:`porosity_limit`; 1/q₁ for q₃ = q₁²), so the surface collapses at f = f_F and the admissible porosity is
[0, f_F). The derivatives of Φ with respect to f pick up κ (piecewise constant; the kink at f_c is not smoothed).
The fallback solve eliminates the growth law without the nucleation term, so it is used only without nucleation
(with coalescence alone it is unchanged: f* enters through Φ only). When the primary solve fails with nucleation, or
both solves fail with coalescence, a homotopy is used (diagnostic ``fallback_solve`` = 2): the primary system with the
nucleation term scaled by λ and κ_λ = 1 + λ(κ − 1), solved from λ = 0 (growth only) to λ = 1 exactly, each solve
started at the previous solution, the λ step doubled after a success and halved after a failure (smallest 2⁻¹²); the
end point is the same backward Euler solution. In the primary Newton, a step that crosses the kink f = f_c is replaced
by the step computed with the Jacobian of the side it lands on when that step lands on the same side. The tangent
formula is unchanged (R₃ does not depend on the trial stress).

Last resort (ASM D2f, diagnostic ``fallback_solve`` = 3): when the primary, fallback and homotopy solves all fail
for a batch, each point is re-solved alone by the same chain and, if that fails, by a multi-start search: MINPACK
hybrid steps (``scipy.optimize.root``, method "hybr", analytic Jacobian) from a grid of 200 starts (f from f_n towards
f_lim, ε̄ − ε̄_n from 1e-5 to 3e-2, Δε_v and Δε_q small), each end point polished by the primary Newton to
``local_tol``. Exactly one distinct admissible root must be found; none or several raise (no rule for choosing between
roots is assumed). The grid can miss roots, so uniqueness is only among the roots found.

Disclosed history (ASM D2c run 1, implementation defect): without these two devices the primary solve failed with
nucleation under triaxial loading (DN04, DN05): with A ≈ 8 near ε_N the Newton iterates from (0, 0, f_n, ε̄_n)
approached a fold where the Jacobian is singular with R ≠ 0, and with coalescence they chattered at f = f_c; in both
cases a solution exists (continuation in f_N reaches it with a condition number of about 1.6e4).

Not provided (``FiniteGTNHencky`` passes nucleation and coalescence through, ASM D2d): stress-controlled
nucleation, a smoothed f*, temperature or rate dependence, kinematic hardening, Lemaitre damage, and any localisation
regularisation; a structural failure claim needs the latter (package file 06). Triaxiality dependence is not validated
against data.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.special import erf

from toporlogy.core import tensor as T
from toporlogy.core.constitutive import (HistoryUpdate, Kinematics, MaterialRequest, MaterialResponse,
                                         ReturnMappingFailure, small_strain_history_evaluate)

__all__ = ["GTN", "porosity_limit"]

_DEFAULT_REQUEST = MaterialRequest()
_EYE = np.eye(3)
_ONE6 = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
_I6 = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
_IDEV6 = _I6 - np.outer(_ONE6, _ONE6) / 3.0
_ISYM4 = 0.5 * (np.einsum("ik,jl->ijkl", _EYE, _EYE) + np.einsum("il,jk->ijkl", _EYE, _EYE))
_IDEV4 = _ISYM4 - np.einsum("ij,kl->ijkl", _EYE, _EYE) / 3.0
_ONE4 = np.einsum("ij,kl->ijkl", _EYE, _EYE)
_HYD = 1e-14
_F_MIN = 1e-20                  # porosity below this is flushed to the absorbing f = 0 (module notes)
_DZ_MAX = 4.0                   # largest change of ln f per Newton iteration (module notes)
_Z_FLOOR = math.log(1e-300)     # lower end of the porosity bracket
_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def _num(name: str, v: float, lower: float, strict: bool) -> float:
    x = float(v)
    if not (math.isfinite(x) and (x > lower if strict else x >= lower)):
        raise ValueError(f"{name} must be finite and {'>' if strict else '>='} {lower}, got {v!r}")
    return x


def _ddot(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...ij->...", A, B)


def porosity_limit(q1: float, q3: float) -> float:
    """Smallest f in (0, 1] at which 1 + q₃f² − 2q₁f reaches 0 (the yield surface collapses), 1 if none below 1."""
    if q3 == 0.0:
        return min(1.0, 1.0 / (2.0 * q1))
    disc = q1 * q1 - q3
    if disc < 0.0:
        return 1.0
    return min(1.0, (q1 - math.sqrt(disc)) / q3)


class GTN:
    """Porous plasticity with the GTN yield function, porosity growth and linear matrix hardening (module notes).

    ``K``, ``G`` [Pa]; ``yield_stress`` σ₀ > 0 [Pa]; ``hardening`` H ≥ 0 [Pa]; ``q1``, ``q2`` > 0, ``q3`` ≥ 0 [-];
    ``porosity`` f₀ in [0, f_lim) [-]. State: ``plastic_strain`` (n, 3, 3), ``alpha`` = ε̄ (n,), ``porosity`` f (n,).

    Optional (ASM D2c, module notes): ``nucleation`` = (f_N > 0, ε_N, s_N > 0), strain-controlled nucleation with a
    normal distribution in ε̄; ``coalescence`` = (f_c, f_F) with 0 < f_c < f_lim* and f_c < f_F ≤ 1, the bilinear
    effective porosity f*. Without them (the default) the model is the growth-only D2 model."""

    name = "gtn"
    kinematics = "small"
    conservative = False
    physical = True
    state_fields: tuple[str, ...] = ("plastic_strain", "alpha", "porosity")

    def __init__(self, K: float, G: float, yield_stress: float, q1: float, q2: float, q3: float, porosity: float,
                 hardening: float = 0.0, local_tol: float = 1e-12, local_max_iter: int = 60,
                 nucleation: tuple[float, float, float] | None = None,
                 coalescence: tuple[float, float] | None = None) -> None:
        self.K = _num("K", K, 0.0, True)
        self.G = _num("G", G, 0.0, True)
        self.s0 = _num("yield_stress", yield_stress, 0.0, True)
        self.H = _num("hardening", hardening, 0.0, False)
        self.q1 = _num("q1", q1, 0.0, True)
        self.q2 = _num("q2", q2, 0.0, True)
        self.q3 = _num("q3", q3, 0.0, False)
        self.f_lim_star = porosity_limit(self.q1, self.q3)
        self.nucleation: tuple[float, float, float] | None = None
        if nucleation is not None:
            fN, eN, sN = nucleation
            self.nucleation = (_num("nucleation f_N", fN, 0.0, True), _num("nucleation eps_N", eN, -math.inf, True),
                               _num("nucleation s_N", sN, 0.0, True))
        self.coalescence: tuple[float, float] | None = None
        self.kappa = 1.0
        if coalescence is None:
            self.f_lim = self.f_lim_star
        else:
            fc = _num("coalescence f_c", coalescence[0], 0.0, True)
            fF = _num("coalescence f_F", coalescence[1], 0.0, True)
            if not (fc < self.f_lim_star and fc < fF <= 1.0):
                raise ValueError(f"GTN: coalescence needs 0 < f_c < f_lim* = {self.f_lim_star:.6g} and f_c < f_F <= 1, "
                                 f"got f_c = {coalescence[0]!r}, f_F = {coalescence[1]!r}")
            self.coalescence = (fc, fF)
            self.kappa = (self.f_lim_star - fc) / (fF - fc)
            self.f_lim = fF
        self.f0 = _num("porosity", porosity, 0.0, False)
        if not self.f0 < self.f_lim:
            raise ValueError(f"GTN: porosity {porosity!r} must be below f_lim = {self.f_lim:.6g} (the yield surface "
                             "is empty at and beyond it)")
        self.local_tol, self.local_max_iter = float(local_tol), int(local_max_iter)
        self.Ce6 = self.K * np.outer(_ONE6, _ONE6) + 2.0 * self.G * _IDEV6

    # ------------------------------------------------------------------------------------------------ yield function
    def flow_stress(self, ebar: np.ndarray) -> np.ndarray:
        return self.s0 + self.H * np.asarray(ebar, float)

    def effective_porosity(self, f: np.ndarray) -> np.ndarray:
        """f*(f): f without coalescence; f_c + κ(f − f_c) above f_c with κ = (f_lim* − f_c)/(f_F − f_c)."""
        return self._fstar(np.asarray(f, float), 1.0)

    def _kappa(self, lam: float) -> float:
        return self.kappa if lam == 1.0 else 1.0 + lam * (self.kappa - 1.0)

    def _fstar(self, f: np.ndarray, lam: float) -> np.ndarray:
        if self.coalescence is None:
            return f
        fc = self.coalescence[0]
        return np.where(f > fc, fc + self._kappa(lam) * (f - fc), f)

    def _dfstar(self, f: np.ndarray, lam: float) -> np.ndarray | float:
        if self.coalescence is None:
            return 1.0
        return np.where(np.asarray(f, float) > self.coalescence[0], self._kappa(lam), 1.0)

    def nucleated(self, ebar: np.ndarray, ebar_n: np.ndarray) -> np.ndarray:
        """Nucleated porosity between ε̄_n and ε̄: (f_N/2)(erf(u) − erf(u_n)), u = (ε̄ − ε_N)/(s_N √2); 0 without
        nucleation."""
        ebar = np.asarray(ebar, float)
        if self.nucleation is None:
            return np.zeros_like(ebar)
        fN, eN, sN = self.nucleation
        return 0.5 * fN * (erf((ebar - eN) / (sN * _SQRT2)) - erf((np.asarray(ebar_n, float) - eN) / (sN * _SQRT2)))

    def _nucleation_rate(self, ebar: np.ndarray) -> np.ndarray:
        """A(ε̄) = d(nucleated)/dε̄ = f_N/(s_N √(2π)) exp(−½((ε̄ − ε_N)/s_N)²); 0 without nucleation."""
        ebar = np.asarray(ebar, float)
        if self.nucleation is None:
            return np.zeros_like(ebar)
        fN, eN, sN = self.nucleation
        return fN / (sN * _SQRT2PI) * np.exp(-0.5 * ((ebar - eN) / sN) ** 2)

    def _absorbing(self, f_n: np.ndarray, lam: float = 1.0) -> np.ndarray:
        """Points where f = 0 is absorbing: f_n < 1e-20 and no nucleation (or the homotopy at λ = 0)."""
        if self.nucleation is not None and lam != 0.0:
            return np.zeros(np.shape(f_n), bool)
        return np.asarray(f_n) < _F_MIN

    def yield_value(self, sm: np.ndarray, q: np.ndarray, f: np.ndarray, ebar: np.ndarray) -> np.ndarray:
        """Φ(σ_m, q, f*(f), ε̄)."""
        sf = self.flow_stress(ebar)
        fs = self.effective_porosity(f)
        return (q / sf) ** 2 + 2.0 * self.q1 * fs * np.cosh(1.5 * self.q2 * sm / sf) - (1.0 + self.q3 * fs * fs)

    def _derivs(self, sm: np.ndarray, q: np.ndarray, f: np.ndarray, sf: np.ndarray, lam: float = 1.0,
                fk: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Φ and its derivatives; "f", "mf" are derivatives with respect to the porosity f (chain rule through
        f*(f), branch of the kink chosen by ``fk``, default f), all others use f*. ``lam``: homotopy parameter."""
        q1, q2, q3 = self.q1, self.q2, self.q3
        fs = self._fstar(f, lam)
        kap = self._dfstar(f if fk is None else fk, lam)
        b = 1.5 * q2 * sm / sf
        ch, sh = np.cosh(b), np.sinh(b)
        return {
            "phi": (q / sf) ** 2 + 2.0 * q1 * fs * ch - (1.0 + q3 * fs * fs),
            "q": 2.0 * q / sf ** 2,
            "m": 3.0 * q1 * q2 * fs * sh / sf,
            "f": (2.0 * q1 * ch - 2.0 * q3 * fs) * kap,
            "s": -2.0 * q ** 2 / sf ** 3 - 2.0 * q1 * fs * b * sh / sf,
            "qq": 2.0 / sf ** 2 + 0.0 * q,
            "qs": -4.0 * q / sf ** 3,
            "mm": 4.5 * q1 * q2 ** 2 * fs * ch / sf ** 2,
            "mf": 3.0 * q1 * q2 * sh / sf * kap,
            "ms": -3.0 * q1 * q2 * fs * (b * ch + sh) / sf ** 2,
        }

    def initial_state(self, n: int) -> dict[str, np.ndarray]:
        return {"plastic_strain": np.zeros((n, 3, 3)), "alpha": np.zeros(n), "porosity": np.full(n, self.f0)}

    def evaluate(self, kin: Kinematics, params: Mapping[str, Any] | None, committed: Mapping[str, np.ndarray],
                 request: MaterialRequest = _DEFAULT_REQUEST) -> MaterialResponse:
        return small_strain_history_evaluate(self, kin, committed, request)

    # ------------------------------------------------------------------------------------------------ local system
    def _system4(self, x: np.ndarray, sm_t: np.ndarray, q_t: np.ndarray, f_n: np.ndarray, e_n: np.ndarray,
                hyd: np.ndarray, jac: bool = True, lam: float = 1.0, fk: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Primary local system: residual (n, 4), Jacobian (n, 4, 4) and ∂R/∂(σ_m*, q*) (n, 4, 2) at
        x = (Δε_v, Δε_q, f, ε̄). At points with f_n < 1e-20 (absorbing zero porosity, no nucleation) R₁ → Δε_v and
        R₃ → f. ``lam`` < 1: homotopy (nucleation scaled by λ, κ_λ = 1 + λ(κ − 1)); ``fk``: porosity that picks
        the branch of the f* kink in the Jacobian (default f)."""
        zf = self._absorbing(f_n, lam)
        a, b, f, e = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        K, G, H, s0 = self.K, self.G, self.H, self.s0
        sm = sm_t - K * a
        q = q_t - 3.0 * G * b
        sf = self.s0 + H * e
        d = self._derivs(sm, q, f, sf, lam, fk)
        R = np.empty((len(a), 4))
        R[:, 0] = np.where(hyd, b, np.where(zf, a, s0 * (a * d["q"] - b * d["m"])))
        R[:, 1] = d["phi"]
        R[:, 2] = np.where(zf, f, f - f_n - (1.0 - f) * a - lam * self.nucleated(e, e_n))
        R[:, 3] = ((1.0 - f) * sf * (e - e_n) - sm * a - q * b) / s0
        if not jac:
            return R, None, None
        J = np.zeros((len(a), 4, 4))
        J[:, 0, 0] = np.where(hyd, 0.0, np.where(zf, 1.0, s0 * (d["q"] + b * K * d["mm"])))
        J[:, 0, 1] = np.where(hyd, 1.0, np.where(zf, 0.0, s0 * (-3.0 * G * a * d["qq"] - d["m"])))
        J[:, 0, 2] = np.where(hyd | zf, 0.0, -s0 * b * d["mf"])
        J[:, 0, 3] = np.where(hyd | zf, 0.0, s0 * H * (a * d["qs"] - b * d["ms"]))
        J[:, 1, 0] = -K * d["m"]
        J[:, 1, 1] = -3.0 * G * d["q"]
        J[:, 1, 2] = d["f"]
        J[:, 1, 3] = H * d["s"]
        J[:, 2, 0] = np.where(zf, 0.0, -(1.0 - f))
        J[:, 2, 2] = np.where(zf, 1.0, 1.0 + a)
        if self.nucleation is not None:
            J[:, 2, 3] = np.where(zf, 0.0, -lam * self._nucleation_rate(e))
        J[:, 3, 0] = (-sm + K * a) / s0
        J[:, 3, 1] = (-q + 3.0 * G * b) / s0
        J[:, 3, 2] = -sf * (e - e_n) / s0
        J[:, 3, 3] = (1.0 - f) * (sf + H * (e - e_n)) / s0
        D = np.zeros((len(a), 4, 2))
        D[:, 0, 0] = np.where(hyd | zf, 0.0, -s0 * b * d["mm"])
        D[:, 0, 1] = np.where(hyd | zf, 0.0, s0 * a * d["qq"])
        D[:, 1, 0] = d["m"]
        D[:, 1, 1] = d["q"]
        D[:, 3, 0] = -a / s0
        D[:, 3, 1] = -b / s0
        return R, J, D

    def _admissible4(self, x: np.ndarray, q_t: np.ndarray, e_n: np.ndarray) -> np.ndarray:
        return (np.all(np.isfinite(x), axis=1) & (x[:, 2] >= 0.0) & (x[:, 2] < self.f_lim)
                & (q_t - 3.0 * self.G * x[:, 1] >= 0.0) & (x[:, 3] >= e_n))

    def _solve4(self, sm_t: np.ndarray, q_t: np.ndarray, f_n: np.ndarray, e_n: np.ndarray, hyd: np.ndarray,
                lam: float = 1.0, x0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        n = len(sm_t)
        zf = self._absorbing(f_n, lam)
        if x0 is None:
            x = np.column_stack([np.zeros(n), np.zeros(n), np.where(zf, 0.0, f_n), e_n])
        else:
            x = x0.copy()
        its = np.zeros(n)
        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(self.local_max_iter + 1):
                R, J, _ = self._system4(x, sm_t, q_t, f_n, e_n, hyd, lam=lam)
                r = np.abs(R).max(axis=1)
                if not np.all(np.isfinite(r)):
                    raise ReturnMappingFailure("GTN return mapping: non-finite residual (cosh overflow or invalid "
                                               "state)")
                act = r > self.local_tol
                if not act.any():
                    return x, its
                if k == self.local_max_iter:
                    raise ReturnMappingFailure(f"GTN return mapping not converged in {self.local_max_iter} local "
                                               f"iterations (max residual {r.max():.3e})")
                assert J is not None
                A = np.flatnonzero(act)
                dx = -np.linalg.solve(J[A], R[A][:, :, None])[:, :, 0]
                if self.coalescence is not None:                 # a step across the f* kink takes the Jacobian
                    fc = self.coalescence[0]                     # of the side it lands on if that side agrees
                    fA = x[A, 2]
                    below = fA <= fc
                    X = np.flatnonzero(below != (fA + dx[:, 2] <= fc))
                    if X.size:
                        fk = np.where(below[X], np.nextafter(fc, np.inf), fc)
                        J2 = self._system4(x[A[X]], sm_t[A[X]], q_t[A[X]], f_n[A[X]], e_n[A[X]], hyd[A[X]],
                                           lam=lam, fk=fk)[1]
                        assert J2 is not None
                        dx2 = -np.linalg.solve(J2, R[A[X]][:, :, None])[:, :, 0]
                        agree = (fA[X] + dx2[:, 2] <= fc) == (fA[X] + dx[X, 2] <= fc)
                        dx[X[agree]] = dx2[agree]
                zA = zf[A]
                dx[zA, 0] = 0.0                                  # absorbing zero porosity: exactly 0, no
                dx[zA, 2] = 0.0                                  # roundoff from the elimination
                t: np.ndarray = np.ones(len(A))
                for _ in range(40):
                    xt = x[A] + t[:, None] * dx
                    ok = self._admissible4(xt, q_t[A], e_n[A])
                    Rt = self._system4(xt, sm_t[A], q_t[A], f_n[A], e_n[A], hyd[A], jac=False, lam=lam)[0]
                    rt = np.where(ok, np.abs(Rt).max(axis=1), np.inf)
                    good = rt < r[A] * (1.0 - 1e-4 * t) + 1e-300
                    if np.all(good):
                        break
                    t = np.where(good, t, 0.5 * t)
                else:
                    raise ReturnMappingFailure("GTN return mapping: line search failed (porosity bound or no "
                                               "decrease)")
                x[A] = x[A] + t[:, None] * dx
                its[A] += 1
        raise ReturnMappingFailure("GTN return mapping: unreachable")             # pragma: no cover

    def _continuation(self, sm_t: np.ndarray, q_t: np.ndarray, f_n: np.ndarray, e_n: np.ndarray, hyd: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
        """Homotopy for nucleation and coalescence: the primary system with the nucleation term scaled by λ and
        κ_λ = 1 + λ(κ − 1), from λ = 0 (growth only) to λ = 1 exactly, each solve started at the previous solution;
        the λ step doubles after a success and halves after a failure (smallest 2⁻¹²)."""
        x, its = self._solve4(sm_t, q_t, f_n, e_n, hyd, lam=0.0)
        lam, dlam = 0.0, 0.25
        while lam < 1.0:
            lt = min(1.0, lam + dlam)
            try:
                x, it = self._solve4(sm_t, q_t, f_n, e_n, hyd, lam=lt, x0=x)
            except ReturnMappingFailure:
                dlam *= 0.5
                if dlam < 2.0 ** -12:
                    raise
                continue
            its += it
            lam, dlam = lt, min(1.0, 2.0 * dlam)
        return x, its

    def _chain(self, sm_t: np.ndarray, q_t: np.ndarray, f_n: np.ndarray, e_n: np.ndarray, hyd: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, float]:
        """Primary, fallback (without nucleation) and homotopy (with an option) at the given points; raises when all
        fail. Returns the solution, iterations and the ``fallback_solve`` code."""
        try:
            x, its = self._solve4(sm_t, q_t, f_n, e_n, hyd)
            return x, its, 0.0
        except ReturnMappingFailure:
            pass
        if self.nucleation is None:
            try:
                y, its = self._solve(sm_t, q_t, f_n, e_n, hyd)
                a = self._system(y, sm_t, q_t, f_n, e_n, hyd, jac=False)[1]
                return np.column_stack([a, y[:, 0], self._porosity(y[:, 1], f_n < _F_MIN), y[:, 2]]), its, 1.0
            except ReturnMappingFailure:
                pass
        if self.nucleation is not None or self.coalescence is not None:
            try:
                x, its = self._continuation(sm_t, q_t, f_n, e_n, hyd)
                return x, its, 2.0
            except ReturnMappingFailure:
                pass
        raise ReturnMappingFailure("GTN return mapping: primary, fallback and homotopy solves failed")

    def _pointwise(self, sm_t: np.ndarray, q_t: np.ndarray, f_n: np.ndarray, e_n: np.ndarray, hyd: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Point by point: :meth:`_chain`, then the multi-start search :meth:`_search` (``fallback_solve`` = 3)."""
        n = len(sm_t)
        x = np.zeros((n, 4))
        its = np.zeros(n)
        code = np.zeros(n)
        for i in range(n):
            sl = slice(i, i + 1)
            args = (sm_t[sl], q_t[sl], f_n[sl], e_n[sl], hyd[sl])
            try:
                xi, ii, ci = self._chain(*args)
            except ReturnMappingFailure:
                xi, ii, ci = self._search(*args), np.zeros(1), 3.0
            x[i], its[i], code[i] = xi[0], ii[0], ci
        return x, its, code

    def _search(self, sm_t: np.ndarray, q_t: np.ndarray, f_n: np.ndarray, e_n: np.ndarray, hyd: np.ndarray
                ) -> np.ndarray:
        """Last resort at one point (module notes): MINPACK hybrid steps (`scipy.optimize.root`, analytic Jacobian)
        from a grid of starts, each end point polished by the primary Newton; the admissible roots are compared and
        a single distinct root is accepted, none or several raise :class:`ReturnMappingFailure`."""
        from scipy.optimize import root

        def fun(z: np.ndarray) -> np.ndarray:
            return self._system4(z[None], sm_t, q_t, f_n, e_n, hyd, jac=False)[0][0]

        def jac(z: np.ndarray) -> np.ndarray:
            J = self._system4(z[None], sm_t, q_t, f_n, e_n, hyd)[1]
            assert J is not None
            return J[0]

        fn, en = float(f_n[0]), float(e_n[0])
        roots: list[np.ndarray] = []
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for frac in (0.0, 0.01, 0.03, 0.1, 0.3):
                for de in (1e-5, 1e-4, 1e-3, 1e-2, 3e-2):
                    for a0 in (0.0, 1e-4, 1e-3, 1e-2):
                        for b0 in (1e-5, 1e-3):
                            z0 = np.array([a0, b0, fn + frac * (self.f_lim - fn), en + de])
                            try:
                                s = root(fun, z0, jac=jac, method="hybr", options={"xtol": 1e-14})
                            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                                continue
                            if not np.all(np.isfinite(s.x)) or not self._admissible4(s.x[None], q_t, e_n)[0]:
                                continue
                            try:
                                xp, _ = self._solve4(sm_t, q_t, f_n, e_n, hyd, x0=s.x[None])
                            except ReturnMappingFailure:
                                continue
                            if not self._admissible4(xp, q_t, e_n)[0]:
                                continue
                            if not any(np.all(np.abs(xp[0] - r) <= 1e-8 * np.maximum(np.abs(r), 1e-6))
                                       for r in roots):
                                roots.append(xp[0])
        if len(roots) != 1:
            raise ReturnMappingFailure(f"GTN return mapping: the multi-start search found {len(roots)} admissible "
                                       "roots (one is required)")
        return roots[0][None]

    # fallback (reduced system with the growth law eliminated; module notes)
    @staticmethod
    def _porosity(z: np.ndarray, zf: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return np.where(zf, 0.0, np.exp(np.where(zf, 0.0, z)))

    def _system(self, y: np.ndarray, sm_t: np.ndarray, q_t: np.ndarray, f_n: np.ndarray, e_n: np.ndarray,
                hyd: np.ndarray, jac: bool = True
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
        """At y = (Δε_q, ln f, ε̄): Δε_v = (f − f_n)/(1 − f) (the growth law, eliminated), residual (n, 3) =
        (R₁, R₂, R₄), Jacobian (n, 3, 3) over y, ∂R/∂(σ_m*, q*) (n, 3, 2) and dΔε_v/d ln f (n,). Points with
        f_n < 1e-20 keep f = 0 and Δε_v = 0 (absorbing; R₁ → ln f), hydrostatic points keep Δε_q = 0 (R₁ → Δε_q)."""
        zf = f_n < _F_MIN
        b, z, e = y[:, 0], y[:, 1], y[:, 2]
        f = self._porosity(z, zf)
        a = np.where(zf, 0.0, (f - f_n) / (1.0 - f))
        ap = np.where(zf, 0.0, f * (1.0 - f_n) / (1.0 - f) ** 2)                       # da/dz
        K, G, H, s0 = self.K, self.G, self.H, self.s0
        sm = sm_t - K * a
        q = q_t - 3.0 * G * b
        sf = self.s0 + H * e
        d = self._derivs(sm, q, f, sf)
        R = np.empty((len(b), 3))
        R[:, 0] = np.where(hyd, b, np.where(zf, z, s0 * (a * d["q"] - b * d["m"])))
        R[:, 1] = d["phi"]
        R[:, 2] = ((1.0 - f) * sf * (e - e_n) - sm * a - q * b) / s0
        if not jac:
            return R, a, None, None, ap
        J = np.zeros((len(b), 3, 3))
        J[:, 0, 0] = np.where(hyd, 1.0, np.where(zf, 0.0, s0 * (-3.0 * G * a * d["qq"] - d["m"])))
        J[:, 0, 1] = np.where(hyd, 0.0, np.where(zf, 1.0, s0 * (ap * d["q"] + b * K * ap * d["mm"]
                                                                - b * f * d["mf"])))
        J[:, 0, 2] = np.where(hyd | zf, 0.0, s0 * H * (a * d["qs"] - b * d["ms"]))
        J[:, 1, 0] = -3.0 * G * d["q"]
        J[:, 1, 1] = -K * ap * d["m"] + f * d["f"]
        J[:, 1, 2] = H * d["s"]
        J[:, 2, 0] = (-q + 3.0 * G * b) / s0
        J[:, 2, 1] = (-f * sf * (e - e_n) + (K * a - sm) * ap) / s0
        J[:, 2, 2] = (1.0 - f) * (sf + H * (e - e_n)) / s0
        D = np.zeros((len(b), 3, 2))
        D[:, 0, 0] = np.where(hyd | zf, 0.0, -s0 * b * d["mm"])
        D[:, 0, 1] = np.where(hyd | zf, 0.0, s0 * a * d["qq"])
        D[:, 1, 0] = d["m"]
        D[:, 1, 1] = d["q"]
        D[:, 2, 0] = -a / s0
        D[:, 2, 1] = -b / s0
        return R, a, J, D, ap

    def _admissible(self, y: np.ndarray, q_t: np.ndarray, f_n: np.ndarray, e_n: np.ndarray) -> np.ndarray:
        return (np.all(np.isfinite(y), axis=1) & (self._porosity(y[:, 1], f_n < _F_MIN) < self.f_lim)
                & (q_t - 3.0 * self.G * y[:, 0] >= 0.0) & (y[:, 2] >= e_n))

    def _project(self, y: np.ndarray, sm_t: np.ndarray, q_t: np.ndarray, f_n: np.ndarray, e_n: np.ndarray,
                 hyd: np.ndarray) -> np.ndarray:
        """ln f solving R₁ = 0 at the given (Δε_q, ε̄), by a bracketed safeguarded Newton (regular points only).
        R₁ at f_n has the sign of −sinh β (a = 0); as f → 0, R₁ → −σ₀ f_n Φ_q < 0, so a compressive point has a
        root in (0, f_n); a tensile point is bracketed upwards towards f_lim (no root below f_lim: failure)."""
        M = np.flatnonzero((f_n >= _F_MIN) & ~hyd)
        y = y.copy()
        if M.size == 0:
            return y
        yM = y[M].copy()
        args = (sm_t[M], q_t[M], f_n[M], e_n[M], hyd[M])

        def g_of(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            yM[:, 1] = z
            R, _, J, _, _ = self._system(yM, *args)
            assert J is not None
            return R[:, 0], J[:, 0, 1]

        zn = np.log(f_n[M])
        gn, _ = g_of(zn.copy())
        lo, hi = zn.copy(), zn.copy()
        comp = gn > 0.0
        lo[comp] = _Z_FLOOR
        zmax = math.log(self.f_lim * (1.0 - 1e-12))
        up = gn < 0.0
        for _ in range(80):
            if not up.any():
                break
            hi[up] = np.minimum(hi[up] + 1.0, zmax)
            g_hi, _ = g_of(hi.copy())
            done = g_hi >= 0.0
            if np.any(up & ~done & (hi >= zmax)):
                raise ReturnMappingFailure("GTN return mapping: no porosity below f_lim satisfies the flow rule "
                                           "(porous failure)")
            lo = np.where(up & ~done, hi, lo)
            up = up & ~done
        g_lo, _ = g_of(lo.copy())
        if np.any((gn != 0.0) & (g_lo > 0.0)):
            raise ReturnMappingFailure("GTN return mapping: porosity bracket failed")
        z = np.where(comp, hi, lo)
        z = np.where(gn == 0.0, zn, z)
        for _ in range(400):
            g, dg = g_of(z.copy())
            lo = np.where(g < 0.0, z, lo)
            hi = np.where(g > 0.0, z, hi)
            fin = (np.abs(g) <= 1e-3 * self.local_tol) | (hi - lo <= 4e-16 * np.maximum(1.0, np.abs(z)))
            if np.all(fin):
                break
            zt = z - g / dg
            bad = ~np.isfinite(zt) | (zt <= lo) | (zt >= hi)
            z = np.where(fin, z, np.where(bad, 0.5 * (lo + hi), zt))
        else:
            raise ReturnMappingFailure("GTN return mapping: porosity solve not converged")
        y[M, 1] = z
        return y

    def _solve(self, sm_t: np.ndarray, q_t: np.ndarray, f_n: np.ndarray, e_n: np.ndarray, hyd: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
        """Newton on (Δε_q, ε̄) for R₂ and R₄ with ln f re-solved from R₁ = 0 after every step (:meth:`_project`);
        at hydrostatic points ln f takes the Newton step (clipped to |Δ ln f| ≤ 4)."""
        n = len(sm_t)
        with np.errstate(divide="ignore"):
            z0 = np.where(f_n >= _F_MIN, np.log(np.where(f_n >= _F_MIN, f_n, 1.0)), 0.0)
        y = self._project(np.column_stack([np.zeros(n), z0, e_n]), sm_t, q_t, f_n, e_n, hyd)
        reg = (f_n >= _F_MIN) & ~hyd
        its = np.zeros(n)
        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(self.local_max_iter + 1):
                R, _, J, _, _ = self._system(y, sm_t, q_t, f_n, e_n, hyd)
                r = np.abs(R).max(axis=1)
                if not np.all(np.isfinite(r)):
                    raise ReturnMappingFailure("GTN return mapping: non-finite residual (cosh overflow or invalid "
                                               "state)")
                act = r > self.local_tol
                if not act.any():
                    return y, its
                if k == self.local_max_iter:
                    raise ReturnMappingFailure(f"GTN return mapping not converged in {self.local_max_iter} local "
                                               f"iterations (max residual {r.max():.3e})")
                assert J is not None
                A = np.flatnonzero(act)
                dy = -np.linalg.solve(J[A], R[A][:, :, None])[:, :, 0]
                dy[:, 1] = np.where(reg[A], 0.0, np.clip(dy[:, 1], -_DZ_MAX, _DZ_MAX))
                sub = (sm_t[A], q_t[A], f_n[A], e_n[A], hyd[A])
                t: np.ndarray = np.ones(len(A))
                for _ in range(40):
                    yt = y[A] + t[:, None] * dy
                    ok = self._admissible(yt, q_t[A], f_n[A], e_n[A])
                    yt[ok] = self._project(yt[ok], *(v[ok] for v in sub))
                    Rt = self._system(yt, *sub, jac=False)[0]
                    rt = np.where(ok, np.abs(Rt).max(axis=1), np.inf)
                    good = rt < r[A] * (1.0 - 1e-4 * t) + 1e-300
                    if np.all(good):
                        break
                    t = np.where(good, t, 0.5 * t)
                else:
                    raise ReturnMappingFailure("GTN return mapping: line search failed (porosity bound or no "
                                               "decrease)")
                y[A] = yt
                its[A] += 1
        raise ReturnMappingFailure("GTN return mapping: unreachable")             # pragma: no cover

    # ------------------------------------------------------------------------------------------------------ update
    def update(self, eps: np.ndarray, committed: Mapping[str, np.ndarray],
               request: MaterialRequest = _DEFAULT_REQUEST) -> HistoryUpdate:
        ep_n = np.asarray(committed["plastic_strain"], float)
        e_n = np.asarray(committed["alpha"], float)
        f_n = np.asarray(committed["porosity"], float)
        if np.any(~np.isfinite(f_n) | (f_n < 0.0) | (f_n >= self.f_lim)):
            raise ValueError(f"GTN: committed porosity must lie in [0, f_lim = {self.f_lim:.6g})")
        n = len(eps)
        K, G = self.K, self.G
        ee = eps - ep_n
        tre = np.trace(ee, axis1=1, axis2=2)
        s_t = 2.0 * G * (ee - (tre / 3.0)[:, None, None] * _EYE)
        sm_t = K * tre
        q_t = np.sqrt(1.5 * _ddot(s_t, s_t))
        with np.errstate(over="ignore", invalid="ignore"):
            phi_t = self.yield_value(sm_t, q_t, f_n, e_n)
        if not np.all(np.isfinite(phi_t)):
            raise ReturnMappingFailure("GTN: non-finite trial yield value (cosh overflow: strain step too large)")
        plastic = phi_t > self.local_tol
        hyd = q_t <= _HYD * self.s0
        N = np.zeros((n, 3, 3))
        nz = ~hyd
        N[nz] = 1.5 * s_t[nz] / q_t[nz, None, None]
        a = np.zeros(n)
        b = np.zeros(n)
        f = f_n.copy()
        e = e_n.copy()
        its = np.zeros(n)
        fb = np.zeros(n)
        C6 = np.broadcast_to(self.Ce6, (n, 6, 6)).copy() if request.tangent else None
        if plastic.any():
            P = np.flatnonzero(plastic)
            args = (sm_t[P], q_t[P], f_n[P], e_n[P], hyd[P])
            x: np.ndarray | None = None
            try:
                x, its[P] = self._solve4(*args)
                fallback = np.zeros(len(P))
            except ReturnMappingFailure:
                if self.nucleation is None:                         # the fallback eliminates the growth law
                    try:                                            # without the nucleation term (module notes)
                        y, its[P] = self._solve(*args)
                        aP = self._system(y, *args, jac=False)[1]
                        x = np.column_stack([aP, y[:, 0], self._porosity(y[:, 1], f_n[P] < _F_MIN), y[:, 2]])
                        fallback = np.ones(len(P))
                    except ReturnMappingFailure:
                        pass
                if x is None and (self.nucleation is not None or self.coalescence is not None):
                    try:
                        x, its[P] = self._continuation(*args)
                        fallback = np.full(len(P), 2.0)
                    except ReturnMappingFailure:
                        pass
                if x is None:
                    x, its[P], fallback = self._pointwise(*args)
            assert x is not None
            fb[P] = fallback
            a[P], b[P], f[P], e[P] = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
            if request.tangent:
                assert C6 is not None
                _, J, D = self._system4(x, *args)
                assert J is not None and D is not None
                c = -np.linalg.solve(J, D)                                               # (p, 4, 2)
                c[self._absorbing(f_n[P]), 0] = 0.0
                NP = N[P]
                qP = q_t[P] - 3.0 * G * b[P]
                outer = lambda A, B: np.einsum("nij,nkl->nijkl", A, B)                  # noqa: E731
                one = np.broadcast_to(_EYE, NP.shape)
                ratio = np.where(hyd[P], 1.0, qP / np.where(hyd[P], 1.0, q_t[P]))
                sfP = self.flow_stress(e[P])
                dP = self._derivs(sm_t[P] - K * a[P], qP, f[P], sfP)
                with np.errstate(divide="ignore", invalid="ignore"):
                    dl = np.where(hyd[P], a[P] / dP["m"], 0.0)
                ratio = np.where(hyd[P], 1.0 / (1.0 + 6.0 * G * dl / sfP ** 2), ratio)
                C4 = ((K * (1.0 - K * c[:, 0, 0]))[:, None, None, None, None] * _ONE4[None]
                      - (2.0 * G * K * c[:, 0, 1])[:, None, None, None, None] * outer(one, NP)
                      - (2.0 * G * K * c[:, 1, 0])[:, None, None, None, None] * outer(NP, one)
                      + ((4.0 * G / 3.0) * (1.0 - ratio) - 4.0 * G * G * c[:, 1, 1])[:, None, None, None, None]
                      * outer(NP, NP)
                      + (2.0 * G * ratio)[:, None, None, None, None] * _IDEV4[None])
                C6[P] = T.tensor_to_stiffness(C4)
        dep = (a / 3.0)[:, None, None] * _EYE + b[:, None, None] * N
        ep = ep_n + dep
        sm = sm_t - K * a
        q = q_t - 3.0 * G * b
        ratio_s = np.where(hyd, 1.0, q / np.where(hyd, 1.0, q_t))
        sig = ratio_s[:, None, None] * s_t + sm[:, None, None] * _EYE
        wp = _ddot(sig, dep)
        energy = dissipation = None
        if self.H == 0.0:
            energy = 0.5 * _ddot(sig, eps - ep) if request.energy else None
            dissipation = wp
        diag = {"yield_residual": np.where(plastic, self.yield_value(sm, q, f, e), phi_t),
                "plastic": plastic.astype(float), "local_iterations": its, "fallback_solve": fb,
                "delta_ev": a, "delta_eq": b,
                "plastic_work": wp, "mean_stress": sm, "equivalent_stress": q}
        return HistoryUpdate(sig, C6, {"plastic_strain": ep, "alpha": e, "porosity": f}, diag, energy, dissipation)
