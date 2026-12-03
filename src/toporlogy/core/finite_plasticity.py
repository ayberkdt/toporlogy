"""Multiplicative finite-strain J2 plasticity with Hencky elasticity (ASM F1; preregistration
``docs/foundations/prereg/ASM_F1_finite_j2.md``).

Model (as specified in the ASM package, file 04; the textbook sources R01–R03 were NOT read in this session):
F = Fe Fp, det Fp = 1; Hencky energy ψe = μ‖dev Ee‖² + ½κ(tr Ee)², Ee = ln Ue; isotropic hardening
κ(p) = σ_y + H p + (σ_∞ − σ_y)(1 − e^(−δp)) (the package's Q = σ_∞ − σ_y, b = δ); yield f = q − κ(p),
q = √(3/2)‖dev M‖ (Mandel stress); associative flow Lp = γ̇ N, N = (3/2) dev M/q, zero plastic spin; exponential
update Fp_{n+1} = exp(Δγ N) Fp_n, p_{n+1} = p_n + Δγ.

Reduction (derived here, checked by the full-residual test F06). With isotropic ψe the Mandel stress is coaxial with
Ce; in the spatial form the Kirchhoff stress is τ = 2μ dev εe + κ tr(εe) 1, εe = ½ ln be, be = Fe Feᵀ. The trial
be_tr = F Cp_n⁻¹ Fᵀ (Cp = Fpᵀ Fp), and since N (pushed forward: n̂ = (3/2) dev τ_tr/q_tr) commutes with be_tr, the
exponential update gives εe_{n+1} = εe_tr − Δγ n̂ exactly. The return is therefore the small-strain radial return in
(εe_tr, τ): it is delegated to :class:`toporlogy.core.viscoplastic.PhysicalJ2` (VERIFIED_SCOPE, same hardening law)
called with ε = εe_tr and zero plastic strain. Then Fe_{n+1} = exp(−Δγ n̂) Fe_tr, Fp_{n+1} = Fe_tr⁻¹ exp(Δγ n̂) F
(= exp(Δγ N) Fp_n with N = Re_trᵀ n̂ Re_tr), P = τ F⁻ᵀ.

Consistent tangent (exact derivative of this update): dτ = 𝔻 : dεe_tr with 𝔻 the algorithmic tangent of PhysicalJ2,
dεe_tr = ½ 𝕃 : dbe_tr with 𝕃 the Fréchet derivative of the matrix logarithm at be_tr
(:func:`toporlogy.core.spectral.spectral_frechet`, exact at repeated eigenvalues), dbe_tr = dF Y + Yᵀ dFᵀ with
Y = Cp_n⁻¹ Fᵀ, and dP = dτ F⁻ᵀ − τ F⁻ᵀ dFᵀ F⁻ᵀ. At f_tr = 0 exactly the elastic (one-sided) tangent is returned
(PhysicalJ2's convention f_tr > 0 for plastic).

Energy ψ = ½ τ:εe + ψ_h(p) per unit reference volume (Hencky is quadratic in εe), ψ_h as PhysicalJ2; dissipation
increment D = q Δp − Δψ_h ≥ σ_y Δp ≥ 0. Scope: material point only — there is no finite-strain history FE element in
this repository (FE bridge = package task FE-A, not done); no plane stress, no kinematic hardening, no rate or
temperature (F2), no substepping (a failed local solve raises, the committed state is never modified).

Rate dependence (ASM F2, rate part; ``docs/foundations/prereg/ASM_F2_finite_perzyna.md``): the reduction uses only
that the small-strain return is radial (plastic strain increment deviatoric and coaxial with the trial deviator at
fixed pressure), so it holds unchanged for Perzyna overstress flow, Δp = (Δt/τ0)⟨f_{n+1}/σ_ref⟩^m:
:class:`FinitePerzynaHencky` delegates to :class:`toporlogy.core.viscoplastic.Perzyna` the way :class:`FiniteJ2Hencky`
delegates to ``PhysicalJ2`` (shared base ``_HenckyExponentialMap``). Temperature dependence and thermal expansion (the
rest of F2) are not implemented.

Constitutive contract (FE bridge, ASM task FE-A; ``docs/foundations/prereg/ASM_FEA_finite_history.md``):
:func:`finite_history_evaluate` is the ``evaluate`` of a finite-strain history model written as
``update(F (n, 3, 3), committed, request) -> FiniteHistoryUpdate``. It returns the contract's finite measures, the
second Piola–Kirchhoff stress S = F⁻¹P and ℂ = dS/dE, from A = ∂P/∂F by A_iJkL = δ_ik S_LJ + F_iM ℂ_MJNL F_kN, i.e.
ℂ_MJNL = F⁻¹_Mi F⁻¹_Nk (A_iJkL − δ_ik S_LJ). ℂ acts on symmetric dE only and S is symmetric, so both index pairs are
symmetrised (exact identities; they remove roundoff only). 2-D: plane strain by embedding (F₃₃ = 1, S₃₃ in the
diagnostics); plane stress is refused.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from toporlogy.core import tensor as T
from toporlogy.core.constitutive import InadmissibleState, Kinematics, MaterialRequest, MaterialResponse
from toporlogy.core.porous_plasticity import GTN
from toporlogy.core.spectral import spectral_frechet, spectral_function
from toporlogy.core.viscoplastic import Perzyna, PhysicalJ2

__all__ = ["FiniteGTNHencky", "FiniteJ2Hencky", "FinitePerzynaHencky", "FiniteHistoryUpdate", "finite_history_evaluate",
           "log_frechet_tensor"]

_EYE = np.eye(3)
_SYM_BASIS = np.zeros((6, 3, 3))
for _k, (_a, _b) in enumerate(T.VOIGT_3D):
    _SYM_BASIS[_k, _a, _b] = 1.0
    _SYM_BASIS[_k, _b, _a] = 1.0


@dataclass
class FiniteHistoryUpdate:
    """Result of :meth:`FiniteJ2Hencky.update`: first Piola–Kirchhoff stress P (n, 3, 3) [Pa], tangent
    A_iJkL = ∂P_iJ/∂F_kL (n, 3, 3, 3, 3) or None, trial state, diagnostics, energy per reference volume (n,) or None,
    dissipation increment (n,)."""

    stress: np.ndarray
    tangent: np.ndarray | None
    trial_state: dict[str, np.ndarray]
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)
    energy: np.ndarray | None = None
    dissipation: np.ndarray | None = None


def log_frechet_tensor(A: np.ndarray) -> np.ndarray:
    """𝕃_klmn with dlog(A)_kl = 𝕃_klmn dA_mn for symmetric dA (minor-symmetric in mn)."""
    n = len(A)
    L = np.empty((n, 3, 3, 3, 3))
    for k, (a, b) in enumerate(T.VOIGT_3D):
        d = spectral_frechet(A, np.broadcast_to(_SYM_BASIS[k], (n, 3, 3)), "log")
        if a == b:
            L[:, :, :, a, a] = d
        else:
            L[:, :, :, a, b] = L[:, :, :, b, a] = 0.5 * d
    return L


class _HenckyExponentialMap:
    """Shared update of the isotropic Hencky / exponential-map laws (module notes): ``small`` is a small-strain
    model with isotropic elasticity (``update(eps, {"plastic_strain", "alpha", *extra_state}, request)``) whose plastic
    strain increment is coaxial with the trial strain (deviatoric for J2 and Perzyna; with a volumetric part for GTN),
    so that the increment commutes with be_tr and εe_{n+1} = εe_tr − Δεp holds exactly in the log strain. Further
    state fields of ``small`` (``extra_state``, e.g. the porosity of GTN) are passed through unchanged in form."""

    name = "hencky_exponential_map"
    kinematics = "finite"
    conservative = False
    physical = True
    state_fields: tuple[str, ...] = ("Fp", "p")
    extra_state: tuple[str, ...] = ()
    small: Any

    def initial_state(self, n: int) -> dict[str, np.ndarray]:
        st = {"Fp": np.broadcast_to(_EYE, (n, 3, 3)).copy(), "p": np.zeros(n)}
        inner = self.small.initial_state(n) if self.extra_state else {}
        st.update({k: inner[k] for k in self.extra_state})
        return st

    def evaluate(self, kin: Kinematics, params: Any = None, committed: dict[str, np.ndarray] | None = None,
                 request: MaterialRequest | None = None) -> MaterialResponse:
        """Constitutive-contract form (module notes): S (Voigt), ℂ = dS/dE (Voigt), energy, trial state."""
        assert committed is not None, f"{self.name}: the committed state is required"
        return finite_history_evaluate(self, kin, committed, MaterialRequest() if request is None else request)

    def update(self, F: Any, committed: dict[str, np.ndarray], request: MaterialRequest | None = None
               ) -> FiniteHistoryUpdate:
        """Stress, tangent and trial state at deformation gradients ``F`` (n, 3, 3) from the committed state (never
        modified). Non-finite F, det F ≤ 0 or an inadmissible committed Fp → :class:`InadmissibleState`."""
        req = MaterialRequest(energy=True) if request is None else request
        F = np.asarray(F, float)
        if F.ndim != 3 or F.shape[1:] != (3, 3) or not np.all(np.isfinite(F)):
            raise InadmissibleState(f"{self.name}: F must be a finite (n, 3, 3) array")
        n = len(F)
        J = np.linalg.det(F)
        if not np.all(J > 0.0):
            raise InadmissibleState(f"{self.name}: det F <= 0")
        Fp_n = np.asarray(committed["Fp"], float).reshape(n, 3, 3)
        p_n = np.asarray(committed["p"], float).reshape(n)
        Jp = np.linalg.det(Fp_n)
        if not (np.all(np.isfinite(Fp_n)) and np.all(Jp > 0.0) and np.all(np.isfinite(p_n)) and np.all(p_n >= 0.0)):
            raise InadmissibleState(f"{self.name}: inadmissible committed state")
        Fp_inv = np.linalg.inv(Fp_n)
        Fe_tr = F @ Fp_inv
        be_tr = Fe_tr @ np.swapaxes(Fe_tr, 1, 2)
        be_tr = 0.5 * (be_tr + np.swapaxes(be_tr, 1, 2))
        eps_tr = 0.5 * spectral_function(be_tr, "log")
        zero = {"plastic_strain": np.zeros((n, 3, 3)), "alpha": p_n}
        zero.update({k: np.asarray(committed[k], float).reshape(n) for k in self.extra_state})
        ss = self.small.update(eps_tr, zero, MaterialRequest(energy=bool(req.energy), tangent=bool(req.tangent),
                                                             step=req.step))
        tau = ss.stress
        dep = ss.trial_state["plastic_strain"]                       # spatial plastic increment, coaxial with εe_tr
        p_new = ss.trial_state["alpha"]
        exp_dep = spectral_function(0.5 * (dep + np.swapaxes(dep, 1, 2)), "exp")
        Fp_new = np.linalg.solve(Fe_tr, exp_dep @ F)                 # Fe_tr⁻¹ exp(Δγ n̂) F
        elastic = ss.diagnostics["plastic"] == 0.0
        Fp_new[elastic] = Fp_n[elastic]                              # elastic branch: state unchanged (bitwise)
        Finv = np.linalg.inv(F)
        FinvT = np.swapaxes(Finv, 1, 2)
        P = tau @ FinvT
        A = None
        if req.tangent:
            assert ss.tangent is not None
            D4 = T.stiffness_to_tensor(ss.tangent)                   # dτ_ij = D_ijkl dε_kl
            L4 = log_frechet_tensor(be_tr)
            Y = np.linalg.solve(Fp_n, np.swapaxes(Fp_inv, 1, 2)) @ np.swapaxes(F, 1, 2)   # Cp⁻¹ Fᵀ
            # dbe_mn/dF_ab = δ_ma Y_bn + Y_bm δ_na
            Gm = np.einsum("nijkl,nklmq->nijmq", D4, L4)             # D : 𝕃
            # dτ_ij/dF_ab = ½ (Gm_ijaq Y_bq + Gm_ijma Y_bm) = Gm_ijaq Y_bq (minor symmetry of 𝕃 in mq)
            dtau = np.einsum("nijaq,nbq->nijab", Gm, Y)
            A = (np.einsum("nikab,nJk->niJab", dtau, Finv)
                 - np.einsum("nik,nbk,nJa->niJab", tau, Finv, Finv))
        dp = p_new - p_n
        q = np.sqrt(1.5) * np.sqrt(np.einsum("nij,nij->n", T.deviator(tau), T.deviator(tau)))
        diag = {k: v for k, v in ss.diagnostics.items() if np.ndim(v) == 1}     # plastic, yield_residual, …
        diag.update({"kirchhoff": tau, "cauchy": tau / J[:, None, None], "equivalent_stress": q, "delta_p": dp,
                     "det_Fp": np.linalg.det(Fp_new), "log_strain_elastic": eps_tr - dep})
        trial = {"Fp": Fp_new, "p": p_new}
        trial.update({k: ss.trial_state[k] for k in self.extra_state})
        return FiniteHistoryUpdate(P, A, trial, diag, ss.energy, ss.dissipation)


class FiniteJ2Hencky(_HenckyExponentialMap):
    """Finite J2 plasticity, Hencky elasticity, exponential map (module notes). Parameters as
    :class:`toporlogy.core.viscoplastic.PhysicalJ2`: bulk and shear modulus ``K``, ``G`` [Pa], ``yield_stress``,
    ``hardening`` H, optional ``saturation_stress`` σ_∞ and ``saturation_rate`` δ. State: ``Fp`` (n, 3, 3), ``p``
    (n,)."""

    name = "finite_j2_hencky"

    def __init__(self, K: float, G: float, yield_stress: float, hardening: float = 0.0,
                 saturation_stress: float | None = None, saturation_rate: float = 0.0, local_tol: float = 1e-13,
                 local_max_iter: int = 50) -> None:
        self.small = PhysicalJ2(K, G, yield_stress, hardening, saturation_stress, saturation_rate, local_tol,
                                local_max_iter)
        self.K, self.G = self.small.K, self.small.G


class FinitePerzynaHencky(_HenckyExponentialMap):
    """Finite Perzyna overstress viscoplasticity, Hencky elasticity, exponential map (ASM F2, rate part; module
    notes): Δγ = Δp = (Δt/τ0) ⟨f_{n+1}/σ_ref⟩^m with f = q − (σ_y + H p) of the Mandel stress, backward Euler. The
    return is that of :class:`toporlogy.core.viscoplastic.Perzyna` (VERIFIED_SCOPE, same parameters: ``K``, ``G``,
    ``yield_stress``, ``hardening`` H, ``tau0`` [s], ``sigma_ref`` [Pa], ``m``) in (½ ln be_tr, τ). Needs the
    physical time step ``request.step`` (Δt = 0: elastic probe, no flow). No temperature dependence (the F2 thermal
    part is not implemented). State: ``Fp`` (n, 3, 3), ``p`` (n,)."""

    name = "finite_perzyna_hencky"

    def __init__(self, K: float, G: float, yield_stress: float, hardening: float, tau0: float, sigma_ref: float,
                 m: float, local_tol: float = 1e-14, local_max_iter: int = 200) -> None:
        self.small = Perzyna(K, G, yield_stress, hardening, tau0, sigma_ref, m, local_tol, local_max_iter)
        self.K, self.G = self.small.K, self.small.G


class FiniteGTNHencky(_HenckyExponentialMap):
    """Finite-strain porous plasticity (ASM D2b slice; ``docs/foundations/prereg/ASM_D2b_finite_gtn.md``): Hencky
    elasticity, multiplicative F = Fe Fp with the exponential update Fp_{n+1} = Fe_tr⁻¹ exp(Δεp) F, and the return of
    :class:`toporlogy.core.porous_plasticity.GTN` (same parameters) in (½ ln be_tr, τ), the Kirchhoff
    stress taking the place of σ in Φ. The GTN increment Δεp = Δε_v 1/3 + Δε_q N is coaxial with εe_tr (N ∥ dev εe_tr
    by isotropy), so the reduction of the module notes holds; tr Δεp ≠ 0, so det Fp_{n+1} = det Fp_n exp(Δε_v) (plastic
    volume change of the voided aggregate, not det Fp = 1). The porosity follows the backward Euler growth of GTN in
    the log strain, 1 − f = (1 − f_n)/(1 + Δε_v), which differs from det Fp = (1 − f₀)/(1 − f) at first order in the
    step. Optional ``nucleation`` and ``coalescence`` are those of GTN (ASM D2d,
    ``docs/foundations/prereg/ASM_D2d_finite_gtn_nucleation_coalescence.md``): the nucleated porosity depends on
    ε̄ = ``p`` and f* enters Φ only, so the reduction is unchanged. State: ``Fp`` (n, 3, 3), ``p`` = ε̄ (n,),
    ``porosity`` (n,). Not provided: temperature, rate, regularisation; energy and dissipation only for H = 0 (as
    GTN)."""

    name = "finite_gtn_hencky"
    state_fields: tuple[str, ...] = ("Fp", "p", "porosity")
    extra_state: tuple[str, ...] = ("porosity",)

    def __init__(self, K: float, G: float, yield_stress: float, q1: float, q2: float, q3: float, porosity: float,
                 hardening: float = 0.0, local_tol: float = 1e-12, local_max_iter: int = 60,
                 nucleation: tuple[float, float, float] | None = None,
                 coalescence: tuple[float, float] | None = None) -> None:
        self.small = GTN(K, G, yield_stress, q1, q2, q3, porosity, hardening, local_tol, local_max_iter,
                         nucleation=nucleation, coalescence=coalescence)
        self.K, self.G = self.small.K, self.small.G


_IP2 = np.array([0, 1, 5])


def finite_history_evaluate(model: Any, kin: Kinematics, committed: dict[str, np.ndarray],
                            request: MaterialRequest) -> MaterialResponse:
    """The contract ``evaluate`` of a finite-strain history model with ``update(F, committed, request) ->
    FiniteHistoryUpdate`` (module notes): S = F⁻¹P and ℂ = dS/dE in Voigt form (engineering shear on the strain side),
    3-D or 2-D plane strain (F₃₃ = 1)."""
    if kin.measure != "finite":
        raise ValueError(f"{model.name} is a finite-strain model, got {kin.measure} kinematics")
    if kin.dim == 2 and kin.plane != "strain":
        raise ValueError(f"{model.name}: in 2-D plane strain only (plane stress needs a local condensation of the "
                         "history that is not implemented)")
    n, d = kin.n, kin.dim
    F = np.broadcast_to(_EYE, (n, 3, 3)).copy()
    F[:, :d, :d] += kin.grad
    u = model.update(F, committed, request)
    Finv = np.linalg.inv(F)
    S3 = Finv @ u.stress
    S3 = 0.5 * (S3 + np.swapaxes(S3, 1, 2))
    C6 = None
    if request.tangent:
        assert u.tangent is not None
        Ag = u.tangent - np.einsum("ik,nLJ->niJkL", _EYE, S3)
        C4 = np.einsum("nMi,nNk,niJkL->nMJNL", Finv, Finv, Ag)
        C4 = 0.5 * (C4 + np.swapaxes(C4, 1, 2))
        C4 = 0.5 * (C4 + np.swapaxes(C4, 3, 4))
        C6 = T.tensor_to_stiffness(C4)
    diag = {k: v for k, v in u.diagnostics.items() if np.ndim(v) == 1}
    if d == 2:
        diag["S_zz"] = S3[:, 2, 2].copy()
        S = np.stack([S3[:, 0, 0], S3[:, 1, 1], S3[:, 0, 1]], axis=1)
        C6 = None if C6 is None else C6[:, _IP2][:, :, _IP2]
    else:
        S = S3[:, [p[0] for p in T.VOIGT_3D], [p[1] for p in T.VOIGT_3D]]
    return MaterialResponse(S, C6, u.energy if request.energy else None, u.trial_state, u.dissipation, diag)
