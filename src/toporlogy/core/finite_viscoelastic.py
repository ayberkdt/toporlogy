"""Finite-strain viscoelasticity: an equilibrium hyperelastic energy plus Maxwell branches with Hencky energy and
multiplicative viscous flow (ASM H2; preregistration ``docs/foundations/prereg/ASM_H2_finite_maxwell.md``).

Model (as specified in the ASM package, file 03, H2; the sources R04, R19, R20 were NOT read in this session):
Ψ = Ψ_eq(C) + Σ_i ψ_i(Ee_i), F = Fe_i Fv_i, det Fv_i = 1; ψ_i = μ_i ‖dev Ee_i‖², Ee_i = ln Ue_i (deviatoric Hencky:
a branch carries no volumetric energy, so its isochoric flow never has to relax a volume change — volumetric
relaxation would need its own mechanism, not implemented); Mandel stress Me_i = 2μ_i dev Ee_i; associative
deviatoric flow Lv_i = Ḟv_i Fv_i⁻¹ = dev Me_i/(2η_i), η_i > 0 [Pa s], zero viscous spin; relaxation time
τ_i = η_i/μ_i. Exponential backward-Euler update Fv_{n+1} = exp(Δξ Nv) Fv_n, Nv = dev Me_{n+1}/(2η_i), with Δξ = Δt,
or the reduced time of an optional :class:`~toporlogy.core.viscoelastic.WLFShift` /
:class:`~toporlogy.core.viscoelastic.ArrheniusShift` (horizontal shift, fixed amplitudes).

Reduction (derived here, checked by the full-residual test). As in ASM F1 the branch Kirchhoff stress
τ_i = 2μ_i dev εe_i (εe = ½ ln be) is coaxial with the trial be_tr = F Cv_n⁻¹ Fᵀ, and the update gives
εe_{n+1} = εe_tr − (Δξ/(2η_i)) τ_{n+1} exactly, i.e. dev εe_{n+1} = dev εe_tr/(1 + Δξ/τ_i), tr εe_{n+1} = tr εe_tr;
then Fv_{n+1} = Fe_tr⁻¹ exp(Δεv) F with Δεv = εe_tr − εe_{n+1}. Under a deformation held fixed after a jump the branch
relaxes exactly as dev εe(t) = dev εe(0⁺) e^(−t/τ_i) (backward Euler: (1 + Δt/τ_i)^(−n)).

Stress P = (τ_eq + Σ τ_i) F⁻ᵀ, τ_eq = F S_eq Fᵀ from the equilibrium law's ``response(C, J)``. Tangent A = ∂P/∂F:
equilibrium part A_iJkL = δ_ik S_LJ + F_iM ℂ_MJNL F_kN; branch part as in ASM F1 with 𝔻_i = (2μ_i/(1 + Δξ/τ_i)) ℙ_dev
and the Fréchet derivative of the matrix logarithm. Stored energy ψ = ψ_eq + Σ μ_i ‖dev εe_i‖² per reference volume;
dissipation increment D = Σ (Δξ/(2η_i)) ‖τ_i‖² ≥ 0 (the backward-Euler value of Me:Lv over the step). Contract
``evaluate`` (S, ℂ = dS/dE) through :func:`toporlogy.core.finite_plasticity.finite_history_evaluate`; usable in
:class:`toporlogy.fem.mesh.history.HistoryProblem`. Not implemented: volumetric relaxation, thermoviscoelastic heat,
non-Hencky branch energies.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from toporlogy.core.constitutive import (InadmissibleState, Kinematics, MaterialRequest, MaterialResponse,
                                         require_step)
from toporlogy.core.finite_plasticity import FiniteHistoryUpdate, finite_history_evaluate, log_frechet_tensor
from toporlogy.core.spectral import spectral_function
from toporlogy.core.viscoelastic import ArrheniusShift, WLFShift

__all__ = ["FiniteMaxwellHencky"]

_EYE = np.eye(3)
_PDEV = (0.5 * (np.einsum("ik,jl->ijkl", _EYE, _EYE) + np.einsum("il,jk->ijkl", _EYE, _EYE))
         - np.einsum("ij,kl->ijkl", _EYE, _EYE) / 3.0)


def _dev(A: np.ndarray) -> np.ndarray:
    return A - (np.trace(A, axis1=-2, axis2=-1) / 3.0)[..., None, None] * _EYE


class FiniteMaxwellHencky:
    """Equilibrium hyperelastic law ``equilibrium`` (a physical finite-strain law with ``response(C, J, tangent)``,
    e.g. :class:`~toporlogy.core.hyperelastic.MooneyRivlin`) plus Maxwell branches with shear moduli ``mu`` [Pa] and
    viscosities ``eta`` [Pa s] (scalars or equal-length 1-D arrays), optional temperature ``shift``. State: ``Fv``
    (n, n_branches, 3, 3). Needs the physical time step (and the temperatures with a shift)."""

    name = "finite_maxwell_hencky"
    kinematics = "finite"
    conservative = False
    physical = True
    state_fields: tuple[str, ...] = ("Fv",)

    def __init__(self, equilibrium: Any, mu: Any, eta: Any, shift: WLFShift | ArrheniusShift | None = None) -> None:
        if not (callable(getattr(equilibrium, "response", None))
                and getattr(equilibrium, "kinematics", None) == "finite" and getattr(equilibrium, "physical", False)):
            raise ValueError("FiniteMaxwellHencky: the equilibrium law must be a physical finite-strain law with "
                             "response(C, J, tangent)")
        m = np.atleast_1d(np.asarray(mu, float)).reshape(-1)
        e = np.atleast_1d(np.asarray(eta, float)).reshape(-1)
        if m.shape != e.shape or len(m) == 0:
            raise ValueError("FiniteMaxwellHencky: mu and eta must have the same (non-zero) length")
        if not (np.all(np.isfinite(m)) and np.all(m > 0.0) and np.all(np.isfinite(e)) and np.all(e > 0.0)):
            raise ValueError("FiniteMaxwellHencky: branch moduli and viscosities must be finite and > 0")
        if shift is not None and not isinstance(shift, (WLFShift, ArrheniusShift)):
            raise ValueError("FiniteMaxwellHencky: shift must be a WLFShift, an ArrheniusShift or None")
        self.eq, self.mu, self.eta, self.shift = equilibrium, m, e, shift
        self.tau = e / m

    def initial_state(self, n: int) -> dict[str, np.ndarray]:
        return {"Fv": np.broadcast_to(_EYE, (n, len(self.mu), 3, 3)).copy()}

    def evaluate(self, kin: Kinematics, params: Any = None, committed: dict[str, np.ndarray] | None = None,
                 request: MaterialRequest | None = None) -> MaterialResponse:
        """Constitutive-contract form: S (Voigt), ℂ = dS/dE (Voigt), energy, trial state."""
        assert committed is not None, f"{self.name}: the committed state is required"
        return finite_history_evaluate(self, kin, committed, MaterialRequest() if request is None else request)

    def _dxi(self, request: MaterialRequest, n: int) -> np.ndarray:
        st = require_step(self, request, temperature=self.shift is not None)
        if self.shift is None:
            return np.full(n, float(st.dt))
        return np.array(np.broadcast_to(self.shift.reduced_time_increment(st.temperature_prev, st.temperature, st.dt),
                                        (n,)), float)

    def update(self, F: Any, committed: dict[str, np.ndarray], request: MaterialRequest | None = None
               ) -> FiniteHistoryUpdate:
        """P, A = ∂P/∂F, trial state, energy and dissipation increment at ``F`` (n, 3, 3) for the step
        ``request.step``; ``committed`` is not modified. Non-finite F, det F ≤ 0 or an inadmissible Fv →
        :class:`InadmissibleState`."""
        req = MaterialRequest(energy=True) if request is None else request
        F = np.asarray(F, float)
        if F.ndim != 3 or F.shape[1:] != (3, 3) or not np.all(np.isfinite(F)):
            raise InadmissibleState(f"{self.name}: F must be a finite (n, 3, 3) array")
        n, nb = len(F), len(self.mu)
        J = np.linalg.det(F)
        if not np.all(J > 0.0):
            raise InadmissibleState(f"{self.name}: det F <= 0")
        Fv_n = np.asarray(committed["Fv"], float).reshape(n, nb, 3, 3)
        if not (np.all(np.isfinite(Fv_n)) and np.all(np.linalg.det(Fv_n) > 0.0)):
            raise InadmissibleState(f"{self.name}: inadmissible committed state")
        dxi = self._dxi(req, n)
        Ft = np.swapaxes(F, 1, 2)
        C = Ft @ F
        S_eq, C4_eq, psi_eq, _ = self.eq.response(C, J, tangent=bool(req.tangent))
        tau_eq = F @ S_eq @ Ft
        Finv = np.linalg.inv(F)
        tau_br = np.zeros((n, 3, 3))
        dtau_br = np.zeros((n, 3, 3, 3, 3)) if req.tangent else None
        energy = np.array(psi_eq, float).copy()
        diss = np.zeros(n)
        Fv_new = np.empty_like(Fv_n)
        relax = np.zeros(n)
        for i in range(nb):
            Fvi = Fv_n[:, i]
            Fvi_inv = np.linalg.inv(Fvi)
            Fe_tr = F @ Fvi_inv
            be = Fe_tr @ np.swapaxes(Fe_tr, 1, 2)
            be = 0.5 * (be + np.swapaxes(be, 1, 2))
            eps_tr = 0.5 * spectral_function(be, "log")
            fac = 1.0 / (1.0 + dxi / self.tau[i])                       # (n,)
            de_tr = _dev(eps_tr)
            dev_e = fac[:, None, None] * de_tr
            tau_i = 2.0 * self.mu[i] * dev_e
            deps_v = (1.0 - fac)[:, None, None] * de_tr                # Δεv (deviatoric, coaxial with be_tr)
            Fv_i_new = np.linalg.solve(Fe_tr, spectral_function(0.5 * (deps_v + np.swapaxes(deps_v, 1, 2)), "exp")
                                       @ F)
            still = dxi == 0.0
            Fv_i_new[still] = Fvi[still]                               # instantaneous probe: state unchanged (bitwise)
            Fv_new[:, i] = Fv_i_new
            tau_br += tau_i
            energy += self.mu[i] * np.einsum("nij,nij->n", dev_e, dev_e)
            diss += dxi / (2.0 * self.eta[i]) * np.einsum("nij,nij->n", tau_i, tau_i)
            relax = np.maximum(relax, 1.0 - fac)
            if dtau_br is not None:
                D4 = (2.0 * self.mu[i] * fac)[:, None, None, None, None] * _PDEV
                Gm = np.einsum("nijkl,nklmq->nijmq", D4, log_frechet_tensor(be))
                Y = np.linalg.solve(Fvi, np.swapaxes(Fvi_inv, 1, 2)) @ Ft     # Cv⁻¹ Fᵀ
                dtau_br += np.einsum("nijaq,nbq->nijab", Gm, Y)
        tau = tau_eq + tau_br
        P = tau @ np.swapaxes(Finv, 1, 2)
        A = None
        if req.tangent:
            assert C4_eq is not None and dtau_br is not None
            A = (np.einsum("ik,nLJ->niJkL", _EYE, S_eq) + np.einsum("niM,nMJNL,nkN->niJkL", F, C4_eq, F)
                 + np.einsum("nikab,nJk->niJab", dtau_br, Finv)
                 - np.einsum("nik,nbk,nJa->niJab", tau_br, Finv, Finv))
        diag = {"kirchhoff": tau, "kirchhoff_branches": tau_br, "cauchy": tau / J[:, None, None],
                "reduced_time_increment": dxi, "relaxed_fraction": relax,
                "det_Fv_minus_1": np.abs(np.linalg.det(Fv_new) - 1.0).max(axis=1)}
        return FiniteHistoryUpdate(P, A, {"Fv": Fv_new}, diag, energy if req.energy else None, diss)
