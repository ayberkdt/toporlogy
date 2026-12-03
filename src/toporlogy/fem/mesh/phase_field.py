"""Variational phase-field fracture on the general mesh: displacement and damage fields, staggered alternating
minimisation with a bound-constrained damage solve (ASM P1; preregistration
``docs/foundations/prereg/ASM_P1_phase_field.md``; material-point part in :mod:`toporlogy.core.phase_field`).

Energy (small strain, quasi-static, isothermal; sources R14–R16 NOT read, model as specified in the ASM package)

    Π(u, d) = Σ_q w_q [g(d) ψ⁺(ε) + ψ⁻(ε) + (Gc/c_w)(w(d)/ℓ + ℓ |∇d|²)] − f_extᵀ u,

with u and d interpolated by the same nodal shape functions (independent fields: dim DOFs per node for u, one for d),
plane strain (ε₃₃ = 0) in 2-D, 3-D otherwise. Residuals and tangent blocks are the exact derivatives of Π:

    r_u = Σ Bᵀ (g σ⁺ + σ⁻) dV − f_ext,     r_d = Σ [N (g′ψ⁺ + (Gc/(c_w ℓ)) w′) + (2 Gc ℓ/c_w) ∇N·∇d] dV,
    K_uu = Σ Bᵀ (g D⁺ + D⁻) B dV,  K_ud = Σ Bᵀ g′ σ⁺ N dV,
    K_dd = Σ [N Nᵀ (g″ψ⁺ + (Gc/(c_w ℓ)) w″) + (2 Gc ℓ/c_w) ∇N ∇Nᵀ] dV.

Solve (one load step, :meth:`PhaseFieldProblem.step`): alternate (a) minimise Π over u at fixed d (Π is convex in u
for fixed d: Newton with the K_uu tangent and an energy backtracking line search) and (b) minimise Π over d at fixed
u subject to lower ≤ d ≤ 1 (for fixed u Π is a convex quadratic in d: projected Newton with ε-active sets and a
projected Armijo search, Bertsekas' method; the bound is a variational inequality, not a clipping of an
unconstrained solve). Irreversibility: lower = the committed damage of the previous step (``irreversible=True``) or 0
(``irreversible=False``, a negative control). Natural damage boundary condition ∇d·n = 0 unless damage values are
prescribed (e.g. d = 1 on a crack). The step is converged when, after a damage solve, the displacement residual at
the new damage is below ``tol`` times the force scale; each damage solve ends with the KKT residual below ``tol``
times Gc/ℓ times the largest nodal volume. Alternating minimisation does not increase Π at fixed load (each
half-step is a minimisation); the energies after every half-step are returned. A failed step raises
:class:`toporlogy.fem.mesh.history.StepRejected` and leaves u, d and the committed damage unchanged.

Not implemented: the history-field operator split H = max ψ⁺ (an alternative, not an exact minimisation), monolithic
Newton, adaptive load stepping, path following, plane stress.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from toporlogy.core.phase_field import crack_density, degradation, split_energy
from toporlogy.fem.mesh import kernels as kn
from toporlogy.fem.mesh.assembly import Pattern, assemble_vector
from toporlogy.fem.mesh.history import StepRejected
from toporlogy.fem.mesh.linear import Factorization
from toporlogy.fem.mesh.mesh import Mesh
from toporlogy.fem.mesh.quadrature import rule

__all__ = ["PhaseFieldProblem", "PhaseFieldStep"]

_PAIRS2 = ((0, 0), (1, 1), (0, 1))
_PAIRS3 = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


@dataclass
class PhaseFieldStep:
    """Converged state of one load step: u, d, reactions r_u (full vector; nonzero on prescribed DOFs), energies,
    staggered iterations, Π after every half-step, final KKT residual of the damage solve and displacement residual
    (both relative)."""

    u: np.ndarray
    d: np.ndarray
    reactions: np.ndarray
    elastic: float
    fracture: float
    total: float
    n_stagger: int
    energy_history: list[float]
    kkt: float
    residual_u: float


def _positive(x: Any, what: str) -> float:
    v = float(x)
    if not (np.isfinite(v) and v > 0.0):
        raise ValueError(f"PhaseFieldProblem: {what} must be finite and > 0, got {x!r}")
    return v


class PhaseFieldProblem:
    """Brittle small-strain phase-field fracture on ``mesh`` (module notes). E [Pa], ν, Gc [J/m²], ℓ [m];
    ``model`` "AT1" | "AT2"; ``split`` "spectral" | "none"; residual stiffness 0 < k < 1."""

    def __init__(self, mesh: Mesh, E: float, nu: float, Gc: float, ell: float, model: str = "AT2",
                 split: str = "spectral", k: float = 1e-9, irreversible: bool = True, thickness: float = 1.0,
                 degree: int | None = None) -> None:
        E = _positive(E, "E")
        nu = float(nu)
        if not (-1.0 < nu < 0.5):
            raise ValueError(f"PhaseFieldProblem: nu must be in (-1, 0.5), got {nu!r}")
        self.Gc, self.ell = _positive(Gc, "Gc"), _positive(ell, "ell")
        self.k = float(k)
        if not (0.0 < self.k < 1.0):
            raise ValueError(f"PhaseFieldProblem: residual stiffness k must be in (0, 1), got {k!r}")
        if split not in ("spectral", "none"):
            raise ValueError(f"PhaseFieldProblem: split must be 'spectral' or 'none', got {split!r}")
        if mesh.dim == 3 and thickness != 1.0:
            raise ValueError("thickness applies to 2-D meshes only")
        self.cd = crack_density(model)
        self.split, self.irreversible = split, bool(irreversible)
        self.lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        self.mu = E / (2 * (1 + nu))
        self.mesh = mesh
        self.dim = int(mesh.dim)
        self.k_v = 3 if self.dim == 2 else 6
        self.pairs = _PAIRS2 if self.dim == 2 else _PAIRS3
        deg = kn.default_degree(mesh.ref, mesh.cell_points()) if degree is None else int(degree)
        self.geom = kn.geometry(mesh.ref, mesh.cell_points(), rule(mesh.ref.cell, deg))
        self.B = kn.strain_matrix(self.geom.dNdx)                      # (ne, nq, k, nloc·dim)
        self.N = self.geom.N                                            # (nq, nloc)
        self.G = self.geom.dNdx                                         # (ne, nq, nloc, dim)
        self.dV = self.geom.dV * (float(thickness) if self.dim == 2 else 1.0)
        self.ne, self.nq = self.dV.shape
        self.udofs = mesh.cell_dofs(self.dim)
        self.ddofs = np.asarray(mesh.cells, np.int64)
        self.nu_dof, self.nd = mesh.n_nodes * self.dim, mesh.n_nodes
        self.pat_uu = Pattern(self.udofs, (self.nu_dof, self.nu_dof))
        self.pat_dd = Pattern(self.ddofs, (self.nd, self.nd))
        self.pat_ud = Pattern(self.udofs, (self.nu_dof, self.nd), cols=self.ddofs)
        vol = assemble_vector(self.nd, self.ddofs, np.einsum("qn,eq->en", self.N, self.dV))
        self.d_scale = self.Gc / self.ell * float(vol.max())           # scale of the damage residual
        self.u = np.zeros(self.nu_dof)
        self.d = np.zeros(self.nd)
        self.d_committed = np.zeros(self.nd)

    # ------------------------------------------------------------------ point fields
    def strains(self, u: np.ndarray) -> np.ndarray:
        """Small strains (ne·nq, 3, 3) (plane strain embeds ε₃₃ = 0)."""
        ev = np.einsum("eqkj,ej->eqk", self.B, np.asarray(u, float)[self.udofs]).reshape(-1, self.k_v)
        eps = np.zeros((len(ev), 3, 3))
        for v, (i, j) in enumerate(self.pairs):
            if i == j:
                eps[:, i, i] = ev[:, v]
            else:
                eps[:, i, j] = eps[:, j, i] = 0.5 * ev[:, v]
        return eps

    def _fields(self, u: np.ndarray, d: np.ndarray, tangent: bool) -> dict[str, Any]:
        sp_ = split_energy(self.strains(u), self.lam, self.mu, self.split, tangent=tangent)
        de = np.asarray(d, float)[self.ddofs]                             # (ne, nloc)
        dq = (de @ self.N.T).reshape(-1)                                  # (ne·nq,)
        gd = np.einsum("eqnj,en->eqj", self.G, de).reshape(-1, self.dim)  # ∇d
        g, g1, g2 = degradation(dq, self.k)
        w, w1, w2 = self.cd.w(dq)
        return {"sp": sp_, "dq": dq, "gd": gd, "g": g, "g1": g1, "g2": g2, "w": w, "w1": w1, "w2": w2}

    def stress(self, u: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Point stresses σ = g(d) σ⁺ + σ⁻ (ne·nq, 3, 3)."""
        f = self._fields(u, d, tangent=False)
        return f["g"][:, None, None] * f["sp"].sig_plus + f["sp"].sig_minus

    def point_damage(self, d: np.ndarray) -> np.ndarray:
        """Damage at the quadrature points (ne·nq,)."""
        return (np.asarray(d, float)[self.ddofs] @ self.N.T).reshape(-1)

    def _voigt(self, s: np.ndarray) -> np.ndarray:
        return np.stack([s[:, i, j] for i, j in self.pairs], axis=1)

    def _voigt4(self, D: np.ndarray) -> np.ndarray:
        return np.stack([np.stack([D[:, i, j, k, m] for k, m in self.pairs], axis=1) for i, j in self.pairs], axis=1)

    # ------------------------------------------------------------------ energy, residuals, tangents
    def energy(self, u: np.ndarray, d: np.ndarray, f_ext: np.ndarray | None = None) -> dict[str, float]:
        """Elastic Σ w (gψ⁺ + ψ⁻), fracture Σ w (Gc/c_w)(w(d)/ℓ + ℓ|∇d|²), external work f·u and total Π."""
        f = self._fields(u, d, tangent=False)
        dv = self.dV.reshape(-1)
        el = float(np.sum(dv * (f["g"] * f["sp"].psi_plus + f["sp"].psi_minus)))
        fr = float(np.sum(dv * (self.Gc / self.cd.c_w) * (f["w"] / self.ell
                                                          + self.ell * np.sum(f["gd"] ** 2, axis=1))))
        wext = 0.0 if f_ext is None else float(np.dot(f_ext, u))
        return {"elastic": el, "fracture": fr, "external": wext, "total": el + fr - wext}

    def residual(self, u: np.ndarray, d: np.ndarray, f_ext: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
        """(r_u, r_d) = (∂Π/∂u, ∂Π/∂d) as full nodal vectors."""
        f = self._fields(u, d, tangent=False)
        return self._ru(f, f_ext), self._rd(f)

    def _ru(self, f: dict[str, Any], f_ext: np.ndarray | None) -> np.ndarray:
        sig = f["g"][:, None, None] * f["sp"].sig_plus + f["sp"].sig_minus
        sv = self._voigt(sig).reshape(self.ne, self.nq, self.k_v)
        fe = np.einsum("eqkj,eqk,eq->ej", self.B, sv, self.dV)
        r = assemble_vector(self.nu_dof, self.udofs, fe)
        return r if f_ext is None else r - f_ext

    def _rd(self, f: dict[str, Any]) -> np.ndarray:
        c = self.Gc / self.cd.c_w
        src = (f["g1"] * f["sp"].psi_plus + c / self.ell * f["w1"]).reshape(self.ne, self.nq)
        flux = (2.0 * c * self.ell * f["gd"]).reshape(self.ne, self.nq, self.dim)
        fe = np.einsum("qn,eq,eq->en", self.N, src, self.dV) + np.einsum("eqnj,eqj,eq->en", self.G, flux, self.dV)
        return assemble_vector(self.nd, self.ddofs, fe)

    def tangent(self, u: np.ndarray, d: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
        """(K_uu, K_ud, K_dd) = second derivatives of Π (module notes)."""
        f = self._fields(u, d, tangent=True)
        return self._kuu(f), self._kud(f), self._kdd(f)

    def _kuu(self, f: dict[str, Any]) -> sp.csr_matrix:
        sp_ = f["sp"]
        D = f["g"][:, None, None, None, None] * sp_.D_plus + sp_.D_minus
        Dv = self._voigt4(D).reshape(self.ne, self.nq, self.k_v, self.k_v)
        Ke = np.einsum("eqki,eqkl,eqlj,eq->eij", self.B, Dv, self.B, self.dV)
        return self.pat_uu.assemble(Ke)

    def _kud(self, f: dict[str, Any]) -> sp.csr_matrix:
        sv = self._voigt(f["g1"][:, None, None] * f["sp"].sig_plus).reshape(self.ne, self.nq, self.k_v)
        Ke = np.einsum("eqki,eqk,qn,eq->ein", self.B, sv, self.N, self.dV)
        return self.pat_ud.assemble(Ke)

    def _kdd(self, f: dict[str, Any]) -> sp.csr_matrix:
        c = self.Gc / self.cd.c_w
        m = (f["g2"] * f["sp"].psi_plus + c / self.ell * f["w2"]).reshape(self.ne, self.nq)
        Ke = (np.einsum("qn,qm,eq,eq->enm", self.N, self.N, m, self.dV)
              + 2.0 * c * self.ell * np.einsum("eqnj,eqmj,eq->enm", self.G, self.G, self.dV))
        return self.pat_dd.assemble(Ke)

    # ------------------------------------------------------------------ sub-solves
    def solve_u(self, d: np.ndarray, u0: np.ndarray, prescribed: tuple[np.ndarray, np.ndarray] | None = None,
                f_ext: np.ndarray | None = None, tol: float = 1e-10, max_iter: int = 50) -> tuple[np.ndarray, float]:
        """Minimise Π over u at fixed d from ``u0`` with the prescribed displacements; returns (u, relative
        residual on the free DOFs). Raises :class:`StepRejected` when Newton does not converge."""
        u = np.array(u0, float)
        fixed = np.zeros(self.nu_dof, bool)
        if prescribed is not None:
            dofs, vals = np.asarray(prescribed[0], np.int64), np.asarray(prescribed[1], float)
            u[dofs] = vals
            fixed[dofs] = True
        free = np.flatnonzero(~fixed)
        scale = 0.0 if f_ext is None else float(np.abs(f_ext).max())
        for _ in range(max_iter + 1):
            f = self._fields(u, d, tangent=True)
            r = self._ru(f, f_ext)
            fint = r if f_ext is None else r + f_ext
            scale = max(scale, float(np.abs(fint).max()))
            rmax = float(np.abs(r[free]).max()) if len(free) else 0.0
            if rmax <= tol * scale or rmax == 0.0:
                return u, (rmax / scale if scale > 0 else 0.0)
            K = self._kuu(f)
            du = Factorization(K[free][:, free], "spd").solve(-r[free])
            e0 = self.energy(u, d, f_ext)["total"]
            slope = float(np.dot(r[free], du))
            alpha = 1.0
            for _ls in range(40):
                ut = u.copy()
                ut[free] += alpha * du
                if self.energy(ut, d, f_ext)["total"] <= e0 + 1e-4 * alpha * slope + 1e-14 * abs(e0):
                    break
                alpha *= 0.5
            else:
                raise StepRejected("PhaseFieldProblem.solve_u: line search failed")
            u = ut
        raise StepRejected(f"PhaseFieldProblem.solve_u: no convergence in {max_iter} iterations")

    def kkt_residual(self, r_d: np.ndarray, d: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                     free: np.ndarray) -> float:
        """max |projected gradient| over the non-prescribed damage DOFs, relative to Gc/ℓ · max nodal volume:
        r_d at interior points, min(r_d, 0) at the lower bound, max(r_d, 0) at the upper bound."""
        pg = r_d.copy()
        at_lo, at_hi = d <= lower, d >= upper
        pg[at_lo] = np.minimum(r_d[at_lo], 0.0)
        pg[at_hi] = np.maximum(r_d[at_hi], 0.0)
        return float(np.abs(pg[free]).max()) / self.d_scale if len(free) else 0.0

    def solve_d(self, u: np.ndarray, d0: np.ndarray, lower: np.ndarray, upper: np.ndarray | float = 1.0,
                prescribed: tuple[np.ndarray, np.ndarray] | None = None, tol: float = 1e-10,
                max_iter: int = 100) -> tuple[np.ndarray, float, int]:
        """Minimise Π over d at fixed u subject to lower ≤ d ≤ upper (projected Newton, module notes); returns
        (d, KKT residual, iterations). Raises :class:`StepRejected` without convergence."""
        lo = np.asarray(lower, float).copy()
        hi = np.broadcast_to(np.asarray(upper, float), lo.shape).copy()
        fixed = np.zeros(self.nd, bool)
        d = np.clip(np.asarray(d0, float), lo, hi)
        if prescribed is not None:
            dofs, vals = np.asarray(prescribed[0], np.int64), np.asarray(prescribed[1], float)
            if np.any(vals < lo[dofs]) or np.any(vals > hi[dofs]):
                raise ValueError("PhaseFieldProblem.solve_d: prescribed damage outside [lower, upper]")
            d[dofs] = vals
            fixed[dofs] = True
        nfree = np.flatnonzero(~fixed)
        for it in range(max_iter + 1):
            f = self._fields(u, d, tangent=False)
            r = self._rd(f)
            kkt = self.kkt_residual(r, d, lo, hi, nfree)
            if kkt <= tol:
                return d, kkt, it
            H = self._kdd(f)
            diag = H.diagonal()
            proj = np.clip(d - r / diag, lo, hi)
            wk = float(np.abs(proj - d)[nfree].max())
            eps_act = min(1e-3, wk)
            act = (~fixed) & (((d <= lo + eps_act) & (r > 0.0)) | ((d >= hi - eps_act) & (r < 0.0)))
            fr = np.flatnonzero((~fixed) & ~act)
            p = np.zeros(self.nd)
            ia = np.flatnonzero(act)
            p[ia] = -r[ia] / diag[ia]
            if len(fr):
                p[fr] = Factorization(H[fr][:, fr], "spd").solve(-r[fr])
            e0 = self.energy(u, d)["total"]
            alpha = 1.0
            for _ls in range(40):
                dt = np.clip(d + alpha * p, lo, hi)
                dt[fixed] = d[fixed]
                if self.energy(u, dt)["total"] <= e0 + 1e-4 * float(np.dot(r, dt - d)) + 1e-14 * abs(e0):
                    break
                alpha *= 0.5
            else:
                raise StepRejected("PhaseFieldProblem.solve_d: projected line search failed")
            d = dt
        raise StepRejected(f"PhaseFieldProblem.solve_d: no convergence in {max_iter} iterations")

    # ------------------------------------------------------------------ load step
    def step(self, prescribed: tuple[np.ndarray, np.ndarray] | None = None,
             prescribed_d: tuple[np.ndarray, np.ndarray] | None = None, f_ext: np.ndarray | None = None,
             tol: float = 1e-9, max_stagger: int = 500, max_iter: int = 50) -> PhaseFieldStep:
        """One load step by alternating minimisation (module notes); commits u, d and the damage lower bound on
        success, leaves them unchanged and raises :class:`StepRejected` otherwise."""
        lower = self.d_committed.copy() if self.irreversible else np.zeros(self.nd)
        u, d = self.u.copy(), self.d.copy()
        hist: list[float] = []
        for it in range(1, max_stagger + 1):
            u, _ = self.solve_u(d, u, prescribed, f_ext, tol=tol, max_iter=max_iter)
            hist.append(self.energy(u, d, f_ext)["total"])
            d, kkt, _ = self.solve_d(u, d, lower, 1.0, prescribed_d, tol=tol, max_iter=max_iter * 2)
            en = self.energy(u, d, f_ext)
            hist.append(en["total"])
            f = self._fields(u, d, tangent=False)
            r = self._ru(f, f_ext)
            fint = r if f_ext is None else r + f_ext
            fixed = np.zeros(self.nu_dof, bool)
            if prescribed is not None:
                fixed[np.asarray(prescribed[0], np.int64)] = True
            scale = max(float(np.abs(fint).max()), 0.0 if f_ext is None else float(np.abs(f_ext).max()))
            rmax = float(np.abs(r[~fixed]).max()) if np.any(~fixed) else 0.0
            if rmax <= tol * scale or rmax == 0.0:
                self.u, self.d = u, d
                self.d_committed = d.copy()
                return PhaseFieldStep(u.copy(), d.copy(), fint * fixed, en["elastic"], en["fracture"], en["total"],
                                      it, hist, kkt, rmax / scale if scale > 0 else 0.0)
        raise StepRejected(f"PhaseFieldProblem.step: staggered iterations did not converge in {max_stagger}")
