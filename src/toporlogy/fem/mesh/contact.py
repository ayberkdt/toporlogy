"""Frictionless node-to-node contact on a flat interface, small displacement, linear elastic bulk (ASM Z13 slice;
preregistration ``docs/foundations/prereg/ASM_Z13_contact.md``).

Pairs. A :class:`toporlogy.fem.mesh.interface.SplitMesh` gives paired faces on a plane, with coincident minus and plus
nodes. :func:`node_pairs` reduces them to unique node pairs (minus node i, plus node i) with the common unit normal n,
from the minus side into the plus side, and a tributary measure w_i = Σ_faces ∫ N_i dA (× thickness in 2-D). A
uniform pressure p across the interface then gives the nodal contact force λ_i = p w_i exactly, so λ_i / w_i is the
nodal pressure. It refuses a curved interface (normals differ), non-coincident pairs and degenerate measures.

Gap and conditions. The gap is g = G u + g₀, with (G u)_i = n · (u⁺_i − u⁻_i) and g₀ the initial gap (0 for a split
mesh). λ_i ≥ 0 is the compressive contact force: +λ_i n acts on the plus node and −λ_i n on the minus node. The
discrete Signorini conditions are

    K u − f − Gᵀλ = 0,   g ≥ 0,   λ ≥ 0,   λ_i g_i = 0.

Solver (:func:`solve_contact`). Primal–dual active set: start with every pair active; solve the saddle-point system
[[K_ff, c G_A,fᵀ], [c G_A,f, 0]] (Dirichlet DOFs eliminated; constraint rows and multipliers scaled by c so that both
blocks have the stiffness scale, ASM Z13 run 1 defect: unscaled rows left closed gaps of 2.4e-5 max|u| on Q9) with
g_A = 0 and λ = 0 on the inactive pairs; then set
A ← {i : λ_i − c g_i > 0} with c = max diag K_ff. It stops when A repeats. For a linear elastic bulk this is a
semismooth Newton method on the complementarity function and terminates in finitely many steps in exact arithmetic
(no convergence proof is claimed here). It raises :class:`ContactNotConverged` after ``max_iter`` solves, or when a
saddle system is singular (a body without support in the current active set). No penalty is used, so g_A = 0 to
roundoff.

Coulomb friction, 2-D (ASM Z13b; ``docs/foundations/prereg/ASM_Z13b_friction.md``). Tangent t = (n_y, −n_x), slip
s_i = t · (u⁺_i − u⁻_i) (operator :func:`tangent_operator`), friction force λ_t: the force on the plus node is
+λ_n n − λ_t t and the opposite on the minus node. One quasi-static step from the converged u_prev (backward Euler in
the slip increment Δs = s − s_prev) satisfies, besides the Signorini conditions, |λ_t| ≤ μ λ_n; Δs = 0 where
|λ_t| < μ λ_n (stick); λ_t = μ λ_n sign(Δs) where Δs ≠ 0 (slip), so λ_t Δs ≥ 0 and the step dissipation Σ λ_t Δs ≥ 0.
:func:`solve_friction` uses the primal–dual active set with stick/slip sets (written here from the general idea of
semismooth Newton methods for frictional contact, no source read in this session): each pair is OPEN (λ = 0), STICK
(g = 0, Δs = 0) or SLIP± (g = 0, λ_t = ±μ λ_n); with the signs fixed every iteration is one linear saddle solve,
non-symmetric through the slip columns (general LU), constraint rows and multipliers scaled by c = max diag K_ff as
above. Update with z = λ_t + c_u Δs and the bound μ(λ_n − c_u g): open if λ_n − c_u g ≤ 0, else stick if |z| ≤ bound,
else slip with the sign of z; it stops when the sets repeat. A fixed point satisfies the step conditions for any
c_u > 0, so on a cycle the iteration restarts from all-stick with c_u reduced tenfold (c_u = c first; at most three
restarts; ASM Z13b run 1 defect: with c_u = c the sets cycled on the first unloading step of the shear-lag strip, at
the loaded end where a pair lifts off); it raises :class:`ContactNotConverged` on a fourth cycle, after ``max_iter``
solves in total or on a singular system. No convergence proof is claimed (Coulomb friction is not a convex
problem). 2-D only; μ = 0 reduces to the frictionless problem.

Not provided: 3-D friction, regularised or velocity-dependent friction, mortar or node-to-segment discretisation,
non-matching meshes, finite sliding, self-contact, nonlinear bulk, and contact combined with the cohesive interface of
ASM Z2 (the cohesive law has its own penalty closure).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from toporlogy.fem.mesh import kernels as kn
from toporlogy.fem.mesh.interface import SplitMesh
from toporlogy.fem.mesh.linear import Factorization
from toporlogy.fem.mesh.problem import Dirichlet, ElasticProblem

__all__ = ["OPEN", "SLIP_NEG", "SLIP_POS", "STICK", "ContactNotConverged", "ContactResult", "FrictionResult",
           "NodePairs", "gap_operator", "node_pairs", "solve_contact", "solve_friction", "tangent_operator"]


class ContactNotConverged(RuntimeError):
    """The active-set iteration did not repeat its active set within ``max_iter`` solves, or a saddle system was
    singular."""


@dataclass(frozen=True)
class NodePairs:
    """Unique node pairs (m,) ``minus`` and ``plus``, unit ``normal`` (dim,) from minus into plus, tributary measure
    ``weight`` (m,) [m² in 3-D, m² per thickness in 2-D]."""

    minus: np.ndarray
    plus: np.ndarray
    normal: np.ndarray
    weight: np.ndarray


def node_pairs(split: SplitMesh, thickness: float = 1.0, tol: float = 1e-9) -> NodePairs:
    """Unique node pairs of a split mesh with the common normal and tributary measure (module notes)."""
    mesh = split.mesh
    mf = np.asarray(split.minus_faces, np.int64)
    pf = np.asarray(split.plus_faces, np.int64)
    P = mesh.points
    L = float(np.ptp(P, axis=0).max())
    if np.abs(P[mf] - P[pf]).max() > tol * L:
        raise ValueError("node_pairs: paired nodes do not coincide")
    fref = kn.facet_reference(mesh.ref)
    fg = kn.facet_geometry(fref, P[mf], np.asarray(split.minus_centroids, float), 2 * fref.degree)
    n = fg.normal.reshape(-1, mesh.dim)
    if np.abs(n - n[0]).max() > tol:
        raise ValueError("node_pairs: the interface is not flat (normals differ)")
    t = thickness if mesh.dim == 2 else 1.0
    wf = np.einsum("qa,fq->fa", fg.N, fg.dS) * t
    minus, first = np.unique(mf.ravel(), return_index=True)
    plus = pf.ravel()[first]
    for a, b in zip(mf.ravel(), pf.ravel(), strict=True):
        if plus[np.searchsorted(minus, a)] != b:
            raise ValueError("node_pairs: a minus node is paired with two plus nodes")
    w = np.zeros(len(minus))
    np.add.at(w, np.searchsorted(minus, mf.ravel()), wf.ravel())
    if not np.all(w > 0.0):
        raise ValueError("node_pairs: a node has a non-positive tributary measure (element faces with negative "
                         "consistent weights are not supported)")
    return NodePairs(minus, plus, n[0].copy(), w)


def gap_operator(pairs: NodePairs, ndof: int, ncomp: int) -> sp.csr_matrix:
    """G (m, ndof) with (G u)_i = n · (u⁺_i − u⁻_i)."""
    m = len(pairs.minus)
    rows = np.repeat(np.arange(m), 2 * ncomp)
    cols = np.concatenate([np.column_stack([ncomp * pairs.plus + c, ncomp * pairs.minus + c]) for c in range(ncomp)],
                          axis=1).ravel()
    vals = np.concatenate([np.column_stack([np.full(m, pairs.normal[c]), np.full(m, -pairs.normal[c])])
                           for c in range(ncomp)], axis=1).ravel()
    return sp.csr_matrix((vals, (rows, cols)), shape=(m, ndof))


@dataclass(frozen=True)
class ContactResult:
    """Displacement u (ndof,), contact force λ (m,) [N, or N per thickness in 2-D], gap g (m,), active set (m,),
    number of saddle solves, reactions K u − f − Gᵀλ (ndof,) (non-zero only at constrained DOFs, to roundoff)."""

    u: np.ndarray
    force: np.ndarray
    gap: np.ndarray
    active: np.ndarray
    iterations: int
    reactions: np.ndarray


def solve_contact(problem: ElasticProblem, f: np.ndarray, bc: Dirichlet, pairs: NodePairs,
                  gap0: np.ndarray | None = None, max_iter: int = 50) -> ContactResult:
    """Frictionless contact by the primal–dual active-set method (module notes)."""
    m = len(pairs.minus)
    g0 = np.zeros(m) if gap0 is None else np.asarray(gap0, float)
    if g0.shape != (m,):
        raise ValueError(f"solve_contact: gap0 must have shape ({m},), got {g0.shape}")
    F = np.asarray(f, float)
    if F.shape != (problem.ndof,):
        raise ValueError(f"solve_contact: one load case of {problem.ndof} entries required")
    if bc.n_cases != 1:
        raise ValueError("solve_contact: one Dirichlet case required")
    if max_iter < 1:
        raise ValueError("solve_contact: max_iter must be >= 1")
    c_dofs = bc.dofs
    free = np.setdiff1d(problem.active, c_dofs)
    K = problem.K
    G = gap_operator(pairs, problem.ndof, problem.ncomp)
    Uc = bc.values[:, 0]
    Kff = K[free][:, free]
    rhs = F[free] - K[free][:, c_dofs] @ Uc
    Gf = G[:, free]
    gc = G[:, c_dofs] @ Uc + g0
    cpar = float(Kff.diagonal().max())
    active = np.ones(m, bool)
    seen: list[bytes] = []
    for it in range(1, max_iter + 1):
        ia = np.flatnonzero(active)
        GA = Gf[ia]
        A = sp.bmat([[Kff, cpar * GA.T], [cpar * GA, None]], format="csr") if len(ia) else Kff
        b = np.concatenate([rhs, -cpar * gc[ia]])
        try:
            x = Factorization(A, "symmetric_indefinite").solve(b)
        except RuntimeError as e:
            raise ContactNotConverged(f"solve_contact: singular saddle system at solve {it} ({e})") from None
        if not np.all(np.isfinite(x)):
            raise ContactNotConverged(f"solve_contact: non-finite solution at solve {it}")
        lam = np.zeros(m)
        lam[ia] = -cpar * x[len(free):]
        u = np.zeros(problem.ndof)
        u[c_dofs] = Uc
        u[free] = x[:len(free)]
        g = G @ u + g0
        new = lam - cpar * g > 0.0
        seen.append(active.tobytes())
        if np.array_equal(new, active):
            R = K @ u - F - G.T @ lam
            R[free] = 0.0
            return ContactResult(u, lam, g, active.copy(), it, R)
        if new.tobytes() in seen:
            raise ContactNotConverged(f"solve_contact: the active set cycles (solve {it})")
        active = new
    raise ContactNotConverged(f"solve_contact: no fixed active set after {max_iter} solves")


# --------------------------------------------------------------------------------------------- Coulomb friction (2-D)
OPEN, STICK, SLIP_POS, SLIP_NEG = 0, 1, 2, 3


@dataclass(frozen=True)
class FrictionResult:
    """One frictional step (module notes): displacement u (ndof,), normal force λ_n (m,) ≥ 0, friction force λ_t (m,)
    (the force on the plus node is +λ_n n − λ_t t, |λ_t| ≤ μ λ_n, λ_t Δs ≥ 0), gap g (m,), slip increment
    Δs = t · Δ(u⁺ − u⁻) (m,), status (m,) (OPEN, STICK, SLIP_POS, SLIP_NEG), number of saddle solves, reactions
    (ndof,), step dissipation Σ λ_t Δs (backward Euler)."""

    u: np.ndarray
    normal: np.ndarray
    friction: np.ndarray
    gap: np.ndarray
    slip: np.ndarray
    status: np.ndarray
    iterations: int
    reactions: np.ndarray
    dissipation: float


def tangent_operator(pairs: NodePairs, ndof: int) -> sp.csr_matrix:
    """2-D: T (m, ndof) with (T u)_i = t · (u⁺_i − u⁻_i), t = (n_y, −n_x)."""
    if len(pairs.normal) != 2:
        raise ValueError("tangent_operator: 2-D pairs only")
    t = np.array([pairs.normal[1], -pairs.normal[0]])
    return gap_operator(NodePairs(pairs.minus, pairs.plus, t, pairs.weight), ndof, 2)


def solve_friction(problem: ElasticProblem, f: np.ndarray, bc: Dirichlet, pairs: NodePairs, mu: float,
                   u_prev: np.ndarray | None = None, gap0: np.ndarray | None = None,
                   max_iter: int = 60) -> FrictionResult:
    """One quasi-static step with Coulomb friction (coefficient ``mu``) from the converged displacement ``u_prev``
    (zero by default) by the primal–dual active-set method with stick/slip sets (module notes)."""
    if problem.ncomp != 2 or problem.mesh.dim != 2:
        raise ValueError("solve_friction: 2-D problems only")
    mu = float(mu)
    if not (np.isfinite(mu) and mu >= 0.0):
        raise ValueError("solve_friction: mu must be finite and >= 0")
    m = len(pairs.minus)
    g0 = np.zeros(m) if gap0 is None else np.asarray(gap0, float)
    if g0.shape != (m,):
        raise ValueError(f"solve_friction: gap0 must have shape ({m},), got {g0.shape}")
    up = np.zeros(problem.ndof) if u_prev is None else np.asarray(u_prev, float)
    if up.shape != (problem.ndof,):
        raise ValueError(f"solve_friction: u_prev must have {problem.ndof} entries")
    F = np.asarray(f, float)
    if F.shape != (problem.ndof,):
        raise ValueError(f"solve_friction: one load case of {problem.ndof} entries required")
    if bc.n_cases != 1:
        raise ValueError("solve_friction: one Dirichlet case required")
    c_dofs = bc.dofs
    free = np.setdiff1d(problem.active, c_dofs)
    K = problem.K
    Gn = gap_operator(pairs, problem.ndof, 2)
    Gt = tangent_operator(pairs, problem.ndof)
    Uc = bc.values[:, 0]
    Kff = K[free][:, free]
    rhs = F[free] - K[free][:, c_dofs] @ Uc
    Gnf, Gtf = Gn[:, free], Gt[:, free]
    gc = Gn[:, c_dofs] @ Uc + g0
    sc = Gt @ up - Gt[:, c_dofs] @ Uc                       # Δs = 0  ⇔  Gt_f u_f = sc
    cpar = float(Kff.diagonal().max())
    cu = cpar                                               # update parameter (reduced on a cycle, ASM Z13b run 1)
    restarts = 0
    status = np.full(m, STICK, np.int64)
    seen: list[bytes] = []
    for it in range(1, max_iter + 1):
        act = np.flatnonzero(status != OPEN)
        stk = np.flatnonzero(status == STICK)
        slp = np.flatnonzero((status == SLIP_POS) | (status == SLIP_NEG))
        sig = np.where(status == SLIP_POS, 1.0, -1.0)
        # equilibrium: K u − Gnᵀ λ_n + Gtᵀ λ_t = f, λ_t = μ σ λ_n on the slip set
        cols_n = -Gnf[act].T
        if len(slp):
            sel = sp.csr_matrix((np.ones(len(slp)), (np.arange(len(slp)), np.searchsorted(act, slp))),
                                shape=(len(slp), len(act)))
            cols_n = cols_n + Gtf[slp].T @ sp.diags(mu * sig[slp]) @ sel
        if len(act) == 0:
            A = Kff.tocsr()
        elif len(stk) == 0:
            A = sp.bmat([[Kff, cpar * cols_n], [cpar * Gnf[act], None]], format="csr")
        else:
            A = sp.bmat([[Kff, cpar * cols_n, cpar * Gtf[stk].T], [cpar * Gnf[act], None, None],
                         [cpar * Gtf[stk], None, None]], format="csr")
        b = np.concatenate([rhs, -cpar * gc[act], cpar * sc[stk]])
        try:
            x = Factorization(A, "general").solve(b)
        except RuntimeError as e:
            raise ContactNotConverged(f"solve_friction: singular saddle system at solve {it} ({e})") from None
        if not np.all(np.isfinite(x)):
            raise ContactNotConverged(f"solve_friction: non-finite solution at solve {it}")
        nf = len(free)
        ln = np.zeros(m)
        lt = np.zeros(m)
        ln[act] = cpar * x[nf:nf + len(act)]
        lt[stk] = cpar * x[nf + len(act):]
        lt[slp] = mu * sig[slp] * ln[slp]
        u = np.zeros(problem.ndof)
        u[c_dofs] = Uc
        u[free] = x[:nf]
        g = Gn @ u + g0
        ds = Gt @ (u - up)
        new = np.full(m, OPEN, np.int64)
        on = ln - cu * g > 0.0
        z = lt + cu * ds
        bound = mu * (ln - cu * g)
        new[on & (np.abs(z) <= bound)] = STICK
        new[on & (np.abs(z) > bound) & (z > 0.0)] = SLIP_POS
        new[on & (np.abs(z) > bound) & (z <= 0.0)] = SLIP_NEG
        seen.append(status.tobytes())
        if np.array_equal(new, status):
            R = K @ u - F - Gn.T @ ln + Gt.T @ lt
            R[free] = 0.0
            return FrictionResult(u, ln, lt, g, ds, status.copy(), it, R, float(lt @ ds))
        if new.tobytes() in seen:
            if restarts == 3:
                raise ContactNotConverged(f"solve_friction: the stick/slip sets cycle (solve {it}, after 3 restarts)")
            restarts += 1
            cu *= 0.1
            seen = []
            new = np.full(m, STICK, np.int64)
        status = new
    raise ContactNotConverged(f"solve_friction: no fixed stick/slip sets after {max_iter} solves")
