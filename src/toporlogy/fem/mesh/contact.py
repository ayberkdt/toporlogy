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

Not provided: friction (no Coulomb law, no stick/slip, no friction dissipation), mortar or node-to-segment
discretisation, non-matching meshes, finite sliding, self-contact, nonlinear bulk, and contact combined with the
cohesive interface of ASM Z2 (the cohesive law has its own penalty closure).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from toporlogy.fem.mesh import kernels as kn
from toporlogy.fem.mesh.interface import SplitMesh
from toporlogy.fem.mesh.linear import Factorization
from toporlogy.fem.mesh.problem import Dirichlet, ElasticProblem

__all__ = ["ContactNotConverged", "ContactResult", "NodePairs", "gap_operator", "node_pairs", "solve_contact"]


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
