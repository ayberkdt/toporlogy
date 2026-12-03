"""J-integral and interaction integral by the domain method, 2-D linear elasticity, small strain, straight traction-free
crack (ASM L2b; preregistration ``docs/foundations/prereg/ASM_L2b_jintegral.md``).

Crack frame. The crack tip is ``tip`` and ``direction`` is the unit vector of crack advance (e₁'); the crack faces
lie behind the tip along −e₁'. Gradients and stresses are rotated into this frame (H' = R H Rᵀ, σ' = R σ Rᵀ).

Domain integral (equivalent-domain form of Rice's contour integral). With a weight q equal to 1 near the tip and 0
on and outside the outer contour,

    J = ∫_A (σ'_ij ∂u'_i/∂x'_1 − W δ_1j) ∂q/∂x'_j dA,    W = ½ σ : ε,

per unit thickness. q is interpolated from nodal values with the element shape functions; :func:`plateau_weight` sets
q = 1 for r ≤ r_in, 0 for r ≥ r_out and linear in r between, so ∇q vanishes near the tip and the near-tip field does
not enter. The form needs straight traction-free crack faces inside the domain and no body force; where the domain
reaches a traction-free outer boundary, that boundary must be parallel to the crack (n₁' = 0).

Interaction integral. For the actual field (σ, ε, H) and an auxiliary field (σᵃ, εᵃ, Hᵃ),

    I = ∫_A (σ'_ij Hᵃ'_i1 + σᵃ'_ij H'_i1 − σ'_kl εᵃ'_kl δ_1j) ∂q/∂x'_j dA,

and with the leading Williams field of unit K_I (or K_II) as auxiliary field, K_I = E′ I / 2 (or K_II). E′ = E in
plane stress and E/(1 − ν²) in plane strain. Then J = (K_I² + K_II²)/E′ for the leading-term field.

Williams leading-term field (:func:`williams_displacement`, :func:`williams_stress`), polar coordinates (r, θ) in the
crack frame, θ ∈ (−π, π], μ the shear modulus, κ = 3 − 4ν (plane strain) or (3 − ν)/(1 + ν) (plane stress):

    u₁ = K_I/(2μ) √(r/2π) cos(θ/2)(κ − 1 + 2 sin²(θ/2)) + K_II/(2μ) √(r/2π) sin(θ/2)(κ + 1 + 2 cos²(θ/2))
    u₂ = K_I/(2μ) √(r/2π) sin(θ/2)(κ + 1 − 2 cos²(θ/2)) − K_II/(2μ) √(r/2π) cos(θ/2)(κ − 1 − 2 sin²(θ/2))

    σ₁₁ = K_I/√(2πr) cos(θ/2)(1 − sin(θ/2) sin(3θ/2)) − K_II/√(2πr) sin(θ/2)(2 + cos(θ/2) cos(3θ/2))
    σ₂₂ = K_I/√(2πr) cos(θ/2)(1 + sin(θ/2) sin(3θ/2)) + K_II/√(2πr) sin(θ/2) cos(θ/2) cos(3θ/2)
    σ₁₂ = K_I/√(2πr) cos(θ/2) sin(θ/2) cos(3θ/2) + K_II/√(2πr) cos(θ/2)(1 − sin(θ/2) sin(3θ/2))

These expressions were written from memory, not read from a source in this session. They are checked against
themselves before use: σ = C ε(u) by differences of u, equilibrium, traction-free faces, and the contour J of the
field (preregistration, check JI01). The displacement gradient of the auxiliary field is taken by central differences
of u with step 1e-6 r (truncation and roundoff about 1e-10 relative).

:func:`crack_mesh` cuts a straight crack along a mesh line of a 2-D mesh: the nodes on the line y = tip_y with x below
tip_x are duplicated for the cells above the line (the tip node is shared). Sources R11–R13 not read.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from toporlogy.fem.mesh import kernels as kn
from toporlogy.fem.mesh.mesh import Mesh
from toporlogy.fem.mesh.problem import ElasticProblem
from toporlogy.fem.mesh.quadrature import rule

__all__ = ["DomainResult", "crack_mesh", "domain_integrals", "effective_modulus", "kolosov", "plateau_weight",
           "williams_displacement", "williams_stress"]


def effective_modulus(E: float, nu: float, plane: str) -> float:
    """E′: E (plane stress) or E/(1 − ν²) (plane strain)."""
    if plane == "strain":
        return E / (1.0 - nu * nu)
    if plane == "stress":
        return float(E)
    raise ValueError(f"plane must be 'strain' or 'stress', got {plane!r}")


def kolosov(nu: float, plane: str) -> float:
    """κ: 3 − 4ν (plane strain) or (3 − ν)/(1 + ν) (plane stress)."""
    if plane == "strain":
        return 3.0 - 4.0 * nu
    if plane == "stress":
        return (3.0 - nu) / (1.0 + nu)
    raise ValueError(f"plane must be 'strain' or 'stress', got {plane!r}")


def _polar(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, float).reshape(-1, 2)
    return np.hypot(x[:, 0], x[:, 1]), np.arctan2(x[:, 1], x[:, 0])


def williams_displacement(x: np.ndarray, K_I: float, K_II: float, E: float, nu: float, plane: str) -> np.ndarray:
    """Leading-term displacement (n, 2) at points x (n, 2) in the crack frame (tip at the origin; module notes)."""
    r, t = _polar(x)
    mu = E / (2.0 * (1.0 + nu))
    k = kolosov(nu, plane)
    a = np.sqrt(r / (2.0 * np.pi)) / (2.0 * mu)
    c, s = np.cos(t / 2), np.sin(t / 2)
    u1 = a * (K_I * c * (k - 1 + 2 * s * s) + K_II * s * (k + 1 + 2 * c * c))
    u2 = a * (K_I * s * (k + 1 - 2 * c * c) - K_II * c * (k - 1 - 2 * s * s))
    return np.column_stack([u1, u2])


def williams_stress(x: np.ndarray, K_I: float, K_II: float) -> np.ndarray:
    """Leading-term in-plane stress (n, 2, 2) at points x (n, 2) in the crack frame (module notes)."""
    r, t = _polar(x)
    f = 1.0 / np.sqrt(2.0 * np.pi * r)
    c, s, c3, s3 = np.cos(t / 2), np.sin(t / 2), np.cos(1.5 * t), np.sin(1.5 * t)
    s11 = f * (K_I * c * (1 - s * s3) - K_II * s * (2 + c * c3))
    s22 = f * (K_I * c * (1 + s * s3) + K_II * s * c * c3)
    s12 = f * (K_I * c * s * c3 + K_II * c * (1 - s * s3))
    out = np.empty((len(r), 2, 2))
    out[:, 0, 0], out[:, 1, 1], out[:, 0, 1], out[:, 1, 0] = s11, s22, s12, s12
    return out


def _williams_gradient(x: np.ndarray, K_I: float, K_II: float, E: float, nu: float, plane: str) -> np.ndarray:
    """Displacement gradient (n, 2, 2), [i, j] = ∂u_i/∂x_j, by central differences with step 1e-6 r."""
    x = np.asarray(x, float).reshape(-1, 2)
    h = 1e-6 * np.hypot(x[:, 0], x[:, 1])
    G = np.empty((len(x), 2, 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = 1.0
        up = williams_displacement(x + h[:, None] * e, K_I, K_II, E, nu, plane)
        um = williams_displacement(x - h[:, None] * e, K_I, K_II, E, nu, plane)
        G[:, :, j] = (up - um) / (2.0 * h[:, None])
    return G


def crack_mesh(mesh: Mesh, tip, tol: float = 1e-9) -> Mesh:
    """A copy of the 2-D mesh with a straight crack along the mesh line y = tip_y for x < tip_x (module notes). Raises
    ValueError if no cell edge lies on the crack line behind the tip."""
    if mesh.dim != 2:
        raise ValueError("crack_mesh: 2-D meshes only")
    tx, ty = (float(v) for v in tip)
    P = mesh.points
    L = float(np.ptp(P, axis=0).max())
    on = (np.abs(P[:, 1] - ty) <= tol * L) & (P[:, 0] < tx - tol * L)
    cent = mesh.cell_points().mean(axis=1)
    above = cent[:, 1] > ty
    edge = False
    for fl in mesh.ref.facets:
        edge = edge or bool(np.any(np.all(on[mesh.cells[:, list(fl)]], axis=1) & ~above))
    if not edge:
        raise ValueError("crack_mesh: no cell edge on the crack line behind the tip")
    dup = np.flatnonzero(on & np.isin(np.arange(mesh.n_nodes), np.unique(mesh.cells[above])))
    new_id = np.full(mesh.n_nodes, -1, np.int64)
    new_id[dup] = mesh.n_nodes + np.arange(len(dup))
    cells = mesh.cells.copy()
    pc = cells[above]
    cells[above] = np.where(new_id[pc] >= 0, new_id[pc], pc)
    return Mesh(np.vstack([P, P[dup]]), cells, mesh.element, cell_tags=mesh.cell_tags.copy())


def plateau_weight(points: np.ndarray, tip, r_in: float, r_out: float) -> np.ndarray:
    """Nodal q: 1 for r ≤ r_in, 0 for r ≥ r_out, linear in r between (module notes)."""
    if not 0.0 <= r_in < r_out:
        raise ValueError("plateau_weight: need 0 <= r_in < r_out")
    r = np.hypot(*(np.asarray(points, float) - np.asarray(tip, float)).T)
    return np.clip((r_out - r) / (r_out - r_in), 0.0, 1.0)


@dataclass(frozen=True)
class DomainResult:
    """J (per unit thickness), K_I and K_II from the interaction integral (None without elastic constants), and the
    number of cells with a non-zero weight gradient."""

    J: float
    K_I: float | None
    K_II: float | None
    cells: int


def _voigt_to_tensor(v: np.ndarray) -> np.ndarray:
    T = np.empty(v.shape[:-1] + (2, 2))
    T[..., 0, 0], T[..., 1, 1], T[..., 0, 1], T[..., 1, 0] = v[..., 0], v[..., 1], v[..., 2], v[..., 2]
    return T


def domain_integrals(problem: ElasticProblem, u: np.ndarray, tip, direction, r_in: float, r_out: float,
                     E: float | None = None, nu: float | None = None, plane: str | None = None,
                     degree: int | None = None) -> DomainResult:
    """J and, when E, ν and the plane assumption are given, K_I and K_II by the interaction integral with the unit
    Williams fields (module notes), on the 2-D elastic problem ``problem`` with displacement ``u``; the weight is
    :func:`plateau_weight` (r_in, r_out) around ``tip``; ``degree`` is the quadrature degree (default the stiffness
    rule). The constants must be those of ``problem.D``; they are not inferred. Raises ValueError for a non-2-D
    problem, a zero direction or a domain that contains no weight gradient."""
    mesh = problem.mesh
    if mesh.dim != 2 or problem.ncomp != 2:
        raise ValueError("domain_integrals: 2-D elastic problems only")
    d = np.asarray(direction, float)
    nd = float(np.hypot(*d))
    if not nd > 0.0:
        raise ValueError("domain_integrals: direction must be non-zero")
    e1 = d / nd
    R = np.array([[e1[0], e1[1]], [-e1[1], e1[0]]])                  # rows: crack-frame axes in global coordinates
    tip = np.asarray(tip, float)
    q = plateau_weight(mesh.points, tip, r_in, r_out)
    qe = q[mesh.cells]
    cells = np.flatnonzero((qe.max(axis=1) > 0.0) & (qe.min(axis=1) < 1.0))
    if cells.size == 0:
        raise ValueError("domain_integrals: no cell has a weight gradient (check tip, r_in, r_out)")
    deg = kn.stiffness_degree(mesh.ref) if degree is None else int(degree)
    g = kn.geometry(mesh.ref, mesh.cell_points(cells), rule(mesh.ref.cell, deg), cells=cells)
    ue = problem.element_values(u)[cells]
    H = kn.gradients(g, ue)                                           # (ne, nq, 2, 2)
    eps = 0.5 * (H + np.swapaxes(H, -1, -2))
    ev = np.stack([eps[..., 0, 0], eps[..., 1, 1], 2.0 * eps[..., 0, 1]], axis=-1)
    D = np.broadcast_to(problem.D, (mesh.n_cells, 3, 3))[cells]
    sig = _voigt_to_tensor(np.einsum("ekl,eql->eqk", D, ev))
    dq = np.einsum("en,eqnj->eqj", qe[cells], g.dNdx)
    w = g.dV
    Hc = np.einsum("ai,eqij,bj->eqab", R, H, R)
    Sc = np.einsum("ai,eqij,bj->eqab", R, sig, R)
    dqc = np.einsum("aj,eqj->eqa", R, dq)
    W = 0.5 * np.einsum("eqij,eqij->eq", sig, eps)
    J = float(np.einsum("eq,eqj,eqj->", w, np.einsum("eqij,eqi->eqj", Sc, Hc[..., :, 0]), dqc)
              - np.einsum("eq,eq,eq->", w, W, dqc[..., 0]))
    if E is None or nu is None or plane is None:
        return DomainResult(J, None, None, int(cells.size))
    Ep = effective_modulus(E, nu, plane)
    xc = np.einsum("ai,eqi->eqa", R, g.x - tip).reshape(-1, 2)
    K = []
    for kI, kII in ((1.0, 0.0), (0.0, 1.0)):
        Sa = williams_stress(xc, kI, kII).reshape(Hc.shape)
        Ha = _williams_gradient(xc, kI, kII, E, nu, plane).reshape(Hc.shape)
        ea = 0.5 * (Ha + np.swapaxes(Ha, -1, -2))
        vec = np.einsum("eqij,eqi->eqj", Sc, Ha[..., :, 0]) + np.einsum("eqij,eqi->eqj", Sa, Hc[..., :, 0])
        Wint = np.einsum("eqkl,eqkl->eq", Sc, ea)
        I_ = float(np.einsum("eq,eqj,eqj->", w, vec, dqc) - np.einsum("eq,eq,eq->", w, Wint, dqc[..., 0]))
        K.append(0.5 * Ep * I_)
    return DomainResult(J, K[0], K[1], int(cells.size))
