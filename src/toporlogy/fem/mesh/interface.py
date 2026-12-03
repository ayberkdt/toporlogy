"""Zero-thickness cohesive interface elements on the general mesh, small displacement (ASM Z2; preregistration
``docs/foundations/prereg/ASM_Z2_interface.md``; the interface law is :class:`toporlogy.core.cohesive.CohesiveLaw`).

Geometry. An interface is a list of paired faces: a "minus" face of a cell on one side and the coincident "plus" face
(same node positions, distinct nodes) on the other side, both with the facet node ordering of the minus face. The
unit normal n points from the minus side into the plus side (away from the minus cell's centroid); local frame rows
(n, t₁, t₂): 2-D t₁ = n rotated by +90°, t₂ = 0; 3-D t₁ = first facet tangent (normalised), t₂ = n × t₁. With a common
shear and tear strength the law is isotropic in the tangential plane, so the choice of t₁ does not change any result
(a 3-D interface with tear strength ≠ shear strength is refused: it would need a material in-plane direction).

Kinematics (small displacement, fixed reference frame; finite rotation and surface-measure terms are not derived and
not enabled): jump ⟦u⟧ = Σ_a N_a (u⁺_a − u⁻_a), local separation δ = R ⟦u⟧ = B_δ u_e with element DOFs ordered
[minus nodes, plus nodes]. Internal force f = Σ_q B_δᵀ t(δ) dA, tangent K = Σ_q B_δᵀ (∂t/∂δ) B_δ dA (2-D: the
(n, s) block), dA = w |J_s| (× thickness in 2-D). Interface energy Σ ψ dA, dissipation Σ D dA (J; J/m in 2-D per
thickness is included through dA).

:func:`split_mesh` duplicates the nodes of a mesh on the plane x_axis = value for the cells on the + side and returns
the paired faces. :class:`CohesiveProblem` solves a linear elastic bulk (:class:`toporlogy.fem.mesh.problem.
ElasticProblem` stiffness) with the cohesive interface by Newton per load step under prescribed displacements; the
interface state (per quadrature point) is committed on convergence, a failed step raises
:class:`toporlogy.fem.mesh.history.StepRejected` and leaves u and the state unchanged. Not implemented: contact with
active sets (only the law's frictionless compression penalty), friction, finite sliding, arc length.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from toporlogy.core.cohesive import CohesiveLaw
from toporlogy.fem.mesh import kernels as kn
from toporlogy.fem.mesh.assembly import Pattern, assemble_vector
from toporlogy.fem.mesh.history import StepRejected
from toporlogy.fem.mesh.linear import Factorization
from toporlogy.fem.mesh.mesh import Mesh
from toporlogy.fem.mesh.problem import ElasticProblem
from toporlogy.fem.mesh.quadrature import rule

__all__ = ["CohesiveProblem", "CohesiveStep", "InterfaceElements", "SplitMesh", "split_mesh"]


@dataclass
class SplitMesh:
    """A mesh with duplicated interface nodes: ``minus_faces`` and ``plus_faces`` (nf, nfn) node indices (paired,
    same order), ``minus_centroids`` / ``plus_centroids`` (nf, dim) of the owning cells."""

    mesh: Mesh
    minus_faces: np.ndarray
    plus_faces: np.ndarray
    minus_centroids: np.ndarray
    plus_centroids: np.ndarray


def split_mesh(mesh: Mesh, axis: int, value: float, tol: float = 1e-9) -> SplitMesh:
    """Duplicate the nodes on the plane x_axis = ``value`` for the cells whose centroid lies above it (module
    notes). Raises ValueError if no cell facet lies on the plane."""
    P = mesh.points
    L = float(np.ptp(P, axis=0).max())
    on = np.abs(P[:, axis] - value) <= tol * L
    cent = mesh.cell_points().mean(axis=1)
    plus_cell = cent[:, axis] > value
    used = np.unique(mesh.cells[plus_cell])
    dup = np.flatnonzero(on & np.isin(np.arange(mesh.n_nodes), used))
    new_id = np.full(mesh.n_nodes, -1, np.int64)
    new_id[dup] = mesh.n_nodes + np.arange(len(dup))
    pts = np.vstack([P, P[dup]])
    cells = mesh.cells.copy()
    pc = cells[plus_cell]
    pc = np.where(new_id[pc] >= 0, new_id[pc], pc)
    cells[plus_cell] = pc
    ref = mesh.ref
    mf, pf, mc = [], [], []
    for e in np.flatnonzero(~plus_cell):
        for fl in ref.facets:
            nodes = mesh.cells[e, list(fl)]
            if np.all(on[nodes]):
                mf.append(nodes)
                pf.append(new_id[nodes])
                mc.append(cent[e])
    if not mf:
        raise ValueError("split_mesh: no cell facet lies on the plane")
    mf_a, pf_a = np.array(mf, np.int64), np.array(pf, np.int64)
    if np.any(pf_a < 0):
        raise ValueError("split_mesh: a facet on the plane has no cell on the + side")
    new = Mesh(pts, cells, mesh.element)
    pcent = new.cell_points().mean(axis=1)
    owner: dict[tuple[int, ...], int] = {}
    for e in np.flatnonzero(plus_cell):
        for fl in ref.facets:
            owner[tuple(sorted(cells[e, list(fl)].tolist()))] = int(e)
    pcs = np.array([pcent[owner[tuple(sorted(f.tolist()))]] for f in pf_a])
    return SplitMesh(new, mf_a, pf_a, np.array(mc), pcs)


class InterfaceElements:
    """Paired faces on ``mesh`` (module notes). Checks: equal shapes, coincident paired nodes (relative ``tol``),
    disjoint minus/plus nodes, non-degenerate faces and, when ``plus_centroids`` is given, that every plus cell lies
    on the + side of the normal."""

    def __init__(self, mesh: Mesh, minus_faces: Any, plus_faces: Any, minus_centroids: Any,
                 plus_centroids: Any = None, thickness: float = 1.0, degree: int | None = None,
                 tol: float = 1e-9) -> None:
        mf = np.asarray(minus_faces, np.int64)
        pf = np.asarray(plus_faces, np.int64)
        if mf.ndim != 2 or mf.shape != pf.shape or len(mf) == 0:
            raise ValueError("InterfaceElements: minus and plus faces must be equal non-empty (nf, nfn) arrays")
        if np.intersect1d(mf, pf).size:
            raise ValueError("InterfaceElements: a node appears on both sides (duplicated DOFs required)")
        P = mesh.points
        L = float(np.ptp(P, axis=0).max())
        if np.abs(P[mf] - P[pf]).max() > tol * L:
            raise ValueError("InterfaceElements: paired nodes do not coincide (face pairing error)")
        fref = kn.facet_reference(mesh.ref)
        if fref.n_nodes != mf.shape[1]:
            raise ValueError(f"InterfaceElements: faces of {mesh.element} have {fref.n_nodes} nodes")
        self.dim = int(mesh.dim)
        if mesh.dim == 3 and thickness != 1.0:
            raise ValueError("thickness applies to 2-D meshes only")
        deg = 2 * fref.degree if degree is None else int(degree)
        fg = kn.facet_geometry(fref, P[mf], np.asarray(minus_centroids, float), deg)
        n = fg.normal                                                   # (nf, nq, dim)
        if plus_centroids is not None:
            side = np.einsum("fqi,fqi->fq", n, np.asarray(plus_centroids, float)[:, None, :] - fg.x)
            if np.any(side <= 0.0):
                raise ValueError("InterfaceElements: a plus cell lies on the minus side (swapped faces/normals)")
        nf, nq = fg.dS.shape
        R = np.zeros((nf, nq, 3, self.dim))
        R[:, :, 0, :] = n
        if self.dim == 2:
            R[:, :, 1, 0], R[:, :, 1, 1] = -n[..., 1], n[..., 0]
        else:
            dN = fref.grad(rule(fref.cell, deg).points)                  # (nq, nfn, 2)
            t1 = np.einsum("fni,qn->fqi", P[mf], dN[..., 0])
            t1 = t1 - np.einsum("fqi,fqi->fq", t1, n)[..., None] * n
            t1 /= np.linalg.norm(t1, axis=-1, keepdims=True)
            R[:, :, 1, :] = t1
            R[:, :, 2, :] = np.cross(n, t1)
        nfn = mf.shape[1]
        Bj = np.zeros((nf, nq, self.dim, 2 * nfn * self.dim))           # jump ⟦u⟧ per component
        for a in range(nfn):
            for c in range(self.dim):
                Bj[:, :, c, a * self.dim + c] = -fg.N[:, a]
                Bj[:, :, c, (nfn + a) * self.dim + c] = fg.N[:, a]
        self.B = np.einsum("fqri,fqij->fqrj", R, Bj)                     # (nf, nq, 3, 2 nfn dim)
        self.dA = fg.dS * (float(thickness) if self.dim == 2 else 1.0)
        self.normal, self.x = n, fg.x
        self.nf, self.nq = nf, nq
        self.minus_faces, self.plus_faces = mf, pf
        self.dofs = np.concatenate([(mf[:, :, None] * self.dim + np.arange(self.dim)).reshape(nf, -1),
                                    (pf[:, :, None] * self.dim + np.arange(self.dim)).reshape(nf, -1)], axis=1)
        self.ndof = mesh.n_nodes * self.dim
        self.pattern = Pattern(self.dofs, (self.ndof, self.ndof))

    @property
    def area(self) -> float:
        """Total interface measure Σ dA."""
        return float(self.dA.sum())

    def separations(self, u: np.ndarray) -> np.ndarray:
        """Local separations δ = [δ_n, δ_s, δ_t] (nf·nq, 3)."""
        return np.einsum("fqrj,fj->fqr", self.B, np.asarray(u, float)[self.dofs]).reshape(-1, 3)

    def assemble(self, law: CohesiveLaw, u: np.ndarray, committed: dict[str, np.ndarray],
                 tangent: bool = True) -> tuple[np.ndarray, sp.csr_matrix | None, Any]:
        """(f_int, K or None, the law's update) at u from the committed interface state."""
        upd = law.update(self.separations(u), committed)
        t = upd.traction.reshape(self.nf, self.nq, 3)
        if self.dim == 2:
            t = t.copy()
            t[..., 2] = 0.0
        fe = np.einsum("fqrj,fqr,fq->fj", self.B, t, self.dA)
        f = assemble_vector(self.ndof, self.dofs, fe)
        K = None
        if tangent:
            assert upd.tangent is not None
            C = upd.tangent.reshape(self.nf, self.nq, 3, 3).copy()
            if self.dim == 2:
                C[..., 2, :] = 0.0
                C[..., :, 2] = 0.0
            Ke = np.einsum("fqri,fqrs,fqsj,fq->fij", self.B, C, self.B, self.dA)
            K = self.pattern.assemble(Ke)
        return f, K, upd


@dataclass
class CohesiveStep:
    """Converged step: u, reactions (internal force on prescribed DOFs, zero elsewhere), interface tractions and
    separations (nf·nq, 3), damage (nf·nq,), bulk energy ½uᵀKu, interface energy Σψ dA, step dissipation Σ D dA,
    Newton iterations."""

    u: np.ndarray
    reactions: np.ndarray
    traction: np.ndarray
    separation: np.ndarray
    damage: np.ndarray
    bulk_energy: float
    interface_energy: float
    dissipation: float
    iterations: int


class CohesiveProblem:
    """Linear elastic bulk (Voigt D, engineering shear; plane strain or plane stress as the caller builds D in 2-D)
    plus a cohesive interface (module notes)."""

    def __init__(self, mesh: Mesh, D: np.ndarray, interface: InterfaceElements, law: CohesiveLaw,
                 thickness: float = 1.0) -> None:
        if interface.ndof != mesh.n_nodes * mesh.dim:
            raise ValueError("CohesiveProblem: the interface belongs to a different mesh")
        if mesh.dim == 3 and abs(law.T - law.S) > 0.0:
            raise ValueError("CohesiveProblem: a 3-D interface needs tear strength = shear strength (no material "
                             "in-plane direction is defined)")
        self.mesh, self.interface, self.law = mesh, interface, law
        self.Kb = ElasticProblem(mesh, D, thickness=thickness).K
        self.ndof = mesh.n_nodes * mesh.dim
        self.u = np.zeros(self.ndof)
        self.state = law.initial_state(interface.nf * interface.nq)

    def residual(self, u: np.ndarray, state: dict[str, np.ndarray] | None = None,
                 f_ext: np.ndarray | None = None) -> np.ndarray:
        """Bulk plus interface internal force minus f_ext at u (from the committed state by default)."""
        fi, _, _ = self.interface.assemble(self.law, u, self.state if state is None else state, tangent=False)
        r = self.Kb @ u + fi
        return r if f_ext is None else r - f_ext

    def tangent(self, u: np.ndarray, state: dict[str, np.ndarray] | None = None) -> sp.csr_matrix:
        _, Ki, _ = self.interface.assemble(self.law, u, self.state if state is None else state, tangent=True)
        assert Ki is not None
        return (self.Kb + Ki).tocsr()

    def step(self, prescribed: tuple[np.ndarray, np.ndarray], f_ext: np.ndarray | None = None, tol: float = 1e-10,
             max_iter: int = 50) -> CohesiveStep:
        """Newton for one load step (module notes)."""
        dofs, vals = np.asarray(prescribed[0], np.int64), np.asarray(prescribed[1], float)
        u = self.u.copy()
        u[dofs] = vals
        fixed = np.zeros(self.ndof, bool)
        fixed[dofs] = True
        free = np.flatnonzero(~fixed)
        scale = 0.0 if f_ext is None else float(np.abs(f_ext).max())
        for it in range(max_iter + 1):
            fi, Ki, upd = self.interface.assemble(self.law, u, self.state, tangent=True)
            fb = self.Kb @ u
            fint = fb + fi
            r = fint if f_ext is None else fint - f_ext
            scale = max(scale, float(np.abs(fb).max()), float(np.abs(fi).max()))
            rmax = float(np.abs(r[free]).max()) if len(free) else 0.0
            if rmax <= tol * scale or rmax == 0.0:
                self.u = u
                self.state = {k: np.array(v, float) for k, v in upd.trial_state.items()}
                dA = self.interface.dA.reshape(-1)
                return CohesiveStep(u.copy(), fint * fixed, upd.traction.copy(),
                                    self.interface.separations(u), np.array(self.state["damage"]),
                                    0.5 * float(u @ fb), float(np.sum(upd.energy * dA)),
                                    float(np.sum(upd.dissipation * dA)), it)
            if it == max_iter:
                break
            assert Ki is not None
            K = (self.Kb + Ki).tocsr()
            try:
                du = Factorization(K[free][:, free], "symmetric_indefinite").solve(-r[free])
            except RuntimeError as e:                                   # exactly singular tangent (ASM Z3 run 1)
                raise StepRejected(f"CohesiveProblem.step: singular tangent at iteration {it} ({e})") from e
            if not np.all(np.isfinite(du)):
                raise StepRejected(f"CohesiveProblem.step: non-finite Newton update at iteration {it}")
            u = u.copy()
            u[free] += du
        raise StepRejected(f"CohesiveProblem.step: no convergence in {max_iter} Newton iterations")
