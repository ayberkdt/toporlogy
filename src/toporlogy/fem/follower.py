"""Follower pressure: a pressure that acts normal to the deformed surface (Total Lagrangian, grid domains).

A dead :class:`~toporlogy.boundary.loads.Pressure` keeps the direction and size of the reference faces. A follower
pressure p (positive pushes into the part, as ``Pressure``) acts on the current faces x = X + u:

* 2-D, a straight edge a → b of thickness t: f_a = f_b = −(p t / 2) J (x_b − x_a), J v = (v_y, −v_x). The edge is
  oriented so that J (X_b − X_a) is its outward normal times its length. f is linear in u, its stiffness
  ∂f_a/∂x_a = (p t / 2) J, ∂f_a/∂x_b = −(p t / 2) J is constant.
* 3-D, a bilinear face c0 … c3 (counter-clockwise seen from outside; ξ, η ∈ [−1, 1]²):
  f_a = −p ∫ N_a (x_ξ × x_η) dξ dη, by 2 × 2 Gauss points (exact: the integrand is at most quadratic in ξ and in η);
  ∂f_a/∂x_c = −p ∫ N_a (−N_c,ξ [x_η]× + N_c,η [x_ξ]×) dξ dη, [v]× w = v × w.

At u = 0 both give −p A n / (corners) per corner, the nodal load of ``Pressure(normals="faces")`` on the same faces.
The load stiffness is not symmetric in general (it is for a pressure on a closed surface), so a solver of
:class:`~toporlogy.fem.nonlinear.NonlinearElasticity` with follower loads factors the full tangent by sparse LU. The
pressure does not depend on the design: the design gradient has no load term, the adjoint solve uses the
transposed tangent. Pre-registered checks: ``docs/olcumler/takipci_yuk_onkayit.md``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp

from toporlogy.core.domain import Domain, require_grid

__all__ = ["FollowerPressure"]

_J = np.array([[0.0, 1.0], [-1.0, 0.0]])
_XI = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])           # corners c0 … c3 in (ξ, η)
_G = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]) / math.sqrt(3.0)


def _cross_matrix(v: np.ndarray) -> np.ndarray:
    """[v]× for rows of v (..., 3) → (..., 3, 3)."""
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                     np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


class FollowerPressure:
    """Pressure ``p`` on boundary ``facets`` that follows the deformed surface (module notes).

    ``facets``: node numbers, (n, 2) edges in 2-D or (n, 4) faces in 3-D, oriented as in the module notes (use
    :meth:`on_selection` to take the complete surface faces of a selection with that orientation)."""

    def __init__(self, domain: Domain, facets: Any, p: float, name: str | None = None) -> None:
        require_grid(domain, "FollowerPressure")
        dim = domain.dim
        fac = np.asarray(facets, np.int64)
        nc = 2 if dim == 2 else 4
        if fac.ndim != 2 or fac.shape[1] != nc or len(fac) == 0:
            raise ValueError(f"facets: a non-empty ({'n, 2' if dim == 2 else 'n, 4'}) array of node numbers in "
                             f"{dim}-D, got shape {fac.shape}")
        if fac.min() < 0 or fac.max() >= domain.nn:
            raise ValueError("facets: node number out of range")
        if not math.isfinite(float(p)):
            raise ValueError(f"p must be finite, got {p!r}")
        self.domain, self.facets, self.p = domain, fac, float(p)
        self.name = name or "FollowerPressure"
        self.dim, self.nc = dim, nc
        self.X = domain.node_coords()[fac]                                     # (n, nc, dim)
        self.dofs = (dim * fac[:, :, None] + np.arange(dim)).reshape(len(fac), -1)
        self.scale = float(domain.thickness) if dim == 2 else 1.0
        if dim == 3:
            N = 0.25 * (1 + _G[:, None, 0] * _XI[None, :, 0]) * (1 + _G[:, None, 1] * _XI[None, :, 1])   # (4g, 4c)
            dNxi = 0.25 * _XI[None, :, 0] * (1 + _G[:, None, 1] * _XI[None, :, 1])
            dNeta = 0.25 * _XI[None, :, 1] * (1 + _G[:, None, 0] * _XI[None, :, 0])
            self._N, self._dNxi, self._dNeta = N, dNxi, dNeta
        nd = len(fac) * nc * dim
        self._rows = np.repeat(self.dofs, nc * dim, axis=1).ravel()
        self._cols = np.tile(self.dofs, (1, nc * dim)).ravel()
        assert len(self._rows) == nd * nc * dim

    @classmethod
    def on_selection(cls, domain: Domain, where: Any, p: float, name: str | None = None) -> FollowerPressure:
        """The complete surface faces of selector ``where`` (as :class:`~toporlogy.boundary.loads.Pressure`), each
        oriented so that its right-hand normal is the outward staircase normal."""
        from toporlogy.boundary import EmptySelectionError
        from toporlogy.boundary.part import PartInfo
        info = PartInfo(domain)
        nodes = where.select(info)
        sel, _ = info.patch(nodes, False)
        if not len(sel):
            raise EmptySelectionError(f"{name or 'FollowerPressure'}: the selection contains no complete surface face")
        F, N, _, _ = info.faces
        fac, nrm = F[sel], N[sel]
        X = domain.node_coords()
        if domain.dim == 2:
            t = X[fac[:, 1]] - X[fac[:, 0]]
            flip = np.einsum("ij,ij->i", t @ _J.T, nrm) < 0
            fac = np.where(flip[:, None], fac[:, ::-1], fac)
        else:
            fac = fac[:, [0, 1, 3, 2]]                    # lexicographic corners → a cycle
            a = X[fac[:, 1]] - X[fac[:, 0]]
            b = X[fac[:, 3]] - X[fac[:, 0]]
            flip = np.einsum("ij,ij->i", np.cross(a, b), nrm) < 0
            fac = np.where(flip[:, None], fac[:, ::-1], fac)
        return cls(domain, fac, p, name)

    # ------------------------------------------------------------------ element level
    def _current(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, float)
        if u.shape != (self.domain.ndof,):
            raise ValueError(f"u must have {self.domain.ndof} entries, got shape {u.shape}")
        return self.X + u[self.dofs].reshape(self.X.shape)

    def facet_forces(self, u: np.ndarray) -> np.ndarray:
        """Nodal forces of each facet at displacement ``u`` (n, nc · dim), load factor 1."""
        x = self._current(u)
        if self.dim == 2:
            t = x[:, 1] - x[:, 0]
            half = -0.5 * self.p * self.scale * (t @ _J.T)                       # (n, 2)
            return np.concatenate([half, half], axis=1)
        xxi = np.einsum("gc,ncd->ngd", self._dNxi, x)
        xeta = np.einsum("gc,ncd->ngd", self._dNeta, x)
        nda = np.cross(xxi, xeta)                                              # (n, g, 3)
        return (-self.p * np.einsum("ga,ngd->nad", self._N, nda)).reshape(len(x), -1)

    def facet_stiffness(self, u: np.ndarray) -> np.ndarray:
        """∂(facet forces)/∂(facet displacements) (n, nc · dim, nc · dim)."""
        n, nc, dim = len(self.facets), self.nc, self.dim
        if self.dim == 2:
            k = 0.5 * self.p * self.scale * _J
            blk = np.block([[k, -k], [k, -k]])
            return np.broadcast_to(blk, (n, 4, 4)).copy()
        x = self._current(u)
        xxi = np.einsum("gc,ncd->ngd", self._dNxi, x)
        xeta = np.einsum("gc,ncd->ngd", self._dNeta, x)
        Cxi, Ceta = _cross_matrix(xxi), _cross_matrix(xeta)                     # (n, g, 3, 3)
        # d(nda)/dx_c = -dNxi_c [x_eta]x + dNeta_c [x_xi]x
        dnda = (-np.einsum("gc,ngij->ngcij", self._dNxi, Ceta) + np.einsum("gc,ngij->ngcij", self._dNeta, Cxi))
        K = -self.p * np.einsum("ga,ngcij->naicj", self._N, dnda)               # (n, a, i, c, j)
        return K.reshape(n, nc * dim, nc * dim)

    # ------------------------------------------------------------------ assembled
    def force(self, u: np.ndarray) -> np.ndarray:
        """Assembled nodal force (ndof,) at displacement ``u``, load factor 1."""
        return np.bincount(self.dofs.ravel(), weights=self.facet_forces(u).ravel(), minlength=self.domain.ndof)

    def stiffness(self, u: np.ndarray) -> sp.csr_matrix:
        """Assembled ∂f/∂u (ndof × ndof, not symmetric in general)."""
        nd = self.domain.ndof
        return sp.csr_matrix((self.facet_stiffness(u).ravel(), (self._rows, self._cols)), shape=(nd, nd))

    def resultant(self, u: np.ndarray) -> np.ndarray:
        """Net force (dim,) at displacement ``u``."""
        return self.facet_forces(u).reshape(len(self.facets), self.nc, self.dim).sum(axis=(0, 1))
