"""Follower pressure in the non-linear solid: pre-registered checks FL0-FL9 (docs/olcumler/takipci_yuk_onkayit.md)."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse.linalg as spla
from scipy.optimize import brentq

from toporlogy.boundary import Pressure, SurfaceNodes, Where
from toporlogy.boundary.part import PartInfo
from toporlogy.configuration.build import build_setup
from toporlogy.configuration.registry import ConfigError
from toporlogy.core.constitutive import J2Plasticity, LinearElastic
from toporlogy.core.domain import Domain
from toporlogy.fem.follower import FollowerPressure
from toporlogy.fem.nonlinear import NonlinearConvergenceError, NonlinearElasticity

HERE = Path(__file__).resolve().parent
NU = 0.3


def _right(L: float) -> Where:
    return Where(lambda X: X[:, 0] >= L - 1e-9, label="right")


def _dead(d: Domain, where, p: float) -> np.ndarray:
    a = Pressure(where, p).apply(PartInfo(d))
    F = np.zeros(d.ndof)
    F[(d.dim * a.nodes[:, None] + np.arange(d.dim)).ravel()] = a.forces.ravel()
    return F


def _domains() -> list[Domain]:
    return [Domain((8, 3), h=1.0), Domain((4, 2, 2), h=1.0)]


def _random_u(d: Domain, seed: int) -> np.ndarray:
    return 0.1 * d.h * np.random.default_rng(seed).standard_normal(d.ndof)


def _rotation(d: Domain) -> np.ndarray:
    if d.dim == 2:
        c, s = math.cos(0.7), math.sin(0.7)
        return np.array([[c, -s], [s, c]])
    a = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(0.9) * K + (1 - math.cos(0.9)) * K @ K


# ---------------------------------------------------------------------------------------------- FL0
def test_fl0_default_path_is_bit_identical_to_the_code_before_the_change() -> None:
    import _fl_fingerprint as fp
    ref = json.loads((HERE / "baseline" / "fl_fingerprint_3e9049b.json").read_text(encoding="utf-8"))
    now = {"study": fp.study_print(), "svk2d": fp.physics_print(2, "svk"), "neo3d": fp.physics_print(3, "neo_hooke")}
    for key in ("study", "svk2d", "neo3d"):
        assert now[key] == ref[key], key


# ---------------------------------------------------------------------------------------------- FL1
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("which", ["right", "surface"])
def test_fl1_reference_load_equals_the_dead_face_pressure(dim: int, which: str) -> None:
    d = _domains()[dim - 2]
    where = _right(float(d.shape[0] * d.h)) if which == "right" else SurfaceNodes()
    fol = FollowerPressure.on_selection(d, where, 0.7).force(np.zeros(d.ndof))
    dead = _dead(d, where, 0.7)
    assert np.abs(fol - dead).max() <= 1e-14 * np.abs(dead).max()


# ---------------------------------------------------------------------------------------------- FL2
@pytest.mark.parametrize("dim", [2, 3])
def test_fl2_load_stiffness_against_central_differences(dim: int) -> None:
    d = _domains()[dim - 2]
    fp = FollowerPressure.on_selection(d, SurfaceNodes(), 0.7)
    u = _random_u(d, 1)
    K = fp.stiffness(u).toarray()
    step = 1e-6
    fd = np.zeros_like(K)
    for j in range(d.ndof):
        e = np.zeros(d.ndof)
        e[j] = step
        fd[:, j] = (fp.force(u + e) - fp.force(u - e)) / (2 * step)
    err = np.abs(K - fd).max() / np.abs(K).max()
    print(f"FL2 {dim}-D: {err:.2e}")
    assert err <= 1e-7


# ---------------------------------------------------------------------------------------------- FL3
@pytest.mark.parametrize("dim", [2, 3])
def test_fl3_forces_turn_with_a_rigid_rotation(dim: int) -> None:
    d = _domains()[dim - 2]
    fp = FollowerPressure.on_selection(d, SurfaceNodes(), 0.7)
    u = _random_u(d, 2)
    Q = _rotation(d)
    X = d.node_coords()
    x = X + u.reshape(-1, dim)
    u_rot = (x @ Q.T - X).reshape(-1)
    f = fp.facet_forces(u).reshape(len(fp.facets), fp.nc, dim)
    f_rot = fp.facet_forces(u_rot).reshape(len(fp.facets), fp.nc, dim)
    assert np.abs(f_rot - f @ Q.T).max() <= 1e-12 * np.abs(f).max()


# ---------------------------------------------------------------------------------------------- FL4
@pytest.mark.parametrize("dim", [2, 3])
def test_fl4_closed_surface_is_balanced_and_symmetric_an_open_one_is_not(dim: int) -> None:
    d = _domains()[dim - 2]
    p = 0.7
    u = _random_u(d, 3)
    closed = FollowerPressure.on_selection(d, SurfaceNodes(), p)
    area = len(closed.facets) * (d.h * d.thickness if dim == 2 else d.h * d.h)
    assert np.linalg.norm(closed.resultant(u)) <= 1e-12 * p * area
    K = closed.stiffness(u).toarray()
    asym = np.abs(K - K.T).max() / np.abs(K).max()
    Ko = FollowerPressure.on_selection(d, _right(float(d.shape[0] * d.h)), p).stiffness(u).toarray()
    asym_open = np.abs(Ko - Ko.T).max() / np.abs(Ko).max()
    print(f"FL4 {dim}-D: closed {asym:.2e}, open {asym_open:.2e}")
    assert asym <= 1e-12
    assert asym_open >= 0.1


# ---------------------------------------------------------------------------------------------- FL5 / FL6
def _bar_supports(d: Domain) -> np.ndarray:
    X = d.node_coords()
    dim = d.dim
    left = np.flatnonzero(np.isclose(X[:, 0], 0.0))
    fixed = [dim * left]                                               # u_x = 0 on x = 0
    fixed.append(dim * left[np.isclose(X[left, 1], 0.0)] + 1)          # u_y = 0 on x = 0, y = 0
    if dim == 3:
        corner = left[np.isclose(X[left, 1], 0.0) & np.isclose(X[left, 2], 0.0)]
        fixed.append(dim * corner + 2)                                 # u_z = 0 at the origin
    return np.concatenate(fixed)


def _bar_stretch(d: Domain, p: float, follower: bool) -> tuple[float, float]:
    L = float(d.shape[0] * d.h)
    where = _right(L)
    fol = (FollowerPressure.on_selection(d, where, p),) if follower else ()
    ph = NonlinearElasticity(d, _bar_supports(d), nu=NU, material="svk", load_steps=4, rtol=1e-12, follower=fol)
    F = np.zeros(d.ndof) if follower else _dead(d, where, p)
    U = ph.solve_numpy(np.ones(ph.n_elements), F)[:, 0]
    X = d.node_coords()
    right = np.flatnonzero(np.isclose(X[:, 0], L))
    ux = U[d.dim * right]
    return 1.0 + float(ux.mean()) / L, float(ux.max() - ux.min())


def test_fl5_plane_stress_strip_stretch_matches_the_semi_analytical_solution() -> None:
    d = Domain((8, 3), h=1.0)
    p = -0.2

    def eq(l1: float) -> float:
        l2 = math.sqrt(1.0 - NU * (l1 * l1 - 1.0))
        return l1 * (l1 * l1 - 1.0) / 2.0 + p * l2
    ref = brentq(eq, 1.0, 1.5, xtol=1e-15, rtol=1e-15)
    lam, spread = _bar_stretch(d, p, follower=True)
    lam_dead, _ = _bar_stretch(d, p, follower=False)
    print(f"FL5: lambda1 {lam:.12f}, reference {ref:.12f}, dead {lam_dead:.12f}, spread {spread:.2e}")
    assert abs(lam - ref) <= 1e-10 * ref
    assert spread <= 1e-10 * 8.0
    assert abs(lam_dead - lam) >= 1e-3 * lam                          # FL5b


def test_fl6_3d_bar_stretch_matches_the_semi_analytical_solution() -> None:
    d = Domain((6, 2, 2), h=1.0)
    p = -0.2

    def eq(l1: float) -> float:
        e11 = (l1 * l1 - 1.0) / 2.0
        return l1 * e11 + p * (1.0 - 2.0 * NU * e11)
    ref = brentq(eq, 1.0, 1.5, xtol=1e-15, rtol=1e-15)
    lam, spread = _bar_stretch(d, p, follower=True)
    print(f"FL6: lambda1 {lam:.12f}, reference {ref:.12f}, spread {spread:.2e}")
    assert abs(lam - ref) <= 1e-10 * ref


# ---------------------------------------------------------------------------------------------- FL7
def _cantilever(p: float = 0.05) -> tuple[NonlinearElasticity, np.ndarray, np.ndarray]:
    d = Domain((12, 4), h=1.0)
    X = d.node_coords()
    left = np.flatnonzero(np.isclose(X[:, 0], 0.0))
    top = Where(lambda Y: Y[:, 1] >= 4.0 - 1e-9, label="top")
    fp = FollowerPressure.on_selection(d, top, p)
    ph = NonlinearElasticity(d, (2 * left[:, None] + np.arange(2)).ravel(), nu=NU, material="svk", load_steps=4,
                             rtol=1e-12, follower=(fp,))
    tip = np.flatnonzero(np.isclose(X[:, 0], 12.0))
    g = np.zeros((d.ndof, 1))
    g[2 * tip + 1, 0] = 1.0
    E = 0.5 + 0.5 * np.random.default_rng(7).random(ph.n_elements)
    return ph, g, E


def _fl7(p: float) -> None:
    ph, g, E = _cantilever(p)
    F = np.zeros((ph.domain.ndof, 1))
    U = ph.solve_numpy(E, F)
    dE = ph.adjoint_gradient(E, U, g)
    picks = [0, 5, 17, 30, 47]
    fd = []
    for e in picks:
        step = 1e-6 * E[e]
        Ep, Em = E.copy(), E.copy()
        Ep[e] += step
        Em[e] -= step
        fd.append(float(g[:, 0] @ (ph.solve_numpy(Ep, F)[:, 0] - ph.solve_numpy(Em, F)[:, 0])) / (2 * step))
    fd_arr = np.array(fd)
    err = np.abs(dE[picks] - fd_arr).max() / np.abs(fd_arr).max()
    # FL7b (negative control): the adjoint solved with the tangent itself instead of its transpose
    st = ph.element_state(U[:, 0], E, None, need_K=True, need_dE=True)
    Af = ph.full_tangent(ph._assemble_mat(st["K"]), U[:, 0], 1.0)
    lam = np.zeros(ph.domain.ndof)
    lam[ph.free] = spla.spsolve(Af.tocsc(), g[ph.free, 0])
    wrong = -np.einsum("ep,ep->e", lam[ph.edof], st["dfdE"])
    err_wrong = np.abs(wrong[picks] - fd_arr).max() / np.abs(fd_arr).max()
    print(f"FL7 (p = {p}): adjoint {err:.2e}, untransposed {err_wrong:.2e}")
    assert err <= 1e-6
    assert err_wrong >= 1e-3


@pytest.mark.xfail(strict=True, raises=NonlinearConvergenceError, reason=(
    "pre-registered FL7/FL7b could not be evaluated on the first run: at p = 0.05 Newton stops at load factor 0.18 "
    "(the dead pressure also stops, at 0.57; at p = 0.02 at 0.45 / 0.65: docs/olcumler/takipci_yuk_tani.txt). The "
    "load was chosen too large for this 12 x 4 cantilever (linear tip deflection about 2.7 x its length); the "
    "post hoc test below uses p = 0.005 with the same thresholds"))
def test_fl7_design_gradient_against_central_differences() -> None:
    _fl7(0.05)


def test_fl7_posthoc_design_gradient_at_a_load_the_solver_reaches() -> None:
    """Post hoc (after the first run): FL7/FL7b at p = 0.005 (tip deflection about 0.3 x the length), same thresholds."""
    _fl7(0.005)


# ---------------------------------------------------------------------------------------------- FL8
def test_fl8_refusals() -> None:
    d = Domain((6, 2), h=1.0)
    other = Domain((6, 2), h=1.0)
    X = d.node_coords()
    left = np.flatnonzero(np.isclose(X[:, 0], 0.0))
    fixed = (2 * left[:, None] + np.arange(2)).ravel()
    fp = FollowerPressure.on_selection(d, _right(6.0), 0.01)
    with pytest.raises(ValueError, match="finite-strain"):
        NonlinearElasticity(d, fixed, material=LinearElastic(np.eye(3)), follower=(fp,))
    with pytest.raises(ValueError):
        NonlinearElasticity(d, fixed, material=J2Plasticity(NU, 0.01), follower=(fp,))
    with pytest.raises(ValueError, match="merit energy"):
        NonlinearElasticity(d, fixed, merit="energy", follower=(fp,))
    with pytest.raises(ValueError, match="same domain"):
        NonlinearElasticity(other, fixed, follower=(fp,))
    ph = NonlinearElasticity(d, fixed, follower=(fp,))
    with pytest.raises(ValueError, match="one load case"):
        ph.solve_numpy(np.ones(ph.n_elements), np.zeros((d.ndof, 2)))
    with pytest.raises(ValueError, match="follower"):
        ph.continuation_problem(np.ones(ph.n_elements), np.zeros(d.ndof))


# ---------------------------------------------------------------------------------------------- FL9
def test_fl9_yaml_follower_pressure() -> None:
    from test_model_epoch import CFG
    cfg = copy.deepcopy(CFG)
    cfg["physics"].update({"follower_where": {"type": "plane", "axis": "y", "at": "max"}, "follower_p": 0.002})
    st = build_setup(cfg).study
    assert len(st.physics.follower) == 1 and len(st.physics.follower[0].facets) == 16
    r = st.run(max_iter=3)
    assert np.isfinite(r.objective)
    bad = copy.deepcopy(CFG)
    bad["physics"].update({"follower_p": 0.002})
    with pytest.raises(ConfigError):
        build_setup(bad)
