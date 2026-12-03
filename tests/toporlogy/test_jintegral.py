"""ASM L2b: J-integral and interaction integral by the domain method (preregistration
docs/foundations/prereg/ASM_L2b_jintegral.md; check IDs JI01–JI07)."""
from __future__ import annotations

import numpy as np
import pytest

from toporlogy.core.linear_elastic import isotropic_plane_strain, isotropic_plane_stress
from toporlogy.fem.mesh.jintegral import (crack_mesh, domain_integrals, effective_modulus, plateau_weight,
                                          williams_displacement, williams_stress)
from toporlogy.fem.mesh.mesh import Mesh, rectangle
from toporlogy.fem.mesh.problem import Dirichlet, ElasticProblem

E, NU = 1000.0, 0.3
DOMAINS = [(0.25, 0.5), (0.375, 0.625), (0.5, 0.75), (0.25, 0.875)]
MODES = [(1.0, 0.0), (0.0, 1.0), (1.0, 0.5)]


def D_of(plane: str) -> np.ndarray:
    return isotropic_plane_strain(E, NU) if plane == "strain" else isotropic_plane_stress(E, NU)


def j_exact(kI: float, kII: float, plane: str) -> float:
    return (kI * kI + kII * kII) / effective_modulus(E, NU, plane)


def rot(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def kfield(n: int, kI: float, kII: float, plane: str = "strain", element: str = "Q9", angle: float = 0.0) -> dict:
    """Square [-1, 1]² with a crack from (-1, 0) to the tip (0, 0), rotated by ``angle``; the Williams displacement is
    prescribed on the outer boundary (the crack faces stay free)."""
    base = rectangle(n, n, 2.0, 2.0, element, origin=(-1.0, -1.0))
    n0 = base.n_nodes
    cm = crack_mesh(base, (0.0, 0.0))
    P0 = cm.points.copy()
    lower = (np.abs(P0[:, 1]) <= 1e-12) & (P0[:, 0] < 0) & (np.arange(len(P0)) < n0)
    P0[lower, 1] = -0.0                                           # lower crack face: θ = −π
    Rm = rot(angle)
    mesh = Mesh(cm.points @ Rm.T, cm.cells, cm.element)
    prob = ElasticProblem(mesh, D_of(plane))
    outer = np.flatnonzero(np.abs(cm.points).max(axis=1) >= 1.0 - 1e-12)
    U = williams_displacement(P0[outer], kI, kII, E, NU, plane) @ Rm.T
    dofs = (2 * outer[:, None] + np.arange(2)).ravel()
    u = prob.solve(np.zeros(prob.ndof), Dirichlet([(dofs, U.ravel())])).u[:, 0]
    return {"prob": prob, "u": u, "dir": Rm[:, 0], "tip": np.zeros(2)}


def integrals(case: dict, r_in: float, r_out: float, plane: str = "strain"):
    return domain_integrals(case["prob"], case["u"], case["tip"], case["dir"], r_in, r_out, E=E, nu=NU, plane=plane)


def stress_from_gradient(H: np.ndarray, plane: str) -> np.ndarray:
    eps = 0.5 * (H + np.swapaxes(H, -1, -2))
    v = np.stack([eps[:, 0, 0], eps[:, 1, 1], 2 * eps[:, 0, 1]], axis=-1) @ D_of(plane).T
    S = np.empty_like(H)
    S[:, 0, 0], S[:, 1, 1], S[:, 0, 1], S[:, 1, 0] = v[:, 0], v[:, 1], v[:, 2], v[:, 2]
    return S


def fd_gradient(f, x: np.ndarray, rel: float = 1e-5) -> np.ndarray:
    """Central differences of f (n, ...) at x (n, 2): result (n, ..., 2)."""
    h = rel * np.hypot(x[:, 0], x[:, 1])
    cols = []
    for j in range(2):
        e = np.zeros(2)
        e[j] = 1.0
        hh = h.reshape((-1,) + (1,) * (f(x).ndim - 1))
        cols.append((f(x + h[:, None] * e) - f(x - h[:, None] * e)) / (2 * hh))
    return np.stack(cols, axis=-1)


@pytest.fixture(scope="module")
def mode_i() -> dict:
    return {n: kfield(n, 1.0, 0.0) for n in (16, 32, 64)}


# --------------------------------------------------------------------------------------------------------- JI01
def test_JI01_williams_field_self_consistency():
    rng = np.random.default_rng(0)
    r = rng.uniform(0.1, 1.0, 200)
    t = rng.uniform(-0.99 * np.pi, 0.99 * np.pi, 200)
    x = np.column_stack([r * np.cos(t), r * np.sin(t)])
    gl, wl = np.polynomial.legendre.leggauss(200)
    th, wt = np.pi * gl, np.pi * wl
    rc = 0.5
    xc = np.column_stack([rc * np.cos(th), rc * np.sin(th)])
    nrm = np.column_stack([np.cos(th), np.sin(th)])
    worst = {"const": 0.0, "eq": 0.0, "face": 0.0, "J": 0.0}
    for plane in ("strain", "stress"):
        for kI, kII in MODES:
            S = williams_stress(x, kI, kII)
            H = fd_gradient(lambda p: williams_displacement(p, kI, kII, E, NU, plane), x)
            worst["const"] = max(worst["const"], float(np.abs(stress_from_gradient(H, plane) - S).max()
                                                       / np.abs(S).max()))
            dS = fd_gradient(lambda p: williams_stress(p, kI, kII), x)
            div = np.einsum("nijj->ni", dS)
            worst["eq"] = max(worst["eq"], float((np.abs(div) * r[:, None]).max() / np.abs(S).max()))
            for sgn in (1.0, -1.0):
                xf = np.column_stack([-r, np.full_like(r, sgn * 0.0)])
                Sf = williams_stress(xf, kI, kII)
                ref = np.hypot(kI, kII) / np.sqrt(2 * np.pi * r)
                worst["face"] = max(worst["face"], float((np.abs(Sf[:, :, 1]).max(axis=1) / ref).max()))
            Sc = williams_stress(xc, kI, kII)
            Hc = fd_gradient(lambda p: williams_displacement(p, kI, kII, E, NU, plane), xc)
            Ec = 0.5 * (Hc + np.swapaxes(Hc, -1, -2))
            W = 0.5 * np.einsum("nij,nij->n", Sc, Ec)
            integrand = W * nrm[:, 0] - np.einsum("nij,nj,ni->n", Sc, nrm, Hc[:, :, 0])
            J = float(np.sum(integrand * rc * wt))
            worst["J"] = max(worst["J"], abs(J / j_exact(kI, kII, plane) - 1.0))
    print(f"\nJI01 sigma vs C eps(u) {worst['const']:.1e}; equilibrium r|div sigma|/|sigma| {worst['eq']:.1e}; "
          f"face traction {worst['face']:.1e}; contour J {worst['J']:.1e}")
    assert worst["const"] <= 1e-6 and worst["eq"] <= 1e-6 and worst["face"] <= 1e-12 and worst["J"] <= 1e-8


# --------------------------------------------------------------------------------------------------------- JI02
def test_JI02_path_independence_and_refinement(mode_i):
    Je = j_exact(1.0, 0.0, "strain")
    err = {n: np.array([integrals(c, *d).J / Je - 1.0 for d in DOMAINS]) for n, c in mode_i.items()}
    for n, e in err.items():
        print(f"\nJI02 Q9 n={n}: J/J_exact - 1 per domain " + ", ".join(f"{v:+.2e}" for v in e))
    fine = err[64]
    spread = float(fine.max() - fine.min())
    mono = bool(np.all(np.abs(err[32]) <= np.abs(err[16])) and np.all(np.abs(err[64]) <= np.abs(err[32])))
    order = np.log2(np.abs(err[32]) / np.abs(err[64]))
    print(f"JI02 finest max |err| {np.abs(fine).max():.2e}, spread {spread:.2e}, monotone {mono}, observed order "
          + ", ".join(f"{v:.2f}" for v in order))
    assert np.abs(fine).max() <= 1e-2 and spread <= 5e-3 and mono


# --------------------------------------------------------------------------------------------------------- JI03
def test_JI03_triangles():
    c = kfield(64, 1.0, 0.0, element="T6")
    Je = j_exact(1.0, 0.0, "strain")
    e = np.array([integrals(c, *d).J / Je - 1.0 for d in DOMAINS])
    print("\nJI03 T6 n=64: J/J_exact - 1 per domain " + ", ".join(f"{v:+.2e}" for v in e))
    assert np.abs(e).max() <= 1e-2


# --------------------------------------------------------------------------------------------------------- JI04
def test_JI04_mixed_mode_interaction_integral():
    rows = []
    ok = True
    for kI, kII in [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, -0.5)]:
        c = kfield(64, kI, kII)
        r = integrals(c, 0.25, 0.75)
        assert r.K_I is not None and r.K_II is not None
        kn = np.hypot(kI, kII)
        eI, eII = abs(r.K_I - kI) / kn, abs(r.K_II - kII) / kn
        cons = abs(r.J - (r.K_I ** 2 + r.K_II ** 2) / effective_modulus(E, NU, "strain")) / r.J
        rows.append((kI, kII, r.K_I, r.K_II, eI, eII, cons))
        ok = ok and eI <= 1e-2 and eII <= 1e-2 and cons <= 2e-2
        if kII == 0.0:
            ok = ok and abs(r.K_II) <= 1e-8 * kn
        if kI == 0.0:
            ok = ok and abs(r.K_I) <= 1e-8 * kn
    for row in rows:
        print("\nJI04 (K_I, K_II) = ({:+.1f}, {:+.1f}): computed ({:+.5f}, {:+.5f}), errors {:.1e}, {:.1e}; "
              "J vs (K_I^2+K_II^2)/E' {:.1e}".format(*row))
    assert ok


# --------------------------------------------------------------------------------------------------------- JI05
def test_JI05_rotation_invariance_and_plane_stress():
    a = integrals(kfield(32, 1.0, 0.5), 0.25, 0.75)
    b = integrals(kfield(32, 1.0, 0.5, angle=np.pi / 6), 0.25, 0.75)
    assert a.K_I is not None and a.K_II is not None and b.K_I is not None and b.K_II is not None
    kn = np.hypot(1.0, 0.5)
    rinv = max(abs(a.K_I - b.K_I) / kn, abs(a.K_II - b.K_II) / kn, abs(a.J - b.J) / a.J)
    ps = integrals(kfield(64, 1.0, 0.5, plane="stress"), 0.25, 0.75, plane="stress")
    assert ps.K_I is not None and ps.K_II is not None
    eps_ = max(abs(ps.K_I - 1.0) / kn, abs(ps.K_II - 0.5) / kn)
    ej = abs(ps.J / j_exact(1.0, 0.5, "stress") - 1.0)
    print(f"\nJI05 rotation by 30 deg: max relative change of K_I, K_II, J {rinv:.1e}; plane stress n=64: K errors "
          f"{eps_:.1e}, J error {ej:.1e}")
    assert rinv <= 1e-8 and eps_ <= 1e-2 and ej <= 1e-2


# --------------------------------------------------------------------------------------------------------- JI06
@pytest.mark.xfail(strict=True, reason="ASM_L2b run 1 (test design): the rigid translation was required to give "
                   "exactly 0, but sum_n dN_n/dx vanishes only to roundoff (max 3.1e-17); post hoc JI06b")
def test_JI06_negative_controls_and_refusals():
    mesh = rectangle(16, 16, 2.0, 2.0, "Q9", origin=(-1.0, -1.0))
    prob = ElasticProblem(mesh, D_of("strain"))
    G = np.array([[2e-3, 1e-3], [-5e-4, -1e-3]])                  # uniform gradient with rotation
    u = (mesh.points @ G.T).ravel()
    eps = 0.5 * (G + G.T)
    sig0 = float(np.abs(D_of("strain") @ np.array([eps[0, 0], eps[1, 1], 2 * eps[0, 1]])).max())
    unc = abs(domain_integrals(prob, u, (0.0, 0.0), (1.0, 0.0), 0.25, 0.75).J) / (sig0 * sig0 / E)
    c = kfield(16, 0.0, 0.0)
    pts = c["prob"].mesh.points
    ut = np.tile([1e-3, -5e-4], len(pts))
    rt = domain_integrals(c["prob"], ut, (0.0, 0.0), (1.0, 0.0), 0.25, 0.75, E=E, nu=NU, plane="strain")
    assert rt.K_I is not None and rt.K_II is not None
    ur = (np.column_stack([1e-3 - 2e-3 * pts[:, 1], -5e-4 + 2e-3 * pts[:, 0]])).ravel()
    rr = domain_integrals(c["prob"], ur, (0.0, 0.0), (1.0, 0.0), 0.25, 0.75, E=E, nu=NU, plane="strain")
    assert rr.K_I is not None and rr.K_II is not None
    trans = max(abs(rt.J), abs(rt.K_I), abs(rt.K_II))
    print(f"\nJI06 uncracked uniform field: |J|/(sigma0^2 L/E) {unc:.1e}; rigid translation on the cracked mesh: "
          f"max(|J|, |K_I|, |K_II|) {trans:.1e}; rigid rotation 2e-3: |J| {abs(rr.J):.1e}, K_I {rr.K_I:.1e}, "
          f"K_II {rr.K_II:.1e} (recorded)")
    assert unc <= 1e-10 and trans == 0.0 and abs(rr.J) <= 1e-12
    with pytest.raises(ValueError):
        plateau_weight(pts, (0.0, 0.0), 0.5, 0.5)
    with pytest.raises(ValueError):
        domain_integrals(c["prob"], ur, (0.0, 0.0), (0.0, 0.0), 0.25, 0.75)
    with pytest.raises(ValueError):
        domain_integrals(c["prob"], ur, (10.0, 10.0), (1.0, 0.0), 0.25, 0.75)
    with pytest.raises(ValueError):
        crack_mesh(mesh, (0.0, 0.03))


def test_JI06b_posthoc_negative_controls_roundoff_bound_and_refusals():
    """Post hoc (ASM_L2b run 1): JI06 with the rigid-translation bound at roundoff (1e-12 on the natural scale
    E |u| / sqrt(L) = 1 of this problem) instead of exact zero, and the refusals that run 1 did not reach."""
    mesh = rectangle(16, 16, 2.0, 2.0, "Q9", origin=(-1.0, -1.0))
    prob = ElasticProblem(mesh, D_of("strain"))
    G = np.array([[2e-3, 1e-3], [-5e-4, -1e-3]])
    u = (mesh.points @ G.T).ravel()
    eps = 0.5 * (G + G.T)
    sig0 = float(np.abs(D_of("strain") @ np.array([eps[0, 0], eps[1, 1], 2 * eps[0, 1]])).max())
    unc = abs(domain_integrals(prob, u, (0.0, 0.0), (1.0, 0.0), 0.25, 0.75).J) / (sig0 * sig0 / E)
    c = kfield(16, 0.0, 0.0)
    pts = c["prob"].mesh.points
    ut = np.tile([1e-3, -5e-4], len(pts))
    rt = domain_integrals(c["prob"], ut, (0.0, 0.0), (1.0, 0.0), 0.25, 0.75, E=E, nu=NU, plane="strain")
    assert rt.K_I is not None and rt.K_II is not None
    ur = (np.column_stack([1e-3 - 2e-3 * pts[:, 1], -5e-4 + 2e-3 * pts[:, 0]])).ravel()
    rr = domain_integrals(c["prob"], ur, (0.0, 0.0), (1.0, 0.0), 0.25, 0.75)
    trans = max(abs(rt.J), abs(rt.K_I), abs(rt.K_II))
    print(f"\nJI06b uncracked {unc:.1e}; rigid translation {trans:.1e}; rigid rotation |J| {abs(rr.J):.1e}")
    assert unc <= 1e-10 and trans <= 1e-12 and abs(rr.J) <= 1e-12
    with pytest.raises(ValueError):
        plateau_weight(pts, (0.0, 0.0), 0.5, 0.5)
    with pytest.raises(ValueError):
        domain_integrals(c["prob"], ur, (0.0, 0.0), (0.0, 0.0), 0.25, 0.75)
    with pytest.raises(ValueError):
        domain_integrals(c["prob"], ur, (10.0, 10.0), (1.0, 0.0), 0.25, 0.75)
    with pytest.raises(ValueError):
        crack_mesh(mesh, (0.0, 0.03))


# --------------------------------------------------------------------------------------------------------- JI07
def test_JI07_dcb_j_equals_compliance_energy_release_rate():
    MM = 1e-3
    Ld, h, a = 60 * MM, 1.5 * MM, 30 * MM
    nx, ny = 320, 16
    le = Ld / nx
    Es, nus = 70e9, 0.3
    D = isotropic_plane_strain(Es, nus)
    base = rectangle(nx, ny, Ld, 2 * h, "Q9")

    def solve(crack: float):
        mesh = crack_mesh(base, (crack, h))
        prob = ElasticProblem(mesh, D)
        P = mesh.points

        def node(x, y):
            return int(np.argmin(np.hypot(P[:, 0] - x, P[:, 1] - y)))

        up, lo, far = node(0.0, 1.5 * h), node(0.0, 0.5 * h), node(Ld, h)
        dofs = [2 * up + 1, 2 * lo + 1, 2 * lo, 2 * far + 1]
        delta = 1e-4
        s = prob.solve(np.zeros(prob.ndof), Dirichlet([(dofs, [delta / 2, -delta / 2, 0.0, 0.0])]))
        Pload = float(s.reactions[2 * up + 1, 0])
        return prob, s.u[:, 0], delta / Pload, Pload

    prob, u, C, Pl = solve(a)
    Cp = (solve(a + 2 * le)[2] - solve(a - 2 * le)[2]) / (4 * le)
    G = Pl * Pl / 2.0 * Cp
    doms = [(2 * le, 6 * le), (3 * le, 8 * le), (4 * le, 12 * le)]
    Js = np.array([domain_integrals(prob, u, (a, h), (1.0, 0.0), *d).J for d in doms])
    e = Js / G - 1.0
    print(f"\nJI07 DCB a = {a / MM:.1f} mm, Q9 {nx}x{ny}: P {Pl:.4e} N, C {C:.4e} m/N, G (compliance) {G:.5e} J/m^2; "
          "J/G - 1 per domain " + ", ".join(f"{v:+.2e}" for v in e) + f"; spread {e.max() - e.min():.1e}")
    assert np.abs(e).max() <= 1e-2 and float(e.max() - e.min()) <= 5e-3
