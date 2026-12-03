"""ASM P1: variational phase-field fracture, AT1/AT2, spectral split, staggered bound-constrained solve
(preregistration docs/foundations/prereg/ASM_P1_phase_field.md; check IDs PF01–PF07)."""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest

from toporlogy.core.phase_field import degradation, split_energy
from toporlogy.fem.mesh.history import StepRejected
from toporlogy.fem.mesh.linear import Factorization
from toporlogy.fem.mesh.mesh import box, perturb, rectangle
from toporlogy.fem.mesh.phase_field import PhaseFieldProblem
from toporlogy.fem.mesh.problem import ElasticProblem

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203-p1:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


E, NU, GC, K_RES = 210e9, 0.3, 2.7e3, 1e-9
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
M = LAM + 2 * MU
ELL = 0.1
E_C = math.sqrt(3 * GC / (8 * (1 - K_RES) * M * ELL))
I3 = np.eye(3)


def D_voigt(dim: int) -> np.ndarray:
    if dim == 2:
        return np.array([[M, LAM, 0.0], [LAM, M, 0.0], [0.0, 0.0, MU]])
    D = np.zeros((6, 6))
    D[:3, :3] = LAM
    D[np.arange(3), np.arange(3)] = M
    D[np.arange(3, 6), np.arange(3, 6)] = MU
    return D


def iso4() -> np.ndarray:
    I4s = 0.5 * (np.einsum("ik,jl->ijkl", I3, I3) + np.einsum("il,jk->ijkl", I3, I3))
    return LAM * np.einsum("ij,kl->ijkl", I3, I3) + 2 * MU * I4s


def d_at2(psi: float, k: float = K_RES) -> float:
    return 2 * (1 - k) * psi / (2 * (1 - k) * psi + GC / ELL)


def d_at1(psi: float, k: float = K_RES) -> float:
    return max(0.0, 1.0 - 3 * GC / (16 * (1 - k) * ELL * psi)) if psi > 0 else 0.0


def g_of(d: float, k: float = K_RES) -> float:
    return k + (1 - k) * (1 - d) ** 2


# --------------------------------------------------------------------------------------------- helpers
def homog_box(model: str, split: str = "spectral", irreversible: bool = True):
    m = perturb(box(2, 2, 2), 0.08, seed=3)
    return m, PhaseFieldProblem(m, E, NU, GC, ELL, model=model, split=split, k=K_RES, irreversible=irreversible)


def affine_bc(m, eps: np.ndarray):
    nodes = m.boundary_nodes()
    U = m.points @ eps.T
    dofs = np.concatenate([3 * nodes + c for c in range(3)])
    vals = np.concatenate([U[nodes, c] for c in range(3)])
    o = np.argsort(dofs)
    return dofs[o], vals[o]


def uni(e: float) -> np.ndarray:
    return np.diag([e, 0.0, 0.0])


def shear(gam: float) -> np.ndarray:
    eps = np.zeros((3, 3))
    eps[0, 1] = eps[1, 0] = gam / 2
    return eps


def strip(model: str, L: float, h_over_l: float):
    nx = int(round(2 * L / (h_over_l * ELL)))
    m = rectangle(nx, 1, 2 * L, 0.05, element="Q4")
    pf = PhaseFieldProblem(m, E, NU, GC, ELL, model=model, k=K_RES)
    crack = np.flatnonzero(np.isclose(m.points[:, 0], L))
    d, kkt, _ = pf.solve_d(np.zeros(pf.nu_dof), np.zeros(pf.nd), np.zeros(pf.nd), 1.0,
                           prescribed=(crack, np.ones(len(crack))), tol=1e-12)
    return m, pf, d, kkt


# --------------------------------------------------------------------------------------------------------- PF01
def test_PF01_zero_damage_reproduces_elastic_fe():
    print()
    for name, mesh in (("Q4", perturb(rectangle(4, 3, 1.0, 0.75), 0.05, seed=1)),
                       ("H8", perturb(box(3, 2, 2), 0.05, seed=2))):
        dim = mesh.dim
        pf = PhaseFieldProblem(mesh, E, NU, GC, ELL, model="AT2", k=K_RES)
        ep = ElasticProblem(mesh, D_voigt(dim))
        u_any = 1e-3 * RNG.uniform(-1, 1, pf.nu_dof)
        Kuu, _, _ = pf.tangent(u_any, np.zeros(pf.nd))
        Kel = ep.K
        eK = float(abs(Kuu - Kel).max() / abs(Kel).max())
        P = mesh.points
        bot = np.flatnonzero(np.isclose(P[:, 1], 0.0))
        top = np.flatnonzero(np.isclose(P[:, 1], P[:, 1].max()))
        dofs = np.concatenate([dim * bot + c for c in range(dim)] + [dim * top + c for c in range(dim)])
        U = np.zeros((mesh.n_nodes, dim))
        U[top, 1] = 2e-5 * (2 * P[top, 0] - 1.0)                  # tension on the right, compression on the left
        U[top, 0] = 1e-5
        vals = np.concatenate([U[bot, c] for c in range(dim)] + [U[top, c] for c in range(dim)])
        o = np.argsort(dofs)
        dofs, vals = dofs[o], vals[o]
        u, _ = pf.solve_u(np.zeros(pf.nd), np.zeros(pf.nu_dof), (dofs, vals), tol=1e-13)
        fixed = np.zeros(pf.nu_dof, bool)
        fixed[dofs] = True
        fr = np.flatnonzero(~fixed)
        u_el = np.zeros(pf.nu_dof)
        u_el[dofs] = vals
        u_el[fr] = Factorization(Kel[fr][:, fr], "spd").solve(-(Kel[fr][:, dofs] @ vals))
        eu = float(np.abs(u - u_el).max() / np.abs(u_el).max())
        pf1 = PhaseFieldProblem(mesh, E, NU, GC, ELL, model="AT1", k=K_RES)
        r = pf1.step((dofs, vals), tol=1e-11)
        psi_max = float(split_energy(pf1.strains(r.u), LAM, MU).psi_plus.max())
        eu1 = float(np.abs(r.u - u_el).max() / np.abs(u_el).max())
        print(f"PF01 {name}: K vs elastic {eK:.2e}; u vs elastic {eu:.2e}; AT1 step: max psi+/psi_c "
              f"{psi_max / (3 * GC / (16 * ELL)):.3f}, d max {r.d.max():.1e}, u {eu1:.2e}")
        assert eK <= 1e-12 and eu <= 1e-10
        assert np.all(r.d == 0.0) and eu1 <= 1e-10


# --------------------------------------------------------------------------------------------------------- PF02
def test_PF02_at2_profile_and_surface_energy():
    L = 10 * ELL
    errs, nod = {}, {}
    for a in (1.0, 0.5, 0.25, 0.125):
        m, pf, d, kkt = strip("AT2", L, a)
        x = m.points[:, 0]
        exact = np.cosh((L - np.abs(x - L)) / ELL) / math.cosh(L / ELL)
        Gam = GC * 0.05 * math.tanh(L / ELL)
        Gh = pf.energy(np.zeros(pf.nu_dof), d)["fracture"]
        assert Gh >= Gam * (1 - 1e-12)
        errs[a] = abs(Gh - Gam) / Gam
        nod[a] = float(np.abs(d - exact).max())
    orders = [math.log2(errs[a] / errs[a / 2]) for a in (0.5, 0.25)]
    print(f"\nPF02 AT2 energy errors {errs}, orders {orders}, nodal {nod}")
    assert errs[0.25] <= 2e-2 and errs[0.125] <= 2e-2
    assert all(1.8 <= q <= 2.2 for q in orders)
    assert nod[0.125] <= 5e-3


# --------------------------------------------------------------------------------------------------------- PF03
def test_PF03_at1_profile_and_initiation_thresholds():
    L = 5 * ELL
    errs, nod = {}, {}
    for a in (1.0, 0.5, 0.25, 0.125):
        m, pf, d, kkt = strip("AT1", L, a)
        s = np.abs(m.points[:, 0] - L)
        exact = np.where(s <= 2 * ELL, (1 - s / (2 * ELL)) ** 2, 0.0)
        Gam = GC * 0.05
        Gh = pf.energy(np.zeros(pf.nu_dof), d)["fracture"]
        assert Gh >= Gam * (1 - 1e-12)
        assert np.all(d[s >= 2 * ELL + 2 * a * ELL - 1e-12] == 0.0)
        assert np.all((d >= 0.0) & (d <= 1.0))
        errs[a] = abs(Gh - Gam) / Gam
        nod[a] = float(np.abs(d - exact).max())
    order = math.log2(errs[0.25] / errs[0.125])
    print(f"\nPF03 AT1 energy errors {errs}, order (1/4, 1/8) {order:.3f}, nodal {nod}")
    assert errs[0.25] <= 2e-2 and errs[0.125] <= 2e-2 and order >= 1.5 and nod[0.125] <= 1e-2
    worst_d = worst_s = 0.0
    m, pf = homog_box("AT1")
    for r_ in (0.5, 0.99, 1.01, 1.2, 1.5, 2.0, 3.0):
        e = r_ * E_C
        res = pf.step(affine_bc(m, uni(e)), tol=1e-11)
        dq = pf.point_damage(res.d)
        s11 = pf.stress(res.u, res.d)[:, 0, 0]
        if r_ < 1:
            assert np.all(res.d == 0.0)
            worst_s = max(worst_s, float(np.abs(s11 - M * e).max() / (M * e)))
        else:
            dr = d_at1(0.5 * M * e * e)
            worst_d = max(worst_d, float(np.abs(dq - dr).max()))
            worst_s = max(worst_s, float(np.abs(s11 - g_of(dr) * M * e).max() / (g_of(dr) * M * e)))
            assert dq.min() > 0.0
    m, pf = homog_box("AT2")
    for r_ in (0.01, 0.5, 1.0, 2.0, 3.0):
        e = r_ * E_C
        res = pf.step(affine_bc(m, uni(e)), tol=1e-11)
        dq = pf.point_damage(res.d)
        s11 = pf.stress(res.u, res.d)[:, 0, 0]
        dr = d_at2(0.5 * M * e * e)
        assert dq.min() > 0.0
        worst_d = max(worst_d, float(np.abs(dq - dr).max()))
        worst_s = max(worst_s, float(np.abs(s11 - g_of(dr) * M * e).max() / (g_of(dr) * M * e)))
    print(f"PF03 homogeneous AT1/AT2: worst d {worst_d:.2e}, worst sigma11 {worst_s:.2e} (e_c = {E_C:.4e})")
    assert worst_d <= 1e-9 and worst_s <= 1e-9


# --------------------------------------------------------------------------------------------------------- PF04
def fd_check(split: str, eps: np.ndarray) -> tuple[float, float]:
    out = split_energy(eps[None], LAM, MU, split)
    es = ed = 0.0
    for sign, psi, sig, D in ((1, out.psi_plus, out.sig_plus, out.D_plus), (-1, out.psi_minus, out.sig_minus,
                                                                            out.D_minus)):
        for _ in range(3):
            H = RNG.normal(size=(3, 3))
            H = 0.5 * (H + H.T)
            H /= np.linalg.norm(H)
            an_s = float(np.einsum("ij,ij->", sig[0], H))
            an_d = np.einsum("ijkl,kl->ij", D[0], H)
            bs = bd = math.inf
            for h in (1e-6, 1e-7, 1e-8, 1e-9):
                hh = h * max(1e-3, float(np.linalg.norm(eps)))
                op = split_energy((eps + hh * H)[None], LAM, MU, split)
                om = split_energy((eps - hh * H)[None], LAM, MU, split)
                pp, pm = (op.psi_plus, om.psi_plus) if sign == 1 else (op.psi_minus, om.psi_minus)
                sp_, sm_ = (op.sig_plus, om.sig_plus) if sign == 1 else (op.sig_minus, om.sig_minus)
                fs = float(pp[0] - pm[0]) / (2 * hh)
                fd = (sp_[0] - sm_[0]) / (2 * hh)
                ref_s = max(abs(an_s), float(np.linalg.norm(sig[0])) * 1e-3, 1e-300)
                bs = min(bs, abs(fs - an_s) / ref_s)
                nd = float(np.linalg.norm(an_d))
                bd = min(bd, float(np.linalg.norm(fd - an_d)) / nd if nd > 0 else float(np.linalg.norm(fd)) / (MU))
            es, ed = max(es, bs), max(ed, bd)
    return es, ed


@pytest.mark.xfail(strict=True, reason="test design (ASM_P1 Result): the FD errors of sigma- and D- were measured relative to "
                   "their own norms, which are roundoff (sigma- ~3e-8 Pa, D- ~1e-5 Pa) at a positive definite random strain "
                   "where both vanish identically, so the ratio is 1 or ~1e6; the FE part never ran; post hoc PF04b "
                   "below")
def test_PF04_split_identities_tangent_and_compression():
    C4 = iso4()
    strains = [1e-3 * RNG.normal(size=(3, 3)) for _ in range(200)]
    strains = [0.5 * (s + s.T) for s in strains]
    rep = [1e-3 * I3, -1e-3 * I3, np.diag([1e-3, 1e-3, -5e-4]), np.diag([-1e-3, -1e-3, 5e-4]), shear(2e-3)]
    allst = np.array(strains + rep)
    o = split_energy(allst, LAM, MU, "spectral")
    sig = np.einsum("ijkl,nkl->nij", C4, allst)
    psi = 0.5 * np.einsum("nij,nij->n", sig, allst)
    e_sum = max(float(np.abs(o.psi_plus + o.psi_minus - psi).max() / psi.max()),
                float(np.abs(o.sig_plus + o.sig_minus - sig).max() / np.abs(sig).max()))
    sym = 0.0
    for D in (o.D_plus, o.D_minus):
        sym = max(sym, float(np.abs(D - np.swapaxes(D, 1, 2)).max()), float(np.abs(D - np.swapaxes(D, 3, 4)).max()),
                  float(np.abs(D - np.transpose(D, (0, 3, 4, 1, 2))).max()))
    sym /= 2 * MU
    efs = efd = 0.0
    for s in strains[:20] + rep[:4]:                       # pure shear sits on a kink (tr = 0, zero eigenvalue)
        a, b = fd_check("spectral", s)
        efs, efd = max(efs, a), max(efd, b)
    a, b = fd_check("none", strains[0])
    efs, efd = max(efs, a), max(efd, b)
    neg = split_energy(np.array([-np.abs(np.diag(RNG.uniform(1e-4, 1e-3, 3))) for _ in range(10)]), LAM, MU)
    pos = split_energy(np.array([np.diag(RNG.uniform(0, 1e-3, 3)) for _ in range(10)]), LAM, MU)
    sh = split_energy(shear(2e-3)[None], LAM, MU)
    psi_sh = MU * (2e-3) ** 2 / 2
    e_sh = max(abs(sh.psi_plus[0] - psi_sh / 2), abs(sh.psi_minus[0] - psi_sh / 2)) / psi_sh
    nn = split_energy(allst[:5], LAM, MU, "none")
    e_none = max(float(np.abs(nn.psi_plus - psi[:5]).max() / psi[:5].max()),
                 float(np.abs(nn.D_plus - C4).max() / (2 * MU)))
    print(f"\nPF04 split: sum {e_sum:.2e}, symmetry {sym:.2e}, FD sigma {efs:.2e}, FD D {efd:.2e}, "
          f"shear halves {e_sh:.2e}, none {e_none:.2e}")
    assert e_sum <= 1e-13 and sym <= 1e-14 and efs <= 1e-6 and efd <= 1e-6
    assert np.all(neg.psi_plus == 0.0) and np.all(pos.psi_minus == 0.0)
    assert e_sh <= 1e-13 and e_none <= 1e-13
    # FE, homogeneous, AT2
    m, pf = homog_box("AT2")
    r = pf.step(affine_bc(m, uni(-3 * E_C)), tol=1e-11)
    assert np.all(r.d == 0.0)
    m, pfn = homog_box("AT2", split="none")
    e = -3 * E_C
    rn = pfn.step(affine_bc(m, uni(e)), tol=1e-11)
    dn = float(np.abs(pfn.point_damage(rn.d) - d_at2(0.5 * M * e * e)).max())
    m, pft = homog_box("AT2")
    e = 3 * E_C
    rt = pft.step(affine_bc(m, uni(e)), tol=1e-11)
    dt = float(np.abs(pft.point_damage(rt.d) - d_at2(0.5 * M * e * e)).max())
    m, pfs = homog_box("AT2")
    gam = 4 * E_C
    rs = pfs.step(affine_bc(m, shear(gam)), tol=1e-11)
    dr = d_at2(MU * gam * gam / 4)
    ds = float(np.abs(pfs.point_damage(rs.d) - dr).max())
    s12 = pfs.stress(rs.u, rs.d)[:, 0, 1]
    ref = (g_of(dr) + 1) * MU * gam / 2
    es12 = float(np.abs(s12 - ref).max() / ref)
    print(f"PF04 FE: compression spectral d max {r.d.max():.1e}; none d err {dn:.2e}; tension d err {dt:.2e}; "
          f"shear d err {ds:.2e}, sigma12 err {es12:.2e} (d = {dr:.4f}, residual factor {(g_of(dr) + 1) / 2:.4f})")
    assert dn <= 1e-9 and dt <= 1e-9 and ds <= 1e-9 and es12 <= 1e-9


def test_PF04b_posthoc_fd_relative_to_full_stress_and_stiffness():
    """Post hoc (ASM_P1 Result, run 1): PF04 measured the FD error of σ⁻ and D⁻ relative to their own norms, which
    are roundoff (σ⁻ ≈ 3e-8 Pa, D⁻ ≈ 1e-5 Pa) at a positive definite strain where both vanish identically; here the
    FD errors are relative to the full stress ‖σ‖ and to ‖ℂ:H‖. Every other line and threshold is unchanged."""
    C4 = iso4()
    strains = [1e-3 * RNG.normal(size=(3, 3)) for _ in range(200)]
    strains = [0.5 * (s + s.T) for s in strains]
    rep = [1e-3 * I3, -1e-3 * I3, np.diag([1e-3, 1e-3, -5e-4]), np.diag([-1e-3, -1e-3, 5e-4]), shear(2e-3)]
    allst = np.array(strains + rep)
    o = split_energy(allst, LAM, MU, "spectral")
    sig = np.einsum("ijkl,nkl->nij", C4, allst)
    psi = 0.5 * np.einsum("nij,nij->n", sig, allst)
    e_sum = max(float(np.abs(o.psi_plus + o.psi_minus - psi).max() / psi.max()),
                float(np.abs(o.sig_plus + o.sig_minus - sig).max() / np.abs(sig).max()))
    sym = 0.0
    for D in (o.D_plus, o.D_minus):
        sym = max(sym, float(np.abs(D - np.swapaxes(D, 1, 2)).max()), float(np.abs(D - np.swapaxes(D, 3, 4)).max()),
                  float(np.abs(D - np.transpose(D, (0, 3, 4, 1, 2))).max()))
    sym /= 2 * MU
    efs = efd = 0.0
    for s in strains[:20] + rep[:4]:                       # pure shear sits on a kink (tr = 0, zero eigenvalue)
        a, b = fd_check_full("spectral", s)
        efs, efd = max(efs, a), max(efd, b)
    a, b = fd_check_full("none", strains[0])
    efs, efd = max(efs, a), max(efd, b)
    neg = split_energy(np.array([-np.abs(np.diag(RNG.uniform(1e-4, 1e-3, 3))) for _ in range(10)]), LAM, MU)
    pos = split_energy(np.array([np.diag(RNG.uniform(0, 1e-3, 3)) for _ in range(10)]), LAM, MU)
    sh = split_energy(shear(2e-3)[None], LAM, MU)
    psi_sh = MU * (2e-3) ** 2 / 2
    e_sh = max(abs(sh.psi_plus[0] - psi_sh / 2), abs(sh.psi_minus[0] - psi_sh / 2)) / psi_sh
    nn = split_energy(allst[:5], LAM, MU, "none")
    e_none = max(float(np.abs(nn.psi_plus - psi[:5]).max() / psi[:5].max()),
                 float(np.abs(nn.D_plus - C4).max() / (2 * MU)))
    print(f"\nPF04 split: sum {e_sum:.2e}, symmetry {sym:.2e}, FD sigma {efs:.2e}, FD D {efd:.2e}, "
          f"shear halves {e_sh:.2e}, none {e_none:.2e}")
    assert e_sum <= 1e-13 and sym <= 1e-14 and efs <= 1e-6 and efd <= 1e-6
    assert np.all(neg.psi_plus == 0.0) and np.all(pos.psi_minus == 0.0)
    assert e_sh <= 1e-13 and e_none <= 1e-13
    # FE, homogeneous, AT2
    m, pf = homog_box("AT2")
    r = pf.step(affine_bc(m, uni(-3 * E_C)), tol=1e-11)
    assert np.all(r.d == 0.0)
    m, pfn = homog_box("AT2", split="none")
    e = -3 * E_C
    rn = pfn.step(affine_bc(m, uni(e)), tol=1e-11)
    dn = float(np.abs(pfn.point_damage(rn.d) - d_at2(0.5 * M * e * e)).max())
    m, pft = homog_box("AT2")
    e = 3 * E_C
    rt = pft.step(affine_bc(m, uni(e)), tol=1e-11)
    dt = float(np.abs(pft.point_damage(rt.d) - d_at2(0.5 * M * e * e)).max())
    m, pfs = homog_box("AT2")
    gam = 4 * E_C
    rs = pfs.step(affine_bc(m, shear(gam)), tol=1e-11)
    dr = d_at2(MU * gam * gam / 4)
    ds = float(np.abs(pfs.point_damage(rs.d) - dr).max())
    s12 = pfs.stress(rs.u, rs.d)[:, 0, 1]
    ref = (g_of(dr) + 1) * MU * gam / 2
    es12 = float(np.abs(s12 - ref).max() / ref)
    print(f"PF04b FE: compression spectral d max {r.d.max():.1e}; none d err {dn:.2e}; tension d err {dt:.2e}; "
          f"shear d err {ds:.2e}, sigma12 err {es12:.2e} (d = {dr:.4f}, residual factor {(g_of(dr) + 1) / 2:.4f})")
    assert dn <= 1e-9 and dt <= 1e-9 and ds <= 1e-9 and es12 <= 1e-9



def fd_check_full(split: str, eps: np.ndarray) -> tuple[float, float]:
    """FD errors of σ± and D± relative to the full stress ‖σ(ε)‖ and to ‖ℂ:H‖ (post hoc measure, PF04b)."""
    out = split_energy(eps[None], LAM, MU, split)
    C4 = iso4()
    sig_full = float(np.linalg.norm(np.einsum("ijkl,kl->ij", C4, eps)))
    es = ed = 0.0
    for sign, sig, D in ((1, out.sig_plus, out.D_plus), (-1, out.sig_minus, out.D_minus)):
        for _ in range(3):
            H = RNG.normal(size=(3, 3))
            H = 0.5 * (H + H.T)
            H /= np.linalg.norm(H)
            an_s = float(np.einsum("ij,ij->", sig[0], H))
            an_d = np.einsum("ijkl,kl->ij", D[0], H)
            ref_d = float(np.linalg.norm(np.einsum("ijkl,kl->ij", C4, H)))
            bs = bd = math.inf
            for h in (1e-6, 1e-7, 1e-8, 1e-9):
                hh = h * max(1e-3, float(np.linalg.norm(eps)))
                op = split_energy((eps + hh * H)[None], LAM, MU, split)
                om = split_energy((eps - hh * H)[None], LAM, MU, split)
                pp, pm = (op.psi_plus, om.psi_plus) if sign == 1 else (op.psi_minus, om.psi_minus)
                sp_, sm_ = (op.sig_plus, om.sig_plus) if sign == 1 else (op.sig_minus, om.sig_minus)
                bs = min(bs, abs(float(pp[0] - pm[0]) / (2 * hh) - an_s) / sig_full)
                bd = min(bd, float(np.linalg.norm((sp_[0] - sm_[0]) / (2 * hh) - an_d)) / ref_d)
            es, ed = max(es, bs), max(ed, bd)
    return es, ed


# --------------------------------------------------------------------------------------------------------- PF05
def plate():
    m = perturb(rectangle(8, 4, 1.0, 0.5), 0.03, seed=5)
    P = m.points
    bot = np.flatnonzero(np.isclose(P[:, 1], 0.0))
    top = np.flatnonzero(np.isclose(P[:, 1], 0.5))
    corner = int(bot[np.argmin(P[bot, 0])])
    dofs = np.concatenate([2 * bot + 1, [2 * corner], 2 * top + 1])
    o = np.argsort(dofs)

    def bc(s: float):
        vals = np.concatenate([np.zeros(len(bot)), [0.0], s * E_C * 0.5 * P[top, 0]])
        return dofs[o], vals[o]
    return m, bc


def test_PF05_irreversibility_kkt_and_energy_decrease():
    m, pf = homog_box("AT2")
    ds = []
    kkts = []
    for r_ in (2.0, 1.0, 2.0, 3.0):
        res = pf.step(affine_bc(m, uni(r_ * E_C)), tol=1e-11)
        ds.append(res.d.copy())
        kkts.append(res.kkt)
    d2, d3 = d_at2(0.5 * M * (2 * E_C) ** 2), d_at2(0.5 * M * (3 * E_C) ** 2)
    e_rev = max(float(np.abs(ds[0] - d2).max()), float(np.abs(ds[3] - d3).max()))
    assert np.array_equal(ds[1], ds[0]) and np.array_equal(ds[2], ds[0])
    m, pfn = homog_box("AT2", irreversible=False)
    pfn.step(affine_bc(m, uni(2 * E_C)), tol=1e-11)
    rn = pfn.step(affine_bc(m, uni(1 * E_C)), tol=1e-11)
    e_neg = float(np.abs(rn.d - d_at2(0.5 * M * E_C ** 2)).max())
    print(f"\nPF05 homogeneous: d errors {e_rev:.2e}, KKT {max(kkts):.1e}; negative control d(e_c) err {e_neg:.2e}")
    assert e_rev <= 1e-9 and max(kkts) <= 1e-9 and e_neg <= 1e-9
    path = (0.5, 1.0, 1.5, 2.0, 1.0, 0.5, 1.5, 2.5)
    for irr in (True, False):
        mesh, bc = plate()
        pf2 = PhaseFieldProblem(mesh, E, NU, GC, ELL, model="AT2", k=K_RES, irreversible=irr)
        prev = np.zeros(pf2.nd)
        worst_inc, min_step, kmax, ns = 0.0, math.inf, 0.0, []
        for s in path:
            res = pf2.step(bc(s), tol=1e-10, max_stagger=3000)
            h = np.array(res.energy_history)
            worst_inc = max(worst_inc, float(np.max(np.diff(h), initial=0.0)) / abs(h).max())
            min_step = min(min_step, float((res.d - prev).min()))
            kmax = max(kmax, res.kkt)
            ns.append(res.n_stagger)
            prev = res.d.copy()
        print(f"PF05 2-D irreversible={irr}: min d increment {min_step:.3e}, max relative energy increase "
              f"{worst_inc:.1e}, KKT {kmax:.1e}, staggers {ns}, d max {prev.max():.3f}")
        assert kmax <= 1e-9 and worst_inc <= 1e-10
        if irr:
            assert min_step >= 0.0
        else:
            assert min_step < -1e-6


# --------------------------------------------------------------------------------------------------------- PF06
def test_PF06_residual_and_tangent_consistency():
    meshes = (("Q4", perturb(rectangle(2, 2, 0.4, 0.4), 0.03, seed=7)),
              ("T3", perturb(rectangle(2, 2, 0.4, 0.4, element="T3"), 0.03, seed=8)),
              ("H8", perturb(box(2, 2, 1, 0.4, 0.4, 0.2), 0.03, seed=9)),
              ("T4", perturb(box(2, 2, 1, 0.4, 0.4, 0.2, element="T4"), 0.03, seed=10)))
    worst = {"ru": 0.0, "rd": 0.0, "Kuu": 0.0, "Kud": 0.0, "Kdu": 0.0, "Kdd": 0.0, "sym": 0.0}
    for name, mesh in meshes:
        dim = mesh.dim
        sup = np.flatnonzero(np.isclose(mesh.points[:, 0], 0.0))
        fixed = np.zeros(mesh.n_nodes * dim, bool)
        fixed[np.concatenate([dim * sup + c for c in range(dim)])] = True
        fu = np.flatnonzero(~fixed)
        for model in ("AT1", "AT2"):
            for split in ("spectral", "none"):
                pf = PhaseFieldProblem(mesh, E, NU, GC, ELL, model=model, split=split, k=1e-3)
                u = np.zeros(pf.nu_dof)
                u[fu] = 1e-3 * 0.4 * RNG.uniform(-1, 1, len(fu))
                d = RNG.uniform(0.1, 0.9, pf.nd)
                ru, rd = pf.residual(u, d)
                Kuu, Kud, Kdd = pf.tangent(u, d)
                worst["sym"] = max(worst["sym"], float(abs(Kuu - Kuu.T).max() / abs(Kuu).max()),
                                   float(abs(Kdd - Kdd.T).max() / abs(Kdd).max()))
                for _ in range(4):
                    v = np.zeros(pf.nu_dof)
                    v[fu] = RNG.normal(size=len(fu))
                    v /= np.linalg.norm(v)
                    w = RNG.normal(size=pf.nd)
                    w /= np.linalg.norm(w)
                    best = dict.fromkeys(("ru", "rd", "Kuu", "Kud", "Kdu", "Kdd"), math.inf)
                    for h in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
                        hu = h * 4e-4
                        Pp = pf.energy(u + hu * v, d)["total"]
                        Pm = pf.energy(u - hu * v, d)["total"]
                        a = float(ru @ v)
                        best["ru"] = min(best["ru"], abs((Pp - Pm) / (2 * hu) - a) / (np.linalg.norm(ru[fu]) + 1e-300))
                        Qp = pf.energy(u, d + h * w)["total"]
                        Qm = pf.energy(u, d - h * w)["total"]
                        b = float(rd @ w)
                        best["rd"] = min(best["rd"], abs((Qp - Qm) / (2 * h) - b) / np.linalg.norm(rd))
                        rup, rdp = pf.residual(u + hu * v, d)
                        rum, rdm = pf.residual(u - hu * v, d)
                        x = Kuu @ v
                        best["Kuu"] = min(best["Kuu"], float(np.linalg.norm(((rup - rum) / (2 * hu) - x)[fu])
                                                             / np.linalg.norm(x[fu])))
                        y = Kud.T @ v
                        best["Kdu"] = min(best["Kdu"], float(np.linalg.norm((rdp - rdm) / (2 * hu) - y)
                                                             / np.linalg.norm(y)))
                        rup, rdp = pf.residual(u, d + h * w)
                        rum, rdm = pf.residual(u, d - h * w)
                        z = Kud @ w
                        best["Kud"] = min(best["Kud"], float(np.linalg.norm(((rup - rum) / (2 * h) - z)[fu])
                                                             / np.linalg.norm(z[fu])))
                        q = Kdd @ w
                        best["Kdd"] = min(best["Kdd"], float(np.linalg.norm((rdp - rdm) / (2 * h) - q)
                                                             / np.linalg.norm(q)))
                    for kk, vv in best.items():
                        worst[kk] = max(worst[kk], vv)
        print(f"\nPF06 after {name}: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()), end="")
    print()
    assert all(worst[k] <= 1e-6 for k in ("ru", "rd", "Kuu", "Kud", "Kdu", "Kdd"))
    assert worst["sym"] <= 1e-14


# --------------------------------------------------------------------------------------------------------- PF07
def test_PF07_rollback_and_refusals():
    mesh, bc = plate()
    pf = PhaseFieldProblem(mesh, E, NU, GC, ELL, model="AT2", k=K_RES)
    pf.step(bc(1.0), tol=1e-10, max_stagger=3000)
    pf.step(bc(1.5), tol=1e-10, max_stagger=3000)
    snap = (pf.u.copy(), pf.d.copy(), pf.d_committed.copy())
    with pytest.raises(StepRejected):
        pf.step(bc(2.0), tol=1e-10, max_stagger=1)
    assert np.array_equal(pf.u, snap[0]) and np.array_equal(pf.d, snap[1]) and np.array_equal(pf.d_committed, snap[2])
    r_retry = pf.step(bc(2.0), tol=1e-10, max_stagger=3000)
    fresh = PhaseFieldProblem(mesh, E, NU, GC, ELL, model="AT2", k=K_RES)
    fresh.step(bc(1.0), tol=1e-10, max_stagger=3000)
    fresh.step(bc(1.5), tol=1e-10, max_stagger=3000)
    r_fresh = fresh.step(bc(2.0), tol=1e-10, max_stagger=3000)
    assert np.array_equal(r_retry.u, r_fresh.u) and np.array_equal(r_retry.d, r_fresh.d)
    print(f"\nPF07 rollback: bitwise; retried step staggers {r_retry.n_stagger}")
    m = rectangle(2, 2)
    for kw in ({"Gc": 0.0}, {"ell": -1.0}, {"k": 0.0}, {"k": 1.0}, {"nu": 0.5}, {"model": "AT3"},
               {"split": "voldev"}):
        args = {"E": E, "nu": NU, "Gc": GC, "ell": ELL}
        args.update({k: v for k, v in kw.items() if k in args})
        extra = {k: v for k, v in kw.items() if k not in args}
        with pytest.raises(ValueError):
            PhaseFieldProblem(m, args["E"], args["nu"], args["Gc"], args["ell"], **extra)
    with pytest.raises(ValueError):
        pf.solve_d(np.zeros(pf.nu_dof), pf.d, pf.d_committed, 1.0, prescribed=(np.array([int(np.argmax(pf.d))]),
                                                                              np.array([0.0])))
    assert degradation(np.array([0.0, 1.0]), K_RES)[0][1] == K_RES
