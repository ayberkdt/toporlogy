"""Physical hyperelastic laws (``toporlogy.core.hyperelastic``): checks H01–H11, T02, T04, T06, T07, T08, T12, PS of
``docs/foundations/prereg/ASM_H1_hyperelastic.md`` (preregistered before this file was run).

Oracles are independent of the production derivatives: torch float64 autograd of energies written here from the
energy definitions, closed-form incompressible homogeneous stresses, the legacy unit-modulus neo-Hooke kernel at
isochoric states (cross-implementation), and central differences of the production stress. All constants are
synthetic.
"""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest
import torch
from scipy.optimize import brentq

from toporlogy.core import tensor as T
from toporlogy.core.constitutive import (InadmissibleState, Kinematics, MaterialRequest, energy_oracle,
                                         neo_hooke_response)
from toporlogy.core.hyperelastic import ArrudaBoyce, FiberTension, Gent, MooneyRivlin, Ogden, arruda_boyce_mu0

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Reseed RNG from the test's own name (draws independent of the test order)."""
    seed = zlib.crc32(f"20261203:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


MPA = 1.0e6
KAPPA = 50.0 * MPA
AB_COEF = (1.0 / 2.0, 1.0 / 20.0, 11.0 / 1050.0, 19.0 / 7000.0, 519.0 / 673750.0)   # ASM file 03
FIB_DIR = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
VA = np.array([p[0] for p in T.VOIGT_3D])
VB = np.array([p[1] for p in T.VOIGT_3D])
ONE6 = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
IDEV6 = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5]) - np.outer(ONE6, ONE6) / 3.0


def build(name: str, scale: float = 1.0):
    """The synthetic laws of the preregistration; ``scale`` multiplies every stress-like parameter (T07)."""
    s = scale
    if name == "mr":
        return MooneyRivlin(0.4 * MPA * s, 0.1 * MPA * s, KAPPA * s)
    if name == "ogden":
        return Ogden([0.6 * MPA * s, 0.004 * MPA * s, 0.012 * MPA * s], [1.3, 5.0, -2.0], KAPPA * s)
    if name == "gent":
        return Gent(1.0 * MPA * s, 5.0, KAPPA * s)
    if name == "ab":
        return ArrudaBoyce(1.0 * MPA * s, 8.0, KAPPA * s)
    if name == "fiber":
        return FiberTension(MooneyRivlin(0.4 * MPA * s, 0.1 * MPA * s, KAPPA * s), 2.0 * MPA * s, 1.5, FIB_DIR)
    raise KeyError(name)


LAWS = ["mr", "ogden", "gent", "ab", "fiber"]


# ------------------------------------------------------------------------------------------- torch oracle energies
def _E_from_voigt(Ev):
    rows = []
    for i in range(3):
        row = []
        for j in range(3):
            v = [k for k, (a, b) in enumerate(T.VOIGT_3D) if {a, b} == {i, j}][0]
            row.append(Ev[v] * (1.0 if i == j else 0.5))
        rows.append(torch.stack(row))
    return torch.stack(rows)


def oracle_energy(name: str, vol: str = "log"):
    """ψ(E_voigt) as a torch function written from the energy definitions (preregistration, Synthetic parameters)."""
    def iso_and_vol(C):
        J = torch.sqrt(torch.linalg.det(C))
        I1 = torch.trace(C)
        I2 = 0.5 * (I1 ** 2 - torch.trace(C @ C))
        I1b, I2b = J ** (-2.0 / 3.0) * I1, J ** (-4.0 / 3.0) * I2
        U = 0.5 * KAPPA * torch.log(J) ** 2 if vol == "log" else 0.5 * KAPPA * (J - 1.0) ** 2
        return J, I1b, I2b, U

    def psi(Ev):
        C = torch.eye(3, dtype=torch.float64) + 2.0 * _E_from_voigt(Ev)
        J, I1b, I2b, U = iso_and_vol(C)
        if name in ("mr", "fiber"):
            w = 0.4 * MPA * (I1b - 3.0) + 0.1 * MPA * (I2b - 3.0)
            if name == "fiber":
                a = torch.as_tensor(FIB_DIR)
                x = torch.relu(a @ C @ a - 1.0)
                w = w + 2.0 * MPA / (2.0 * 1.5) * (torch.exp(1.5 * x ** 2) - 1.0)
        elif name == "gent":
            w = -0.5 * 1.0 * MPA * 5.0 * torch.log(1.0 - (I1b - 3.0) / 5.0)
        elif name == "ab":
            w = sum(1.0 * MPA * c / 8.0 ** (i - 1) * (I1b ** i - 3.0 ** i) for i, c in enumerate(AB_COEF, start=1))
        elif name == "ogden":
            lam2 = torch.linalg.eigvalsh(C) * J ** (-2.0 / 3.0)           # squared isochoric stretches
            w = 0.0
            for mu, al in ((0.6 * MPA, 1.3), (0.004 * MPA, 5.0), (0.012 * MPA, -2.0)):
                w = w + 2.0 * mu / al ** 2 * (torch.sum(lam2 ** (al / 2.0)) - 3.0)
        else:
            raise KeyError(name)
        return w + U
    return psi


# ----------------------------------------------------------------------------------------------- helpers
def rand_rot() -> np.ndarray:
    return T.random_rotations(1, RNG)[0]


def rand_F(lo: float = 0.75, hi: float = 1.35) -> np.ndarray:
    Q = rand_rot()
    U = Q @ np.diag(RNG.uniform(lo, hi, 3)) @ Q.T
    return rand_rot() @ U


def ev(law, F, energy: bool = True):
    """Production S (3, 3), ℂ (6, 6), ψ at one deformation gradient F."""
    r = law.evaluate(Kinematics((F - np.eye(3))[None], "finite"), None, None, MaterialRequest(energy=energy))
    S = T.voigt_to_stress(r.stress[0])
    return S, r.tangent[0], (None if r.energy is None else float(r.energy[0]))


def F_from_C(C: np.ndarray) -> np.ndarray:
    w, Q = np.linalg.eigh(C)
    return (Q * np.sqrt(w)) @ Q.T


def ev_C(law, C):
    return ev(law, F_from_C(C), energy=False)


def rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def green_voigt(F: np.ndarray) -> np.ndarray:
    return T.strain_to_voigt(0.5 * (F.T @ F - np.eye(3)))


# ----------------------------------------------------------------------------------------------- H01, H02
@pytest.mark.parametrize("name", LAWS)
def test_h01_small_strain_tangent(name):
    law = build(name)
    S, C6, psi = ev(law, np.eye(3))
    ref = law.kappa * np.outer(ONE6, ONE6) + 2.0 * law.mu0 * IDEV6
    assert np.max(np.abs(C6 - ref)) <= 1e-12 * max(law.kappa, law.mu0)
    if name == "ab":
        _, _, Hs = energy_oracle(oracle_energy("ab"), np.zeros(6))
        assert abs(Hs[3, 3] - arruda_boyce_mu0(1.0 * MPA, 8.0)) <= 1e-12 * law.kappa


@pytest.mark.parametrize("name", LAWS)
def test_h02_stress_free_reference(name):
    law = build(name)
    S, _, psi = ev(law, np.eye(3))
    assert np.max(np.abs(S)) <= 1e-12 * law.mu0
    assert abs(psi) <= 1e-12 * law.mu0


# ----------------------------------------------------------------------------------------------- H03
@pytest.mark.parametrize("name", LAWS)
def test_h03ab_stress_energy_tangent_vs_autograd_oracle(name):
    law = build(name)
    worst = [0.0, 0.0, 0.0]
    for _ in range(12):
        F = rand_F()
        S, C6, psi = ev(law, F)
        v, g, Hs = energy_oracle(oracle_energy(name), green_voigt(F))
        worst = [max(worst[0], rel(T.stress_to_voigt(S), g)), max(worst[1], abs(psi - v) / abs(v)),
                 max(worst[2], rel(C6, Hs))]
    assert worst[0] <= 1e-10 and worst[1] <= 1e-10, worst
    assert worst[2] <= 1e-9, worst


def _w12(name: str, I1: float, I2: float) -> tuple[float, float]:
    if name == "mr":
        return 0.4 * MPA, 0.1 * MPA
    if name == "gent":
        return 0.5 * MPA / (1.0 - (I1 - 3.0) / 5.0), 0.0
    if name == "ab":
        return sum(MPA * c * i * I1 ** (i - 1) / 8.0 ** (i - 1) for i, c in enumerate(AB_COEF, start=1)), 0.0
    raise KeyError(name)


@pytest.mark.parametrize("name", ["mr", "gent", "ab", "ogden"])
@pytest.mark.parametrize("lam", [0.8, 1.2, 1.5])
def test_h03c_incompressible_closed_forms(name, lam):
    law = build(name)
    cases = {"uniaxial": (np.diag([lam, lam ** -0.5, lam ** -0.5]), 0, 1),
             "equibiaxial": (np.diag([lam, lam, lam ** -2.0]), 0, 2),
             "pure_shear": (np.diag([lam, 1.0, 1.0 / lam]), 0, 2)}
    for case, (F, a, b) in cases.items():
        S, _, _ = ev(law, F)
        sig = T.cauchy_from_pk2(F, S)
        got = sig[a, a] - sig[b, b]
        if name == "ogden":
            st = np.diag(F)
            ref = sum(2.0 * mu / al * (st[a] ** al - st[b] ** al)
                      for mu, al in ((0.6 * MPA, 1.3), (0.004 * MPA, 5.0), (0.012 * MPA, -2.0)))
        else:
            C = F.T @ F
            I1 = float(np.trace(C))
            I2 = 0.5 * (I1 ** 2 - float(np.trace(C @ C)))
            W1, W2 = _w12(name, I1, I2)
            if case == "uniaxial":
                ref = 2.0 * (lam ** 2 - 1.0 / lam) * (W1 + W2 / lam)
            elif case == "equibiaxial":
                ref = 2.0 * (lam ** 2 - lam ** -4.0) * (W1 + lam ** 2 * W2)
            else:
                ref = 2.0 * (lam ** 2 - lam ** -2.0) * (W1 + W2)
        assert abs(got - ref) <= 1e-10 * abs(ref), (case, got, ref)


# ----------------------------------------------------------------------------------------------- H04
@pytest.mark.parametrize("name", LAWS)
def test_h04_objectivity(name):
    law = build(name)
    for _ in range(8):
        F, Q = rand_F(), rand_rot()
        S, _, psi = ev(law, F)
        S2, _, psi2 = ev(law, Q @ F)
        assert rel(S2, S) <= 1e-10 and abs(psi2 - psi) <= 1e-10 * abs(psi)
        assert rel(T.cauchy_from_pk2(Q @ F, S2), Q @ T.cauchy_from_pk2(F, S) @ Q.T) <= 1e-10


# ----------------------------------------------------------------------------------------------- H05
def test_h05_gent_lock_up_is_refused_not_clipped():
    law = build("gent")

    def x_of(lam):
        return (lam ** 2 + 2.0 / lam - 3.0) / 5.0

    lam99 = brentq(lambda l: x_of(l) - 0.99, 1.0, 10.0)
    lam101 = brentq(lambda l: x_of(l) - 1.01, 1.0, 10.0)
    S, C6, psi = ev(law, np.diag([lam99, lam99 ** -0.5, lam99 ** -0.5]))
    assert np.all(np.isfinite(S)) and np.all(np.isfinite(C6)) and math.isfinite(psi)
    with pytest.raises(InadmissibleState, match="lock-up"):
        ev(law, np.diag([lam101, lam101 ** -0.5, lam101 ** -0.5]))


# ----------------------------------------------------------------------------------------------- H06
def _repeated_states() -> list[np.ndarray]:
    out = []
    for lam in (0.85, 1.25):
        Q = rand_rot()
        out.append(Q @ np.diag([lam, lam, lam ** -2.0]) @ Q.T)
        out.append(Q @ np.diag([lam, lam * (1.0 + 1e-9), 1.1]) @ Q.T)
    out.append(np.eye(3) * 1.1)
    return out


def test_h06a_ogden_alpha2_equals_mooney_rivlin_including_repeated_stretches():
    og = Ogden([0.7 * MPA], [2.0], KAPPA)
    mr = MooneyRivlin(0.35 * MPA, 0.0, KAPPA)
    for F in _repeated_states() + [rand_F() for _ in range(4)]:
        S1, C1, p1 = ev(og, F)
        S2, C2, p2 = ev(mr, F)
        assert rel(S1, S2) <= 1e-12 and rel(C1, C2) <= 1e-12 and abs(p1 - p2) <= 1e-12 * max(abs(p2), 1.0)


def _fd_tangent_error(law, C0: np.ndarray, C6: np.ndarray, n_dir: int = 6) -> float:
    worst = 0.0
    for _ in range(n_dir):
        d = RNG.standard_normal((3, 3))
        dE = 0.5 * (d + d.T)
        dE /= np.max(np.abs(dE))
        ref = C6 @ T.strain_to_voigt(dE)
        errs = []
        for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
            Sp, _, _ = ev_C(law, C0 + 2.0 * h * dE)
            Sm, _, _ = ev_C(law, C0 - 2.0 * h * dE)
            errs.append(rel(T.stress_to_voigt((Sp - Sm) / (2.0 * h)), ref))
        worst = max(worst, min(errs))
    return worst


def test_h06bc_ogden_repeated_stretches_tangent_and_finite():
    law = build("ogden")
    for F in _repeated_states():
        C0 = F.T @ F
        S, C6, psi = ev(law, F)
        assert np.all(np.isfinite(S)) and np.all(np.isfinite(C6)) and math.isfinite(psi)
        assert _fd_tangent_error(law, C0, C6) <= 1e-6


# ----------------------------------------------------------------------------------------------- H07
def test_h07_mooney_rivlin_reduces_to_legacy_neo_hooke_at_isochoric_states():
    mu = 0.8 * MPA
    mr = MooneyRivlin(mu / 2.0, 0.0, KAPPA)
    for _ in range(8):
        a, b = RNG.uniform(0.8, 1.25, 2)
        Q1, Q2 = rand_rot(), rand_rot()
        F = Q1 @ np.diag([a, b, 1.0 / (a * b)]) @ Q2
        H = F - np.eye(3)
        S, C6, _ = ev(mr, F)
        S_l, C_l, _ = neo_hooke_response(T.green_lagrange(H[None]), T.jacobian_minus_one(H[None]), KAPPA, mu)
        assert rel(S, S_l[0]) <= 1e-10 and rel(C6, C_l[0]) <= 1e-10


# ----------------------------------------------------------------------------------------------- H08, T08
def test_h08_t08_refusals():
    law = build("mr")
    with pytest.raises(ValueError, match="plane strain only"):
        law.evaluate(Kinematics(np.zeros((1, 2, 2)), "finite", "stress"))
    with pytest.raises(ValueError, match="finite-strain"):
        law.evaluate(Kinematics(np.zeros((1, 3, 3)), "small"))
    with pytest.raises(InadmissibleState):
        law.evaluate(Kinematics((np.diag([1.0, 1.0, -0.5]) - np.eye(3))[None], "finite"))
    with pytest.raises(InadmissibleState):
        law.evaluate(Kinematics(np.full((1, 3, 3), np.nan), "finite"))
    bad = [lambda: MooneyRivlin(0.0, 0.1, 1.0), lambda: MooneyRivlin(0.4, -0.1, 1.0),
           lambda: MooneyRivlin(0.4, 0.1, 0.0), lambda: Gent(1.0, 0.0, 1.0), lambda: Gent(-1.0, 5.0, 1.0),
           lambda: ArrudaBoyce(1.0, 0.0, 1.0), lambda: Ogden([1.0], [0.0], 1.0), lambda: Ogden([-1.0], [2.0], 1.0),
           lambda: Ogden([1.0, 2.0], [2.0], 1.0), lambda: Ogden([], [], 1.0),
           lambda: FiberTension(build("mr"), 1.0, 1.0, [0.0, 0.0, 0.0]),
           lambda: FiberTension(build("mr"), 0.0, 1.0, [1.0, 0.0, 0.0])]
    for b in bad:
        with pytest.raises(ValueError):
            b()


# ----------------------------------------------------------------------------------------------- H10
def test_h10ab_fiber_material_symmetry():
    law = build("fiber")
    for _ in range(6):
        F, Q = rand_F(), rand_rot()
        S, _, psi = ev(law, F)
        rot = FiberTension(build("mr"), 2.0 * MPA, 1.5, Q @ FIB_DIR)          # (a) rotated reference frame
        S2, _, psi2 = ev(rot, F @ Q.T)
        assert abs(psi2 - psi) <= 1e-10 * abs(psi) and rel(S2, Q @ S @ Q.T) <= 1e-10
        Qa = T.rotation_from_rotvec(FIB_DIR * RNG.uniform(-math.pi, math.pi))  # (b) rotation about a0
        S3, _, psi3 = ev(law, F @ Qa.T)
        assert abs(psi3 - psi) <= 1e-10 * abs(psi) and rel(S3, Qa @ S @ Qa.T) <= 1e-10


@pytest.mark.xfail(strict=True, reason="H10c FAILED on the first run (ASM_H1_hyperelastic.md, Result): the third case "
                   "(fibre stretch 1.0) lies on the I4 = 1 switch, not in compression; the computed I4 - 1 is a "
                   "round-off positive value, so the one-sided tangent from above (fibre term) applies. Test-design "
                   "error; post hoc test below")
def test_h10c_fiber_inactive_in_compression_equals_base():
    law, base = build("fiber"), build("mr")
    A = np.outer(FIB_DIR, FIB_DIR)
    for lam_f, lam_t in ((0.9, 1.05), (0.97, 0.9), (1.0, 1.2)):
        F = rand_rot() @ (lam_f * A + lam_t * (np.eye(3) - A))
        S, C6, psi = ev(law, F)
        Sb, Cb, pb = ev(base, F)
        assert np.array_equal(S, Sb) and np.array_equal(C6, Cb) and psi == pb


def test_h10c_posthoc_strict_compression_and_the_switch_point():
    """Post hoc (after the H10c failure): strictly compressive fibre states equal the base law exactly; at the switch
    (fibre stretch 1.0) the stress equals the base law to 1e-12 rel (the fibre stress k1 x e^(k2 x^2) is of the
    order of the round-off in I4 - 1) and the tangent is one of the two one-sided tangents."""
    law, base = build("fiber"), build("mr")
    A = np.outer(FIB_DIR, FIB_DIR)
    for lam_f, lam_t in ((0.9, 1.05), (0.97, 0.9), (0.999, 1.2)):
        F = rand_rot() @ (lam_f * A + lam_t * (np.eye(3) - A))
        S, C6, psi = ev(law, F)
        Sb, Cb, pb = ev(base, F)
        assert np.array_equal(S, Sb) and np.array_equal(C6, Cb) and psi == pb
    F = rand_rot() @ (A + 1.2 * (np.eye(3) - A))
    S, C6, _ = ev(law, F)
    Sb, Cb, _ = ev(base, F)
    assert rel(S, Sb) <= 1e-12
    Aup = 4.0 * 2.0 * MPA * np.outer(T.stress_to_voigt(A), T.stress_to_voigt(A))   # 4 d2 a0a0 x a0a0 at x = 0
    assert rel(C6, Cb) <= 1e-12 or rel(C6, Cb + Aup) <= 1e-12


def test_h10d_fiber_active_vs_oracle():
    law = build("fiber")
    A = np.outer(FIB_DIR, FIB_DIR)
    worst = [0.0, 0.0]
    for _ in range(8):
        F = rand_rot() @ (RNG.uniform(1.05, 1.3) * A + RNG.uniform(0.85, 1.0) * (np.eye(3) - A))
        S, C6, psi = ev(law, F)
        v, g, Hs = energy_oracle(oracle_energy("fiber"), green_voigt(F))
        worst = [max(worst[0], rel(T.stress_to_voigt(S), g)), max(worst[1], rel(C6, Hs))]
    assert worst[0] <= 1e-10 and worst[1] <= 1e-9, worst


# ----------------------------------------------------------------------------------------------- H11
def test_h11_negative_controls_detect_wrong_measure_and_wrong_volumetric_term():
    law = build("mr")
    F = rand_rot() @ np.diag([1.3, 0.85, 1.1])
    S, C6, _ = ev(law, F)
    Ft = torch.tensor(F, dtype=torch.float64, requires_grad=True)
    psi = oracle_energy("mr")
    E = 0.5 * (Ft.T @ Ft - torch.eye(3, dtype=torch.float64))
    Ev = torch.stack([E[i, j] * (1.0 if i == j else 2.0) for i, j in T.VOIGT_3D])
    (P,) = torch.autograd.grad(psi(Ev), Ft)
    assert rel(S, P.numpy()) > 1e-3                                     # (a) S is not PK1
    Fj = np.diag([1.2 ** (1 / 3)] * 3) @ np.diag([1.1, 1.0 / 1.1, 1.0])  # J = 1.2
    _, Cj, _ = ev(law, Fj)
    _, _, Hw = energy_oracle(oracle_energy("mr", vol="quadratic"), green_voigt(Fj))
    assert rel(Cj, Hw) > 1e-3                                           # (b) wrong U detected


# ----------------------------------------------------------------------------------------------- T02, T04, T06
@pytest.mark.parametrize("name", LAWS)
def test_t02_virtual_work(name):
    law = build(name)
    for _ in range(6):
        F = rand_F()
        S, _, _ = ev(law, F)
        dF = RNG.standard_normal((3, 3))
        P = T.pk1_from_pk2(F, S)
        lhs = float(np.sum(P * dF))
        rhs = float(np.sum(S * 0.5 * (F.T @ dF + dF.T @ F)))
        assert abs(lhs - rhs) <= 1e-12 * (np.sum(np.abs(P)) * np.max(np.abs(dF)))


@pytest.mark.parametrize("name", LAWS)
def test_t04_tangent_vs_central_differences(name):
    law = build(name)
    worst = 0.0
    for _ in range(4):
        F = rand_F()
        C0 = F.T @ F
        if name == "fiber" and abs(FIB_DIR @ C0 @ FIB_DIR - 1.0) < 1e-2:
            continue                                                    # away from the I4 = 1 switch
        _, C6, _ = ev(law, F)
        worst = max(worst, _fd_tangent_error(law, C0, C6))
    assert worst <= 1e-6, worst


@pytest.mark.parametrize("name", LAWS)
def test_t06_closed_loop_work_vanishes(name):
    law = build(name)
    E1 = np.array([[0.12, 0.03, 0.0], [0.03, -0.05, 0.02], [0.0, 0.02, 0.04]])
    E2 = np.array([[0.02, -0.04, 0.03], [-0.04, 0.15, 0.0], [0.03, 0.0, -0.06]])
    n = 2 ** 10                                                         # sub-steps per segment
    pts = [np.zeros((3, 3)), E1, E2, np.zeros((3, 3))]
    path = np.concatenate([np.linspace(pts[k], pts[k + 1], n + 1)[:-1] for k in range(3)] + [pts[-1][None]])
    Fs = np.stack([F_from_C(np.eye(3) + 2.0 * E) for E in path])
    r = law.evaluate(Kinematics(Fs - np.eye(3), "finite"), None, None, MaterialRequest(energy=True, tangent=False))
    Ev = np.stack([T.strain_to_voigt(E) for E in path])
    W = float(np.sum(0.5 * (r.stress[1:] + r.stress[:-1]) * np.diff(Ev, axis=0)))
    assert abs(W) <= 1e-6 * float(np.max(r.energy)), (W, float(np.max(r.energy)))


# ----------------------------------------------------------------------------------------------- T07, T12, PS
@pytest.mark.parametrize("name", LAWS)
def test_t07_units_pa_vs_mpa(name):
    pa, mpa = build(name), build(name, scale=1e-6)
    for _ in range(4):
        F = rand_F()
        S1, C1, p1 = ev(pa, F)
        S2, C2, p2 = ev(mpa, F)
        assert rel(S2 * 1e6, S1) <= 1e-13 and rel(C2 * 1e6, C1) <= 1e-13 and abs(p2 * 1e6 - p1) <= 1e-13 * abs(p1)


@pytest.mark.parametrize("name", LAWS)
def test_t12_batch_equals_loop(name):
    law = build(name)
    Fs = np.stack([rand_F() for _ in range(12)])
    r = law.evaluate(Kinematics(Fs - np.eye(3), "finite"), None, None, MaterialRequest(energy=True))
    for i in range(12):
        ri = law.evaluate(Kinematics((Fs[i] - np.eye(3))[None], "finite"), None, None, MaterialRequest(energy=True))
        assert rel(r.stress[i], ri.stress[0]) <= 1e-13 and rel(r.tangent[i], ri.tangent[0]) <= 1e-13
        assert abs(r.energy[i] - ri.energy[0]) <= 1e-13 * abs(ri.energy[0])


@pytest.mark.parametrize("name", LAWS)
def test_ps_plane_strain_is_the_embedded_3d_block(name):
    law = build(name)
    ip = [0, 1, 5]
    for _ in range(4):
        F2 = np.eye(2) + 0.2 * RNG.standard_normal((2, 2))
        if np.linalg.det(F2) <= 0.3:
            continue
        H2 = F2 - np.eye(2)
        H3 = np.zeros((3, 3))
        H3[:2, :2] = H2
        r2 = law.evaluate(Kinematics(H2[None], "finite", "strain"))
        r3 = law.evaluate(Kinematics(H3[None], "finite"))
        assert rel(r2.stress[0], r3.stress[0, ip]) <= 1e-14
        assert rel(r2.tangent[0], r3.tangent[0][np.ix_(ip, ip)]) <= 1e-14
