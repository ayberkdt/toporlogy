"""3-D fibre-direction design: pre-registered checks FA0-FA9 (docs/olcumler/aci3d_onkayit.md). Relative errors are
max-norm: max|a − b| / max|b|."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from toporlogy.configuration.build import build_setup
from toporlogy.core import tensor as T
from toporlogy.core.domain import Domain
from toporlogy.core.linear_elastic import ElasticTensor
from toporlogy.core.material_field import PhaseMaterial, fibre_constants, stiffness_along
from toporlogy.design.chain import Chain
from toporlogy.design.orientation import AngleBlock, OrientationTensorFilter, OrientedEmbed, fibre_direction
from toporlogy.design.phases import TensorPhases
from toporlogy.fem.tensor_elastic import TensorElasticity
from toporlogy.optimization.responses import Compliance, Volume
from toporlogy.optimization.study import Constraint, Study
from toporlogy.optimizers.mma import MMA

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TI = dict(E_p=0.1, E_t=1.0, nu_p=0.3, nu_pt=0.03, G_t=0.05)
ORTHO = dict(E1=1.0, E2=0.1, E3=0.1, G12=0.05, G13=0.05, G23=0.04, nu12=0.3, nu13=0.3, nu23=0.3)


def rel(a: Any, b: Any) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def ti_phase(name: str = "fibre") -> PhaseMaterial:
    return PhaseMaterial(name, ElasticTensor.transversely_isotropic(**TI, axis=0), density=1.0, cost=1.0)


def ti_c6() -> np.ndarray:
    return ElasticTensor.transversely_isotropic(**TI, axis=0).stiffness()


def frame(a: np.ndarray, turn: float) -> np.ndarray:
    """A rotation R with R e1 = a, turned by ``turn`` about a."""
    a = a / np.linalg.norm(a)
    t = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    b = np.cross(a, t)
    b /= np.linalg.norm(b)
    c = np.cross(a, b)
    b2 = math.cos(turn) * b + math.sin(turn) * c
    return np.column_stack([a, b2, np.cross(a, b2)])


def off_axis_modulus(C6: np.ndarray, psi: float) -> float:
    S = np.linalg.inv(C6)
    c, s = math.cos(psi), math.sin(psi)
    return 1.0 / (S[0, 0] * c ** 4 + (2 * S[0, 1] + S[5, 5]) * s * s * c * c + S[1, 1] * s ** 4)


# ---------------------------------------------------------------------------------------------- FA0
def test_fa0_2d_angle_path_is_bit_identical_to_the_code_before_the_change() -> None:
    import _fa_fingerprint as fp
    ref = json.loads((HERE / "baseline" / "fa_fingerprint_9d57efc.json").read_text(encoding="utf-8"))
    for name in fp.EXAMPLES:
        assert fp.study_print(name) == ref[name], name


# ---------------------------------------------------------------------------------------------- FA1 / FA2 / FA3
@pytest.mark.parametrize("kind", ["ti", "iso"])
def test_fa1_spencer_form_reproduces_the_material_frame(kind: str) -> None:
    C = ti_c6() if kind == "ti" else ElasticTensor.isotropic(1.0, 0.3).stiffness()
    e1 = np.zeros((3, 3))
    e1[0, 0] = 1.0
    assert rel(stiffness_along(fibre_constants(C), e1).numpy(), C) <= 1e-14


def test_fa2_spencer_form_equals_any_rotation_that_carries_e1_to_the_fibre() -> None:
    C = ti_c6()
    C4 = T.stiffness_to_tensor(C)
    k = fibre_constants(C)
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(20):
        a = rng.standard_normal(3)
        a /= np.linalg.norm(a)
        got = stiffness_along(k, np.outer(a, a)).numpy()
        for turn in (0.0, 0.8):
            worst = max(worst, rel(got, T.tensor_to_stiffness(T.rotate4(C4, frame(a, turn)))))
    print(f"FA2: {worst:.2e}")
    assert worst <= 1e-13


def test_fa3_off_axis_modulus_matches_the_closed_form() -> None:
    C = ti_c6()
    k = fibre_constants(C)
    rng = np.random.default_rng(12)
    worst = 0.0
    for _ in range(10):
        a = rng.standard_normal(3)
        a /= np.linalg.norm(a)
        psi = float(rng.uniform(0.0, math.pi / 2))
        R = frame(a, float(rng.uniform(0, 2 * math.pi)))
        d = math.cos(psi) * R[:, 0] + math.sin(psi) * R[:, 1]           # angle psi to the fibre
        S4 = T.compliance_to_tensor(np.linalg.inv(stiffness_along(k, np.outer(a, a)).numpy()))
        e_dir = 1.0 / float(np.einsum("i,j,k,l,ijkl->", d, d, d, d, S4))
        worst = max(worst, abs(e_dir - off_axis_modulus(C, psi)) / off_axis_modulus(C, psi))
    print(f"FA3: {worst:.2e}")
    assert worst <= 1e-12


# ---------------------------------------------------------------------------------------------- FA4
def test_fa4_orientation_filter() -> None:
    d = Domain((5, 4, 3), h=1.0)
    flt = OrientationTensorFilter(d, 1.5)
    a = torch.as_tensor(np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8]))
    uni = a.expand(d.shape + (3,)).clone()
    P = flt(uni)
    assert rel(P.numpy(), np.broadcast_to(np.outer(a, a), P.shape)) <= 1e-14               # (a)
    sign = torch.as_tensor(np.where(np.indices(d.shape).sum(0) % 2 == 0, 1.0, -1.0))
    assert rel(flt(uni * sign[..., None]).numpy(), P.numpy()) <= 1e-14                      # (b)
    rng = np.random.default_rng(13)
    r = torch.as_tensor(rng.standard_normal(d.shape + (3,)))
    r = r / r.norm(dim=-1, keepdim=True)
    Pr = flt(r)
    assert rel((Pr @ Pr).numpy(), Pr.numpy()) <= 1e-12                                       # (c)
    assert float((torch.diagonal(Pr, dim1=-2, dim2=-1).sum(-1) - 1).abs().max()) <= 1e-12
    A = r[..., :, None] * r[..., None, :]
    At = torch.stack([torch.stack([flt.filter(A[..., i, j]) for j in range(3)], -1) for i in range(3)], -2)
    w, v = np.linalg.eigh(At.numpy())
    top = v[..., :, -1]
    assert rel(Pr.numpy(), top[..., :, None] * top[..., None, :]) <= 1e-12                 # (d)


# ---------------------------------------------------------------------------------------------- FA5
def cantilever3d(block: AngleBlock, density: bool = True, shape: tuple[int, int, int] = (6, 3, 3)
                 ) -> tuple[Study, OrientedEmbed]:
    d = Domain(shape, h=1.0)
    X = d.node_coords()
    left = np.flatnonzero(np.isclose(X[:, 0], 0.0))
    fixed = (3 * left[:, None] + np.arange(3)).ravel()
    tip = np.flatnonzero(np.isclose(X[:, 0], shape[0]) & np.isclose(X[:, 2], shape[2] / 2)
                         & np.isclose(X[:, 1], shape[1] / 2))
    if len(tip) == 0:
        tip = np.flatnonzero(np.isclose(X[:, 0], shape[0]))
    F = np.zeros(d.ndof)
    F[3 * tip + 2] = -1.0 / len(tip)
    emb = OrientedEmbed(d, block, density=density)
    tp = TensorPhases(d, [ti_phase()])
    tp.attach_angle(emb)
    te = TensorElasticity(d, fixed)
    te.bind(tp)
    cons = [Constraint(Volume(), 0.5)] if density else [Constraint(Volume(), 1.0)]
    return Study(d, te, F, Chain([emb]), tp, Compliance(), cons, MMA(move=0.1)), emb


def _fd_check(st: Study, x: np.ndarray, picks: list[int]) -> float:
    ev = st.evaluate(x)
    assert np.all(np.isfinite(ev.df0))
    fd = []
    for i in picks:
        xp, xm = x.copy(), x.copy()
        xp[i] += 1e-6
        xm[i] -= 1e-6
        fd.append((st.evaluate(xp).f0 - st.evaluate(xm).f0) / 2e-6)
    return rel(ev.df0[picks], fd)


@pytest.mark.parametrize("rmin", [None, 1.5])
def test_fa5_gradient_against_central_differences(rmin: float | None) -> None:
    st, emb = cantilever3d(AngleBlock(rmin=rmin))
    x = 0.2 + 0.6 * np.random.default_rng(14).random(st.n_var)
    lay = emb.layout
    picks = [lay["density"].offset + 3, lay["density"].offset + 40, lay["angle"].offset + 5,
             lay["angle"].offset + 30, lay["elevation"].offset + 7, lay["elevation"].offset + 50]
    err = _fd_check(st, x, picks)
    print(f"FA5 rmin {rmin}: {err:.2e}")
    assert err <= 1e-6


def test_fa5b_gradient_at_a_uniform_aligned_start() -> None:
    st, emb = cantilever3d(AngleBlock(rmin=1.5))
    lay = emb.layout
    x = np.full(st.n_var, 0.5)
    x[lay["angle"].offset:lay["angle"].offset + lay["angle"].size] = 0.6
    x[lay["elevation"].offset:lay["elevation"].offset + lay["elevation"].size] = 0.7
    picks = [lay["density"].offset + 3, lay["angle"].offset + 5, lay["angle"].offset + 30,
             lay["elevation"].offset + 7, lay["elevation"].offset + 50]
    err = _fd_check(st, x, picks)
    print(f"FA5b: {err:.2e}")
    assert err <= 1e-6


# ---------------------------------------------------------------------------------------------- FA6
def test_fa6_homogeneous_off_axis_bar() -> None:
    nx, ny, nz = 8, 2, 2
    d = Domain((nx, ny, nz), h=1.0)
    X = d.node_coords()
    left = np.flatnonzero(np.isclose(X[:, 0], 0.0))
    origin = left[np.isclose(X[left, 1], 0.0) & np.isclose(X[left, 2], 0.0)]
    top = left[np.isclose(X[left, 1], ny) & np.isclose(X[left, 2], 0.0)]
    fixed = np.concatenate([3 * left, 3 * origin + 1, 3 * origin + 2, 3 * top + 2])
    t = 0.01
    F = np.zeros(d.ndof)
    right = np.isclose(X[:, 0], nx)
    for j in range(ny):
        for k in range(nz):
            for dj, dk in ((0, 0), (1, 0), (0, 1), (1, 1)):
                n = np.flatnonzero(right & np.isclose(X[:, 1], j + dj) & np.isclose(X[:, 2], k + dk))
                F[3 * n] += t / 4.0
    th, ph = math.radians(35.0), math.radians(20.0)
    blk = AngleBlock(location="global")
    emb = OrientedEmbed(d, blk)
    tp = TensorPhases(d, [ti_phase()])
    tp.attach_angle(emb)
    te = TensorElasticity(d, fixed)
    te.bind(tp)
    st = Study(d, te, F, Chain([emb]), tp, Compliance(), [Constraint(Volume(), 1.0)], MMA())
    lay = emb.layout
    x = np.ones(st.n_var)
    x[lay["angle"].offset] = blk.s_of(th)
    x[lay["elevation"].offset] = blk.s_of_elevation(ph)
    ev = st.evaluate(x)
    a = fibre_direction(torch.tensor(th, dtype=torch.float64), torch.tensor(ph, dtype=torch.float64)).numpy()
    psi = math.acos(abs(float(a[0])))   # after the first run: float64 (the first run built a in float32)
    A = ny * nz
    ref = (t * A) ** 2 * nx / (A * off_axis_modulus(ti_c6(), psi))
    err = abs(ev.f0 - ref) / ref
    print(f"FA6: compliance {ev.f0:.12e}, closed form {ref:.12e}, {err:.2e}")
    assert err <= 1e-10


# ---------------------------------------------------------------------------------------------- FA7
def _fa7() -> tuple[float, float, float]:
    """(final compliance, compliance with every fibre along x, mean P_xx) of the direction-only design."""
    blk = AngleBlock(start=math.radians(30.0), elevation_start=math.radians(45.0), rmin=1.5)
    st, emb = cantilever3d(blk, density=False, shape=(12, 3, 3))
    lay = emb.layout
    x_x = np.empty(st.n_var)
    x_x[lay["angle"].offset:lay["angle"].offset + lay["angle"].size] = blk.s_of(0.0)
    x_x[lay["elevation"].offset:lay["elevation"].offset + lay["elevation"].size] = blk.s_of_elevation(0.0)
    c_x = st.evaluate(x_x).f0
    r = st.run(max_iter=40)
    emb(torch.as_tensor(r.x))
    P = emb.take()
    pxx = float(P[..., 0, 0].mean())
    print(f"FA7: c_final {r.objective:.6e}, c(x) {c_x:.6e}, mean P_xx {pxx:.4f}")
    return float(r.objective), float(c_x), pxx


def test_fa7_direction_only_design_beats_fibres_along_x() -> None:
    c_final, c_x, _ = _fa7()
    assert c_final <= c_x


@pytest.mark.xfail(strict=True, reason=(
    "pre-registered FA7 (mean P_xx >= 0.9) FAILED on the first run: mean P_xx 0.869 after 40 MMA iterations, while "
    "the compliance 93.95 is 17 % below that of fibres all along x (113.8): the compliance optimum turns fibres "
    "away from x near the support and the load; the prediction that bending aligns them with x was wrong"))
def test_fa7_direction_only_design_aligns_with_the_bending_stress() -> None:
    assert _fa7()[2] >= 0.9


# ---------------------------------------------------------------------------------------------- FA8
def test_fa8_refusals() -> None:
    d3 = Domain((4, 2, 2), h=1.0)
    emb = OrientedEmbed(d3, AngleBlock())
    with pytest.raises(ValueError, match="transversely isotropic"):
        TensorPhases(d3, [PhaseMaterial("o", ElasticTensor.orthotropic(**ORTHO))]).attach_angle(emb)
    with pytest.raises(ValueError, match="isotropic"):
        TensorPhases(d3, [PhaseMaterial("i", ElasticTensor.isotropic(1.0, 0.3))]).attach_angle(emb)
    with pytest.raises(ValueError, match="3-D only"):
        OrientedEmbed(Domain((4, 2), h=1.0), AngleBlock(elevation_start=0.1))
    with pytest.raises(ValueError, match="period"):
        OrientedEmbed(d3, AngleBlock(period=math.pi / 2))


# ---------------------------------------------------------------------------------------------- FA9
def test_fa9_yaml_example_runs() -> None:
    cfg = yaml.safe_load((ROOT / "examples" / "research" / "fiber_angle_cantilever3d.yaml").read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg["domain"]["shape"] = [8, 2, 2]
    st = build_setup(cfg).study
    d = st.domain
    assert st.n_var == 3 * d.n_design
    r = st.run(max_iter=3)
    assert np.isfinite(r.objective)
