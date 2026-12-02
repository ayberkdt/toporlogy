"""Usability fixes: mesh thickness check, converged with feasibility, physics state in checkpoints, parallel
exploration runs, several constraints in OC and SiMPL.

Pre-registered in docs/olcumler/kullanilabilirlik_onkayit.md (KU1-KU5) before the first run; thresholds there.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse.linalg as spla
import torch
import yaml

import toporlogy as T
from test_model_epoch import CFG as NONLINEAR_CFG
from toporlogy.configuration.build import build_setup
from toporlogy.design.chain import Embed, Passive
from toporlogy.execution import exploration_runs as X
from toporlogy.fem.elements import D_plane_stress
from toporlogy.fem.mesh import ElasticProblem, HeatProblem, rectangle
from toporlogy.optimization import checkpoint as CK
from toporlogy.optimization.responses import Response
from toporlogy.optimizers.simpl import SiMPL

ROOT = Path(__file__).resolve().parents[2]
MBB = ROOT / "examples" / "mbb2d.yaml"
LINEAR_CFG = {
    "domain": {"type": "box", "shape": [30, 10], "h": 1.0},
    "supports": [{"type": "fixed", "where": {"type": "plane", "axis": "x", "at": "min"}, "dofs": "x"},
                 {"type": "fixed", "where": {"type": "point", "at": ["max", "min"]}, "dofs": "y"}],
    "load_cases": [{"loads": [{"type": "force", "where": {"type": "point", "at": ["min", "max"]}, "force": [0, -1]}]}],
    "chain": [{"type": "density_filter", "rmin": 1.5}],
    "constraints": [{"response": "volume", "upper": 0.5}],
    "optimizer": {"type": "mma", "move": 0.05},
}


# ------------------------------------------------------------------------------------------------- KU1
@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_ku1a_non_positive_thickness_is_refused(bad: float) -> None:
    m = rectangle(2, 2, element="Q4")
    with pytest.raises(ValueError, match="thickness"):
        ElasticProblem(m, D_plane_stress(0.3), thickness=bad)
    with pytest.raises(ValueError, match="thickness"):
        HeatProblem(m, 1.0, thickness=bad)


def test_ku1b_stiffness_scales_with_thickness() -> None:
    m = rectangle(3, 2, element="Q4")
    for make in (lambda t: ElasticProblem(m, D_plane_stress(0.3), thickness=t), lambda t: HeatProblem(m, 1.0,
                                                                                                      thickness=t)):
        K1, K25 = make(1.0).K, make(2.5).K
        rel = spla.norm(K25 - 2.5 * K1) / spla.norm(K25)
        print(f"KU1b: rel {rel:.2e}")
        assert rel <= 1e-14


# ------------------------------------------------------------------------------------------------- KU2
def _linear(upper: float) -> Any:
    c = copy.deepcopy(LINEAR_CFG)
    c["constraints"][0]["upper"] = upper
    return build_setup(c).study


def test_ku2a_design_change_stop_on_an_infeasible_design_is_not_converged() -> None:
    st = _linear(0.3)
    r = st.run(x0=np.full(st.n_var, 0.9), max_iter=5, tol=1.0)
    print(f"KU2a: termination {r.termination}, feasible {r.feasible}, max violation {r.max_violation:.3f}")
    assert r.termination == "design_change" and r.feasible is False and r.converged is False


def test_ku2b_design_change_stop_on_a_feasible_design_is_converged() -> None:
    st = _linear(0.95)
    r = st.run(x0=np.full(st.n_var, 0.5), max_iter=5, tol=1.0)
    assert r.termination == "design_change" and r.feasible is True and r.converged is True


def test_ku2c_iteration_cap_is_not_converged() -> None:
    st = _linear(0.5)
    r = st.run(max_iter=2, tol=1e-12)
    assert r.termination == "max_iter" and r.converged is False


# ------------------------------------------------------------------------------------------------- KU3
class _Stop(Exception):
    pass


def _nonlinear() -> Any:
    return build_setup(copy.deepcopy(NONLINEAR_CFG)).study


def _interrupted_then_resumed(path: Path) -> Any:
    def stop(it: int, ev: Any, change: float) -> None:
        if it == 12:
            raise _Stop
    with pytest.raises(_Stop):
        _nonlinear().run(max_iter=30, tol=1e-9, callback=stop, checkpoint=str(path), checkpoint_every=1)
    return _nonlinear().run(max_iter=30, tol=1e-9, resume=str(path))


@pytest.fixture(scope="module")
def nonlinear_full() -> Any:
    return _nonlinear().run(max_iter=30, tol=1e-9)


def test_ku3a_resume_with_the_physics_state_is_bit_for_bit(nonlinear_full: Any, tmp_path: Path) -> None:
    full = nonlinear_full
    res = _interrupted_then_resumed(tmp_path / "a.ckpt")
    ep = np.asarray(full.history["model_epoch"])
    print(f"KU3a: {full.iterations} iterations, epoch changes {int(np.count_nonzero(np.diff(ep)))}, "
          f"x equal {np.array_equal(res.x, full.x)}")
    assert res.iterations == full.iterations
    assert np.array_equal(res.x, full.x) and res.objective == full.objective
    for k in full.history:
        if k != "seconds":
            assert np.array_equal(np.asarray(res.history[k]), np.asarray(full.history[k])), k


def test_ku3b_without_the_physics_state_the_resume_differs(nonlinear_full: Any, tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CK, "_physics_state", lambda study: None)
    res = _interrupted_then_resumed(tmp_path / "b.ckpt")
    d = float(np.abs(res.x - nonlinear_full.x).max())
    print(f"KU3b: max |x_resumed - x_full| without the physics state {d:.3e}")
    assert not np.array_equal(res.x, nonlinear_full.x)


def test_ku3c_physics_state_into_a_physics_without_it_is_refused(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    ck = tmp_path / "c.ckpt"
    _nonlinear().run(max_iter=2, checkpoint=str(ck), checkpoint_every=1)
    other = _nonlinear()
    monkeypatch.setattr(type(other.physics), "restore_checkpoint_state", None)
    with pytest.raises(ValueError, match="physics state"):
        other.run(max_iter=4, resume=str(ck))


# ------------------------------------------------------------------------------------------------- KU4
def _evaluator(root: Path, workers: int) -> Any:
    raw = yaml.safe_load(MBB.read_text(encoding="utf-8"))
    return X.ConfigEvaluator(raw, X.RunCache(root / "cache", code="K"),
                             base_overrides=["domain.shape=[30,10]", "run.max_iter=15"], workers=workers)


def test_ku4a_parallel_rows_equal_the_serial_rows(tmp_path: Path) -> None:
    pts = [{"constraints.0.upper": 0.4}, {"constraints.0.upper": 0.45}, {"constraints.0.upper": 0.4},
           {"constraints.0.upper": 0.5}]
    ser, par = _evaluator(tmp_path / "s", 1), _evaluator(tmp_path / "p", 2)
    a, b = ser(pts, "high"), par(pts, "high")
    print(f"KU4a: serial stats {ser.stats}, parallel stats {par.stats}, sources {[r['source'] for r in b]}")
    assert ser.stats == par.stats
    for ra, rb in zip(a, b, strict=True):
        assert (ra["status"], ra["source"], ra["run_status"]) == (rb["status"], rb["source"], rb["run_status"])
        oa = {k: v for k, v in ra["outputs"].items() if k != "seconds"}
        ob = {k: v for k, v in rb["outputs"].items() if k != "seconds"}
        assert oa == ob


@pytest.mark.parametrize("bad", [0, True, 1.5])
def test_ku4b_invalid_workers_are_refused(bad: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="workers"):
        _evaluator(tmp_path, bad)


def test_ku4b_custom_runner_needs_one_worker(tmp_path: Path) -> None:
    raw = yaml.safe_load(MBB.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="custom runner"):
        X.ConfigEvaluator(raw, X.RunCache(tmp_path / "c", code="K"), runner=lambda *a, **k: {}, workers=2)


# ------------------------------------------------------------------------------------------------- KU5
class RegionVolume(Response):
    """Mean physical density over a mask of the elements (volume-like)."""

    def __init__(self, mask: np.ndarray, name: str) -> None:
        self.mask, self.name = torch.as_tensor(mask), name

    def __call__(self, ctx: Any) -> torch.Tensor:
        return ctx.xphys[self.mask].sum() / float(self.mask.sum())


class NegativeVolume(Response):
    name = "negative"

    def __call__(self, ctx: Any) -> torch.Tensor:
        return -ctx.xphys.mean()


def _two_region_study(optimizer: Any, filtered: bool = True, negative: bool = False) -> Any:
    d = T.Domain((30, 10))
    left = d.nodes_where(lambda X: X[:, 0] == 0)
    roller = d.nodes_where(lambda X: (X[:, 0] == 30) & (X[:, 1] == 0))
    top_left = d.nodes_where(lambda X: (X[:, 0] == 0) & (X[:, 1] == 10))
    fixed = np.concatenate([d.dofs(left, 0), d.dofs(roller, 1)])
    F = d.load_vector()[:, 0]
    F[d.dofs(top_left, 1)] = -1.0
    c = d.element_centers()[:, 0].reshape(d.shape)
    cons = [T.Constraint(RegionVolume(c < 15, "left"), 0.4), T.Constraint(RegionVolume(c >= 15, "right"), 0.6)]
    if negative:
        cons[1] = T.Constraint(NegativeVolume(), -0.1)
    chain = T.standard_chain(d, 1.5, projection=False) if filtered else T.Chain([Embed(d), Passive(d)])
    return T.Study(d, T.Elasticity(d, fixed), F, chain, T.SIMP(d, emin_ratio=1e-9), T.Compliance(), cons, optimizer)


def _run_watched(st: Any, n: int = 60) -> tuple[Any, float, list[int]]:
    worst, cycles = [0.0], []

    def cb(it: int, ev: Any, change: float) -> None:
        cycles.append(int(getattr(st.optimizer, "last_cycles", 0)))
    real_step = st.optimizer.step

    def step(x, f0, df0, g, dg, constraint_fn=None):  # noqa: ANN001, ANN202
        xn = real_step(x, f0, df0, g, dg, constraint_fn)
        worst[0] = max(worst[0], float(np.max(constraint_fn(xn))))
        return xn
    st.optimizer.step = step
    r = st.run(max_iter=n, tol=1e-12, callback=cb)
    return r, worst[0], cycles


@pytest.fixture(scope="module")
def mma_reference() -> float:
    return float(_two_region_study(T.MMA()).run(max_iter=60, tol=1e-12).objective)


def test_ku5a_ku5b_oc_meets_two_coupled_constraints(mma_reference: float) -> None:
    st = _two_region_study(T.OC())
    r, worst, cycles = _run_watched(st)
    print(f"KU5a/b OC: worst g {worst:.2e}, unconverged {st.optimizer.n_unconverged}, cycles {min(cycles)}-"
          f"{max(cycles)}, c {r.objective:.4f} vs MMA {mma_reference:.4f} ({r.objective / mma_reference:.4f})")
    assert worst <= 1e-3 and st.optimizer.n_unconverged == 0
    assert r.objective <= 1.05 * mma_reference


def test_ku5c_disjoint_constraints_need_at_most_two_cycles() -> None:
    st = _two_region_study(T.OC(), filtered=False)
    _r, _worst, cycles = _run_watched(st, 20)
    print(f"KU5c: cycles {sorted(set(cycles))}")
    assert max(cycles) <= 2


def test_ku5d_simpl_meets_two_coupled_constraints(mma_reference: float) -> None:
    st = _two_region_study(SiMPL())
    r, worst, _cycles = _run_watched(st)
    print(f"KU5d SiMPL: worst g {worst:.2e}, unconverged {st.optimizer.n_unconverged}, c {r.objective:.4f} vs MMA "
          f"{mma_reference:.4f} ({r.objective / mma_reference:.4f})")
    assert worst <= 1e-6 and st.optimizer.n_unconverged == 0
    assert r.objective <= 1.05 * mma_reference


@pytest.mark.parametrize("make", [lambda: T.OC(), lambda: SiMPL()])
def test_ku5e_a_constraint_that_is_not_volume_like_is_refused(make: Any) -> None:
    st = _two_region_study(make(), negative=True)
    with pytest.raises(ValueError, match="volume-like"):
        st.run(max_iter=2)
