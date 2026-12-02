"""Memory-bounded (checkpointed) adjoint of the transient Study physics (fem.transient_heat / fem.dynamics_newmark
``march``, physics option ``checkpoint_every``).

Pre-registered in docs/olcumler/gecici_checkpoint_onkayit.md (CK0-CK5) before the first run; thresholds there. CK0
compares with a fingerprint written by the code before the change (tests/toporlogy/_ck_fingerprint.py at 7e5ea6b).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from _ck_fingerprint import grid_spd_print, study_print
from test_transient_study import dyn_cfg, heat_cfg
from toporlogy.configuration.build import build_setup
from toporlogy.configuration.registry import ConfigError
from toporlogy.fem.dynamics_newmark import Newmark, NewmarkPhysics
from toporlogy.fem.grid_spd import GridSPD
from toporlogy.fem.transient_heat import TransientHeat, TransientHeatPhysics
from toporlogy.optimization.transient import time_weights

FP = Path(__file__).resolve().parent / "baseline" / "ck_fingerprint_7e5ea6b.json"
ERRORS = (ValueError, ConfigError)


def _x(st: Any, seed: int = 2) -> np.ndarray:
    return 0.2 + 0.7 * np.random.default_rng(seed).random(st.n_var)


def _eval(cfg: dict) -> tuple[float, np.ndarray]:
    st = build_setup(cfg).study
    ev = st.evaluate(_x(st))
    return float(ev.f0), np.asarray(ev.df0, float)


# ------------------------------------------------------------------------------------------------- CK0
def test_ck0_default_path_is_bit_identical_to_the_pre_change_fingerprint() -> None:
    ref = json.loads(FP.read_text(encoding="utf-8"))
    for key, cfg in (("heat2d", heat_cfg(2)), ("heat3d", heat_cfg(3)), ("dyn2d", dyn_cfg(2))):
        now = study_print(cfg)
        assert now["f0"] == ref[key]["f0"], key
        assert now["df0"] == ref[key]["df0"], key
    assert grid_spd_print() == ref["grid_spd"]


# ------------------------------------------------------------------------------------------------- CK1
CASES = [("heat2d", heat_cfg, 2, 12, m) for m in (1, 3, 8, 12, 17)] + \
        [("dyn2d", dyn_cfg, 2, 30, m) for m in (1, 3, 8, 30, 35)] + [("heat3d", heat_cfg, 3, 12, 4)]


@pytest.mark.parametrize(("name", "make", "dim", "n", "m"), CASES)
def test_ck1_checkpointed_value_and_gradient_equal_the_default(name: str, make: Any, dim: int, n: int, m: int) -> None:
    f0, g0 = _eval(make(dim))
    f1, g1 = _eval(make(dim, checkpoint_every=m))
    ev, eg = abs(f1 - f0) / abs(f0), float(np.linalg.norm(g1 - g0) / np.linalg.norm(g0))
    print(f"CK1 {name} m={m}: value rel {ev:.2e}, gradient rel {eg:.2e}")
    assert ev <= 1e-14 and eg <= 1e-12


# ------------------------------------------------------------------------------------------------- CK2, CK3
def _active(st: Any, x: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """(E_active, x̄) at the physical density of x, x̄ a leaf that requires gradients."""
    xt = torch.as_tensor(np.asarray(st.evaluate(x, False).xphys, float)).requires_grad_(True)
    E = st.interp(xt).reshape(-1)[torch.as_tensor(st.domain.active_elements)]
    return E, xt


def _saved(fn: Any) -> int:
    total = [0]

    def pack(t: torch.Tensor) -> torch.Tensor:
        total[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return total[0]


def _heat_bytes(n_steps: int, m: int | None) -> int:
    st = build_setup(heat_cfg(2, n_steps=n_steps)).study
    ph = st.physics
    E, xt = _active(st, _x(st))
    w = time_weights(ph.n_steps, ph.dt)
    if m is None:
        def full() -> None:
            T = ph.history(E, xt)
            (torch.as_tensor(w) * (T @ torch.as_tensor(ph.q))).sum()
        return _saved(full)
    ph.checkpoint_every = m
    return _saved(lambda: ph.time_integral(E, xt, w, ph.q))


def _dyn_bytes(n_steps: int, m: int | None) -> int:
    st = build_setup(dyn_cfg(2, n_steps=n_steps)).study
    ph = st.physics
    E, xt = _active(st, _x(st))
    F = np.asarray(st.F, float).reshape(-1)
    w = time_weights(ph.n_steps, ph.dt) * np.array([ph.load_factor(float(s)) for s in ph.times()])
    if m is None:
        def full() -> None:
            res = ph.history(E, xt, F)
            (torch.as_tensor(w) * (res.u @ torch.as_tensor(F))).sum()
        return _saved(full)
    ph.checkpoint_every = m
    return _saved(lambda: ph.time_integral(E, xt, F, w))


def test_ck2_saved_memory_is_reduced() -> None:
    for name, f in (("heat2d", _heat_bytes), ("dyn2d", _dyn_bytes)):
        full, ck = f(64, None), f(64, 8)
        print(f"CK2 {name}: N=64 default {full} B, m=8 {ck} B, ratio {ck / full:.3f}")
        assert ck <= 0.25 * full


def test_ck3_saved_memory_scales_with_the_segment_count() -> None:
    r_full = _heat_bytes(128, None) / _heat_bytes(64, None)
    r_ck = _heat_bytes(128, 8) / _heat_bytes(64, 8)
    print(f"CK3 heat2d: default 128/64 {r_full:.3f}, m=8 128/64 {r_ck:.3f}")
    assert 1.8 <= r_full <= 2.2 and 1.8 <= r_ck <= 2.2


# ------------------------------------------------------------------------------------------------- CK4
def _systems(ph: Any) -> list[GridSPD]:
    return [ph.heat.system] if isinstance(ph, TransientHeatPhysics) else [ph.nm.effective, ph.nm.mass]


def _cost(cfg: dict, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int, int]:
    st = build_setup(cfg).study
    ph = st.physics
    calls = [0]
    orig = GridSPD._forward

    def counted(self: GridSPD, coef: np.ndarray, rhs: np.ndarray) -> Any:
        calls[0] += 1
        return orig(self, coef, rhs)
    fac0 = sum(s.n_factorizations for s in _systems(ph))
    runs0 = ph.n_runs
    with monkeypatch.context() as mp:
        mp.setattr(GridSPD, "_forward", counted)
        st.evaluate(_x(st))
    return calls[0], sum(s.n_factorizations for s in _systems(ph)) - fac0, ph.n_runs - runs0


@pytest.mark.parametrize("make", [heat_cfg, dyn_cfg])
def test_ck4_recompute_cost(make: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    s0, f0, r0 = _cost(make(2), monkeypatch)
    s1, f1, r1 = _cost(make(2, checkpoint_every=8), monkeypatch)
    print(f"CK4 {make.__name__}: solves default {s0}, m=8 {s1}; factorisations {f0}, {f1}; runs {r0}, {r1}")
    assert s1 <= 2 * s0 and f1 == f0 and r0 == 1 and r1 == 1


# ------------------------------------------------------------------------------------------------- CK5
CK5_XFAIL = ("CK5 FAILED on the first run for '4' (gecici_checkpoint_onkayit.md): the YAML registry converts a numeric "
             "string to an integer for every int option (configuration/registry.py), so checkpoint_every: '4' builds "
             "with m = 4; the physics constructors refuse it. The pre-registered expectation contradicted the "
             "repository's coercion rule")


@pytest.mark.parametrize("bad", [0, -2, 2.5, True, pytest.param("4", marks=pytest.mark.xfail(strict=True,
                                                                                              reason=CK5_XFAIL))])
def test_ck5_invalid_checkpoint_every_is_refused(bad: Any) -> None:
    st = build_setup(heat_cfg(2)).study
    ph = st.physics
    with pytest.raises(ValueError, match="checkpoint_every"):
        TransientHeatPhysics(ph.heat, ph.q, ph.dt, ph.n_steps, checkpoint_every=bad)
    dst = build_setup(dyn_cfg(2)).study
    with pytest.raises(ValueError, match="checkpoint_every"):
        NewmarkPhysics(dst.physics.nm, 1.0, 4, checkpoint_every=bad)
    with pytest.raises(ERRORS):
        build_setup(heat_cfg(2, checkpoint_every=bad))
    with pytest.raises(ERRORS):
        build_setup(dyn_cfg(2, checkpoint_every=bad))


def test_ck5_posthoc_numeric_string_follows_the_registry_rule() -> None:
    """Post hoc (after CK5 failed for '4'): YAML '4' is the integer 4, as for every int option of the registry."""
    assert build_setup(heat_cfg(2, checkpoint_every="4")).study.physics.checkpoint_every == 4
    assert build_setup(heat_cfg(2, n_steps="12")).study.physics.n_steps == 12


def test_march_without_observer_returns_the_last_state_of_run() -> None:
    st = build_setup(heat_cfg(2)).study
    ph = st.physics
    E, xt = _active(st, _x(st))
    k, c = ph.conductivities(E), ph.capacities(xt)
    T0, q = torch.as_tensor(ph.T0), torch.as_tensor(ph.q)
    T = ph.heat.run(k, c, T0, ph.dt, ph.n_steps, q)
    TN, s = ph.heat.march(k, c, T0, ph.dt, ph.n_steps, q, checkpoint_every=5)
    assert torch.equal(TN, T[-1]) and float(s) == 0.0
    assert isinstance(ph.heat, TransientHeat) and isinstance(st.physics, TransientHeatPhysics)
    dst = build_setup(dyn_cfg(2)).study
    nm: Newmark = dst.physics.nm
    E2, xt2 = _active(dst, _x(dst))
    rho = dst.physics.densities(xt2)
    z = torch.zeros(dst.domain.ndof, dtype=torch.float64)
    res = nm.run(E2, rho, z, z, 1.0, 7)
    u, v, a, s2 = nm.march(E2, rho, z, z, 1.0, 7, checkpoint_every=3)
    assert torch.equal(u, res.u[-1]) and torch.equal(v, res.v[-1]) and torch.equal(a, res.a[-1]) and float(s2) == 0.0
