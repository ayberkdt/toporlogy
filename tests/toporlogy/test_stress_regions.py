"""Regional (clustered) stress aggregation and the stress over robust realisations (optimization/stress_regions.py).

Pre-registered in docs/olcumler/gerilme_bolgesel_onkayit.md (RS1-RS6, RR1-RR3, RY1-RY3) before the first run;
thresholds there. The study is the L-bracket example (examples/research/stress_lbracket2d.yaml) at a grey interior
design, where the relaxation x̄^q has a finite derivative.
"""
from __future__ import annotations

import copy
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from toporlogy.configuration.build import build_setup
from toporlogy.configuration.registry import ConfigError
from toporlogy.optimization.local import Aggregated
from toporlogy.optimization.robust import RobustSet
from toporlogy.optimization.stress import VonMises
from toporlogy.optimization.stress_regions import (RealisationField, RegionField, Regions, kmeans_regions,
                                                   regional_responses)

REPO = Path(__file__).resolve().parents[2]
FD_TOL, FD_H = 1e-6, 1e-6


@cache
def _raw() -> dict[str, Any]:
    return yaml.safe_load((REPO / "examples" / "research" / "stress_lbracket2d.yaml").read_text(encoding="utf-8"))


def _study(**stress: Any) -> Any:
    raw = copy.deepcopy(_raw())
    raw["constraints"][0]["response"].update(stress)
    return build_setup(raw).study


def _x(study: Any, seed: int = 0) -> np.ndarray:
    n = len(study.default_start())
    return np.random.default_rng(seed).uniform(0.3, 0.7, n)


def _fd_errors(study: Any, x: np.ndarray, rows: list[int], n_dir: int = 3, h: float = FD_H,
               richardson: bool = False) -> list[float]:
    """Relative error of dg·d against the central difference of g along random directions (FD evaluations without
    gradients: the stress-level groups and the adaptive scales stay as the gradient evaluation set them)."""
    ev = study.evaluate(x, gradients=True)
    rng = np.random.default_rng(1)
    out = []

    def central(d: np.ndarray, step: float) -> np.ndarray:
        gp = study.evaluate(x + step * d, gradients=False).g
        gm = study.evaluate(x - step * d, gradients=False).g
        return (gp - gm) / (2 * step)

    for _ in range(n_dir):
        d = rng.standard_normal(len(x))
        g1 = central(d, h)
        g = (4 * g1 - central(d, 2 * h)) / 3 if richardson else g1
        for i in rows:
            fd = g[i]
            ad = float(ev.dg[i] @ d)
            out.append(abs(fd - ad) / max(abs(fd), abs(ad), 1e-300))
    return out


# ------------------------------------------------------------------------------------------------- RS
def test_rs1_kmeans_is_a_deterministic_partition() -> None:
    pts = np.random.default_rng(3).random((200, 2))
    a, b = kmeans_regions(pts, 5), kmeans_regions(pts, 5)
    assert np.array_equal(a, b)
    assert a.shape == (200,) and set(a.tolist()) <= set(range(5))
    st = _study(regions=4, clustering="spatial")
    groups = st.constraints[0].response.field.regions.groups
    allidx = torch.cat(groups).sort().values
    assert torch.equal(allidx, torch.arange(len(allidx)))            # every element exactly once
    assert len(allidx) == len(st.constraints[0].response.field.regions.field.elements)


@pytest.mark.parametrize("clustering", ["stress_level", "spatial"])
def test_rs2_one_region_equals_the_plain_aggregate(clustering: str) -> None:
    plain, one = _study(), _study(regions=1, clustering=clustering)
    x = _x(plain)
    a, b = plain.evaluate(x), one.evaluate(x)
    assert [c.key for c in one.constraints] == ["stress_0", "connectivity"]
    assert np.array_equal(a.g, b.g)
    assert np.array_equal(a.dg, b.dg)


RS3_XFAIL = ("RS3 FAILED on the first run (gerilme_bolgesel_onkayit.md): central difference h = 1e-6 lies in the "
             "round-off region; max rel 3.86e-6 (stress_level), 2.07e-5 (spatial); the unchanged plain constraint "
             "gives 2.53e-6 at the same h (gerilme_bolgesel_fd_tani.txt)")


@pytest.mark.xfail(strict=True, reason=RS3_XFAIL)
@pytest.mark.parametrize("clustering", ["stress_level", "spatial"])
def test_rs3_region_gradients_against_central_differences(clustering: str) -> None:
    st = _study(regions=4, clustering=clustering)
    errs = _fd_errors(st, _x(st), rows=[0, 1, 2, 3])
    print(f"RS3 {clustering}: max rel {max(errs):.2e}")
    assert max(errs) <= FD_TOL


@pytest.mark.parametrize("clustering", ["stress_level", "spatial"])
def test_rs3_posthoc_richardson(clustering: str) -> None:
    """Post hoc (after RS3 failed): the repository's Richardson check (h = 1e-3, test_stress.py), RS3's threshold."""
    st = _study(regions=4, clustering=clustering)
    errs = _fd_errors(st, _x(st), rows=[0, 1, 2, 3], h=1e-3, richardson=True)
    print(f"RS3 post hoc {clustering}: max rel {max(errs):.2e}")
    assert max(errs) <= FD_TOL


def test_rs4_stress_level_region_zero_holds_the_maximum() -> None:
    st = _study(regions=4)
    x = _x(st)
    st.evaluate(x)
    responses = [c.response for c in st.constraints[:4]]
    maxima = [r.last_max for r in responses]
    regions = responses[0].field.regions
    sizes = [len(g) for g in regions.groups]
    assert maxima[0] == max(maxima)
    assert max(sizes) - min(sizes) <= 1
    full = regions.field
    st2 = _study()
    st2.evaluate(x)
    assert maxima[0] == st2.constraints[0].response.last_max
    assert full is responses[3].field.regions.field


def test_rs5_evaluation_without_gradients_keeps_the_groups() -> None:
    st = _study(regions=3)
    x = _x(st)
    st.evaluate(x, gradients=True)
    regions = st.constraints[0].response.field.regions
    before = [g.clone() for g in regions.groups]
    st.evaluate(_x(st, seed=7), gradients=False)
    assert all(torch.equal(a, b) for a, b in zip(before, regions.groups, strict=True))
    st.evaluate(_x(st, seed=7), gradients=True)
    assert not all(torch.equal(a, b) for a, b in zip(before, regions.groups, strict=True))


def test_rs6_invalid_input_is_refused() -> None:
    st = _study()
    field = st.constraints[0].response.field
    with pytest.raises(ValueError, match="integer >= 1"):
        Regions(field, 0)
    with pytest.raises(ValueError, match="clustering"):
        Regions(field, 2, "random")
    with pytest.raises(ValueError, match="1 <= n"):
        Regions(field, len(field.elements) + 1, "spatial")
    regions = Regions(field, len(field.elements) + 1, "stress_level")
    ctx = st.context(torch.as_tensor(_x(st)), True)
    with pytest.raises(ValueError, match="regions for"):
        RegionField(regions, 0)(ctx)


# ------------------------------------------------------------------------------------------------- RR
def test_rr1_intermediate_realisation_equals_the_plain_field() -> None:
    plain, inter = _study(), _study(realisations=["intermediate"])
    x = _x(plain)
    a, b = plain.evaluate(x), inter.evaluate(x)
    assert np.array_equal(a.g, b.g)
    assert np.array_equal(a.dg, b.dg)


@pytest.mark.xfail(strict=True, reason="RR2 FAILED on the first run: central difference h = 1e-6 in the round-off "
                                       "region, max rel 5.33e-6 (gerilme_bolgesel_fd_tani.txt)")
def test_rr2_three_realisation_gradient_against_central_differences() -> None:
    st = _study(realisations=["eroded", "intermediate", "dilated"])
    errs = _fd_errors(st, _x(st), rows=[0])
    print(f"RR2: max rel {max(errs):.2e}")
    assert max(errs) <= FD_TOL


def test_rr2_posthoc_richardson() -> None:
    """Post hoc (after RR2 failed): Richardson check, h = 1e-3, RR2's threshold."""
    st = _study(realisations=["eroded", "intermediate", "dilated"])
    errs = _fd_errors(st, _x(st), rows=[0], h=1e-3, richardson=True)
    print(f"RR2 post hoc: max rel {max(errs):.2e}")
    assert max(errs) <= FD_TOL


def test_rr3_invalid_realisations_are_refused() -> None:
    field = _study().constraints[0].response.field
    with pytest.raises(ValueError, match="subset"):
        RealisationField(field, RobustSet(), ["eroded", "melted"])
    with pytest.raises(ValueError, match="at most once"):
        RealisationField(field, RobustSet(), ["eroded", "eroded"])
    with pytest.raises(ValueError, match="subset"):
        RealisationField(field, RobustSet(), [])


# ------------------------------------------------------------------------------------------------- RY
def test_ry1_regions_give_named_constraints() -> None:
    assert [c.key for c in _study(regions=4).constraints] == ["stress_0", "stress_1", "stress_2", "stress_3",
                                                              "connectivity"]
    raw = copy.deepcopy(_raw())
    raw["constraints"][0]["response"]["regions"] = 4
    raw["constraints"][0]["name"] = "s"
    keys = [c.key for c in build_setup(raw).study.constraints]
    assert keys == ["s_0", "s_1", "s_2", "s_3", "connectivity"]


def test_ry2_regions_cannot_be_the_objective() -> None:
    raw = copy.deepcopy(_raw())
    raw["objective"] = {"type": "stress", "sigma_lim": 2.5, "regions": 2}
    raw["constraints"] = [{"response": {"type": "volume"}, "upper": 0.5}]
    with pytest.raises(ConfigError, match="only be a constraint"):
        build_setup(raw)


def test_ry3_plain_yaml_stress_is_the_documented_composition() -> None:
    st = _study()
    x = _x(st)
    a = st.evaluate(x)
    d = st.domain
    c = d.element_centers()
    mask = ((c >= (34.0, 12.0)) & (c <= (40.0, 16.0))).all(1).reshape(d.shape)
    st.constraints[0].response = Aggregated(VonMises(d, 2.5, nu=0.3, E0=1.0, form="ratio", q=0.5, exclude=mask),
                                            "pnorm", 8.0, 0.5, name="stress")
    b = st.evaluate(x)
    assert np.array_equal(a.g, b.g)
    assert np.array_equal(a.dg, b.dg)


def test_regional_responses_names_and_shared_field() -> None:
    field = _study().constraints[0].response.field
    parts = regional_responses(field, 3, "spatial", name="vm")
    assert [p.name for p in parts] == ["vm_0", "vm_1", "vm_2"]
    assert len({id(p.field.regions) for p in parts}) == 1
