"""Regional (clustered) aggregation of a local field and the field over robust realisations.

Regional aggregation
--------------------
One aggregate over every element (a single P-norm or KS constraint) smooths more the more elements it covers: the
gap between the aggregate and the true maximum grows with their number. Splitting the elements into ``n`` regions and
aggregating each region on its own gives ``n`` constraints, each over fewer elements, for an optimiser that takes
several constraints (MMA, GCMMA) [Le et al. 2010; Holmberg et al. 2013]. Two ways to form the regions:

``"stress_level"``  rank the elements by their current value (largest over the columns: load cases, realisations)
                    and cut the ranking into ``n`` consecutive groups of equal size; region 0 holds the most stressed
                    elements. The groups are formed again at every gradient-enabled evaluation (one per optimiser
                    iteration) and held in line searches and re-evaluations, as the adaptive scale of
                    :class:`~toporlogy.optimization.local.Aggregated` is. This is the stress-level clustering of
                    Holmberg et al. (2013); the grouping rule here (equal counts, consecutive ranks) is this
                    library's reading of it, its constants are not taken from the paper.
``"spatial"``       fixed groups of neighbouring elements: k-means (Lloyd) on the element centroids from a
                    farthest-point start, so the regions never change and each constraint stays one smooth function.

With ``n = 1`` both reduce to the plain aggregate, bit for bit (RS2 in ``docs/olcumler/gerilme_bolgesel_onkayit.md``).

Robust realisations
-------------------
:class:`RealisationField` evaluates a local field on several realisations of
:class:`~toporlogy.optimization.robust.RobustSet` (eroded, intermediate, dilated: one state solve each) and returns
them side by side as columns, elements on the first axis. Aggregated (or split into regions) as one field, the
constraint covers the stress of every realisation, the eroded and dilated designs included, which is the robust
stress formulation of da Silva et al. (2019). One aggregate over all realisations keeps one adaptive scale; three
separate aggregates would each update theirs.

Use
---
* ``regional_constraints(VonMises(...), 4, "stress_level")`` → four :class:`~toporlogy.optimization.study.Constraint`;
* ``Aggregated(RealisationField(VonMises(...), robust), "pnorm", 8, adaptive=0.5)`` → one robust constraint;
* both together: ``regional_constraints(RealisationField(...), 4)``;
* YAML: ``response: {type: stress, regions: 4, clustering: stress_level, realisations: [eroded, intermediate,
  dilated]}`` (with a ``robust`` block for the realisations).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from toporlogy.optimization.local import Aggregated, LocalField
from toporlogy.optimization.responses import EvalContext
from toporlogy.optimization.robust import REALISATIONS, RobustSet
from toporlogy.optimization.study import Constraint
from toporlogy.references import cite

__all__ = ["CLUSTERINGS", "Regions", "RegionField", "RealisationField", "regional_responses",
           "regional_constraints", "kmeans_regions"]

CLUSTERINGS = ("stress_level", "spatial")


def _cached_field(field: LocalField, ctx: EvalContext) -> torch.Tensor:
    """``field(ctx)`` computed once per evaluation: the regions of one field share it (cached in ``ctx.extra``)."""
    extra: dict[Any, Any] = ctx.extra
    key = ("field", id(field), id(ctx.xphys))         # a realisation context shares extra, not x̄
    if key not in extra:
        extra[key] = field(ctx)
    return extra[key]


def kmeans_regions(points: np.ndarray, n: int, iterations: int = 100) -> np.ndarray:
    """Region index (len(points),) of k-means on ``points`` from a deterministic farthest-point start.

    The first centre is the point nearest the centroid of all points; each further centre is the point farthest
    from the centres chosen so far (ties: the lowest index). Lloyd iterations follow until no point changes region.
    A region that empties keeps its last centre (its points went to nearer centres).
    """
    p = np.asarray(points, float)
    if not 1 <= n <= len(p):
        raise ValueError(f"regions: 1 <= n <= {len(p)} (number of entries), got {n}")
    centres = [int(np.argmin(((p - p.mean(0)) ** 2).sum(1)))]
    dist = ((p - p[centres[0]]) ** 2).sum(1)
    for _ in range(1, n):
        centres.append(int(np.argmax(dist)))
        dist = np.minimum(dist, ((p - p[centres[-1]]) ** 2).sum(1))
    c = p[centres].copy()
    label = np.full(len(p), -1)
    for _ in range(iterations):
        new = np.argmin(((p[:, None, :] - c[None, :, :]) ** 2).sum(2), axis=1)
        if np.array_equal(new, label):
            break
        label = new
        for k in range(n):
            if (label == k).any():
                c[k] = p[label == k].mean(0)
    return label


@cite("le_2010", "holmberg_2013", note="regional / clustered P-norm; stress-level clustering after holmberg_2013, "
                                       "grouping rule (equal counts) this library's")
class Regions:
    """Partition of the first axis (the elements) of a local field into ``n`` regions (module notes).

    Parameters
    ----------
    field : LocalField
        Value of shape (n_elements, ...): the first axis is split, the others (load cases, realisations) stay.
    n : int
        Number of regions (≥ 1).
    clustering : {"stress_level", "spatial"}
    points : array (n_elements, dim), optional
        Element centroids for ``"spatial"``; default ``field.domain.element_centers()[field.elements]``.

    Attributes
    ----------
    groups : list of LongTensor or None
        Element indices of every region (current ones).
    """

    def __init__(self, field: LocalField, n: int, clustering: str = "stress_level", points: Any = None) -> None:
        if clustering not in CLUSTERINGS:
            raise ValueError(f"clustering: one of {CLUSTERINGS}")
        if int(n) != n or n < 1:
            raise ValueError(f"regions: an integer >= 1, got {n}")
        self.field, self.n, self.clustering = field, int(n), clustering
        self.groups: list[torch.Tensor] | None = None
        if clustering == "spatial":
            if points is None:
                domain = getattr(field, "domain", None)
                elements = getattr(field, "elements", None)
                if domain is None or elements is None:
                    raise ValueError("spatial regions need points or a field with domain and elements")
                points = domain.element_centers()[elements]
            label = kmeans_regions(np.asarray(points, float), self.n)
            self.groups = [torch.as_tensor(np.flatnonzero(label == k), dtype=torch.long) for k in range(self.n)]

    def current(self, ctx: EvalContext) -> list[torch.Tensor]:
        """The regions for this evaluation (stress-level groups are formed again only when gradients are on)."""
        if self.clustering == "spatial":
            assert self.groups is not None
            return self.groups
        if self.groups is None or torch.is_grad_enabled():
            v = _cached_field(self.field, ctx).detach()
            rank = v.reshape(v.shape[0], -1).amax(dim=1)
            if self.n > len(rank):
                raise ValueError(f"regions: {self.n} regions for {len(rank)} elements")
            order = torch.argsort(rank, descending=True, stable=True)
            # membership by rank, natural order inside a region: the sum runs as in the plain aggregate
            self.groups = [g.sort().values for g in torch.tensor_split(order, self.n)]
        return self.groups


class RegionField(LocalField):
    """The entries of region ``k`` of a :class:`Regions` partition (a view of the shared field)."""

    def __init__(self, regions: Regions, k: int) -> None:
        if not 0 <= k < regions.n:
            raise ValueError(f"region index 0..{regions.n - 1}, got {k}")
        self.regions, self.k = regions, int(k)
        self.needs = frozenset(regions.field.needs)
        self.name = f"{regions.field.name}_r{k}"

    def __call__(self, ctx: EvalContext) -> torch.Tensor:
        idx = self.regions.current(ctx)[self.k].to(ctx.xphys.device)
        return _cached_field(self.regions.field, ctx)[idx]

    def weights(self, ctx: EvalContext) -> torch.Tensor | None:
        w = self.regions.field.weights(ctx)
        if w is None:
            return None
        return w[self.regions.current(ctx)[self.k].to(w.device)]


@cite("da_silva_2019", note="stress of the eroded, intermediate and dilated realisations in one constraint")
class RealisationField(LocalField):
    """A local field on several robust realisations, as columns: value (n_elements, n_columns · n_realisations).

    ``needs`` is empty: each realisation has its own state solve (through ``robust``), the study does none for it.
    """

    needs: frozenset[str] = frozenset()

    def __init__(self, field: LocalField, robust: RobustSet, realisations: Sequence[str] = REALISATIONS) -> None:
        bad = [r for r in realisations if r not in REALISATIONS]
        if bad or not realisations:
            raise ValueError(f"realisations: a non-empty subset of {REALISATIONS}, got {list(realisations)}")
        if len(set(realisations)) != len(realisations):
            raise ValueError(f"realisations: each at most once, got {list(realisations)}")
        self.field, self.robust, self.realisations = field, robust, tuple(realisations)
        self.name = f"robust_{field.name}"
        self.domain = getattr(field, "domain", None)
        self.elements = getattr(field, "elements", None)

    def __call__(self, ctx: EvalContext) -> torch.Tensor:
        need_u = "u" in self.field.needs
        cols = [self.field(self.robust.context(ctx, r, need_u)) for r in self.realisations]
        return torch.cat([c.reshape(c.shape[0], -1) for c in cols], dim=1)

    def weights(self, ctx: EvalContext) -> torch.Tensor | None:
        w = self.field.weights(ctx)
        if w is None:
            return None
        w2 = w.reshape(w.shape[0], -1)
        return torch.cat([w2] * len(self.realisations), dim=1)


def regional_responses(field: LocalField, n: int, clustering: str = "stress_level", kind: str = "pnorm",
                       parameter: float | None = None, adaptive: float | None = 0.5, weighted: bool = False,
                       name: str | None = None) -> list[Aggregated]:
    """One :class:`~toporlogy.optimization.local.Aggregated` per region of ``field`` (each its own adaptive scale);
    names ``<name>_0`` … ``<name>_{n-1}`` (default name: the field's)."""
    regions = Regions(field, n, clustering)
    base = name or field.name
    return [Aggregated(RegionField(regions, k), kind, parameter, adaptive, weighted, name=f"{base}_{k}")
            for k in range(regions.n)]


def regional_constraints(field: LocalField, n: int, clustering: str = "stress_level", kind: str = "pnorm",
                         parameter: float | None = None, adaptive: float | None = 0.5, upper: float = 1.0,
                         scale: float | None = None, weighted: bool = False,
                         name: str | None = None) -> list[Constraint]:
    """``n`` constraints ``A(field restricted to region k) ≤ upper`` (module notes)."""
    return [Constraint(r, float(upper), scale) for r in
            regional_responses(field, n, clustering, kind, parameter, adaptive, weighted, name)]
