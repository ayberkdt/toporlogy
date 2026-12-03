"""Double cantilever beam (DCB, mode I) on the cohesive interface elements of ASM Z2 (ASM Z3 slice, Z10 only;
preregistration ``docs/foundations/prereg/ASM_Z3_dcb.md``).

Specimen (2-D, plane strain or plane stress as the caller builds the Voigt D): two arms of thickness h and length L
on [0, L] × [0, 2h], width b (the 2-D thickness). The interface is the plane y = h; the precrack 0 ≤ x < a₀ keeps its
duplicated nodes but has no interface faces (free crack faces, no contact). Load line x = 0: the opening Δ is
prescribed as u_y = +Δ/2 at the node (0, 3h/2) of the upper arm and u_y = −Δ/2 at (0, h/2) of the lower arm, with
u_x = 0 at the lower node (rigid translation) and u_y = 0 at the lower-side node (L, h) of the far end (rigid
rotation: both load nodes lie on x = 0, so they do not fix it; ASM Z3 run 1 defect). The far support lies on the
symmetry plane, where the mode I solution has u_y = 0, so its reaction vanishes up to roundoff and is recorded. The
load P is the reaction at the upper node.

Control. :func:`opening_control` prescribes a monotone or general opening history and halves a step that raises
:class:`toporlogy.fem.mesh.history.StepRejected` (the problem state is unchanged after a rejection), at most
``max_cuts`` times per requested opening (halving depth: the substep never falls below the requested increment /
2^max_cuts; once halved, the substep size is kept to the end of that increment; ASM Z3 run 1 defect: the first version
counted every rejection, including those after successful substeps, and gave up while making progress); every
accepted step is recorded and the number of rejections per requested opening is kept. There is no arc length:
a DCB with a crack long enough for stable growth does not snap back under opening control; a snap-back would show as
a failure to converge after the cuts and is reported, not hidden.

Local separation control (ASM Z3c; ``docs/foundations/prereg/ASM_Z3c_dcb_separation.md``). Opening control stops
just past the peak (ASM Z3 Result and its correction). :func:`separation_control` prescribes instead the normal
separation of one interface quadrature point per step, the leading point: largest normal separation among the points
with damage < 1 in the committed state. The target is its committed separation plus ``increment`` (halved on
failure, at most ``max_cuts`` times), and Δ is an unknown. Newton on (u_free, Δ) solves the augmented sparse system
[[K_ff, K_fp m], [b_f, b_p m]] (m the Δ multipliers, b the normal-separation row of the point) by a general LU; a step
converges when the free residual is ≤ tol × the internal-force scale and |separation − target| ≤ 1e-9 |target|. Δ may
decrease along the path (snap-back); it is recorded, not hidden. :func:`propagate_delamination` runs opening control
until the first opening it cannot reach and then separation control. ASM Z3b (dissipation control) failed and was
removed.

ENF (ASM Z11; ``docs/foundations/prereg/ASM_Z11_enf.md``). Three-point bending of the same two-arm specimen: span 2L
= ``spec.length`` between the supports at the lower corners (u_y = 0), load u_y = −Δ at the top mid-span node with
u_x = 0 there (rigid translation), precrack 0 ≤ x < a₀ < L. The interface covers every face; the precrack points
start fully damaged (pure mode II λ₀ = S/K, λ_f = 2G_IIc/(Kλ₀), κ = λ_f), so the law leaves only its frictionless
compression closure there (no tension, no shear). Their exact dissipation (G_IIc each) is the model's
``dissipation_offset`` and is subtracted from the path's ``dissipation_exact``. P is the downward load (the
recorded load is sign(m₀) × reaction). :func:`enf_compliance` is the LEFM reference on the same discretisation with
the precrack faces closed (normal stiffness K, no shear), so G_II = P²/(2b) dC/da, P = √(2 b G_IIc / C′), Δ = C P
(:func:`lefm_curve`). Simple beam theory (:func:`enf_beam_compliance`, Euler–Bernoulli, arms sliding without
friction over the crack, no shear deformation): C = (2L³ + 3a³)/(8 E′ b h³), from memory, comparison only.
Separation control with ``component=1`` prescribes the shear separation of the leading point (largest |δ_s| with
damage < 1) in its current sign. With the law's unilateral closure the first step does not converge (ASM Z11 run 1: the
precrack faces sit at zero gap and zero pressure, and about 50 points switch between open and closed at |δ_n| ~ 1e-12 m
each Newton iteration, the residual stalling at 3e-3 of the force scale); the ENF is therefore run with
``CohesiveLaw(normal_tie=True)`` (ASM Z11b; ``docs/foundations/prereg/ASM_Z11b_enf_tie.md``), a linear frictionless
normal tie on the whole interface, valid while its tension stays negligible (checked by the caller).

MMB (ASM Z12; ``docs/foundations/prereg/ASM_Z12_mmb.md``). Mixed-mode bending of the same two-arm specimen, span
2L = ``spec.length``, precrack 0 ≤ x < a₀ < L with free faces (interface on the faces with x ≥ a₀ only, as the DCB).
A rigid lever is represented by its force pattern: the external force is P g with g = +α on u_y at the tab node
(0, 3h/2) of the upper arm and −1 on u_y at the saddle node (L, 2h); the supports hold u_y = 0 at (0, h/2) and (2L, 0)
and u_x = 0 at the saddle. The lever displacement Δ = g · u is work-conjugate to P, so the external work is ∫P dΔ
(trapezoidal) and the mode ratio of the loads is fixed by α (α = c/(c + L) for a lever arm c). The tab load splits into
an opening pair of (α − ¼)P and a symmetric part, so 1/4 < α < 1 is required (positive opening share). Newton runs
on (u_free, P) with one linear constraint b · u = target, solved as the augmented system [[K_ff, −g_f], [b_f, 0]] by
a general LU: b = g gives lever control (:func:`lever_control`, Δ prescribed, halving as :func:`opening_control`),
b = the normal-separation row of the leading point gives local separation control (:func:`lever_separation_control`,
as ASM Z3c, P and Δ unknown); :func:`propagate_mmb` switches from the first to the second at the first rejection. LEFM
reference: G = P²/(2b) dC/da from the lever compliance of the same discretisation (:func:`mmb_compliance`, undamaged
interface for x ≥ a, free faces; it also returns the smallest precrack opening, which must be positive for the free
crack assumption), and the mode partition B = G_II/G = K_II²/(K_I² + K_II²) from the interaction integral of ASM L2b
on a monolithic mesh with a traction-free crack (:func:`mmb_mode_mix`); G_c(B) is the law's BK toughness and
P = √(2 b G_c(B(a)) / C′), Δ = C P (:func:`lefm_curve` with one G_c per crack length). Simple beam theory gives
G_I/G_II = (4/3)(4α − 1)² (:func:`mmb_beam_mode_ratio`, from memory, comparison only).

Crack metrics per accepted step from the interface quadrature points: a_sep = largest x with damage 1 (a₀ if none),
a_dam = largest x with damage > 0 (a₀ if none), separated and damaged interface areas Σ dA, cumulative dissipation
(sum of the step dissipations) and external work by the trapezoidal rule over the prescribed DOFs.

LEFM reference on the same discretisation (:func:`lefm_compliance`, :func:`lefm_curve`): C(a) = Δ/P from linear
solves with the interface bonded (undamaged penalty) for x ≥ a; G = P²/(2b) dC/da by central differences;
propagation at G = G_c: P = √(2 b G_c / C′(a)), Δ = C(a) P. Simple beam theory (Euler–Bernoulli arms clamped at the
crack tip, each a cantilever of length a: Δ = 2 P a³/(3 E′ I), I = b h³/12) gives C = 8 a³/(E′ b h³) and
G = 12 P² a²/(E′ b² h³); :func:`beam_theory_compliance` returns it for comparison only (no root rotation, no shear).
Sources R11–R13 not read.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from toporlogy.core.cohesive import CohesiveLaw
from toporlogy.fem.mesh.history import StepRejected
from toporlogy.fem.mesh.interface import CohesiveProblem, CohesiveStep, InterfaceElements, SplitMesh, split_mesh
from toporlogy.fem.mesh.jintegral import crack_mesh, domain_integrals
from toporlogy.fem.mesh.linear import Factorization
from toporlogy.fem.mesh.mesh import rectangle
from toporlogy.fem.mesh.problem import Dirichlet, ElasticProblem

__all__ = ["DCB", "DCBModel", "DCBPath", "beam_theory_compliance", "dcb_model", "enf_beam_compliance",
           "enf_compliance", "enf_model", "lefm_compliance", "lefm_curve", "lever_control",
           "lever_separation_control", "MMBModel", "mmb_beam_mode_ratio", "mmb_compliance", "mmb_mode_mix",
           "mmb_model", "opening_control", "propagate_delamination", "propagate_mmb", "separation_control"]


FACTORS = np.array([0.5, -0.5, 0.0, 0.0])                               # multipliers of Δ on the prescribed DOFs


@dataclass(frozen=True)
class DCB:
    """DCB geometry in m: arm length ``length`` (L), arm thickness ``arm`` (h), precrack ``a0``, width ``width``
    (b, the 2-D thickness)."""

    length: float
    arm: float
    a0: float
    width: float = 1.0


@dataclass
class DCBModel:
    """A meshed DCB (or ENF, :func:`enf_model`): split mesh, interface, cohesive problem, prescribed DOFs and
    their multipliers of Δ (DCB: [upper u_y, lower u_y, lower u_x, far-end u_y], [½, −½, 0, 0]), interface point x
    (nf·nq,), and the exact dissipation of the initial state (precrack faces of the ENF), subtracted in the path."""

    spec: DCB
    crack: float
    split: SplitMesh
    interface: InterfaceElements
    problem: CohesiveProblem
    dofs: np.ndarray
    factors: np.ndarray
    point_x: np.ndarray
    dissipation_offset: float = 0.0

    def prescribed(self, opening: float) -> tuple[np.ndarray, np.ndarray]:
        return self.dofs, self.factors * float(opening)


def _split(spec: DCB, nx: int, ny_arm: int, element: str) -> SplitMesh:
    if not (0.0 < spec.a0 < spec.length) or spec.arm <= 0.0 or spec.width <= 0.0:
        raise ValueError("DCB: need 0 < a0 < length, arm > 0, width > 0")
    return split_mesh(rectangle(nx, 2 * ny_arm, spec.length, 2.0 * spec.arm, element=element), 1, spec.arm)


def _bonded(sm: SplitMesh, spec: DCB, crack: float, tol: float) -> np.ndarray:
    P = sm.mesh.points
    xmin = P[sm.minus_faces, 0].min(axis=1)
    xmax = P[sm.minus_faces, 0].max(axis=1)
    edges = np.unique(np.concatenate([xmin, xmax]))
    if np.abs(edges - crack).min() > tol * spec.length:
        raise ValueError(f"DCB: crack length {crack} does not lie on an interface face boundary")
    keep = xmin >= crack - tol * spec.length
    if not np.any(keep):
        raise ValueError("DCB: no bonded interface face beyond the crack")
    return keep


def _load_dofs(sm: SplitMesh, spec: DCB, tol: float) -> np.ndarray:
    P = sm.mesh.points
    out = []
    for y in (1.5 * spec.arm, 0.5 * spec.arm):
        hit = np.flatnonzero((np.abs(P[:, 0]) <= tol * spec.length) & (np.abs(P[:, 1] - y) <= tol * spec.length))
        if len(hit) != 1:
            raise ValueError(f"DCB: no unique mesh node at the load point (0, {y}); use an even node count per arm")
        out.append(int(hit[0]))
    up, lo = out
    minus = np.unique(sm.minus_faces)
    far = minus[np.abs(P[minus, 0] - spec.length) <= tol * spec.length]
    if len(far) != 1:
        raise ValueError("DCB: no unique lower-side interface node at the far end (L, h)")
    return np.array([2 * up + 1, 2 * lo + 1, 2 * lo, 2 * int(far[0]) + 1], np.int64)


def dcb_model(spec: DCB, D: np.ndarray, law: CohesiveLaw, nx: int, ny_arm: int, element: str = "Q9",
              crack: float | None = None, tol: float = 1e-9) -> DCBModel:
    """Mesh nx × 2 ny_arm cells of ``element``, split on y = h, interface on the faces with x ≥ crack (a₀ by
    default; must lie on a face boundary), load DOFs at the mid-thickness nodes of the arm ends (module notes)."""
    sm = _split(spec, nx, ny_arm, element)
    a = spec.a0 if crack is None else float(crack)
    keep = _bonded(sm, spec, a, tol)
    it = InterfaceElements(sm.mesh, sm.minus_faces[keep], sm.plus_faces[keep], sm.minus_centroids[keep],
                           sm.plus_centroids[keep], thickness=spec.width)
    cp = CohesiveProblem(sm.mesh, D, it, law, thickness=spec.width)
    return DCBModel(spec, a, sm, it, cp, _load_dofs(sm, spec, tol), FACTORS.copy(),
                    it.x[..., 0].reshape(-1).copy())


@dataclass
class DCBPath:
    """Accepted steps of an opening history (module notes): opening Δ, load P (upper reaction), cumulative external
    work, bulk and interface energy, cumulative dissipation (sum of the law's step increments) and the exact
    cumulative dissipation of the committed state (``CohesiveLaw.cumulative_dissipation``), a_sep, a_dam,
    separated and damaged areas, Newton iterations, reactions on the prescribed DOFs; ``cuts`` (rejections) per
    requested opening (or per separation-controlled step); ``rejected`` the opening at which control failed (None
    if all were reached); ``switch`` the number of opening-controlled steps before :func:`propagate_delamination`
    switched to separation control (None if it did not); ``control`` per separation-controlled step (point index,
    target separation)."""

    opening: list[float] = field(default_factory=list)
    load: list[float] = field(default_factory=list)
    work: list[float] = field(default_factory=list)
    bulk_energy: list[float] = field(default_factory=list)
    interface_energy: list[float] = field(default_factory=list)
    dissipation: list[float] = field(default_factory=list)
    dissipation_exact: list[float] = field(default_factory=list)
    a_sep: list[float] = field(default_factory=list)
    a_dam: list[float] = field(default_factory=list)
    area_sep: list[float] = field(default_factory=list)
    area_dam: list[float] = field(default_factory=list)
    iterations: list[int] = field(default_factory=list)
    reactions: list[list[float]] = field(default_factory=list)
    cuts: list[int] = field(default_factory=list)
    rejected: float | None = None
    switch: int | None = None
    control: list[tuple[int, float]] = field(default_factory=list)

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(getattr(self, k), float) for k in
                ("opening", "load", "work", "bulk_energy", "interface_energy", "dissipation", "dissipation_exact",
                 "a_sep", "a_dam", "area_sep", "area_dam")}


def _record(path: DCBPath, model: DCBModel, r: CohesiveStep, opening: float, prev_g: np.ndarray,
            prev_r: np.ndarray) -> None:
    g = model.factors * opening
    dA = model.interface.dA.reshape(-1)
    react = r.reactions[model.dofs]
    w0 = path.work[-1] if path.work else 0.0
    path.work.append(w0 + 0.5 * float((react + prev_r) @ (g - prev_g)))
    d0 = path.dissipation[-1] if path.dissipation else 0.0
    path.dissipation.append(d0 + r.dissipation)
    path.dissipation_exact.append(float(model.problem.law.cumulative_dissipation(model.problem.state) @ dA)
                                  - model.dissipation_offset)
    path.opening.append(float(opening))
    path.load.append(float(np.sign(model.factors[0]) * react[0]))
    path.bulk_energy.append(r.bulk_energy)
    path.interface_energy.append(r.interface_energy)
    sep = r.damage >= 1.0
    dam = r.damage > 0.0
    a0 = model.crack
    path.a_sep.append(float(model.point_x[sep].max()) if np.any(sep) else a0)
    path.a_dam.append(float(model.point_x[dam].max()) if np.any(dam) else a0)
    path.area_sep.append(float(dA[sep].sum()))
    path.area_dam.append(float(dA[dam].sum()))
    path.iterations.append(int(r.iterations))
    path.reactions.append(react.tolist())


def opening_control(model: DCBModel, openings, tol: float = 1e-9, max_iter: int = 30, max_cuts: int = 10,
                    path: DCBPath | None = None) -> DCBPath:
    """Step through the requested openings from the model's current state (module notes); returns the path (a
    given ``path`` is extended). Stops at the first opening not reached after ``max_cuts`` halvings and records it
    in ``rejected``."""
    path = DCBPath() if path is None else path
    cur = path.opening[-1] if path.opening else 0.0
    last_react = np.asarray(path.reactions[-1], float) if path.reactions else np.zeros(len(model.dofs))
    for target in openings:
        target = float(target)
        size = target - cur
        depth = cuts = 0
        while cur != target:
            g = target if abs(target - cur) <= abs(size) * (1.0 + 1e-12) else cur + size
            try:
                r = model.problem.step(model.prescribed(g), tol=tol, max_iter=max_iter)
            except StepRejected:
                cuts += 1
                depth += 1
                if depth > max_cuts:
                    path.cuts.append(cuts)
                    path.rejected = target
                    return path
                size *= 0.5
                continue
            _record(path, model, r, g, model.factors * cur, last_react)
            last_react = r.reactions[model.dofs].copy()
            cur = g
        path.cuts.append(cuts)
    return path


def _separation_step(model: DCBModel, free: np.ndarray, d0: float, j: int, target: float, tol: float,
                     max_iter: int, component: int = 0) -> tuple[CohesiveStep, float] | None:
    """One step with the separation component ``component`` (0 normal, 1 shear) of interface point ``j`` prescribed
    (= ``target``) and Δ unknown (module notes); commits and returns (step, Δ), or returns None with nothing
    committed."""
    cp, f, dofs = model.problem, model.factors, model.dofs
    it = cp.interface
    fj, qj = divmod(j, it.nq)
    brow = np.zeros(cp.ndof)
    np.add.at(brow, it.dofs[fj], it.B[fj, qj, component])
    bf = sp.csr_matrix(brow[free].reshape(1, -1))
    bp = float(brow[dofs] @ f)
    fixed = np.zeros(cp.ndof, bool)
    fixed[dofs] = True
    u = cp.u.copy()
    D = d0
    scale = 0.0
    for k in range(max_iter + 1):
        u[dofs] = f * D
        fi, Ki, upd = it.assemble(cp.law, u, cp.state, tangent=True)
        fb = cp.Kb @ u
        fint = fb + fi
        c = float(brow @ u) - target
        scale = max(scale, float(np.abs(fb).max()), float(np.abs(fi).max()))
        rf = fint[free]
        if float(np.abs(rf).max()) <= tol * scale and abs(c) <= 1e-9 * abs(target):
            cp.u = u
            cp.state = {key: np.array(v, float) for key, v in upd.trial_state.items()}
            dA = it.dA.reshape(-1)
            step = CohesiveStep(u.copy(), fint * fixed, upd.traction.copy(), it.separations(u),
                                np.array(cp.state["damage"]), 0.5 * float(u @ fb), float(np.sum(upd.energy * dA)),
                                float(np.sum(upd.dissipation * dA)), k)
            return step, D
        if k == max_iter:
            return None
        assert Ki is not None
        K = (cp.Kb + Ki).tocsr()
        Kf = K[free]
        A = sp.bmat([[Kf[:, free], sp.csr_matrix((Kf[:, dofs] @ f).reshape(-1, 1))],
                     [bf, sp.csr_matrix([[bp]])]]).tocsr()
        try:
            x = Factorization(A, "general").solve(-np.append(rf, c))
        except RuntimeError:
            return None
        if not np.all(np.isfinite(x)):
            return None
        u = u.copy()
        u[free] += x[:-1]
        D += float(x[-1])
    return None


def separation_control(model: DCBModel, opening_max: float, increment: float, tol: float = 1e-9, max_iter: int = 30,
                       max_cuts: int = 8, max_steps: int = 5000, path: DCBPath | None = None,
                       component: int = 0) -> DCBPath:
    """Continue from the model's current state with the normal separation of the leading interface point prescribed
    per step (module notes) until the opening reaches ``opening_max`` or ``max_steps`` steps were taken. A failed
    step is retried with the increment halved, at most ``max_cuts`` times; the next step starts again from
    ``increment``. Records ``rejected`` (the opening where it stopped) on failure or when no point with damage < 1 is
    left, and every accepted step in ``path`` like :func:`opening_control`, plus ``control``. ``component`` 0
    (default, ASM Z3c) prescribes the normal separation of the point with the largest normal separation; 1 (ASM Z11,
    ENF) the shear separation of the point with the largest |shear separation|, advanced in its current sign."""
    if not increment > 0.0:
        raise ValueError("separation_control: increment must be positive")
    if component not in (0, 1):
        raise ValueError("separation_control: component must be 0 (normal) or 1 (shear)")
    path = DCBPath() if path is None else path
    f = model.factors
    it = model.interface
    fixed = np.zeros(model.problem.ndof, bool)
    fixed[model.dofs] = True
    free = np.flatnonzero(~fixed)
    last_react = np.asarray(path.reactions[-1], float) if path.reactions else np.zeros(len(model.dofs))
    steps = 0
    while (path.opening[-1] if path.opening else 0.0) < opening_max and steps < max_steps:
        d0 = path.opening[-1] if path.opening else 0.0
        cand = np.flatnonzero(model.problem.state["damage"] < 1.0)
        if cand.size == 0:
            path.rejected = d0
            return path
        sep = it.separations(model.problem.u)[:, component]
        if component == 0:
            j = int(cand[np.argmax(sep[cand])])
            sgn = 1.0
        else:
            j = int(cand[np.argmax(np.abs(sep[cand]))])
            sgn = 1.0 if sep[j] >= 0.0 else -1.0
        h = float(increment)
        out = None
        cuts = 0
        while out is None:
            target = float(sep[j]) + sgn * h
            out = _separation_step(model, free, d0, j, target, tol, max_iter, component)
            if out is None:
                cuts += 1
                if cuts > max_cuts:
                    path.cuts.append(cuts)
                    path.rejected = d0
                    return path
                h *= 0.5
        r, g = out
        _record(path, model, r, g, f * d0, last_react)
        last_react = r.reactions[model.dofs].copy()
        path.cuts.append(cuts)
        path.control.append((j, target))
        steps += 1
    return path


def propagate_delamination(model: DCBModel, openings, opening_max: float, increment: float, tol: float = 1e-9,
                           max_iter: int = 30, max_cuts: int = 10, sep_cuts: int = 8,
                           max_steps: int = 5000, component: int = 0) -> DCBPath:
    """Opening control through ``openings`` (``max_cuts`` halvings) until the first opening that cannot be reached,
    then separation control (``sep_cuts`` halvings) to ``opening_max`` (module notes); ``path.switch`` is the number
    of accepted steps before the switch (None if opening control reached every opening)."""
    path = opening_control(model, openings, tol=tol, max_iter=max_iter, max_cuts=max_cuts)
    if path.rejected is None:
        return path
    path.rejected = None
    path.switch = len(path.opening)
    return separation_control(model, opening_max, increment, tol=tol, max_iter=max_iter, max_cuts=sep_cuts,
                              max_steps=max_steps, path=path, component=component)


def lefm_compliance(spec: DCB, D: np.ndarray, law: CohesiveLaw, nx: int, ny_arm: int, cracks,
                    element: str = "Q9", tol: float = 1e-9) -> np.ndarray:
    """C(a) = Δ/P (m/N) for each crack length (on face boundaries) from one linear solve with the undamaged
    interface tangent on the faces with x ≥ a (module notes)."""
    sm = _split(spec, nx, ny_arm, element)
    Kb = ElasticProblem(sm.mesh, D, thickness=spec.width).K
    dofs = _load_dofs(sm, spec, tol)
    fac = FACTORS
    ndof = sm.mesh.n_nodes * 2
    fixed = np.zeros(ndof, bool)
    fixed[dofs] = True
    free = np.flatnonzero(~fixed)
    out = []
    for a in np.asarray(cracks, float):
        keep = _bonded(sm, spec, float(a), tol)
        it = InterfaceElements(sm.mesh, sm.minus_faces[keep], sm.plus_faces[keep], sm.minus_centroids[keep],
                               sm.plus_centroids[keep], thickness=spec.width)
        _, Ki, _ = it.assemble(law, np.zeros(ndof), law.initial_state(it.nf * it.nq))
        assert Ki is not None
        K = (Kb + Ki).tocsr()
        u = np.zeros(ndof)
        u[dofs] = fac
        u[free] = Factorization(K[free][:, free], "symmetric_indefinite").solve(-(K[:, dofs] @ fac)[free])
        P = float((K @ u)[dofs[0]])
        out.append(1.0 / P)
    return np.asarray(out)


ENF_FACTORS = np.array([-1.0, 0.0, 0.0, 0.0])                         # load u_y = −Δ; u_x, supports fixed


def _enf_dofs(sm: SplitMesh, spec: DCB, tol: float) -> np.ndarray:
    P = sm.mesh.points
    L2, h = spec.length, spec.arm

    def unique(x: float, y: float) -> int:
        hit = np.flatnonzero((np.abs(P[:, 0] - x) <= tol * L2) & (np.abs(P[:, 1] - y) <= tol * L2))
        if len(hit) != 1:
            raise ValueError(f"ENF: no unique mesh node at ({x}, {y}); use an even nx")
        return int(hit[0])

    load, left, right = unique(0.5 * L2, 2.0 * h), unique(0.0, 0.0), unique(L2, 0.0)
    return np.array([2 * load + 1, 2 * load, 2 * left + 1, 2 * right + 1], np.int64)


def _precrack_state(law: CohesiveLaw, n: int, pre: np.ndarray) -> dict[str, np.ndarray]:
    st = law.initial_state(n)
    l0 = law.S / law.K
    lf = 2.0 * law.GIIc / (law.K * l0)
    st["damage"][pre] = 1.0 - law.k
    st["lambda0"][pre] = l0
    st["lambdaf"][pre] = lf
    st["kappa"][pre] = lf
    st["mode_mix0"][pre] = 1.0
    return st


def enf_model(spec: DCB, D: np.ndarray, law: CohesiveLaw, nx: int, ny_arm: int, element: str = "Q9",
              tol: float = 1e-9) -> DCBModel:
    """End-notched flexure (ASM Z11, module notes): span ``spec.length`` (2L) between the supports at (0, 0) and
    (2L, 0), load u_y = −Δ at (L, 2h) with u_x = 0 there, interface on every face; the precrack faces (quadrature
    points with x < a₀) start fully damaged (pure mode II λ₀, λ_f, κ = λ_f), so they carry only the law's frictionless
    compression closure. Raises ValueError unless a₀ < L."""
    if not spec.a0 < 0.5 * spec.length:
        raise ValueError("ENF: need a0 < L (half the span)")
    sm = _split(spec, nx, ny_arm, element)
    keep = _bonded(sm, spec, 0.0, tol)
    it = InterfaceElements(sm.mesh, sm.minus_faces[keep], sm.plus_faces[keep], sm.minus_centroids[keep],
                           sm.plus_centroids[keep], thickness=spec.width)
    cp = CohesiveProblem(sm.mesh, D, it, law, thickness=spec.width)
    x = it.x[..., 0].reshape(-1).copy()
    cp.state = _precrack_state(law, it.nf * it.nq, x < spec.a0)
    offset = float(law.cumulative_dissipation(cp.state) @ it.dA.reshape(-1))
    return DCBModel(spec, spec.a0, sm, it, cp, _enf_dofs(sm, spec, tol), ENF_FACTORS.copy(), x, offset)


def enf_compliance(spec: DCB, D: np.ndarray, law: CohesiveLaw, nx: int, ny_arm: int, cracks,
                   element: str = "Q9", tol: float = 1e-9) -> np.ndarray:
    """ENF C(a) = Δ/P (m/N) from one linear solve per crack length: interface on every face, tangent at zero
    separation with the precrack points (x < a) fully damaged (normal closure stiffness K, no shear) and the others
    undamaged; assumes closed precrack faces (module notes)."""
    sm = _split(spec, nx, ny_arm, element)
    Kb = ElasticProblem(sm.mesh, D, thickness=spec.width).K
    dofs = _enf_dofs(sm, spec, tol)
    keep = _bonded(sm, spec, 0.0, tol)
    it = InterfaceElements(sm.mesh, sm.minus_faces[keep], sm.plus_faces[keep], sm.minus_centroids[keep],
                           sm.plus_centroids[keep], thickness=spec.width)
    x = it.x[..., 0].reshape(-1)
    ndof = sm.mesh.n_nodes * 2
    fixed = np.zeros(ndof, bool)
    fixed[dofs] = True
    free = np.flatnonzero(~fixed)
    out = []
    for a in np.asarray(cracks, float):
        if not 0.0 < a < 0.5 * spec.length:
            raise ValueError("ENF: crack lengths must lie in (0, L)")
        _, Ki, _ = it.assemble(law, np.zeros(ndof), _precrack_state(law, it.nf * it.nq, x < a))
        assert Ki is not None
        K = (Kb + Ki).tocsr()
        u = np.zeros(ndof)
        u[dofs] = ENF_FACTORS
        u[free] = Factorization(K[free][:, free], "symmetric_indefinite").solve(-(K[:, dofs] @ ENF_FACTORS)[free])
        P = -float((K @ u)[dofs[0]])
        out.append(1.0 / P)
    return np.asarray(out)


def enf_beam_compliance(spec: DCB, cracks, E_prime: float) -> np.ndarray:
    """Simple beam theory ENF compliance C = (2L³ + 3a³)/(8 E′ b h³), L = half span (comparison only; module
    notes)."""
    a = np.asarray(cracks, float)
    L = 0.5 * spec.length
    return (2.0 * L ** 3 + 3.0 * a ** 3) / (8.0 * E_prime * spec.width * spec.arm ** 3)


def lefm_curve(cracks, compliance, G_c, width: float) -> dict[str, np.ndarray]:
    """LEFM propagation curve from C(a) on a uniform crack grid: interior points a_i with C′ = (C_{i+1} − C_{i−1}) /
    (a_{i+1} − a_{i−1}), P = √(2 b G_c / C′), Δ = C P; ``G_c`` a number or one value per crack length (mixed mode,
    ASM Z12). Raises ValueError if C′ ≤ 0 or the grid is not uniform."""
    a = np.asarray(cracks, float)
    C = np.asarray(compliance, float)
    if a.ndim != 1 or a.shape != C.shape or len(a) < 3:
        raise ValueError("lefm_curve: need matching 1-D arrays of at least 3 crack lengths")
    da = np.diff(a)
    if np.ptp(da) > 1e-9 * float(da.mean()) or da.min() <= 0.0:
        raise ValueError("lefm_curve: the crack grid must be uniform and increasing")
    dC = (C[2:] - C[:-2]) / (a[2:] - a[:-2])
    if np.any(dC <= 0.0):
        raise ValueError("lefm_curve: compliance must increase with crack length")
    Gc = np.asarray(G_c, float)
    if Gc.ndim and Gc.shape != a.shape:
        raise ValueError("lefm_curve: G_c must be a number or match the crack lengths")
    P = np.sqrt(2.0 * width * (Gc[1:-1] if Gc.ndim else Gc) / dC)
    return {"a": a[1:-1], "C": C[1:-1], "dCda": dC, "load": P, "opening": C[1:-1] * P}


def beam_theory_compliance(spec: DCB, cracks, E_prime: float) -> np.ndarray:
    """Simple beam theory C = 8 a³ / (E′ b h³) (module notes; comparison only)."""
    a = np.asarray(cracks, float)
    return 8.0 * a**3 / (E_prime * spec.width * spec.arm**3)


# ---------------------------------------------------------------------------------------------------------- MMB
@dataclass
class MMBModel:
    """A meshed mixed-mode bending specimen (ASM Z12, :func:`mmb_model`): split mesh, interface (bonded faces only),
    cohesive problem, support DOFs (held at zero: lower-left u_y, saddle u_x, right u_y), force pattern g (ndof,)
    (+α on the tab u_y, −1 on the saddle u_y; the external force is P g and the lever displacement Δ = g · u), tab
    weight α, interface point x."""

    spec: DCB
    alpha: float
    split: SplitMesh
    interface: InterfaceElements
    problem: CohesiveProblem
    supports: np.ndarray
    pattern: np.ndarray
    point_x: np.ndarray
    crack: float


def _mmb_nodes(points: np.ndarray, spec: DCB, tol: float) -> tuple[int, int, int, int]:
    L2, h = spec.length, spec.arm

    def unique(x: float, y: float) -> int:
        hit = np.flatnonzero((np.abs(points[:, 0] - x) <= tol * L2) & (np.abs(points[:, 1] - y) <= tol * L2))
        if len(hit) != 1:
            raise ValueError(f"MMB: no unique mesh node at ({x}, {y}); use an even nx and an even node count per arm")
        return int(hit[0])

    return unique(0.0, 1.5 * h), unique(0.0, 0.5 * h), unique(0.5 * L2, 2.0 * h), unique(L2, 0.0)


def _mmb_check(spec: DCB, alpha: float) -> None:
    if not 0.0 < spec.a0 < 0.5 * spec.length:
        raise ValueError("MMB: need 0 < a0 < L (half the span)")
    if not 0.25 < alpha < 1.0:
        raise ValueError("MMB: need 1/4 < alpha < 1 (opening-mode share of the tab load positive)")


def _mmb_bc(ndof: int, nodes: tuple[int, int, int, int], alpha: float) -> tuple[np.ndarray, np.ndarray]:
    tab, low, sad, right = nodes
    supports = np.array([2 * low + 1, 2 * sad, 2 * right + 1], np.int64)
    g = np.zeros(ndof)
    g[2 * tab + 1] = alpha
    g[2 * sad + 1] = -1.0
    return supports, g


def mmb_model(spec: DCB, D: np.ndarray, law: CohesiveLaw, nx: int, ny_arm: int, alpha: float, element: str = "Q9",
              tol: float = 1e-9) -> MMBModel:
    """Mixed-mode bending (ASM Z12, module notes): span ``spec.length`` (2L); tab load +αP (u_y) at (0, 3h/2) on the
    upper arm, saddle load −P (u_y) at (L, 2h); supports u_y = 0 at (0, h/2) and (2L, 0), u_x = 0 at the saddle;
    interface on the faces with x ≥ a₀ (free precrack faces, no contact). Raises ValueError unless 0 < a₀ < L and
    1/4 < α < 1."""
    _mmb_check(spec, alpha)
    sm = _split(spec, nx, ny_arm, element)
    keep = _bonded(sm, spec, spec.a0, tol)
    it = InterfaceElements(sm.mesh, sm.minus_faces[keep], sm.plus_faces[keep], sm.minus_centroids[keep],
                           sm.plus_centroids[keep], thickness=spec.width)
    cp = CohesiveProblem(sm.mesh, D, it, law, thickness=spec.width)
    supports, g = _mmb_bc(cp.ndof, _mmb_nodes(sm.mesh.points, spec, tol), alpha)
    return MMBModel(spec, float(alpha), sm, it, cp, supports, g, it.x[..., 0].reshape(-1).copy(), spec.a0)


def _record_lever(path: DCBPath, model: MMBModel, r: CohesiveStep, delta: float, P: float) -> None:
    dA = model.interface.dA.reshape(-1)
    d_prev = path.opening[-1] if path.opening else 0.0
    p_prev = path.load[-1] if path.load else 0.0
    w0 = path.work[-1] if path.work else 0.0
    path.work.append(w0 + 0.5 * (P + p_prev) * (delta - d_prev))
    d0 = path.dissipation[-1] if path.dissipation else 0.0
    path.dissipation.append(d0 + r.dissipation)
    path.dissipation_exact.append(float(model.problem.law.cumulative_dissipation(model.problem.state) @ dA))
    path.opening.append(float(delta))
    path.load.append(float(P))
    path.bulk_energy.append(r.bulk_energy)
    path.interface_energy.append(r.interface_energy)
    sep = r.damage >= 1.0
    dam = r.damage > 0.0
    a0 = model.crack
    path.a_sep.append(float(model.point_x[sep].max()) if np.any(sep) else a0)
    path.a_dam.append(float(model.point_x[dam].max()) if np.any(dam) else a0)
    path.area_sep.append(float(dA[sep].sum()))
    path.area_dam.append(float(dA[dam].sum()))
    path.iterations.append(int(r.iterations))
    path.reactions.append(r.reactions[model.supports].tolist())


def _lever_step(model: MMBModel, free: np.ndarray, P0: float, brow: np.ndarray, target: float, tol: float,
                max_iter: int) -> tuple[CohesiveStep, float, float] | None:
    """One step of the force pattern P g with the linear constraint brow · u = target (brow = g: lever control;
    a separation row: local separation control), P unknown (module notes); commits and returns (step, Δ = g · u, P),
    or returns None with nothing committed."""
    cp, g = model.problem, model.pattern
    it = cp.interface
    bf = sp.csr_matrix(brow[free].reshape(1, -1))
    gf = sp.csr_matrix(-g[free].reshape(-1, 1))
    fixed = np.zeros(cp.ndof, bool)
    fixed[model.supports] = True
    u = cp.u.copy()
    P = P0
    scale = 0.0
    ctol = 1e-9 * abs(target) if target != 0.0 else 0.0
    for k in range(max_iter + 1):
        fi, Ki, upd = it.assemble(cp.law, u, cp.state, tangent=True)
        fb = cp.Kb @ u
        fint = fb + fi
        rf = (fint - P * g)[free]
        c = float(brow @ u) - target
        scale = max(scale, float(np.abs(fb).max()), float(np.abs(fi).max()), abs(P) * float(np.abs(g).max()))
        if float(np.abs(rf).max()) <= tol * scale and abs(c) <= ctol:
            cp.u = u
            cp.state = {key: np.array(v, float) for key, v in upd.trial_state.items()}
            dA = it.dA.reshape(-1)
            step = CohesiveStep(u.copy(), fint * fixed, upd.traction.copy(), it.separations(u),
                                np.array(cp.state["damage"]), 0.5 * float(u @ fb), float(np.sum(upd.energy * dA)),
                                float(np.sum(upd.dissipation * dA)), k)
            return step, float(g @ u), P
        if k == max_iter:
            return None
        assert Ki is not None
        K = (cp.Kb + Ki).tocsr()
        A = sp.bmat([[K[free][:, free], gf], [bf, None]]).tocsr()
        try:
            x = Factorization(A, "general").solve(-np.append(rf, c))
        except RuntimeError:
            return None
        if not np.all(np.isfinite(x)):
            return None
        u = u.copy()
        u[free] += x[:-1]
        P += float(x[-1])
    return None


def _free(model: MMBModel) -> np.ndarray:
    fixed = np.zeros(model.problem.ndof, bool)
    fixed[model.supports] = True
    return np.flatnonzero(~fixed)


def lever_control(model: MMBModel, levers, tol: float = 1e-9, max_iter: int = 30, max_cuts: int = 10,
                  path: DCBPath | None = None) -> DCBPath:
    """Step the lever displacement Δ = g · u through ``levers`` with P unknown (module notes), halving like
    :func:`opening_control`; records ``rejected`` at the first lever displacement not reached."""
    path = DCBPath() if path is None else path
    free = _free(model)
    cur = path.opening[-1] if path.opening else 0.0
    for target in levers:
        target = float(target)
        size = target - cur
        depth = cuts = 0
        while cur != target:
            d = target if abs(target - cur) <= abs(size) * (1.0 + 1e-12) else cur + size
            out = _lever_step(model, free, path.load[-1] if path.load else 0.0, model.pattern, d, tol, max_iter)
            if out is None:
                cuts += 1
                depth += 1
                if depth > max_cuts:
                    path.cuts.append(cuts)
                    path.rejected = target
                    return path
                size *= 0.5
                continue
            r, _, P = out
            _record_lever(path, model, r, d, P)
            cur = d
        path.cuts.append(cuts)
    return path


def lever_separation_control(model: MMBModel, lever_max: float, increment: float, tol: float = 1e-9,
                             max_iter: int = 30, max_cuts: int = 8, max_steps: int = 5000,
                             path: DCBPath | None = None) -> DCBPath:
    """Continue with the normal separation of the leading interface point (largest normal separation among the points
    with damage < 1) prescribed per step, P and Δ unknown (module notes), until Δ reaches ``lever_max`` or
    ``max_steps`` steps were taken; halving and records as :func:`separation_control`."""
    if not increment > 0.0:
        raise ValueError("lever_separation_control: increment must be positive")
    path = DCBPath() if path is None else path
    cp, it = model.problem, model.interface
    free = _free(model)
    steps = 0
    while (path.opening[-1] if path.opening else 0.0) < lever_max and steps < max_steps:
        d0 = path.opening[-1] if path.opening else 0.0
        cand = np.flatnonzero(cp.state["damage"] < 1.0)
        if cand.size == 0:
            path.rejected = d0
            return path
        sep = it.separations(cp.u)[:, 0]
        j = int(cand[np.argmax(sep[cand])])
        fj, qj = divmod(j, it.nq)
        brow = np.zeros(cp.ndof)
        np.add.at(brow, it.dofs[fj], it.B[fj, qj, 0])
        h = float(increment)
        out = None
        cuts = 0
        while out is None:
            target = float(sep[j]) + h
            out = _lever_step(model, free, path.load[-1] if path.load else 0.0, brow, target, tol, max_iter)
            if out is None:
                cuts += 1
                if cuts > max_cuts:
                    path.cuts.append(cuts)
                    path.rejected = d0
                    return path
                h *= 0.5
        r, d, P = out
        _record_lever(path, model, r, d, P)
        path.cuts.append(cuts)
        path.control.append((j, target))
        steps += 1
    return path


def propagate_mmb(model: MMBModel, levers, lever_max: float, increment: float, tol: float = 1e-9, max_iter: int = 30,
                  max_cuts: int = 10, sep_cuts: int = 8, max_steps: int = 5000) -> DCBPath:
    """Lever control through ``levers`` until the first lever displacement that cannot be reached, then local
    separation control to ``lever_max`` (as :func:`propagate_delamination`)."""
    path = lever_control(model, levers, tol=tol, max_iter=max_iter, max_cuts=max_cuts)
    if path.rejected is None:
        return path
    path.rejected = None
    path.switch = len(path.opening)
    return lever_separation_control(model, lever_max, increment, tol=tol, max_iter=max_iter, max_cuts=sep_cuts,
                                    max_steps=max_steps, path=path)


def mmb_compliance(spec: DCB, D: np.ndarray, law: CohesiveLaw, nx: int, ny_arm: int, alpha: float, cracks,
                   element: str = "Q9", tol: float = 1e-9) -> dict[str, np.ndarray]:
    """LEFM reference on the same discretisation (module notes): per crack length (on face boundaries), one linear
    solve with the undamaged interface on the faces with x ≥ a and P = 1; returns the lever compliance C = g · u
    (m/N) and the smallest normal opening of the precrack node pairs with x < a (m/N; positive = open faces, as the
    free precrack assumes)."""
    _mmb_check(DCB(spec.length, spec.arm, float(np.min(cracks)), spec.width), alpha)
    if float(np.max(cracks)) >= 0.5 * spec.length:
        raise ValueError("MMB: crack lengths must lie in (0, L)")
    sm = _split(spec, nx, ny_arm, element)
    Kb = ElasticProblem(sm.mesh, D, thickness=spec.width).K
    ndof = sm.mesh.n_nodes * 2
    supports, g = _mmb_bc(ndof, _mmb_nodes(sm.mesh.points, spec, tol), alpha)
    fixed = np.zeros(ndof, bool)
    fixed[supports] = True
    free = np.flatnonzero(~fixed)
    P = sm.mesh.points
    mf, pf = np.asarray(sm.minus_faces).ravel(), np.asarray(sm.plus_faces).ravel()
    C, gap = [], []
    for a in np.asarray(cracks, float):
        keep = _bonded(sm, spec, float(a), tol)
        it = InterfaceElements(sm.mesh, sm.minus_faces[keep], sm.plus_faces[keep], sm.minus_centroids[keep],
                               sm.plus_centroids[keep], thickness=spec.width)
        _, Ki, _ = it.assemble(law, np.zeros(ndof), law.initial_state(it.nf * it.nq))
        assert Ki is not None
        K = (Kb + Ki).tocsr()
        u = np.zeros(ndof)
        u[free] = Factorization(K[free][:, free], "symmetric_indefinite").solve(g[free])
        C.append(float(g @ u))
        pre = P[mf, 0] < a - tol * spec.length
        gap.append(float((u[2 * pf[pre] + 1] - u[2 * mf[pre] + 1]).min()))
    return {"C": np.asarray(C), "gap_min": np.asarray(gap)}


def mmb_mode_mix(spec: DCB, D: np.ndarray, E: float, nu: float, plane: str, alpha: float, nx: int, ny_arm: int,
                 cracks, r_in: float, r_out: float, element: str = "Q9", tol: float = 1e-9) -> dict[str, np.ndarray]:
    """Mode partition of the LEFM reference (module notes): per crack length, a monolithic mesh with a traction-free
    crack along y = h for x < a (:func:`toporlogy.fem.mesh.jintegral.crack_mesh`), the MMB supports and P = 1;
    returns J, K_I, K_II from the domain and interaction integrals (ASM L2b) with the plateau weight (r_in, r_out)
    around (a, h), B = K_II²/(K_I² + K_II²) (= G_II/G), the lever compliance C = g · u of this mesh and the smallest
    crack-face opening (m/N)."""
    _mmb_check(DCB(spec.length, spec.arm, float(np.min(cracks)), spec.width), alpha)
    if float(np.max(cracks)) + r_out >= 0.5 * spec.length:
        raise ValueError("MMB: the J domain must not reach the saddle (a + r_out < L)")
    base = rectangle(nx, 2 * ny_arm, spec.length, 2.0 * spec.arm, element=element)
    out: dict[str, list[float]] = {k: [] for k in ("J", "K_I", "K_II", "B", "C", "gap_min")}
    for a in np.asarray(cracks, float):
        mesh = crack_mesh(base, (a, spec.arm), tol)
        prob = ElasticProblem(mesh, D, thickness=spec.width)
        supports, g = _mmb_bc(prob.ndof, _mmb_nodes(mesh.points, spec, tol), alpha)
        sol = prob.solve(g, Dirichlet([(supports, np.zeros(len(supports)))]))
        u = sol.u[:, 0]
        res = domain_integrals(prob, u, (a, spec.arm), (1.0, 0.0), r_in, r_out, E, nu, plane)
        assert res.K_I is not None and res.K_II is not None
        dup = np.arange(base.n_nodes, mesh.n_nodes)
        line = np.flatnonzero(np.abs(base.points[:, 1] - spec.arm) <= tol * spec.length)
        orig = line[np.argmin(np.abs(base.points[line, 0][None, :] - mesh.points[dup, 0][:, None]), axis=1)]
        out["J"].append(res.J)
        out["K_I"].append(res.K_I)
        out["K_II"].append(res.K_II)
        out["B"].append(res.K_II ** 2 / (res.K_I ** 2 + res.K_II ** 2))
        out["C"].append(float(g @ u))
        out["gap_min"].append(float((u[2 * dup + 1] - u[2 * orig + 1]).min()))
    return {k: np.asarray(v) for k, v in out.items()}


def mmb_beam_mode_ratio(alpha: float) -> float:
    """G_I/G_II = (4/3)((3c − L)/(c + L))² of simple beam theory for a lever arm c, here with α = c/(c + L), i.e.
    (4/3)(4α − 1)²; from memory, not read from a source in this session, comparison only."""
    return 4.0 / 3.0 * (4.0 * alpha - 1.0) ** 2
