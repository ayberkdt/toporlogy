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

Dissipation control (ASM Z3b; ``docs/foundations/prereg/ASM_Z3b_dcb_propagation.md``). Opening control stops at a
limit point just past the peak (ASM Z3 Result). With the linear bulk and ψ = ½(1 − d)Kλ² + ½K min(δ_n, 0)²
(homogeneous of degree 2 in δ at fixed damage), the stored energy is U = ½ uᵀ f_int = ½ Q Δ with Q = Σ (Δ multipliers ×
reactions), the load work-conjugate to Δ. Taking the work increment as the trapezoid ½(Q₀ + Q)(Δ − Δ₀), the
dissipation increment of a step is ½(Q₀Δ − QΔ₀); :func:`dissipation_control` prescribes it (= τ) with Δ as an unknown
(bordered Newton on (u_free, Δ), two solves with the factorised K_ff per iteration; converged when the free residual
is ≤ tol × the internal-force scale and |constraint| ≤ 1e-6 τ; a failed step halves τ). Δ may decrease (snap-back).
:func:`propagate` runs opening control until the first opening it cannot reach and then dissipation control. The
constraint needs the secant-energy identity and a dissipating state: it is not a general arc-length method.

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

from toporlogy.core.cohesive import CohesiveLaw
from toporlogy.fem.mesh.history import StepRejected
from toporlogy.fem.mesh.interface import CohesiveProblem, CohesiveStep, InterfaceElements, SplitMesh, split_mesh
from toporlogy.fem.mesh.linear import Factorization
from toporlogy.fem.mesh.mesh import rectangle
from toporlogy.fem.mesh.problem import ElasticProblem

__all__ = ["DCB", "DCBModel", "DCBPath", "beam_theory_compliance", "dcb_model", "dissipation_control",
           "lefm_compliance", "lefm_curve", "opening_control", "propagate"]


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
    """A meshed DCB: split mesh, interface (faces with x ≥ crack), cohesive problem, prescribed DOFs
    [upper u_y, lower u_y, lower u_x, far-end u_y] and their multipliers of Δ [½, −½, 0, 0], interface point x
    (nf·nq,)."""

    spec: DCB
    crack: float
    split: SplitMesh
    interface: InterfaceElements
    problem: CohesiveProblem
    dofs: np.ndarray
    factors: np.ndarray
    point_x: np.ndarray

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
    requested opening (or per dissipation-controlled step); ``rejected`` the opening at which control failed (None if
    all were reached); ``switch`` the number of opening-controlled steps before :func:`propagate` switched to
    dissipation control (None if it did not)."""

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
    path.dissipation_exact.append(float(model.problem.law.cumulative_dissipation(model.problem.state) @ dA))
    path.opening.append(float(opening))
    path.load.append(float(react[0]))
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


def _dissipation_step(model: DCBModel, free: np.ndarray, d0: float, Q0: float, tau: float, tol: float,
                      max_iter: int) -> tuple[CohesiveStep, float] | None:
    """One step with the dissipation increment ½(Q₀Δ − QΔ₀) = τ (module notes); commits and returns (step, Δ), or
    returns None with nothing committed."""
    cp, f, dofs = model.problem, model.factors, model.dofs
    it = cp.interface
    u = cp.u.copy()
    D = d0
    u[dofs] = f * D
    fixed = np.zeros(cp.ndof, bool)
    fixed[dofs] = True
    scale = 0.0
    for k in range(max_iter + 1):
        fi, Ki, upd = it.assemble(cp.law, u, cp.state, tangent=True)
        fb = cp.Kb @ u
        fint = fb + fi
        Q1 = float(f @ fint[dofs])
        c = 0.5 * (Q0 * D - Q1 * d0) - tau
        scale = max(scale, float(np.abs(fb).max()), float(np.abs(fi).max()))
        rf = fint[free]
        if float(np.abs(rf).max()) <= tol * scale and abs(c) <= 1e-6 * tau:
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
        Kff = K[free][:, free]
        kfp = K[free][:, dofs] @ f
        kpf = f @ K[dofs][:, free]
        kpp = float(f @ (K[dofs][:, dofs] @ f))
        try:
            fac = Factorization(Kff, "symmetric_indefinite")
        except RuntimeError:
            return None
        a = fac.solve(-rf)
        b = fac.solve(-kfp)
        cu = -0.5 * d0 * kpf
        den = float(cu @ b) + 0.5 * Q0 - 0.5 * d0 * kpp
        if not np.isfinite(den) or den == 0.0:
            return None
        dD = -(c + float(cu @ a)) / den
        du = a + b * dD
        if not (np.all(np.isfinite(du)) and np.isfinite(dD)):
            return None
        u = u.copy()
        u[free] += du
        D += dD
        u[dofs] = f * D
    return None


def dissipation_control(model: DCBModel, tau: float, opening_max: float, tol: float = 1e-9, max_iter: int = 30,
                        max_cuts: int = 10, max_steps: int = 5000, path: DCBPath | None = None) -> DCBPath:
    """Continue from the model's current (damaged) state with a prescribed dissipation increment per step until the
    opening reaches ``opening_max`` (module notes). A step that fails is retried with τ halved, at most ``max_cuts``
    times; the next step starts again from ``tau``. Records ``rejected`` (the opening where it stopped) on failure
    and the steps in ``path`` like :func:`opening_control`; Δ may decrease along the path (snap-back)."""
    if tau <= 0.0:
        raise ValueError("dissipation_control: tau must be positive")
    path = DCBPath() if path is None else path
    if not path.opening:
        raise ValueError("dissipation_control: start from a path with at least one accepted step")
    f = model.factors
    fixed = np.zeros(model.problem.ndof, bool)
    fixed[model.dofs] = True
    free = np.flatnonzero(~fixed)
    last_react = np.asarray(path.reactions[-1], float)
    steps = 0
    while path.opening[-1] < opening_max and steps < max_steps:
        d0 = path.opening[-1]
        Q0 = float(f @ last_react)
        t = float(tau)
        out = None
        cuts = 0
        while out is None:
            out = _dissipation_step(model, free, d0, Q0, t, tol, max_iter)
            if out is None:
                cuts += 1
                if cuts > max_cuts:
                    path.cuts.append(cuts)
                    path.rejected = d0
                    return path
                t *= 0.5
        r, g = out
        _record(path, model, r, g, f * d0, last_react)
        last_react = r.reactions[model.dofs].copy()
        path.cuts.append(cuts)
        steps += 1
    return path


def propagate(model: DCBModel, openings, tau: float, opening_max: float, tol: float = 1e-9, max_iter: int = 30,
              max_cuts: int = 10) -> DCBPath:
    """Opening control through ``openings`` until the first opening that cannot be reached, then dissipation control
    to ``opening_max`` (module notes); ``path.switch`` is the number of accepted steps before the switch (None if
    opening control reached every opening)."""
    path = opening_control(model, openings, tol=tol, max_iter=max_iter, max_cuts=max_cuts)
    if path.rejected is None:
        return path
    path.rejected = None
    path.switch = len(path.opening)
    return dissipation_control(model, tau, opening_max, tol=tol, max_iter=max_iter, max_cuts=max_cuts, path=path)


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


def lefm_curve(cracks, compliance, G_c: float, width: float) -> dict[str, np.ndarray]:
    """LEFM propagation curve from C(a) on a uniform crack grid: interior points a_i with C′ = (C_{i+1} − C_{i−1}) /
    (a_{i+1} − a_{i−1}), P = √(2 b G_c / C′), Δ = C P. Raises ValueError if C′ ≤ 0 or the grid is not uniform."""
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
    P = np.sqrt(2.0 * width * G_c / dC)
    return {"a": a[1:-1], "C": C[1:-1], "dCda": dC, "load": P, "opening": C[1:-1] * P}


def beam_theory_compliance(spec: DCB, cracks, E_prime: float) -> np.ndarray:
    """Simple beam theory C = 8 a³ / (E′ b h³) (module notes; comparison only)."""
    a = np.asarray(cracks, float)
    return 8.0 * a**3 / (E_prime * spec.width * spec.arm**3)
