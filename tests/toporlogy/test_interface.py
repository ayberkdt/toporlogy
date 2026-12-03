"""ASM Z2: zero-thickness cohesive interface elements, small displacement (preregistration
docs/foundations/prereg/ASM_Z2_interface.md; check IDs ZI01–ZI06)."""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest

from toporlogy.core.cohesive import CohesiveLaw
from toporlogy.fem.mesh import kernels as kn
from toporlogy.fem.mesh.history import StepRejected
from toporlogy.fem.mesh.interface import CohesiveProblem, InterfaceElements, split_mesh
from toporlogy.fem.mesh.linear import Factorization
from toporlogy.fem.mesh.mesh import box, perturb, rectangle
from toporlogy.fem.mesh.problem import ElasticProblem
from toporlogy.fem.mesh.quadrature import rule

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203-z2:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


E, NU = 70e9, 0.3
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
MM = 1e-3


def D_voigt(dim: int) -> np.ndarray:
    if dim == 2:
        return np.array([[LAM + 2 * MU, LAM, 0.0], [LAM, LAM + 2 * MU, 0.0], [0.0, 0.0, MU]])
    D = np.zeros((6, 6))
    D[:3, :3] = LAM
    D[np.arange(3), np.arange(3)] = LAM + 2 * MU
    D[np.arange(3, 6), np.arange(3, 6)] = MU
    return D


def law(K: float = 1e15, **kw) -> CohesiveLaw:
    args = {"normal_strength": 30e6, "shear_strength": 60e6, "G_Ic": 300.0, "G_IIc": 900.0, "eta": 2.25}
    args.update(kw)
    return CohesiveLaw(K, **args)


def split2d(nx: int = 4, ny: int = 4, lx: float = MM, ly: float = MM, at: float = 0.5 * MM, amp: float = 0.0,
            seed: int = 0, element: str = "Q4"):
    sm = split_mesh(rectangle(nx, ny, lx, ly, element=element), 1, at)
    mesh = perturb(sm.mesh, amp, seed=seed) if amp > 0 else sm.mesh
    return sm, mesh


def split3d(element: str = "H8", amp: float = 0.0, seed: int = 0, n=(2, 2, 2), lz: float = MM, axis: int = 2,
            at: float = 0.5 * MM):
    sm = split_mesh(box(*n, MM, MM, lz, element=element), axis, at)
    mesh = perturb(sm.mesh, amp, seed=seed) if amp > 0 else sm.mesh
    return sm, mesh


def iface(sm, mesh, thickness: float = 1.0, **kw) -> InterfaceElements:
    return InterfaceElements(mesh, sm.minus_faces, sm.plus_faces, sm.minus_centroids, sm.plus_centroids,
                             thickness=thickness, **kw)


# --------------------------------------------------------------------------------------------------------- ZI01
@pytest.mark.xfail(strict=True, reason="test design (ASM_Z2 Result): exact zero separations were demanded from the "
                   "preregistered operator delta = B u_e, a floating sum of +N R u and -N R u terms that leaves roundoff "
                   "(5.3e-23 m at |u| = 2e-6 m, relative 3e-17); the residual check passed; post hoc ZI01b below")
def test_ZI01_rigid_motions():
    print()
    for name, (sm, mesh) in (("Q4", split2d(amp=0.05 * MM, seed=1)), ("H8", split3d(amp=0.05 * MM, seed=2)),
                             ("T4", split3d("T4", amp=0.05 * MM, seed=3))):
        dim = mesh.dim
        it = iface(sm, mesh)
        cp = CohesiveProblem(mesh, D_voigt(dim), it, law())
        X = mesh.points
        W = np.zeros((dim, dim))
        W[0, 1], W[1, 0] = 1e-4, -1e-4
        Kmax = float(abs(cp.Kb).max())
        for u_field in (np.tile(1e-6 * np.arange(1, dim + 1), (mesh.n_nodes, 1)), X @ W.T):
            u = u_field.reshape(-1)
            sep = it.separations(u)
            f = cp.residual(u)
            _, _, upd = it.assemble(cp.law, u, cp.state)
            rel = float(np.abs(f).max()) / (Kmax * float(np.abs(u).max()))
            print(f"ZI01 {name}: max |sep| {np.abs(sep).max():.1e}, max |t| {np.abs(upd.traction).max():.1e}, "
                  f"f rel {rel:.1e}")
            assert np.all(sep == 0.0) and np.all(upd.traction == 0.0) and rel <= 1e-12


def test_ZI01b_posthoc_rigid_motions_roundoff_bound():
    """Post hoc (ASM_Z2 Result): ZI01 with the exact zeros replaced by a roundoff bound, |delta| <= 1e-14 max|u| and
    |t| <= K 1e-14 max|u|; residual threshold unchanged (1e-12)."""
    print()
    for name, (sm, mesh) in (("Q4", split2d(amp=0.05 * MM, seed=1)), ("H8", split3d(amp=0.05 * MM, seed=2)),
                             ("T4", split3d("T4", amp=0.05 * MM, seed=3))):
        dim = mesh.dim
        it = iface(sm, mesh)
        lw = law()
        cp = CohesiveProblem(mesh, D_voigt(dim), it, lw)
        X = mesh.points
        W = np.zeros((dim, dim))
        W[0, 1], W[1, 0] = 1e-4, -1e-4
        Kmax = float(abs(cp.Kb).max())
        for kind, u_field in (("translation", np.tile(1e-6 * np.arange(1, dim + 1), (mesh.n_nodes, 1))),
                              ("rotation", X @ W.T)):
            u = u_field.reshape(-1)
            umax = float(np.abs(u).max())
            sep = it.separations(u)
            f = cp.residual(u)
            _, _, upd = it.assemble(cp.law, u, cp.state)
            rel = float(np.abs(f).max()) / (Kmax * umax)
            s_rel = float(np.abs(sep).max()) / umax
            t_rel = float(np.abs(upd.traction).max()) / (lw.K * umax)
            print(f"ZI01b {name} {kind}: max |sep|/max|u| {s_rel:.1e}, max |t|/(K max|u|) {t_rel:.1e}, f rel {rel:.1e}")
            assert s_rel <= 1e-14 and t_rel <= 1e-14 and rel <= 1e-12


# --------------------------------------------------------------------------------------------------------- ZI02
def uniform_path(sm, mesh, lw: CohesiveLaw, deltas, thickness: float = 1.0, it: InterfaceElements | None = None):
    dim = mesh.dim
    it = iface(sm, mesh, thickness) if it is None else it
    cp = CohesiveProblem(mesh, D_voigt(dim), it, lw, thickness=thickness)
    plus = np.unique(sm.plus_faces)
    cent = mesh.cell_points().mean(axis=1)
    axis = 1 if dim == 2 else 2
    at = float(mesh.points[sm.minus_faces[0, 0], axis])
    plus_cells = cent[:, axis] > at
    plus_nodes = np.unique(mesh.cells[plus_cells])
    minus_nodes = np.setdiff1d(np.arange(mesh.n_nodes), plus_nodes)
    assert np.all(np.isin(plus, plus_nodes))
    dofs = np.concatenate([(minus_nodes[:, None] * dim + np.arange(dim)).ravel(),
                           (plus_nodes[:, None] * dim + np.arange(dim)).ravel()])
    o = np.argsort(dofs)
    out = []
    for jump in deltas:
        vals = np.concatenate([np.zeros(len(minus_nodes) * dim), np.tile(jump, len(plus_nodes))])
        r = cp.step((dofs[o], vals[o]), tol=1e-12)
        Rp = r.reactions.reshape(-1, dim)[plus_nodes].sum(axis=0)
        Rm = r.reactions.reshape(-1, dim)[minus_nodes].sum(axis=0)
        out.append((r, Rp, Rm))
    return it, cp, out


def mixed_path(dim: int):
    th = math.radians(30.0)
    d0 = 3e-8
    lams = np.array([0.5, 1.0, 2.0, 10.0, 4.0, 10.0, 100.0, 1000.0]) * d0
    jumps = []
    for lam in lams:
        dn, ds = lam * math.cos(th), lam * math.sin(th)
        jumps.append(np.array([ds, dn]) if dim == 2 else np.array([ds, 0.0, dn]))
    return lams, th, jumps


def test_ZI02_uniform_separation_path_reactions_and_area_scaling():
    print()
    lw = law()
    res_area = {}
    for name, (sm, mesh) in (("Q4", split2d()), ("Q4 wide", split2d(nx=8, lx=2 * MM)), ("H8", split3d())):
        dim = mesh.dim
        lams, th, jumps = mixed_path(dim)
        it, cp, out = uniform_path(sm, mesh, lw, jumps)
        st = lw.initial_state(1)
        et = er = 0.0
        for jump, (r, Rp, Rm) in zip(jumps, out):
            dn = jump[-1]
            ds = jump[0]
            # local frame: n = +y (2-D) / +z (3-D); t1 = n rotated (2-D) -> s = -jump_x; 3-D t1 from the facet
            sep = r.separation
            mp = lw.update(sep[:1], st)
            st = {k: v.copy() for k, v in mp.trial_state.items()}
            tr = r.traction
            et = max(et, float(np.abs(tr - mp.traction[0]).max() / max(np.abs(mp.traction).max(), 1.0)))
            assert np.allclose(np.abs(sep[:, 0]), dn, rtol=1e-12, atol=0) and np.allclose(
                np.hypot(sep[:, 1], sep[:, 2]), abs(ds), rtol=1e-12, atol=0)
            n_vec = it.normal.reshape(-1, dim)[0]
            # Σ plus reactions = ∫ Rᵀ t dA (uniform t): compare with the jump-direction resolution
            tg = np.zeros(dim)
            t_local = mp.traction[0]
            tg += t_local[0] * n_vec
            tang = jump - (jump @ n_vec) * n_vec
            if np.linalg.norm(tang) > 0:
                tg += math.hypot(t_local[1], t_local[2]) * tang / np.linalg.norm(tang)
            ref = it.area * tg
            scale = max(float(np.abs(ref).max()), 1e-300)
            if float(np.abs(ref).max()) > 0:
                er = max(er, float(np.abs(Rp - ref).max()) / scale, float(np.abs(Rp + Rm).max()) / scale)
        print(f"ZI02 {name}: tractions vs law {et:.1e}, reactions {er:.1e}, final damage {out[-1][0].damage.min():.3f}"
              f"..{out[-1][0].damage.max():.3f}")
        assert et <= 1e-12 and er <= 1e-12
        res_area[name] = (np.array([o[0].interface_energy for o in out]), np.array([o[0].dissipation for o in out]))
    eE = np.abs(res_area["Q4 wide"][0] - 2 * res_area["Q4"][0]).max() / np.abs(res_area["Q4"][0]).max()
    eD = np.abs(res_area["Q4 wide"][1] - 2 * res_area["Q4"][1]).max() / np.abs(res_area["Q4"][1]).max()
    print(f"ZI02 area scaling: energy {eE:.1e}, dissipation {eD:.1e}")
    assert eE <= 1e-12 and eD <= 1e-12


# --------------------------------------------------------------------------------------------------------- ZI03
def test_ZI03_series_patch():
    sm, mesh = split2d(amp=0.05 * MM, seed=4)
    it = iface(sm, mesh)
    lw = law()
    cp = CohesiveProblem(mesh, D_voigt(2), it, lw)
    P = mesh.points
    bot = np.flatnonzero(np.isclose(P[:, 1], 0.0))
    top = np.flatnonzero(np.isclose(P[:, 1], MM))
    corner = int(bot[np.argmin(P[bot, 0])])
    U = 0.5 * 3e-8                                                 # interface below onset
    dofs = np.concatenate([2 * bot + 1, [2 * corner], 2 * top + 1])
    vals = np.concatenate([np.zeros(len(bot) + 1), np.full(len(top), U)])
    o = np.argsort(dofs)
    r = cp.step((dofs[o], vals[o]), tol=1e-13)
    sig = U / (1 / lw.K + (1 - NU ** 2) * MM / E)
    et = float(np.abs(r.traction[:, 0] - sig).max() / sig)
    es = float(np.abs(r.traction[:, 1]).max() / sig)
    g = kn.geometry(mesh.ref, mesh.cell_points(), rule(mesh.ref.cell, 2))
    B = kn.strain_matrix(g.dNdx)
    eps = np.einsum("eqkj,ej->eqk", B, r.u[mesh.cell_dofs(2)])
    s = eps @ D_voigt(2).T
    eb = max(float(np.abs(s[..., 1] - sig).max() / sig), float(np.abs(s[..., 0]).max() / sig),
             float(np.abs(s[..., 2]).max() / sig))
    Rtop = float(r.reactions[2 * top + 1].sum())
    er = abs(Rtop - sig * MM) / (sig * MM)
    print(f"\nZI03 series patch: t_n {et:.1e}, t_s {es:.1e}, bulk {eb:.1e}, top reaction {er:.1e} (sigma {sig:.4e} Pa)")
    assert et <= 1e-10 and es <= 1e-10 and eb <= 1e-10 and er <= 1e-10


# --------------------------------------------------------------------------------------------------------- ZI04
def test_ZI04_orientation_permutation_and_2d_3d_equivalence():
    lw = law()
    print()
    for name, (sm, mesh) in (("Q4", split2d()), ("H8", split3d())):
        dim = mesh.dim
        lams, th, jumps = mixed_path(dim)
        _, _, ref = uniform_path(sm, mesh, lw, jumps)
        perm = RNG.permutation(len(sm.minus_faces))
        if dim == 2:
            idx = [1, 0]
        else:
            idx = [3, 2, 1, 0]
        mf, pf = sm.minus_faces[perm][:, idx], sm.plus_faces[perm][:, idx]
        it2 = InterfaceElements(mesh, mf, pf, sm.minus_centroids[perm], sm.plus_centroids[perm])
        _, _, alt = uniform_path(sm, mesh, lw, jumps, it=it2)
        e = 0.0
        for (r1, Rp1, _), (r2, Rp2, _) in zip(ref, alt):
            sc = max(float(np.abs(Rp1).max()), 1e-30)
            e = max(e, float(np.abs(Rp1 - Rp2).max()) / sc,
                    abs(r1.interface_energy - r2.interface_energy) / max(abs(r1.interface_energy), 1e-30),
                    abs(np.sort(r1.damage) - np.sort(r2.damage)).max())
        print(f"ZI04 {name} permutation: {e:.1e}")
        assert e <= 1e-12
    depth = 0.25 * MM
    res = {}
    for name in ("2d", "3d"):
        if name == "2d":
            sm, mesh = split2d()
            it = iface(sm, mesh, thickness=depth)
            cp = CohesiveProblem(mesh, D_voigt(2), it, lw, thickness=depth)
        else:
            sm, mesh = split3d(n=(4, 4, 1), lz=depth, axis=1)
            it = iface(sm, mesh)
            cp = CohesiveProblem(mesh, D_voigt(3), it, lw)
        dim = mesh.dim
        P = mesh.points
        bot = np.flatnonzero(np.isclose(P[:, 1], 0.0))
        top = np.flatnonzero(np.isclose(P[:, 1], MM))
        dl = [(bot[:, None] * dim + np.arange(dim)).ravel(), (top[:, None] * dim + np.arange(2)).ravel()]
        if dim == 3:
            others = np.setdiff1d(np.arange(mesh.n_nodes), np.concatenate([bot, top]))
            dl.append(3 * others + 2)
            dl.append(3 * top + 2)
        dofs = np.concatenate(dl)
        o = np.argsort(dofs)
        out = []
        for lam in np.array([0.5, 1.0, 2.0, 5.0, 20.0, 100.0, 700.0]) * 3e-8:
            vt = np.zeros((len(top), dim))
            vt[:, 0], vt[:, 1] = 0.5 * lam, lam
            vals = [np.zeros(len(bot) * dim), vt[:, :2].ravel()]
            if dim == 3:
                vals += [np.zeros(len(dl[2])), np.zeros(len(top))]
            r = cp.step((dofs[o], np.concatenate(vals)[o]), tol=1e-12)
            R = r.reactions.reshape(-1, dim)[top, :2].sum(axis=0)
            out.append(np.array([R[0], R[1], r.interface_energy, r.dissipation]))
        res[name] = np.array(out)
    e23 = float((np.abs(res["2d"] - res["3d"]) / np.abs(res["3d"]).max(axis=0)).max())
    print(f"ZI04 2-D vs 3-D slab: {e23:.1e}; final reactions {res['3d'][-1, :2]}, sum D {res['3d'][:, 3].sum():.3e} J")
    assert e23 <= 1e-9


# --------------------------------------------------------------------------------------------------------- ZI05
def test_ZI05_penalty_convergence_and_negative_controls():
    base = rectangle(8, 4, MM, 0.5 * MM)
    P0 = base.points
    left = np.flatnonzero(np.isclose(P0[:, 0], 0.0))
    right = np.flatnonzero(np.isclose(P0[:, 0], MM))
    ep = ElasticProblem(base, D_voigt(2))
    dofs0 = np.concatenate([2 * left, 2 * left + 1, 2 * right + 1])
    vals0 = np.concatenate([np.zeros(2 * len(left)), np.full(len(right), 1e-6)])
    fx = np.zeros(2 * base.n_nodes, bool)
    fx[dofs0] = True
    fr = np.flatnonzero(~fx)
    u_int = np.zeros(2 * base.n_nodes)
    u_int[dofs0] = vals0
    u_int[fr] = Factorization(ep.K[fr][:, fr], "spd").solve(-(ep.K[fr][:, dofs0] @ vals0))
    sm = split_mesh(base, 1, 0.25 * MM)
    mesh = sm.mesh
    orig = np.arange(base.n_nodes)
    pmap = np.zeros(mesh.n_nodes, np.int64)
    pmap[:base.n_nodes] = orig
    pmap[sm.plus_faces.ravel()] = sm.minus_faces.ravel()
    P = mesh.points
    left = np.flatnonzero(np.isclose(P[:, 0], 0.0))
    right = np.flatnonzero(np.isclose(P[:, 0], MM))
    dofs = np.concatenate([2 * left, 2 * left + 1, 2 * right + 1])
    vals = np.concatenate([np.zeros(2 * len(left)), np.full(len(right), 1e-6)])
    o = np.argsort(dofs)
    errs, conds = {}, {}
    for K in (1e16, 1e17, 1e18, 1e19):
        lw = CohesiveLaw(K, 1e10, 1e10, 1e6, 1e6, 2.0)
        it = iface(sm, mesh)
        cp = CohesiveProblem(mesh, D_voigt(2), it, lw)
        r = cp.step((dofs[o], vals[o]), tol=1e-12)
        u = r.u.reshape(-1, 2)
        ui = u_int.reshape(-1, 2)[pmap]
        errs[K] = float(np.abs(u - ui).max() / np.abs(u_int).max())
        fx = np.zeros(cp.ndof, bool)
        fx[dofs] = True
        f2 = np.flatnonzero(~fx)
        Kt = cp.tangent(r.u).toarray()[np.ix_(f2, f2)]
        conds[K] = float(np.linalg.cond(Kt))
        assert r.damage.max() == 0.0
    Ks = sorted(errs)
    ratios = [errs[a] / errs[b] for a, b in zip(Ks[:-1], Ks[1:])]
    cr = [conds[b] / conds[a] for a, b in zip(Ks[:-1], Ks[1:])]
    print(f"\nZI05 errors {errs}, ratios {ratios}; cond {conds}, cond ratios {cr}")
    assert all(8.0 <= q <= 12.0 for q in ratios)
    assert all(q > 1.0 for q in cr) and 5.0 <= cr[-1] <= 15.0
    # negative controls
    sm2, mesh2 = split2d()
    lw = law()
    jumps = [np.array([0.0, f * 3e-8]) for f in (0.5, 1.0, 2.0, 10.0)]
    _, _, good = uniform_path(sm2, mesh2, lw, jumps)
    bad_it = InterfaceElements(mesh2, sm2.plus_faces, sm2.minus_faces, sm2.minus_centroids)   # normal into the minus-named side
    _, _, bad = uniform_path(sm2, mesh2, lw, jumps, it=bad_it)
    peak = max(abs(o[1][1]) for o in good)
    print(f"ZI05 swapped normals: damage good {good[-1][0].damage.max():.3f}, swapped {bad[-1][0].damage.max():.3f}; "
          f"reaction good peak {peak:.3e} N, swapped final {abs(bad[-1][1][1]):.3e} N")
    assert good[-1][0].damage.max() > 0.0 and bad[-1][0].damage.max() == 0.0 and abs(bad[-1][1][1]) > peak
    with pytest.raises(ValueError):
        InterfaceElements(mesh2, sm2.minus_faces, np.roll(sm2.plus_faces, 1, axis=0), sm2.minus_centroids)
    with pytest.raises(ValueError):
        InterfaceElements(mesh2, sm2.plus_faces, sm2.minus_faces, sm2.minus_centroids, sm2.minus_centroids)


# --------------------------------------------------------------------------------------------------------- ZI06
@pytest.mark.xfail(strict=True, reason="test design (ASM_Z2 Result): the 'softening' load (top u_y = 2e-7 m) puts a "
                   "bulk stress of about 15 MPa and an interface separation below delta_0 = 3e-8 m (the bulk takes most of "
                   "the displacement), so no point is damaged and the test stops before the FD, rollback and refusal "
                   "checks; post hoc ZI06b below")
def test_ZI06_tangent_fd_rollback_refusals():
    print()
    lw = law()
    for name, (sm, mesh) in (("Q4", split2d(amp=0.05 * MM, seed=6)), ("H8", split3d(amp=0.05 * MM, seed=7))):
        dim = mesh.dim
        it = iface(sm, mesh)
        cp = CohesiveProblem(mesh, D_voigt(dim), it, lw)
        P = mesh.points
        ax = dim - 1 if dim == 3 else 1
        bot = np.flatnonzero(np.isclose(P[:, ax], 0.0))
        top = np.flatnonzero(np.isclose(P[:, ax], MM))
        dofs = np.concatenate([(bot[:, None] * dim + np.arange(dim)).ravel(), (top[:, None] * dim + np.arange(dim)).ravel()])
        o = np.argsort(dofs)

        def vals(lam: float) -> np.ndarray:
            vt = np.zeros((len(top), dim))
            vt[:, 0], vt[:, ax] = 0.4 * lam, lam
            return np.concatenate([np.zeros(len(bot) * dim), vt.ravel()])[o]
        cp.step((dofs[o], vals(3e-8)), tol=1e-12)
        r = cp.step((dofs[o], vals(2e-7)), tol=1e-12)
        assert r.damage.max() > 0.0
        u_tr = 1.5 * r.u
        Kt = cp.tangent(u_tr)
        fx = np.zeros(cp.ndof, bool)
        fx[dofs] = True
        fr = np.flatnonzero(~fx)
        worst = 0.0
        for _ in range(4):
            v = np.zeros(cp.ndof)
            v[fr] = RNG.normal(size=len(fr))
            v /= np.linalg.norm(v)
            an = (Kt @ v)[fr]
            best = math.inf
            for h in (1e-3, 1e-4, 1e-5, 1e-6):
                hh = h * float(np.abs(u_tr).max())
                fd = (cp.residual(u_tr + hh * v) - cp.residual(u_tr - hh * v))[fr] / (2 * hh)
                best = min(best, float(np.linalg.norm(fd - an) / np.linalg.norm(an)))
            worst = max(worst, best)
        snap_u, snap_s = cp.u.copy(), {k: v.copy() for k, v in cp.state.items()}
        with pytest.raises(StepRejected):
            cp.step((dofs[o], vals(5e-6)), tol=1e-12, max_iter=1)
        assert np.array_equal(cp.u, snap_u) and all(np.array_equal(cp.state[k], snap_s[k]) for k in snap_s)
        print(f"ZI06 {name}: tangent vs FD {worst:.1e}; rollback bitwise")
        assert worst <= 1e-6
    sm, mesh = split3d()
    it = iface(sm, mesh)
    with pytest.raises(ValueError):
        CohesiveProblem(mesh, D_voigt(3), it, law(tear_strength=40e6))
    with pytest.raises(ValueError):
        InterfaceElements(mesh, sm.minus_faces, sm.minus_faces, sm.minus_centroids)
    with pytest.raises(ValueError):
        InterfaceElements(mesh, sm.minus_faces[:-1], sm.plus_faces, sm.minus_centroids)


def test_ZI06b_posthoc_tangent_fd_rollback_refusals_in_softening():
    """Post hoc (ASM_Z2 Result): ZI06 loaded into softening (top u_y 3e-8, 3e-7, 6e-7 m; the bulk alone needs about
    3.9e-7 m for 30 MPa); every check and threshold unchanged."""
    print()
    lw = law()
    for name, (sm, mesh) in (("Q4", split2d(amp=0.05 * MM, seed=6)), ("H8", split3d(amp=0.05 * MM, seed=7))):
        dim = mesh.dim
        it = iface(sm, mesh)
        cp = CohesiveProblem(mesh, D_voigt(dim), it, lw)
        P = mesh.points
        ax = dim - 1 if dim == 3 else 1
        bot = np.flatnonzero(np.isclose(P[:, ax], 0.0))
        top = np.flatnonzero(np.isclose(P[:, ax], MM))
        dofs = np.concatenate([(bot[:, None] * dim + np.arange(dim)).ravel(), (top[:, None] * dim + np.arange(dim)).ravel()])
        o = np.argsort(dofs)

        def vals(lam: float) -> np.ndarray:
            vt = np.zeros((len(top), dim))
            vt[:, 0], vt[:, ax] = 0.4 * lam, lam
            return np.concatenate([np.zeros(len(bot) * dim), vt.ravel()])[o]
        for lam in (3e-8, 3e-7, 6e-7):
            r = cp.step((dofs[o], vals(lam)), tol=1e-12)
        print(f"ZI06b {name}: damage at the FD state {r.damage.min():.3f}..{r.damage.max():.3f}")
        assert r.damage.max() > 0.0
        u_tr = 1.5 * r.u
        Kt = cp.tangent(u_tr)
        fx = np.zeros(cp.ndof, bool)
        fx[dofs] = True
        fr = np.flatnonzero(~fx)
        worst = 0.0
        for _ in range(4):
            v = np.zeros(cp.ndof)
            v[fr] = RNG.normal(size=len(fr))
            v /= np.linalg.norm(v)
            an = (Kt @ v)[fr]
            best = math.inf
            for h in (1e-3, 1e-4, 1e-5, 1e-6):
                hh = h * float(np.abs(u_tr).max())
                fd = (cp.residual(u_tr + hh * v) - cp.residual(u_tr - hh * v))[fr] / (2 * hh)
                best = min(best, float(np.linalg.norm(fd - an) / np.linalg.norm(an)))
            worst = max(worst, best)
        snap_u, snap_s = cp.u.copy(), {k: v.copy() for k, v in cp.state.items()}
        with pytest.raises(StepRejected):
            cp.step((dofs[o], vals(5e-6)), tol=1e-12, max_iter=1)
        assert np.array_equal(cp.u, snap_u) and all(np.array_equal(cp.state[k], snap_s[k]) for k in snap_s)
        print(f"ZI06b {name}: tangent vs FD {worst:.1e}; rollback bitwise")
        assert worst <= 1e-6
    sm, mesh = split3d()
    it = iface(sm, mesh)
    with pytest.raises(ValueError):
        CohesiveProblem(mesh, D_voigt(3), it, law(tear_strength=40e6))
    with pytest.raises(ValueError):
        InterfaceElements(mesh, sm.minus_faces, sm.minus_faces, sm.minus_centroids)
    with pytest.raises(ValueError):
        InterfaceElements(mesh, sm.minus_faces[:-1], sm.plus_faces, sm.minus_centroids)
