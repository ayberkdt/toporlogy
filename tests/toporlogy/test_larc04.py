"""ASM K1c: LaRC04 failure criteria, linear in-plane shear (preregistration docs/foundations/prereg/ASM_K1c_larc04.md;
check IDs K01–K09)."""
from __future__ import annotations

import math
import zlib

import numpy as np
import pytest

import toporlogy.core.larc04 as lmod
from toporlogy.core.larc04 import LaRC04LinearShear

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203-k1c:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


MPA = 1e6
MAT = dict(E11=53.48e9, E22=17.7e9, G12=5.83e9, nu12=0.278, XT=1140 * MPA, XC=570 * MPA, YT=37.5 * MPA,
           YC=130.3 * MPA, SL=66.5 * MPA)


def law(**kw) -> LaRC04LinearShear:
    a = dict(MAT, ply="unidirectional")
    a.update(kw)
    return LaRC04LinearShear(**a)


def tensor(s11=0.0, s22=0.0, s33=0.0, s12=0.0, s13=0.0, s23=0.0) -> np.ndarray:
    return np.array([[[s11, s12, s13], [s12, s22, s23], [s13, s23, s33]]])


def rot1(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def dense_plane(m: LaRC04LinearShear, sig: np.ndarray, n: int = 1000001) -> float:
    """Independent oracle: projection tractions on a dense α grid."""
    a = np.linspace(0.0, math.pi, n, endpoint=False)
    nv = np.stack([np.zeros_like(a), np.cos(a), np.sin(a)], 1)
    mv = np.stack([np.zeros_like(a), -np.sin(a), np.cos(a)], 1)
    t = nv @ sig.T
    sn = np.einsum("ki,ki->k", nv, t)
    tT = np.einsum("ki,ki->k", mv, t)
    tL = t[:, 0]
    f = (tT / (m.S_T - m.eta_T * sn)) ** 2 + (tL / (m.S_is - m.eta_L * sn)) ** 2
    return float(f.max())


def rand_neg_block(scale: float) -> tuple[float, float, float]:
    """σ22, σ33, τ23 with a negative definite transverse block and distinct eigenvalues."""
    e1, e2 = -RNG.uniform(0.1, 1.0) * scale, -RNG.uniform(0.1, 1.0) * scale
    th = RNG.uniform(0, math.pi)
    c, s = math.cos(th), math.sin(th)
    return e1 * c * c + e2 * s * s, e1 * s * s + e2 * c * c, (e1 - e2) * c * s


# ======================================================================================================== K01
def test_k01_uniaxial_strengths() -> None:
    worst = 0.0
    ud = law()
    cases = [(ud, tensor(s11=MAT["XT"]), 3), (ud, tensor(s22=MAT["YT"]), 1), (ud, tensor(s12=MAT["SL"]), 1),
             (ud, tensor(s22=-MAT["YC"]), 2), (ud, tensor(s11=-MAT["XC"]), 4)]
    th = law(ply="thick")
    cases += [(th, tensor(s22=th.Y_is), 1), (th, tensor(s12=th.S_is), 1), (th, tensor(s22=-MAT["YC"]), 2),
              (th, tensor(s11=MAT["XT"]), 3)]
    for m, s, mode in cases:
        r = m.evaluate(s)
        worst = max(worst, abs(float(r.fi[0, mode - 1]) - 1.0))
        assert int(r.mode[0]) == mode
    r2 = ud.evaluate(tensor(s22=-MAT["YC"]))
    r4 = ud.evaluate(tensor(s11=-MAT["XC"]))
    da = abs(float(r2.fracture_angle[0]) - math.radians(53.0))
    dphi = abs(float(r4.misalignment_angle[0]) / ud.phi_c - 1)
    print(f"K01 worst |FI - 1| {worst:.2e}; alpha - alpha0 {da:.2e} rad; phi/phi_c - 1 {dphi:.2e}; psi {r4.kink_plane_angle[0]}")
    assert worst <= 1e-12 and da <= 1e-6 and dphi <= 1e-12 and float(r4.kink_plane_angle[0]) == 0.0


# ======================================================================================================== K02
def test_k02a_g_one_reduces_to_quadratic() -> None:
    m = law(g=1.0)
    s22 = RNG.uniform(0, 1.2, 50) * m.Y_is
    s12 = RNG.uniform(-1.2, 1.2, 50) * m.S_is
    S = np.concatenate([tensor(s22=a, s12=b) for a, b in zip(s22, s12, strict=True)])
    fi = m.evaluate(S).fi[:, 0]
    ref = (s22 / m.Y_is) ** 2 + (s12 / m.S_is) ** 2
    e = float(np.max(np.abs(fi / ref - 1)))
    print(f"K02a {e:.2e}")
    assert e <= 1e-14


def test_k02b_plane_stress_search_vs_eq64_oracle() -> None:
    m = law(ply="thick")
    a = np.linspace(0.0, math.pi, 1000001, endpoint=False)
    lo, hi = 0.0, 0.0
    for _ in range(40):
        s22 = -RNG.uniform(0.05, 1.0) * MAT["YC"]
        s12 = RNG.uniform(-1.0, 1.0) * m.S_is
        sn = 0.5 * s22 * (1 + np.cos(2 * a))
        tT = -0.5 * s22 * np.sin(2 * a)
        tL = s12 * np.cos(a)
        ref = float(np.max((tT / (m.S_T - m.eta_T * sn)) ** 2 + (tL / (m.S_is - m.eta_L * sn)) ** 2))
        got = float(m.evaluate(tensor(s22=s22, s12=s12)).fi[0, 1])
        lo, hi = min(lo, got - ref), max(hi, got - ref)
    print(f"K02b search - oracle in [{lo:.2e}, {hi:.2e}]")
    assert lo >= -1e-12 and hi <= 1e-9


def test_k02c_eq65_vs_projection_and_3d_search() -> None:
    m = law(ply="thick")
    worst_t, lo, hi = 0.0, 0.0, 0.0
    for _ in range(20):
        s22, s33, s23 = rand_neg_block(MAT["YC"])
        s12, s13 = RNG.uniform(-0.6, 0.6, 2) * m.S_is
        sig = tensor(s11=RNG.uniform(-0.9, 1.0) * MAT["YC"], s22=s22, s33=s33, s12=s12, s13=s13, s23=s23)[0]
        al = RNG.uniform(0, math.pi, 7)
        nv = np.stack([np.zeros(7), np.cos(al), np.sin(al)], 1)
        mv = np.stack([np.zeros(7), -np.sin(al), np.cos(al)], 1)
        t = nv @ sig.T
        sn, tT, tL = np.einsum("ki,ki->k", nv, t), np.einsum("ki,ki->k", mv, t), t[:, 0]
        ref = (tT / (m.S_T - m.eta_T * sn)) ** 2 + (tL / (m.S_is - m.eta_L * sn)) ** 2
        worst_t = max(worst_t, float(np.max(np.abs(m.plane_index(s22, s33, s23, s12, s13, al) / ref - 1))))
        got = float(m.evaluate(sig[None]).fi[0, 1])
        d = got - dense_plane(m, sig)
        lo, hi = min(lo, d), max(hi, d)
    print(f"K02c Eq. 65 vs projection {worst_t:.2e}; 3-D search - oracle in [{lo:.2e}, {hi:.2e}]")
    assert worst_t <= 1e-12 and lo >= -1e-12 and hi <= 1e-9


# ======================================================================================================== K03
def test_k03_transverse_rotation() -> None:
    m = law(ply="thick")
    states = []
    for _ in range(4):                                                 # #2 and #3
        s22, s33, s23 = rand_neg_block(MAT["YC"])
        s12, s13 = RNG.uniform(-0.5, 0.5, 2) * m.S_is
        states.append(tensor(s11=RNG.uniform(0, 0.5) * MAT["XT"], s22=s22, s33=s33, s12=s12, s13=s13, s23=s23)[0])
    for _ in range(4):                                                 # #5 and #4 (sigma11 < -YC)
        s22, s33, s23 = rand_neg_block(0.5 * MAT["YC"])
        s12, s13 = RNG.uniform(-0.3, 0.3, 2) * m.S_is
        states.append(tensor(s11=-RNG.uniform(1.1, 2.5) * MAT["YC"], s22=s22, s33=s33, s12=s12, s13=s13, s23=s23)[0])
    worst = 0.0
    for sig in states:
        base = m.evaluate(sig[None])
        for th in np.linspace(0.1, 3.0, 10):
            R = rot1(float(th))
            r = m.evaluate((R @ sig @ R.T)[None])
            for k in (1, 2, 3, 4, 5):
                a, b = float(base.fi[0, k]), float(r.fi[0, k])
                if math.isnan(a):
                    assert math.isnan(b)
                    continue
                worst = max(worst, abs(b - a) / max(abs(a), 1e-300))
    sig1 = tensor(s22=0.5 * m.Y_is, s33=0.4 * m.Y_is, s12=0.3 * m.S_is, s13=0.2 * m.S_is)[0]
    R = rot1(0.7)
    neg = abs(float(m.evaluate((R @ sig1 @ R.T)[None]).fi[0, 0]) / float(m.evaluate(sig1[None]).fi[0, 0]) - 1)
    r33 = m.evaluate(tensor(s33=-MAT["YC"]))
    print(f"K03 invariance {worst:.2e}; #1 under rotation changes by {neg:.3e}; sigma33 = -YC alone: index "
          f"{float(r33.index[0])}")
    assert worst <= 1e-9 and neg > 1e-3 and float(r33.index[0]) == 0.0


# ======================================================================================================== K04–K07
def test_k04_raw_index_not_strength_ratio() -> None:
    m = law()
    s = tensor(s22=0.3 * m.Y_is, s12=0.3 * m.S_is)
    f1, f2 = float(m.evaluate(s).fi[0, 0]), float(m.evaluate(2 * s).fi[0, 0])
    q = f2 / f1
    print(f"K04 FI(2s)/FI(s) = {q:.4f} (g = {m.g:.4f})")
    assert abs(q - 2) > 1e-2 and abs(q - 4) > 1e-2
    assert not any("ratio" in a for a in dir(m))


def test_k05_angle_convergence_and_competing_maxima() -> None:
    worst = 0.0
    for _ in range(20):
        s22, s33, s23 = rand_neg_block(MAT["YC"])
        s12, s13 = RNG.uniform(-0.6, 0.6, 2) * MAT["SL"]
        vals = [law(ply="thick", n_angles=k).plane_search(s22, s33, s23, s12, s13)[0] for k in (36, 90, 180, 720)]
        worst = max(worst, (max(vals) - min(vals)) / max(vals))
    m = law(ply="thick")
    sig = tensor(s22=-100 * MPA, s12=20 * MPA, s13=15 * MPA)[0]
    a = np.linspace(0, math.pi, 200001, endpoint=False)
    f = m.plane_index(-100 * MPA, 0.0, 0.0, 20 * MPA, 15 * MPA, a)
    npk = int(np.sum((f > np.roll(f, 1)) & (f > np.roll(f, -1))))
    got = float(m.evaluate(sig[None]).fi[0, 1])
    d = got - dense_plane(m, sig)
    print(f"K05 spread over n_angles {worst:.2e}; competing maxima: {npk} local maxima, search - oracle {d:.2e}")
    assert worst <= 1e-12 and npk >= 2 and -1e-12 <= d <= 1e-9


def test_k06_shear_sign() -> None:
    m = law(ply="thick")
    worst, flipped = 0.0, True
    for s in ([0, 0.5 * m.Y_is, 0, 0.4 * m.S_is], [0, -0.6 * MAT["YC"], -0.2 * MAT["YC"], 0.5 * m.S_is],
              [-0.8 * MAT["XC"], -0.1 * MAT["YC"], 0, 0.2 * m.S_is], [-0.6 * MAT["XC"], 0.3 * MAT["YT"], 0, 0.1 * m.S_is]):
        a = m.evaluate(tensor(s11=s[0], s22=s[1], s33=s[2], s12=s[3]))
        b = m.evaluate(tensor(s11=s[0], s22=s[1], s33=s[2], s12=-s[3]))
        for k in range(6):
            x, y = float(a.fi[0, k]), float(b.fi[0, k])
            if not math.isnan(x):
                worst = max(worst, abs(y - x) / max(abs(x), 1e-300))
        if not math.isnan(float(a.misalignment_angle[0])):
            flipped &= float(b.misalignment_angle[0]) == -float(a.misalignment_angle[0])
    print(f"K06 {worst:.2e}; phi sign flips {flipped}")
    assert worst <= 1e-14 and flipped


def test_k07_name_no_alias() -> None:
    assert LaRC04LinearShear.name == "larc04_linear_shear"
    names = [n.lower() for n in dir(lmod)]
    assert not any("larc03" in n or "larc05" in n for n in names)


# ======================================================================================================== K08–K09
def test_k08_parameters_and_refusals() -> None:
    m = law()
    a0 = math.radians(53.0)
    e = [abs(m.eta_T / (-1 / math.tan(2 * a0)) - 1),
         abs(m.S_T / (MAT["YC"] * math.cos(a0) * (math.sin(a0) + math.cos(a0) / math.tan(2 * a0))) - 1)]
    p = m.phi_c
    e.append(abs(MAT["XC"] * (math.sin(p) * math.cos(p) - m.eta_L * math.sin(p) ** 2) / MAT["SL"] - 1))
    th = law(ply="thick")
    tn = law(ply="thin", thickness=0.125e-3, G_Ic=165.0, G_IIc=540.0)
    lam = 2 * (1 / MAT["E22"] - (MAT["nu12"] * MAT["E22"] / MAT["E11"]) ** 2 / MAT["E11"])
    e += [abs(th.Y_is / (1.12 * math.sqrt(2) * MAT["YT"]) - 1), abs(th.S_is / (math.sqrt(2) * MAT["SL"]) - 1),
          abs(tn.Y_is / math.sqrt(8 * 165.0 / (math.pi * 0.125e-3 * lam)) - 1),
          abs(tn.S_is / math.sqrt(8 * MAT["G12"] * 540.0 / (math.pi * 0.125e-3)) - 1), abs(tn.g / (165 / 540) - 1),
          abs(th.g / (1.12 ** 2 * lam * MAT["YT"] ** 2 * MAT["G12"] / MAT["SL"] ** 2) - 1)]
    print(f"K08 eta_T {m.eta_T:.4f} S_T {m.S_T / MPA:.3f} MPa eta_L {m.eta_L:.4f} phi_c {math.degrees(m.phi_c):.3f} deg "
          f"phi0 {math.degrees(m.phi0):.3f} deg; thin Y_is {tn.Y_is / MPA:.1f} S_is {tn.S_is / MPA:.1f} MPa; worst {max(e):.2e}")
    assert max(e) <= 1e-14
    for kw in [dict(XC=150 * MPA), dict(XC=6000 * MPA), dict(alpha0=math.radians(44.0)), dict(alpha0=math.radians(90.0)),
               dict(ply="thin"), dict(ply="other"), dict(kink_plane="x"), dict(G12=-1.0)]:
        with pytest.raises(ValueError):
            law(**kw)
    bad = tensor(s12=1.0)
    bad[0, 1, 0] = 2.0
    for s in (bad, np.zeros((1, 3)), np.full((1, 3, 3), np.nan)):
        with pytest.raises(ValueError):
            m.evaluate(s)


def test_k09_misalignment_branches_batch() -> None:
    m = law()
    inst = m.evaluate(tensor(s11=-6000 * MPA))
    assert inst.status[0] == "instability" and math.isinf(float(inst.fibre[0])) and int(inst.mode[0]) == -1
    r5 = m.evaluate(tensor(s11=-200 * MPA, s22=-50 * MPA))
    assert np.isfinite(r5.fi[0, 4]) and np.isnan(r5.fi[0, 1])
    r6 = m.evaluate(tensor(s11=-400 * MPA, s22=30 * MPA))
    rn = m.evaluate(tensor(s11=-200 * MPA, s22=30 * MPA))
    print(f"K09 #5 = {r5.fi[0, 4]:.4f}, #6 = {r6.fi[0, 5]:.4f} (phi {math.degrees(r6.misalignment_angle[0]):.3f} deg), "
          f"n/a fibre = {rn.fibre[0]}")
    assert np.isfinite(r6.fi[0, 5]) and np.isnan(r6.fi[0, 3])
    assert np.isnan(rn.fi[0, 3]) and np.isnan(rn.fi[0, 5]) and float(rn.fibre[0]) == 0.0
    mi = law(kink_plane="in_plane")
    S = np.concatenate([tensor(s11=-RNG.uniform(0.1, 1.2) * MAT["XC"], s22=a, s33=a - RNG.uniform(1, 40) * MPA,
                               s12=RNG.uniform(-40, 40) * MPA, s13=RNG.uniform(-20, 20) * MPA)
                        for a in RNG.uniform(-60, 30, 8) * MPA])
    rp, ri = m.evaluate(S), mi.evaluate(S)
    assert np.array_equal(rp.fi, ri.fi, equal_nan=True)
    single = np.concatenate([m.evaluate(S[i:i + 1]).fi for i in range(8)])
    assert np.array_equal(rp.fi, single, equal_nan=True)
