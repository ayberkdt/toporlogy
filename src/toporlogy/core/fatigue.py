"""Fatigue life and crack growth, uniaxial (ASM L1 and the analytic part of L2; preregistration
``docs/foundations/prereg/ASM_L1_fatigue.md``).

Engineering estimates, not certified life: results depend on specimen, environment, spectrum, scatter and calibration
(package file 10). SI units: stress [Pa], crack length [m], ΔK [Pa√m], N cycles, 2N reversals.

Source status. The formulas are those stated in the ASM package text (file 10): Basquin σa = σ'f (2N)^b,
Coffin–Manson–Basquin εa = σ'f/E (2N)^b + ε'f (2N)^c, Goodman σa,eq = σa/(1 − σm/Su), Smith–Watson–Topper
σmax εa = (σ'f²/E)(2N)^(2b) + σ'f ε'f (2N)^(b+c), Miner D = Σ nᵢ/Nᵢ, K = Yσ√(πa), G = K²/E', Paris da/dN = C ΔK^m
and its closed-form integral. The original papers (Basquin 1910, Coffin 1954, Manson 1953, SWT 1970, Miner 1945,
Paris–Erdogan 1963) were NOT read in this session; the ``cite`` keys name them as background. The stress-life SWT
amplitude √(σmax σa) is derived here from the SWT strain-life form with the elastic term only (εa = σa/E).
**Rainflow**: a three-point stack rule (X the latest range, Y the previous one; X ≥ Y closes Y, as a half cycle when Y
holds the first point of the stack, otherwise as a full cycle; the remaining stack is counted in half cycles). ASTM
E1049 was not read, so the routine is NOT labelled ASTM-compatible. Morrow, Walker, multiaxial critical-plane methods,
ΔK thresholds, closure and NASGRO/Forman laws are NOT implemented (no source read).

Conventions (declared): plateau — a run of equal consecutive values counts as one point at its first index; the first
and last points of a history are always kept. R = σmin/σmax of the two points of a range, NaN where σmax = 0. Goodman
with a compressive mean needs an explicit choice (``compressive_mean`` = "zero": σm < 0 replaced by 0, or "formula":
the formula as written). Life outside the solve bracket is NaN with a status, never a clipped number; inside the bracket
the status says whether the life lies in the calibrated reversal range (if given). Below an explicitly given endurance
amplitude the life is ``inf`` with status "below_endurance_limit"; without that card value there is no endurance limit.
Paris: ΔK = Kmax − Kmin from the full stress range (no closure correction), constant Y; for m > 2 the closed form
reaches infinite length at a finite N (returned as ``inf``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize

from toporlogy.references import cite

__all__ = [
    "RainflowCount", "LifeEstimate", "CrackGrowthEvent",
    "turning_points", "rainflow",
    "basquin_amplitude", "basquin_life", "strain_life_amplitude", "swt_parameter", "strain_life",
    "goodman_amplitude", "swt_amplitude", "stress_life", "miner_damage",
    "stress_intensity", "energy_release_rate", "paris_crack_length", "paris_cycles", "paris_life",
]


# ============================================================================================ cycle counting
def _series(series: Any) -> np.ndarray:
    x = np.asarray(series, float).ravel()
    if len(x) < 2:
        raise ValueError("fatigue: a history needs at least two points")
    if not np.all(np.isfinite(x)):
        raise ValueError("fatigue: the history contains a non-finite value")
    return x


def turning_points(series: Any) -> np.ndarray:
    """Indices (into ``series``) of the turning points: first point, every slope reversal, last point. Plateaus count
    once at their first index. A constant history returns its first index only."""
    x = _series(series)
    idx = np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
    if len(idx) < 2:
        return idx[:1]
    v = x[idx]
    d = np.diff(v)
    rev = np.flatnonzero(d[1:] * d[:-1] < 0.0) + 1
    return idx[np.r_[0, rev, len(v) - 1]]


@dataclass
class RainflowCount:
    """Rainflow result, one entry per counted range: ``range``, ``mean``, ``amplitude`` (= range/2), ``count`` (1.0
    full, 0.5 half cycle), ``ratio`` R = σmin/σmax (NaN where σmax = 0), ``start_index`` / ``end_index`` (indices of the
    two turning points in the original history), ``start_time`` / ``end_time`` (if times were given, else None);
    ``residual`` — indices of the turning points left on the stack (counted as half cycles)."""

    range: np.ndarray
    mean: np.ndarray
    amplitude: np.ndarray
    count: np.ndarray
    ratio: np.ndarray
    start_index: np.ndarray
    end_index: np.ndarray
    residual: np.ndarray
    start_time: np.ndarray | None = None
    end_time: np.ndarray | None = None

    @property
    def cycles(self) -> float:
        """Total number of cycles Σ count."""
        return float(self.count.sum())


def rainflow(series: Any, times: Any = None) -> RainflowCount:
    """Three-point stack rainflow count of a uniaxial history (module notes; not labelled ASTM E1049)."""
    x = _series(series)
    t = None
    if times is not None:
        t = np.asarray(times, float).ravel()
        if t.shape != x.shape or not np.all(np.diff(t) > 0):
            raise ValueError("fatigue: times must match the history and increase strictly")
    stack: list[int] = []
    rec: list[tuple[int, int, float]] = []
    for i in turning_points(x):
        stack.append(int(i))
        while len(stack) >= 3:
            X = abs(x[stack[-1]] - x[stack[-2]])
            Y = abs(x[stack[-2]] - x[stack[-3]])
            if X < Y:
                break
            if len(stack) == 3:
                rec.append((stack[0], stack[1], 0.5))
                stack.pop(0)
            else:
                rec.append((stack[-3], stack[-2], 1.0))
                del stack[-3:-1]
    for a, b in zip(stack[:-1], stack[1:], strict=True):
        rec.append((a, b, 0.5))
    s = np.array([r[0] for r in rec], dtype=int)
    e = np.array([r[1] for r in rec], dtype=int)
    cnt = np.array([r[2] for r in rec], dtype=float)
    xs, xe = x[s], x[e]
    rng = np.abs(xe - xs)
    hi, lo = np.maximum(xs, xe), np.minimum(xs, xe)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.where(hi != 0.0, lo / np.where(hi != 0.0, hi, 1.0), np.nan)
    return RainflowCount(rng, 0.5 * (xs + xe), 0.5 * rng, cnt, R, s, e, np.array(stack, dtype=int),
                         None if t is None else t[s], None if t is None else t[e])


# ============================================================================================ life models
@dataclass
class LifeEstimate:
    """Life per input point: ``reversals`` 2N, ``cycles`` N, ``status`` — "calibrated" / "extrapolated" (inside the
    solve bracket, inside / outside the given calibrated reversal range), "uncalibrated" (no range given),
    "below_endurance_limit" (``inf``), "outside_bracket_low" / "outside_bracket_high" (NaN)."""

    reversals: np.ndarray
    cycles: np.ndarray
    status: np.ndarray


def _status(rev: np.ndarray, calibrated: tuple[float, float] | None) -> np.ndarray:
    if calibrated is None:
        return np.full(rev.shape, "uncalibrated", dtype=object)
    lo, hi = float(calibrated[0]), float(calibrated[1])
    if not (0.0 < lo < hi):
        raise ValueError("fatigue: calibrated_reversals must be (lo, hi) with 0 < lo < hi")
    return np.where((rev >= lo) & (rev <= hi), "calibrated", "extrapolated").astype(object)


def _coeffs(sigma_f: float, b: float) -> tuple[float, float]:
    sf, bb = float(sigma_f), float(b)
    if not (math.isfinite(sf) and sf > 0.0 and math.isfinite(bb) and bb < 0.0):
        raise ValueError("fatigue: need sigma_f > 0 and b < 0")
    return sf, bb


@cite("basquin_1910", note="form as stated in the ASM package, file 10; original not read")
def basquin_amplitude(cycles: Any, sigma_f: float, b: float) -> np.ndarray:
    """σa = σ'f (2N)^b for ``cycles`` N."""
    sf, bb = _coeffs(sigma_f, b)
    return sf * (2.0 * np.asarray(cycles, float)) ** bb


@cite("basquin_1910", note="inverse of the package form")
def basquin_life(sigma_a: Any, sigma_f: float, b: float, calibrated_reversals: tuple[float, float] | None = None,
                 endurance_amplitude: float | None = None) -> LifeEstimate:
    """2N = (σa/σ'f)^(1/b) (closed form; no bracket). ``endurance_amplitude`` (explicit card value) gives ``inf`` at
    or below it; without it there is no endurance limit."""
    sf, bb = _coeffs(sigma_f, b)
    sa = np.atleast_1d(np.asarray(sigma_a, float))
    if not np.all(np.isfinite(sa) & (sa > 0.0)):
        raise ValueError("fatigue: stress amplitudes must be finite and > 0")
    rev = (sa / sf) ** (1.0 / bb)
    status = _status(rev, calibrated_reversals)
    if endurance_amplitude is not None:
        se = float(endurance_amplitude)
        if not (math.isfinite(se) and se > 0.0):
            raise ValueError("fatigue: endurance_amplitude must be finite and > 0")
        below = sa <= se
        rev = np.where(below, np.inf, rev)
        status = np.where(below, "below_endurance_limit", status).astype(object)
    return LifeEstimate(rev, 0.5 * rev, status)


def _strain_coeffs(E: float, sigma_f: float, b: float, eps_f: float, c: float) -> tuple[float, ...]:
    sf, bb = _coeffs(sigma_f, b)
    EE, ef, cc = float(E), float(eps_f), float(c)
    if not (math.isfinite(EE) and EE > 0.0 and math.isfinite(ef) and ef > 0.0 and math.isfinite(cc) and cc < 0.0):
        raise ValueError("fatigue: need E > 0, eps_f > 0 and c < 0")
    return EE, sf, bb, ef, cc


@cite("coffin_1954", note="form as stated in the ASM package, file 10; original not read")
@cite("manson_1953")
def strain_life_amplitude(reversals: Any, E: float, sigma_f: float, b: float, eps_f: float, c: float) -> np.ndarray:
    """εa = σ'f/E (2N)^b + ε'f (2N)^c at ``reversals`` 2N."""
    EE, sf, bb, ef, cc = _strain_coeffs(E, sigma_f, b, eps_f, c)
    r = np.asarray(reversals, float)
    return sf / EE * r ** bb + ef * r ** cc


@cite("smith_watson_topper_1970", note="uniaxial form as stated in the ASM package, file 10; original not read")
def swt_parameter(reversals: Any, E: float, sigma_f: float, b: float, eps_f: float, c: float) -> np.ndarray:
    """(σ'f²/E)(2N)^(2b) + σ'f ε'f (2N)^(b+c) at ``reversals`` 2N (equals σmax εa at failure)."""
    EE, sf, bb, ef, cc = _strain_coeffs(E, sigma_f, b, eps_f, c)
    r = np.asarray(reversals, float)
    return sf ** 2 / EE * r ** (2 * bb) + sf * ef * r ** (bb + cc)


def strain_life(eps_a: Any, E: float, sigma_f: float, b: float, eps_f: float, c: float, sigma_max: Any = None,
                method: str = "none", calibrated_reversals: tuple[float, float] | None = None,
                bracket: tuple[float, float] = (1.0, 1e15)) -> LifeEstimate:
    """Reversals 2N from the strain-life curve (``method`` "none") or the SWT parameter σmax εa (``method`` "swt",
    ``sigma_max`` > 0 required: a compressive-only cycle is undefined in this form). Bracketed root (Brent) in
    log10(2N) on ``bracket``; a root outside the bracket gives NaN with status "outside_bracket_low/high"."""
    EE, sf, bb, ef, cc = _strain_coeffs(E, sigma_f, b, eps_f, c)
    ea = np.atleast_1d(np.asarray(eps_a, float))
    if not np.all(np.isfinite(ea) & (ea > 0.0)):
        raise ValueError("fatigue: strain amplitudes must be finite and > 0")
    if method == "none":
        target = ea

        def curve(r: float) -> float:
            return float(sf / EE * r ** bb + ef * r ** cc)
    elif method == "swt":
        if sigma_max is None:
            raise ValueError("fatigue: method 'swt' needs sigma_max")
        smax = np.broadcast_to(np.asarray(sigma_max, float), ea.shape)
        if not np.all(np.isfinite(smax) & (smax > 0.0)):
            raise ValueError("fatigue: SWT needs sigma_max > 0 (compressive-only cycles are undefined in this form)")
        target = smax * ea

        def curve(r: float) -> float:
            return float(sf ** 2 / EE * r ** (2 * bb) + sf * ef * r ** (bb + cc))
    else:
        raise ValueError("fatigue: method must be 'none' or 'swt'")
    lo, hi = float(bracket[0]), float(bracket[1])
    if not (0.0 < lo < hi):
        raise ValueError("fatigue: bracket must be (lo, hi) with 0 < lo < hi")
    Llo, Lhi = math.log10(lo), math.log10(hi)
    rev = np.full(ea.shape, np.nan)
    status = np.empty(ea.shape, dtype=object)
    for i, tg in enumerate(target):
        g_lo = math.log(curve(lo)) - math.log(tg)
        g_hi = math.log(curve(hi)) - math.log(tg)
        if g_lo < 0.0:
            status[i] = "outside_bracket_low"
            continue
        if g_hi > 0.0:
            status[i] = "outside_bracket_high"
            continue
        L = optimize.brentq(lambda L, tg=tg: math.log(curve(10.0 ** L)) - math.log(tg), Llo, Lhi,
                            xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=500)
        rev[i] = 10.0 ** L
    inside = ~np.isnan(rev)
    if inside.any():
        status[inside] = _status(rev[inside], calibrated_reversals)
    return LifeEstimate(rev, 0.5 * rev, status)


# ============================================================================================ mean stress, Miner
def goodman_amplitude(sigma_a: Any, sigma_m: Any, ultimate_strength: float, *, compressive_mean: str) -> np.ndarray:
    """σa,eq = σa/(1 − σm/Su), 1 − σm/Su > 0 required. ``compressive_mean``: "zero" (σm < 0 treated as 0) or
    "formula" (as written, σa,eq < σa for σm < 0); no default, the choice is declared by the caller."""
    su = float(ultimate_strength)
    if not (math.isfinite(su) and su > 0.0):
        raise ValueError("fatigue: ultimate_strength must be finite and > 0")
    if compressive_mean not in ("zero", "formula"):
        raise ValueError("fatigue: compressive_mean must be 'zero' or 'formula'")
    sa, sm = np.broadcast_arrays(np.asarray(sigma_a, float), np.asarray(sigma_m, float))
    if not np.all(np.isfinite(sa) & (sa >= 0.0) & np.isfinite(sm)):
        raise ValueError("fatigue: need finite sigma_a >= 0 and finite sigma_m")
    sm_eff = np.maximum(sm, 0.0) if compressive_mean == "zero" else sm
    den = 1.0 - sm_eff / su
    if np.any(den <= 0.0):
        raise ValueError("fatigue: Goodman undefined for sigma_m >= ultimate_strength")
    return sa / den


def swt_amplitude(sigma_a: Any, sigma_m: Any) -> np.ndarray:
    """σa,eq = √(σmax σa), σmax = σa + σm > 0 required (derived from the SWT form with the elastic term only)."""
    sa, sm = np.broadcast_arrays(np.asarray(sigma_a, float), np.asarray(sigma_m, float))
    if not np.all(np.isfinite(sa) & (sa >= 0.0) & np.isfinite(sm)):
        raise ValueError("fatigue: need finite sigma_a >= 0 and finite sigma_m")
    smax = sa + sm
    if np.any(smax <= 0.0):
        raise ValueError("fatigue: SWT undefined for sigma_max <= 0 (compressive-only cycle)")
    return np.sqrt(smax * sa)


def stress_life(sigma_a: Any, sigma_m: Any, sigma_f: float, b: float, mean_stress: str,
                ultimate_strength: float | None = None, compressive_mean: str | None = None,
                calibrated_reversals: tuple[float, float] | None = None,
                endurance_amplitude: float | None = None) -> tuple[LifeEstimate, LifeEstimate, np.ndarray]:
    """Basquin life without and with a mean-stress correction (``mean_stress`` "goodman" or "swt"): returns
    (uncorrected, corrected, equivalent amplitude). Both are kept (package L1)."""
    if mean_stress == "goodman":
        if ultimate_strength is None or compressive_mean is None:
            raise ValueError("fatigue: Goodman needs ultimate_strength and compressive_mean")
        eq = goodman_amplitude(sigma_a, sigma_m, ultimate_strength, compressive_mean=compressive_mean)
    elif mean_stress == "swt":
        eq = swt_amplitude(sigma_a, sigma_m)
    else:
        raise ValueError("fatigue: mean_stress must be 'goodman' or 'swt'")
    sa = np.broadcast_to(np.asarray(sigma_a, float), eq.shape)
    unc = basquin_life(sa, sigma_f, b, calibrated_reversals, endurance_amplitude)
    cor = basquin_life(eq, sigma_f, b, calibrated_reversals, endurance_amplitude)
    return unc, cor, eq


@cite("miner_1945", note="linear damage rule as stated in the ASM package; original not read")
@cite("palmgren_1924")
def miner_damage(counts: Any, lives: Any) -> float:
    """D = Σ nᵢ/Nᵢ (linear rule: order and sequence effects are not represented). nᵢ ≥ 0; Nᵢ > 0 (``inf`` adds 0)."""
    n = np.asarray(counts, float).ravel()
    N = np.asarray(lives, float).ravel()
    if n.shape != N.shape:
        raise ValueError("fatigue: counts and lives must have the same length")
    if not (np.all(np.isfinite(n) & (n >= 0.0)) and np.all(~np.isnan(N) & (N > 0.0))):
        raise ValueError("fatigue: need finite counts >= 0 and lives > 0 (inf allowed)")
    return float(np.sum(n / N))


# ============================================================================================ LEFM, Paris
@cite("tada_paris_irwin_2000", note="K = Y sigma sqrt(pi a) with a constant geometry factor Y; handbook not read")
def stress_intensity(Y: float, sigma: Any, a: Any) -> np.ndarray:
    """Mode I K = Yσ√(πa) [Pa√m] for a constant geometry factor ``Y``."""
    return float(Y) * np.asarray(sigma, float) * np.sqrt(np.pi * np.asarray(a, float))


def energy_release_rate(K: Any, E: float, nu: float = 0.0, plane: str = "stress") -> np.ndarray:
    """G = K²/E' with E' = E (plane stress) or E/(1 − ν²) (plane strain); valid under small-scale yielding only."""
    EE = float(E)
    if not (math.isfinite(EE) and EE > 0.0):
        raise ValueError("fatigue: E must be finite and > 0")
    if plane == "stress":
        Ep = EE
    elif plane == "strain":
        if not (-1.0 < nu < 0.5):
            raise ValueError("fatigue: nu must be in (-1, 0.5)")
        Ep = EE / (1.0 - nu ** 2)
    else:
        raise ValueError("fatigue: plane must be 'stress' or 'strain'")
    return np.asarray(K, float) ** 2 / Ep


def _paris(a0: float, C: float, m: float, Y: float, delta_sigma: float) -> tuple[float, float, float, float]:
    vals = (float(a0), float(C), float(m), float(Y), float(delta_sigma))
    if not all(math.isfinite(v) and v > 0.0 for v in vals):
        raise ValueError("fatigue: Paris needs finite a0, C, m, Y, delta_sigma > 0")
    a, CC, mm, YY, ds = vals
    return a, CC, mm, (YY * ds * math.sqrt(math.pi))


@cite("paris_erdogan_1963", note="da/dN = C dK^m and its closed-form integral as stated in the ASM package")
def paris_crack_length(cycles: Any, a0: float, C: float, m: float, Y: float, delta_sigma: float) -> np.ndarray:
    """a(N) for constant Y and Δσ: a^(1−m/2) = a0^(1−m/2) + (1 − m/2) C (YΔσ√π)^m N (m ≠ 2), a0 exp(C (YΔσ√π)² N)
    (m = 2); ``inf`` past the finite-N blow-up of m > 2. N ≥ 0 required."""
    a, CC, mm, k = _paris(a0, C, m, Y, delta_sigma)
    N = np.asarray(cycles, float)
    if not np.all(np.isfinite(N) & (N >= 0.0)):
        raise ValueError("fatigue: cycles must be finite and >= 0")
    if mm == 2.0:
        return np.asarray(a * np.exp(CC * k ** 2 * N))
    p = 1.0 - 0.5 * mm
    base = a ** p + p * CC * k ** mm * N
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(base > 0.0, np.abs(base) ** (1.0 / p), np.inf)
    return np.asarray(out)


@cite("paris_erdogan_1963", note="inverse of the closed-form integral")
def paris_cycles(a0: float, a1: Any, C: float, m: float, Y: float, delta_sigma: float) -> np.ndarray:
    """Cycles to grow from ``a0`` to ``a1`` ≥ a0 (closed form)."""
    a, CC, mm, k = _paris(a0, C, m, Y, delta_sigma)
    a1v = np.asarray(a1, float)
    if not np.all(np.isfinite(a1v) & (a1v >= a)):
        raise ValueError("fatigue: target crack length must be finite and >= a0 (no crack shortening)")
    if mm == 2.0:
        return np.asarray(np.log(a1v / a) / (CC * k ** 2))
    p = 1.0 - 0.5 * mm
    return np.asarray((a1v ** p - a ** p) / (p * CC * k ** mm))


@dataclass
class CrackGrowthEvent:
    """First event of :func:`paris_life`: ``cycles`` to it, crack length ``a`` at it, ``event``
    ("fracture_toughness": Kmax = Kc; "geometry_limit": a = a_limit), ``K_max`` at it."""

    cycles: float
    a: float
    event: str
    K_max: float


def paris_life(a0: float, C: float, m: float, Y: float, delta_sigma: float, sigma_max: float,
               fracture_toughness: float | None = None, a_limit: float | None = None) -> CrackGrowthEvent:
    """Cycles until Kmax = Yσmax√(πa) reaches ``fracture_toughness`` or a reaches ``a_limit`` (the earlier). At least
    one event must be given; a start with Kmax(a0) ≥ Kc returns 0 cycles."""
    a, _, _, _ = _paris(a0, C, m, Y, delta_sigma)
    smax = float(sigma_max)
    if not (math.isfinite(smax) and smax > 0.0):
        raise ValueError("fatigue: sigma_max must be finite and > 0")
    if fracture_toughness is None and a_limit is None:
        raise ValueError("fatigue: give fracture_toughness and/or a_limit")
    cands: list[tuple[float, str]] = []
    if fracture_toughness is not None:
        kc = float(fracture_toughness)
        if not (math.isfinite(kc) and kc > 0.0):
            raise ValueError("fatigue: fracture_toughness must be finite and > 0")
        cands.append((max((kc / (float(Y) * smax)) ** 2 / math.pi, a), "fracture_toughness"))
    if a_limit is not None:
        al = float(a_limit)
        if not (math.isfinite(al) and al > a):
            raise ValueError("fatigue: a_limit must be finite and > a0")
        cands.append((al, "geometry_limit"))
    ae, ev = min(cands, key=lambda z: z[0])
    N = float(paris_cycles(a, ae, C, m, Y, delta_sigma))
    return CrackGrowthEvent(N, ae, ev, float(stress_intensity(Y, smax, ae)))
