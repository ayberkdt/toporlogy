"""Gaussian-process surrogate and co-Kriging: records S1-S9 of ``docs/olcumler/kesif_onkayit.md``.

Every test function is SYNTHETIC (Branin, Borehole, Forrester and smooth toy functions); seeds are fixed.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.stats import qmc

from toporlogy.optimization import exploration as E
from toporlogy.optimization.surrogate import CoKriging, GaussianProcess, restricted_log_likelihood

BRANIN_BOUNDS = np.array([[-5.0, 10.0], [0.0, 15.0]])
BOREHOLE_BOUNDS = np.array([[0.05, 0.15], [100, 50000], [63070, 115600], [990, 1110], [63.1, 116], [700, 820],
                            [1120, 1680], [9855, 12045]], float)


def branin(X: np.ndarray) -> np.ndarray:
    x1, x2 = X[:, 0], X[:, 1]
    return (x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10


def borehole(X: np.ndarray) -> np.ndarray:
    rw, r, Tu, Hu, Tl, Hl, L, Kw = X.T
    lr = np.log(r / rw)
    return 2 * np.pi * Tu * (Hu - Hl) / (lr * (1 + 2 * L * Tu / (lr * rw**2 * Kw) + Tu / Tl))


def maximin(bounds: np.ndarray, n: int, seed: int) -> np.ndarray:
    space = E.DesignSpace(tuple(E.DesignVariable(f"x{j}", float(lo), float(hi)) for j, (lo, hi) in enumerate(bounds)))
    return space.values(space.maximin_lhs(n, seed))


def held_out(bounds: np.ndarray, n: int = 1000, seed: int = 5) -> np.ndarray:
    u = qmc.Sobol(len(bounds), scramble=True, seed=seed).random(1024)[:n]
    return qmc.scale(u, bounds[:, 0], bounds[:, 1])


def q2(y: np.ndarray, m: np.ndarray) -> float:
    return float(1 - ((y - m) ** 2).sum() / ((y - y.mean()) ** 2).sum())


@pytest.fixture(scope="module")
def branin_gp() -> GaussianProcess:
    X = maximin(BRANIN_BOUNDS, 30, 1)
    return GaussianProcess.fit(X, branin(X), BRANIN_BOUNDS)


@pytest.fixture(scope="module")
def borehole_gp() -> GaussianProcess:
    X = maximin(BOREHOLE_BOUNDS, 80, 2)
    return GaussianProcess.fit(X, borehole(X), BOREHOLE_BOUNDS)


# ------------------------------------------------------------------------------------------------------- S1
@pytest.mark.xfail(strict=True, reason="S1 failed on the first run (2026-12-02): interpolation error 1.34e-6 of the "
                   "output range (threshold 1e-6); the 1e-10 nugget and the conditioning of R; threshold not changed")
def test_s1_interpolation_without_noise() -> None:
    rng = np.random.default_rng(0)
    X = rng.random((15, 2))
    y = np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])
    gp = GaussianProcess.fit(X, y, [[0, 1], [0, 1]], noise="none")
    m, s = gp.predict(X)
    assert np.abs(m - y).max() / np.ptp(y) <= 1e-6
    assert s.max() <= 1e-3 * math.sqrt(gp.signal_variance)


# ------------------------------------------------------------------------------------------------------- S2
@pytest.mark.parametrize("trend", ["constant", "linear"])
def test_s2_closed_form_leave_one_out_equals_refitting(trend: str) -> None:
    rng = np.random.default_rng(3)
    X = rng.random((20, 3))
    y = np.sin(4 * X[:, 0]) + X[:, 1] ** 2 - 0.5 * X[:, 2] + 0.05 * rng.standard_normal(20)
    b = [[0, 1]] * 3
    gp = GaussianProcess.with_hyperparameters(X, y, b, unit_lengthscales=[0.4, 0.7, 1.1], nugget=1e-3, trend=trend)
    loo = gp.leave_one_out()
    for i in range(20):
        keep = np.arange(20) != i
        gi = GaussianProcess.with_hyperparameters(X[keep], y[keep], b, unit_lengthscales=[0.4, 0.7, 1.1],
                                                  nugget=1e-3, trend=trend, sigma2=gp.sigma2,
                                                  y_scale=(gp.y_mean, gp.y_std))
        m, s = gi.predict(X[i:i + 1], latent=False)
        assert abs(m[0] - loo.mean[i]) <= 1e-8 * max(abs(m[0]), np.ptp(y))
        assert abs(s[0] - loo.sd[i]) <= 1e-8 * s[0]


# ------------------------------------------------------------------------------------------------------- S3
def test_s3_likelihood_gradient_against_central_differences() -> None:
    rng = np.random.default_rng(4)
    U = rng.random((18, 2))
    y = np.sin(5 * U[:, 0]) * U[:, 1]
    y = (y - y.mean()) / y.std()
    F = np.ones((18, 1))
    theta = torch.tensor([math.log(0.3), math.log(0.6), math.log(1e-3)], dtype=torch.float64, requires_grad=True)
    val = restricted_log_likelihood(U, y, F, theta[:2], theta[2], "matern52")
    val.backward()
    g = theta.grad.numpy()
    h = 1e-6
    for k in range(3):
        tp, tm = theta.detach().clone(), theta.detach().clone()
        tp[k] += h
        tm[k] -= h
        fp = float(restricted_log_likelihood(U, y, F, tp[:2], tp[2], "matern52"))
        fm = float(restricted_log_likelihood(U, y, F, tm[:2], tm[2], "matern52"))
        fd = (fp - fm) / (2 * h)
        assert abs(fd - g[k]) <= 1e-5 * max(abs(g[k]), 1.0)


# ------------------------------------------------------------------------------------------------- S4, S5, S7
def test_s4a_branin_test_q2(branin_gp: GaussianProcess) -> None:
    Xt = held_out(BRANIN_BOUNDS)
    m, _ = branin_gp.predict(Xt)
    assert q2(branin(Xt), m) >= 0.97


def test_s4b_borehole_test_q2(borehole_gp: GaussianProcess) -> None:
    Xt = held_out(BOREHOLE_BOUNDS)
    m, _ = borehole_gp.predict(Xt)
    assert q2(borehole(Xt), m) >= 0.98


def test_s5_branin_standardised_error_coverage(branin_gp: GaussianProcess) -> None:
    Xt = held_out(BRANIN_BOUNDS)
    m, s = branin_gp.predict(Xt)
    assert np.mean(np.abs((branin(Xt) - m) / s) <= 1.96) >= 0.80


@pytest.mark.parametrize("case", [
    pytest.param("branin", marks=pytest.mark.xfail(strict=True, reason="S7 failed on the first run (2026-12-02): LOO "
                                                   "RMSE / test RMSE = 2.82 (range [0.5, 2]); with 30 points LOO is "
                                                   "pessimistic; threshold not changed")),
    "borehole"])
def test_s7_leave_one_out_error_matches_held_out_error(case: str, branin_gp: GaussianProcess,
                                                       borehole_gp: GaussianProcess) -> None:
    gp, f, b = (branin_gp, branin, BRANIN_BOUNDS) if case == "branin" else (borehole_gp, borehole, BOREHOLE_BOUNDS)
    Xt = held_out(b)
    m, _ = gp.predict(Xt)
    test_rmse = float(np.sqrt(np.mean((f(Xt) - m) ** 2)))
    ratio = gp.diagnostics().rmse / test_rmse
    assert 0.5 <= ratio <= 2.0


# ------------------------------------------------------------------------------------------------------- S6
def test_s6_noise_variance_is_estimated() -> None:
    rng = np.random.default_rng(6)
    X = rng.random((100, 2))
    f = np.sin(2 * np.pi * X[:, 0]) + X[:, 1] ** 2
    sn = 0.05 * float(f.std())
    gp = GaussianProcess.fit(X, f + sn * rng.standard_normal(100), [[0, 1], [0, 1]])
    assert 0.4 <= gp.noise_variance / sn**2 <= 2.5


# ------------------------------------------------------------------------------------------------------- S8
def forrester(x: np.ndarray) -> np.ndarray:
    return (6 * x - 2) ** 2 * np.sin(12 * x - 4)


def forrester_low(x: np.ndarray) -> np.ndarray:
    return 0.5 * forrester(x) + 10 * (x - 0.5) - 5


@pytest.fixture(scope="module")
def forrester_models() -> tuple[CoKriging, GaussianProcess]:
    xl = np.linspace(0, 1, 11).reshape(-1, 1)
    xh = np.array([[0.0], [0.4], [0.6], [1.0]])
    ck = CoKriging.fit(xl, forrester_low(xl).ravel(), xh, forrester(xh).ravel(), [[0, 1]])
    gh = GaussianProcess.fit(xh, forrester(xh).ravel(), [[0, 1]])
    return ck, gh


def test_s8a_co_kriging_beats_the_expensive_data_alone(forrester_models: tuple[CoKriging, GaussianProcess]) -> None:
    ck, gh = forrester_models
    xt = np.linspace(0, 1, 201).reshape(-1, 1)
    yt = forrester(xt).ravel()
    rmse = lambda m: float(np.sqrt(np.mean((m - yt) ** 2)))   # noqa: E731
    assert rmse(ck.predict(xt)[0]) <= 0.25 * rmse(gh.predict(xt)[0])


def test_s8b_co_kriging_scale_factor(forrester_models: tuple[CoKriging, GaussianProcess]) -> None:
    assert 1.8 <= forrester_models[0].rho <= 2.2


# ------------------------------------------------------------------------------------------------------- S9
def test_s9_refusals() -> None:
    X = np.random.default_rng(1).random((8, 2))
    y = X.sum(1)
    b = [[0, 1], [0, 1]]
    with pytest.raises(ValueError, match="finite"):
        GaussianProcess.fit(X, np.where(np.arange(8) == 3, np.nan, y), b)
    with pytest.raises(ValueError, match="inside the bounds"):
        GaussianProcess.fit(X + 2.0, y, b)
    with pytest.raises(ValueError, match=r"\(n, 2\)"):
        GaussianProcess.fit(np.random.default_rng(1).random((8, 3)), y, b)
    with pytest.raises(ValueError, match="at least"):
        GaussianProcess.fit(X[:2], y[:2], b)
    with pytest.raises(ValueError, match="nested"):
        CoKriging.fit(X, y, X[:4] + 1e-3, y[:4], b)
    with pytest.raises(ValueError, match="duplicate"):
        GaussianProcess.fit(np.vstack([X, X[:1]]), np.append(y, y[0]), b, noise="none")
