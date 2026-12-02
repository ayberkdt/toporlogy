"""Gaussian-process surrogate and co-Kriging: records S1-S9 of ``docs/olcumler/kesif_onkayit.md``.

Every test function is SYNTHETIC (Branin, Borehole, Forrester and smooth toy functions); seeds are fixed.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.stats import qmc

from toporlogy.optimization import design_space as DS
from toporlogy.optimization.surrogate import CoKriging, GaussianProcess, LeaveOneOut, restricted_log_likelihood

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
    space = DS.DesignSpace(tuple(DS.DesignVariable(f"x{j}", float(lo), float(hi)) for j, (lo, hi) in enumerate(bounds)))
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


# ================================================================ kesif_saglamlik_onkayit.md: H8-H12, F1, L1t
def forrester_low_sfu(x: np.ndarray) -> np.ndarray:
    """Forrester et al. (2008) cheap function with the SFU library constants A = 0.5, B = 10, C = -5:
    A f + B (x - 0.5) - C."""
    return 0.5 * forrester(x) + 10 * (x - 0.5) + 5


XL = np.linspace(0, 1, 11).reshape(-1, 1)
XH = np.array([[0.0], [0.4], [0.6], [1.0]])
XT = np.linspace(0, 1, 201).reshape(-1, 1)


# ------------------------------------------------------------------------------------------------------- H8
@pytest.fixture(scope="module")
def sfu_models() -> tuple[CoKriging, GaussianProcess]:
    ck = CoKriging.fit(XL, forrester_low_sfu(XL).ravel(), XH, forrester(XH).ravel(), [[0, 1]])
    return ck, GaussianProcess.fit(XH, forrester(XH).ravel(), [[0, 1]])


def test_h8a_co_kriging_with_the_source_constants(sfu_models: tuple[CoKriging, GaussianProcess]) -> None:
    ck, gh = sfu_models
    yt = forrester(XT).ravel()
    rmse = lambda m: float(np.sqrt(np.mean((m - yt) ** 2)))   # noqa: E731
    assert rmse(ck.predict(XT)[0]) <= 0.25 * rmse(gh.predict(XT)[0])


def test_h8b_co_kriging_scale_factor_with_the_source_constants(sfu_models: tuple[CoKriging, GaussianProcess]) -> None:
    assert 1.8 <= sfu_models[0].rho <= 2.2


# ------------------------------------------------------------------------------------------------------- H9
def normwise(a: np.ndarray, b: np.ndarray) -> float:
    """max |a - b| / max |b|: the relative difference of H9 and H10."""
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.fixture(scope="module")
def h9_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, GaussianProcess]:
    X = maximin(BRANIN_BOUNDS, 20, 3)
    y = branin(X)
    Xt = held_out(BRANIN_BOUNDS, 200, 9)
    return X, y, Xt, GaussianProcess.fit(X, y, BRANIN_BOUNDS, seed=4)


def test_h9a_training_order_does_not_matter(h9_data: tuple) -> None:
    X, y, Xt, gp = h9_data
    perm = np.random.default_rng(0).permutation(len(y))
    other = GaussianProcess.fit(X[perm], y[perm], BRANIN_BOUNDS, seed=4)
    for a, b in zip(other.predict(Xt), gp.predict(Xt), strict=True):
        assert normwise(a, b) <= 1e-9


@pytest.mark.xfail(strict=True, reason=(
    "H9b failed on the first run (2026-12-02): y -> -3.7 y + 120 moves the fitted mean by 1.5e-7 and the sd by "
    "2.5e-6 (normwise); the standardised data differ by rounding only, the REML optimum is flat (log-likelihoods "
    "4.7e-11 apart) and L-BFGS-B stops at length scales 6.4e-6 apart; with the hyperparameters fixed the map holds "
    "to 4.2e-12; threshold not changed"))
def test_h9b_affine_output_map(h9_data: tuple) -> None:
    X, y, Xt, gp = h9_data
    a, b = -3.7, 120.0
    other = GaussianProcess.fit(X, a * y + b, BRANIN_BOUNDS, seed=4)
    m, s = gp.predict(Xt)
    m2, s2 = other.predict(Xt)
    assert normwise(m2, a * m + b) <= 1e-9
    assert normwise(s2, abs(a) * s) <= 1e-9


def test_h9b_post_hoc_affine_output_map_with_fixed_hyperparameters(h9_data: tuple) -> None:
    """POST HOC (added after H9b failed): with the hyperparameters fixed the map holds to 1e-10, and the refit
    reaches the same restricted log-likelihood within 1e-9 relative."""
    X, y, Xt, gp = h9_data
    a, b = -3.7, 120.0
    m, s = gp.predict(Xt)
    w = GaussianProcess.with_hyperparameters(X, a * y + b, BRANIN_BOUNDS, unit_lengthscales=gp.ell, nugget=gp.nugget)
    m2, s2 = w.predict(Xt)
    assert normwise(m2, a * m + b) <= 1e-10 and normwise(s2, abs(a) * s) <= 1e-10
    other = GaussianProcess.fit(X, a * y + b, BRANIN_BOUNDS, seed=4)
    assert abs(other.log_likelihood - gp.log_likelihood) <= 1e-9 * abs(gp.log_likelihood)


@pytest.mark.xfail(strict=True, reason=(
    "H9c failed on the first run (2026-12-02): 0.90 normwise, from a broadcasting error in the test (the bounds "
    "were scaled by column); with the test corrected, 8.2e-9 for the mean and 3.6e-8 for the sd: the unit "
    "coordinates differ by rounding, the REML optimum is flat (log-likelihoods 5.2e-11 apart) and L-BFGS-B stops at "
    "length scales 1.6e-7 apart; threshold not changed"))
def test_h9c_affine_input_map(h9_data: tuple) -> None:
    X, y, Xt, gp = h9_data
    c, d = np.array([0.01, 250.0]), np.array([3.0, -7.0])
    other = GaussianProcess.fit(c * X + d, y, c[:, None] * BRANIN_BOUNDS + d[:, None], seed=4)
    for p, q in zip(other.predict(c * Xt + d), gp.predict(Xt), strict=True):
        assert normwise(p, q) <= 1e-9


def test_h9c_post_hoc_affine_input_map_with_fixed_hyperparameters(h9_data: tuple) -> None:
    """POST HOC (added after H9c failed): with the unit length scales and nugget fixed, mean and sd agree to 1e-9
    (measured 1.3e-11 and 2.7e-10: the sd near the training points is small and carries the rounding of the unit
    coordinates)."""
    X, y, Xt, gp = h9_data
    c, d = np.array([0.01, 250.0]), np.array([3.0, -7.0])
    w = GaussianProcess.with_hyperparameters(c * X + d, y, c[:, None] * BRANIN_BOUNDS + d[:, None],
                                             unit_lengthscales=gp.ell, nugget=gp.nugget)
    for p, q in zip(w.predict(c * Xt + d), gp.predict(Xt), strict=True):
        assert normwise(p, q) <= 1e-9


# ------------------------------------------------------------------------------------------------------- H10
def test_h10_condition_is_a_rebuild_with_the_same_hyperparameters(h9_data: tuple) -> None:
    X, y, Xt, gp = h9_data
    Xn = held_out(BRANIN_BOUNDS, 3, 21)
    yn = branin(Xn)
    a = gp.condition(Xn, yn)
    b = GaussianProcess.with_hyperparameters(np.vstack([X, Xn]), np.append(y, yn), BRANIN_BOUNDS,
                                             unit_lengthscales=gp.ell, nugget=gp.nugget, sigma2=gp.sigma2,
                                             y_scale=(gp.y_mean, gp.y_std))
    for p, q in zip(a.predict(Xt), b.predict(Xt), strict=True):
        assert normwise(p, q) <= 1e-10


# ------------------------------------------------------------------------------------------------------- H11
def test_h11_leave_one_out_with_a_custom_trend_is_n_refits() -> None:
    X = maximin(BRANIN_BOUNDS, 16, 6)
    y = branin(X)
    F = np.column_stack([np.ones(len(X)), np.sin(X[:, 0]), X[:, 1] ** 2 / 100])
    gp = GaussianProcess.fit(X, y, BRANIN_BOUNDS, trend="custom", F=F, seed=2)
    loo = gp.leave_one_out()
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        gi = GaussianProcess.with_hyperparameters(X[keep], y[keep], BRANIN_BOUNDS, unit_lengthscales=gp.ell,
                                                  nugget=gp.nugget, trend="custom", F=F[keep], sigma2=gp.sigma2,
                                                  y_scale=(gp.y_mean, gp.y_std))
        m, s = gi.predict(X[i:i + 1], F=F[i:i + 1], latent=False)
        assert abs(m[0] - loo.mean[i]) <= 1e-8 * abs(loo.mean[i])
        assert abs(s[0] - loo.sd[i]) <= 1e-8 * loo.sd[i]


# ------------------------------------------------------------------------------------------------------- H12
def test_h12_interpolating_co_kriging_reproduces_the_expensive_data() -> None:
    yh = forrester(XH).ravel()
    ck = CoKriging.fit(XL, forrester_low_sfu(XL).ravel(), XH, yh, [[0, 1]], noise="none")
    assert np.max(np.abs(ck.predict(XH)[0] - yh)) <= 1e-6 * np.ptp(yh)


# ------------------------------------------------------------------------------------------------------- F1
X8 = np.random.default_rng(1).random((8, 2))
Y8 = X8.sum(1)
B2 = [[0, 1], [0, 1]]


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"X": np.where(np.arange(16).reshape(8, 2) == 3, np.nan, X8)}, "X: points must be finite"),
    ({"X": np.where(np.arange(16).reshape(8, 2) == 3, np.inf, X8)}, "X: points must be finite"),
    ({"y": np.where(np.arange(8) == 3, np.nan, Y8)}, "y: output values must be finite"),
    ({"y": np.where(np.arange(8) == 3, -np.inf, Y8)}, "y: output values must be finite"),
    ({"X": np.random.default_rng(1).random((8, 3))}, r"X: points must be \(n, 2\)"),
    ({"y": Y8[:7]}, "y: 7 values for 8 points"),
    ({"bounds": [[1, 0], [0, 1]]}, "bounds"),
    ({"bounds": [[0, 1, 2], [0, 1, 2]]}, "bounds"),
    ({"X": X8 + 2.0}, "X: training points must lie inside the bounds"),
    ({"kernel": "cubic"}, "kernel 'cubic'"),
    ({"trend": "quadratic"}, "trend 'quadratic'"),
    ({"F": np.ones((8, 1))}, "F is only given with trend='custom'"),
    ({"trend": "custom"}, "trend='custom' needs the trend matrix F"),
    ({"trend": "custom", "F": np.ones((7, 1))}, r"F must be a finite \(8, p\)"),
    ({"trend": "custom", "F": np.column_stack([np.ones(8), 2 * np.ones(8)])}, "F: the trend columns"),
    ({"trend": "linear", "X": np.column_stack([X8[:, 0], np.full(8, 0.5)])}, "F: the trend columns"),
    ({"noise": -1e-3}, "noise"),
    ({"noise": np.nan}, "noise"),
    ({"noise": "lots"}, "noise 'lots'"),
    ({"n_starts": 0}, "n_starts"),
    ({"n_starts": 2.5}, "n_starts"),
    ({"n_starts": True}, "n_starts"),
    ({"X": X8[:2], "y": Y8[:2]}, "at least 3 are needed"),
])
def test_f1_surrogate_refusals_name_the_culprit(kwargs: dict, message: str) -> None:
    args = {"X": X8, "y": Y8, "bounds": B2} | kwargs
    X, y, b = args.pop("X"), args.pop("y"), args.pop("bounds")
    with pytest.raises(ValueError, match=message):
        GaussianProcess.fit(X, y, b, **args)


def test_f1_refusals_of_a_built_model() -> None:
    gp = GaussianProcess.fit(X8, Y8, B2, seed=1)
    with pytest.raises(ValueError, match="unit_lengthscales"):
        GaussianProcess.with_hyperparameters(X8, Y8, B2, unit_lengthscales=[0.3], nugget=1e-3)
    with pytest.raises(ValueError, match="unit_lengthscales"):
        GaussianProcess.with_hyperparameters(X8, Y8, B2, unit_lengthscales=[0.3, np.inf], nugget=1e-3)
    with pytest.raises(ValueError, match="nugget"):
        GaussianProcess.with_hyperparameters(X8, Y8, B2, unit_lengthscales=[0.3, 0.3], nugget=0.0)
    with pytest.raises(ValueError, match="sigma2"):
        GaussianProcess.with_hyperparameters(X8, Y8, B2, unit_lengthscales=[0.3, 0.3], nugget=1e-3, sigma2=-1.0)
    with pytest.raises(ValueError, match=r"X: points must be \(n, 2\)"):
        gp.predict(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="F is only given"):
        gp.predict(X8, F=np.ones((8, 1)))
    gc = GaussianProcess.fit(X8, Y8, B2, trend="custom", F=np.column_stack([np.ones(8), X8[:, 0]]), seed=1)
    with pytest.raises(ValueError, match="F: trend rows of the wrong width"):
        gc.predict(X8, F=np.ones((8, 1)))
    with pytest.raises(ValueError, match="give the trend rows"):
        gc.condition(X8[:1], Y8[:1])
    assert gc.condition(X8[:1] * 0.5, Y8[:1], F_new=[[1.0, 0.1]]).F.shape == (9, 2)
    with pytest.raises(ValueError, match="nested design"):
        CoKriging.fit(X8, Y8, X8[:4] + 1e-3, Y8[:4], B2)
    with pytest.raises(ValueError, match="cheap values at the expensive points are all equal"):
        CoKriging.fit(X8, np.where(np.arange(8) < 4, 1.0, Y8), X8[:4], Y8[:4], B2)
    with pytest.raises(ValueError, match="X_hi"):
        CoKriging.fit(X8, Y8, np.zeros((4, 3)), Y8[:4], B2)


def test_f1_numerical_failures_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault injection: the likelihood fails at every start; a Cholesky factor fails in the model build."""
    import toporlogy.optimization.surrogate as S

    def broken(*args: object, **kwargs: object) -> torch.Tensor:
        raise RuntimeError("injected")

    with monkeypatch.context() as mp:
        mp.setattr(S, "restricted_log_likelihood", broken)
        with pytest.raises(RuntimeError, match="no hyperparameter start"):
            GaussianProcess.fit(X8, Y8, B2, n_starts=2)
    real = S.cho_factor
    for size, message in ((8, "singular"), (1, "numerically dependent")):
        def failing(M: np.ndarray, *a: object, size: int = size, **k: object) -> object:
            if M.shape == (size, size):
                raise np.linalg.LinAlgError("injected")
            return real(M, *a, **k)
        with monkeypatch.context() as mp:
            mp.setattr(S, "cho_factor", failing)
            with pytest.raises(ValueError, match=message):
                GaussianProcess.with_hyperparameters(X8, Y8, B2, unit_lengthscales=[0.3, 0.3], nugget=1e-3)


# ------------------------------------------------------------------------------------------------------- L1t
@pytest.mark.parametrize("c", [0.0, 7.25, -3e4])
@pytest.mark.parametrize("noise", ["estimate", "none"])
def test_l1t_constant_data_give_the_constant(c: float, noise: str) -> None:
    gp = GaussianProcess.fit(X8, np.full(8, c), B2, noise=noise)
    m, s = gp.predict(held_out(np.array(B2, float), 50, 2))
    assert np.all(m == c)
    assert np.max(s) <= 1e-12 * (1 + abs(c))
    d = gp.diagnostics()
    assert d.q2 == 1.0 and d.coverage95 == 1.0 and d.rmse == 0.0 and d.trustworthy
    assert np.all(gp.leave_one_out().residual == 0)


def test_l1t_constant_data_with_a_custom_trend() -> None:
    F = np.column_stack([np.ones(8), X8[:, 0]])
    gp = GaussianProcess.fit(X8, np.full(8, 2.0), B2, trend="custom", F=F)
    assert np.all(gp.predict(X8, F=F)[0] == 2.0) and gp.diagnostics().q2 == 1.0


def test_q2_of_constant_data_and_standardised_residuals() -> None:
    """Constant data: Q² = 1 when the LOO residuals are zero, -inf when a trend without a constant term and a given
    output scaling leave non-zero residuals; a zero residual with zero sd standardises to 0, a non-zero one to ±inf."""
    one = np.full(8, 1.0)
    gp = GaussianProcess.with_hyperparameters(X8, one, B2, unit_lengthscales=[0.3, 0.3], nugget=1e-3)
    assert gp.diagnostics().q2 == 1.0
    off = GaussianProcess.with_hyperparameters(X8, one, B2, unit_lengthscales=[0.3, 0.3], nugget=1e-3,
                                               trend="custom", F=X8[:, :1], y_scale=(0.0, 1.0))
    d = off.diagnostics()
    assert d.q2 == -np.inf and not d.trustworthy
    loo = LeaveOneOut(np.zeros(3), np.array([0.0, 0.0, 2.0]), np.array([1.0, 0.0, -2.0]))
    assert loo.standardised.tolist() == [np.inf, 0.0, -1.0]


def test_model_properties_and_observation_variance() -> None:
    gp = GaussianProcess.fit(X8, Y8, B2, seed=1)
    assert gp.dim == 2 and gp.lengthscales.shape == (2,)
    assert gp.noise_variance == pytest.approx(gp.signal_variance * gp.nugget)
    m0, s0 = gp.predict(X8[:3])
    m1, s1 = gp.predict(X8[:3], latent=False)
    assert np.array_equal(m0, m1) and np.all(s1 >= s0)
    ck = CoKriging.fit(XL, forrester_low_sfu(XL).ravel(), XH, forrester(XH).ravel(), [[0, 1]], n_starts=2)
    assert ck.dim == 1 and ck.bounds.tolist() == [[0.0, 1.0]]
    assert ck.diagnostics().n == 4
    assert GaussianProcess.fit(X8, Y8, B2, noise=1e-4, n_starts=1).nugget == 1e-4


# ------------------------------------------------------------------- K1 additions (POST HOC: added after the first
# coverage measurement, kesif_saglamlik_kapsama_ilk.txt, found these paths unexercised)
@pytest.mark.parametrize("kernel", ["matern52", "squared_exponential"])
def test_correlation_matches_its_formula_in_both_implementations(kernel: str) -> None:
    """R_ij against the closed form evaluated with scalar math; the torch matrix (used by REML) equals the NumPy one
    (used by prediction). Matérn 5/2: GPML eq. 4.17; squared exponential e^(−r²/2)."""
    import toporlogy.optimization.surrogate as S
    rng = np.random.default_rng(31)
    A, B, ell = rng.random((5, 3)), rng.random((4, 3)), np.array([0.3, 0.7, 1.9])
    got = S._correlation_np(A, B, ell, kernel)
    for i in range(5):
        for j in range(4):
            r = math.sqrt(sum(((A[i, k] - B[j, k]) / ell[k]) ** 2 for k in range(3)))
            want = (math.exp(-0.5 * r * r) if kernel == "squared_exponential"
                    else (1 + math.sqrt(5) * r + 5 * r * r / 3) * math.exp(-math.sqrt(5) * r))
            assert got[i, j] == pytest.approx(want, rel=1e-13)
    t = S._correlation_torch(torch.as_tensor(A), torch.as_tensor(ell), kernel).numpy()
    assert np.max(np.abs(t - S._correlation_np(A, A, ell, kernel))) <= 1e-15


def test_squared_exponential_gp_predicts_a_smooth_function() -> None:
    """sin(6x) from 12 points: measured 1.8e-5 (Matérn 5/2 on the same data 2.8e-3); threshold 1e-4."""
    x = np.linspace(0.0, 1.0, 12)[:, None]
    f = lambda v: np.sin(6.0 * v[:, 0])                                       # noqa: E731
    gp = GaussianProcess.fit(x, f(x), [[0.0, 1.0]], kernel="squared_exponential", noise="none", seed=2)
    xt = np.linspace(0.0, 1.0, 201)[:, None]
    m, s = gp.predict(xt)
    assert gp.kernel == "squared_exponential"
    assert np.max(np.abs(m - f(xt))) <= 1e-4


def test_a_single_point_and_a_flat_trend_vector_are_accepted() -> None:
    gp = GaussianProcess.fit(X8, Y8, B2, n_starts=2)
    m1, s1 = gp.predict(X8[0])                                                # one point given flat
    m2, s2 = gp.predict(X8[:1])
    assert m1.shape == (1,) and m1[0] == m2[0] and s1[0] == s2[0]
    n = len(Y8)
    a = GaussianProcess.with_hyperparameters(X8, Y8, B2, unit_lengthscales=gp.ell, nugget=gp.nugget, trend="custom",
                                             F=np.ones(n))
    b = GaussianProcess.with_hyperparameters(X8, Y8, B2, unit_lengthscales=gp.ell, nugget=gp.nugget, trend="custom",
                                             F=np.ones((n, 1)))
    assert np.array_equal(a.predict(X8[:3], F=np.ones(3))[0], b.predict(X8[:3], F=np.ones((3, 1)))[0])


def test_a_non_finite_likelihood_counts_as_a_failed_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault injection: REML returns NaN (instead of raising) at every start."""
    import toporlogy.optimization.surrogate as S

    def nan(*args: object, **kwargs: object) -> torch.Tensor:
        return torch.tensor(float("nan"), dtype=torch.float64, requires_grad=True)

    monkeypatch.setattr(S, "restricted_log_likelihood", nan)
    with pytest.raises(RuntimeError, match="no hyperparameter start"):
        GaussianProcess.fit(X8, Y8, B2, n_starts=2)


# ------------------------------------------------------------------- M1 additions (POST HOC: mutants that survived
# the first mutation run, kesif_saglamlik_mutasyon_ilk.txt)
def test_co_kriging_prediction_is_unchanged_when_the_cheap_outputs_are_rescaled(
        sfu_models: tuple[CoKriging, GaussianProcess]) -> None:
    """ρ̂ carries the units of y_hi / y_lo: scaling the cheap outputs by a divides ρ̂ by a and multiplies s_lo by a,
    so ρ̂² s²_lo and the whole prediction stay as they were (mutant 7, ρ̂ s²_lo, changes the sd by the factor a)."""
    ck = sfu_models[0]
    a = 10.0
    scaled = CoKriging.fit(XL, a * forrester_low_sfu(XL).ravel(), XH, forrester(XH).ravel(), [[0, 1]])
    m, s = ck.predict(XT)
    m2, s2 = scaled.predict(XT)
    assert scaled.rho == pytest.approx(ck.rho / a, rel=1e-6)
    assert normwise(m2, m) <= 1e-6 and normwise(s2, s) <= 1e-6   # measured 1.6e-9, 5.0e-8; mutant 7: 2.1
