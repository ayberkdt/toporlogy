"""Gaussian-process surrogate models (Kriging) for few-parameter design studies, with closed-form leave-one-out
diagnostics and a recursive two-fidelity co-Kriging.

A surrogate is an **approximation** of an analysis, never its result: every prediction comes with a standard
deviation, and :meth:`GaussianProcess.diagnostics` says from the data alone (leave-one-out) how far it can be trusted.

Model
-----
Inputs are mapped to the unit cube by the given bounds; outputs are standardised (mean, standard deviation of the
training values). In those coordinates y = F β + Z(u) + ε with

* trend F β: ``"constant"`` (ordinary Kriging), ``"linear"`` (1, u) or ``"custom"`` (a matrix F given by the caller,
  used by :class:`CoKriging`); β by generalised least squares;
* Z a zero-mean process with variance σ² and an anisotropic (ARD) correlation: Matérn 5/2 (default) or squared
  exponential, one length scale per input;
* ε independent noise of variance g σ² ("nugget"). A topology-optimisation result is not a smooth function of its
  parameters (local optima), so ``noise="estimate"`` is the default; ``noise="none"`` interpolates (g = 1e-10).

Hyperparameters (log length scales, log g) maximise the restricted (REML) log-likelihood with σ² and β profiled
out, by L-BFGS-B from several starts; the gradient comes from torch autograd. Prediction is the universal-Kriging
predictor; its variance includes the trend-estimation term. ``latent=True`` (default) gives the variance of the
noise-free response, ``latent=False`` that of a new observation.

Leave-one-out
-------------
With the hyperparameters fixed, the LOO residual and variance of observation i are (Qy)ᵢ / Qᵢᵢ and σ² / Qᵢᵢ with
Q = R⁻¹ − R⁻¹F (FᵀR⁻¹F)⁻¹ FᵀR⁻¹ (Dubrule 1983, written from its standard form; β is re-estimated without point i,
σ² is not). ``diagnostics()`` reports Q² = 1 − Σeᵢ²/Σ(yᵢ − ȳ)², the LOO RMSE and the share of standardised LOO
residuals inside ±1.96. ``trustworthy`` is Q² ≥ :data:`TRUST_Q2` and coverage ≥ :data:`TRUST_COVERAGE`: a rule of
thumb for preliminary design, not a statistical test.

Two fidelities
--------------
:class:`CoKriging` is the autoregressive model f_hi(x) = ρ f_lo(x) + δ(x) of Kennedy and O'Hagan in its recursive
form (Le Gratiet): a GP on the cheap data, then a GP for f_hi on the expensive points with the trend (1, f_lo(x)),
which needs a nested design (every expensive point is also a cheap point). Prediction: mean ρ̂ μ_lo + μ_δ, variance
ρ̂² s²_lo + s²_δ; the uncertainty of ρ̂ itself is not added (stated, not measured).

Verification: ``tests/toporlogy/test_surrogate.py`` (records S1-S9 of ``docs/olcumler/kesif_onkayit.md``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.stats import qmc

__all__ = ["GaussianProcess", "CoKriging", "SurrogateDiagnostics", "LeaveOneOut", "KERNELS", "TRENDS",
           "TRUST_Q2", "TRUST_COVERAGE", "restricted_log_likelihood"]

KERNELS = ("matern52", "squared_exponential")
TRENDS = ("constant", "linear", "custom")
#: preliminary-design rule of thumb: LOO Q² and ±1.96 coverage a surrogate must reach to be called trustworthy
TRUST_Q2 = 0.8
TRUST_COVERAGE = 0.8
#: length-scale search box in unit-cube coordinates; the nugget ratio box when it is estimated
LENGTH_BOUNDS = (1e-2, 2e1)
NUGGET_BOUNDS = (1e-8, 1.0)
INTERPOLATION_NUGGET = 1e-10
SQRT5 = math.sqrt(5.0)


def _as_bounds(bounds: Any) -> np.ndarray:
    b = np.asarray(bounds, float)
    if b.ndim != 2 or b.shape[1] != 2 or not np.isfinite(b).all() or not (b[:, 0] < b[:, 1]).all():
        raise ValueError("bounds: a finite (d, 2) array of (low, high) with low < high")
    return b


def _unit(X: Any, bounds: np.ndarray, check: bool = True) -> np.ndarray:
    x = np.asarray(X, float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.ndim != 2 or x.shape[1] != bounds.shape[0]:
        raise ValueError(f"points must be (n, {bounds.shape[0]})")
    if not np.isfinite(x).all():
        raise ValueError("points must be finite")
    u = (x - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    if check and ((u < -1e-9).any() or (u > 1 + 1e-9).any()):
        raise ValueError("training points must lie inside the bounds")
    return u


def _correlation_np(A: np.ndarray, B: np.ndarray, ell: np.ndarray, kernel: str) -> np.ndarray:
    d = (A[:, None, :] - B[None, :, :]) / ell
    r2 = np.einsum("ijk,ijk->ij", d, d)
    if kernel == "squared_exponential":
        return np.exp(-0.5 * r2)
    r = np.sqrt(r2)
    return (1.0 + SQRT5 * r + (5.0 / 3.0) * r2) * np.exp(-SQRT5 * r)


def _correlation_torch(U: torch.Tensor, ell: torch.Tensor, kernel: str) -> torch.Tensor:
    d = (U[:, None, :] - U[None, :, :]) / ell
    r2 = (d * d).sum(-1)
    if kernel == "squared_exponential":
        return torch.exp(-0.5 * r2)
    r = torch.sqrt(r2 + 1e-300)                     # finite gradient at r = 0 (diagonal); value unchanged
    return (1.0 + SQRT5 * r + (5.0 / 3.0) * r2) * torch.exp(-SQRT5 * r)


def _trend(kind: str, U: np.ndarray) -> np.ndarray:
    if kind == "constant":
        return np.ones((len(U), 1))
    return np.column_stack([np.ones(len(U)), U])


def restricted_log_likelihood(U: np.ndarray, y: np.ndarray, F: np.ndarray, log_ell: Any, log_g: Any,
                              kernel: str) -> torch.Tensor:
    """REML log-likelihood (up to a constant) with σ² and β profiled out, as a torch scalar of (log ℓ, log g)."""
    Ut, yt, Ft = (torch.as_tensor(a, dtype=torch.float64) for a in (U, y, F))
    ell = torch.exp(torch.as_tensor(log_ell, dtype=torch.float64))
    g = torch.exp(torch.as_tensor(log_g, dtype=torch.float64))
    n, p = Ft.shape
    R = _correlation_torch(Ut, ell, kernel) + g * torch.eye(n, dtype=torch.float64)
    L = torch.linalg.cholesky(R)
    Ri_F = torch.cholesky_solve(Ft, L)
    Ri_y = torch.cholesky_solve(yt.reshape(-1, 1), L)
    A = Ft.T @ Ri_F
    LA = torch.linalg.cholesky(A)
    beta = torch.cholesky_solve(Ft.T @ Ri_y, LA)
    e = yt.reshape(-1, 1) - Ft @ beta
    s2 = (e.T @ torch.cholesky_solve(e, L)).reshape(()) / (n - p)
    logdet_R = 2.0 * torch.log(torch.diagonal(L)).sum()
    logdet_A = 2.0 * torch.log(torch.diagonal(LA)).sum()
    return -0.5 * ((n - p) * torch.log(s2) + logdet_R + logdet_A)


@dataclass(frozen=True)
class LeaveOneOut:
    """Closed-form leave-one-out predictions of the training observations (original output units)."""

    mean: np.ndarray
    sd: np.ndarray
    residual: np.ndarray            # y_i − LOO mean_i

    @property
    def standardised(self) -> np.ndarray:
        return self.residual / self.sd


@dataclass(frozen=True)
class SurrogateDiagnostics:
    n: int
    q2: float                       # LOO predictivity coefficient
    rmse: float                     # LOO root mean square error (output units)
    coverage95: float               # share of |standardised LOO residual| <= 1.96
    lengthscales: tuple[float, ...]  # in input units
    signal_sd: float
    noise_sd: float
    trustworthy: bool

    def as_dict(self) -> dict[str, Any]:
        return {"n": self.n, "q2": self.q2, "rmse": self.rmse, "coverage95": self.coverage95,
                "lengthscales": list(self.lengthscales), "signal_sd": self.signal_sd, "noise_sd": self.noise_sd,
                "trustworthy": self.trustworthy}


class GaussianProcess:
    """A fitted Gaussian-process surrogate. Build with :meth:`fit` (hyperparameters by REML) or
    :meth:`with_hyperparameters` (given ones). Immutable: :meth:`condition` returns a new model."""

    def __init__(self, X: Any, y: Any, bounds: Any, *, unit_lengthscales: Any, nugget: float, kernel: str,
                 trend: str, F: Any = None, sigma2: float | None = None, log_likelihood: float = math.nan,
                 _y_scale: tuple[float, float] | None = None) -> None:
        if kernel not in KERNELS:
            raise ValueError(f"kernel: one of {KERNELS}")
        if trend not in TRENDS:
            raise ValueError(f"trend: one of {TRENDS}")
        self.bounds = _as_bounds(bounds)
        self.kernel, self.trend = kernel, trend
        self.U = _unit(X, self.bounds)
        self.X = np.asarray(X, float).reshape(len(self.U), -1).copy()
        y = np.asarray(y, float).reshape(-1)
        if y.size != len(self.U):
            raise ValueError(f"{y.size} values for {len(self.U)} points")
        if not np.isfinite(y).all():
            raise ValueError("output values must be finite (record failed analyses separately, do not pass NaN)")
        self.y = y.copy()
        if _y_scale is None:
            m, s = float(y.mean()), float(y.std())
            _y_scale = (m, s if s > 0 else 1.0)
        self.y_mean, self.y_std = _y_scale
        self.ys = (y - self.y_mean) / self.y_std
        self.F = self._trend_matrix(self.U, F)
        n, p = self.F.shape
        if n < p + 2:
            raise ValueError(f"{n} points for a trend with {p} terms: at least {p + 2} are needed")
        self.ell = np.asarray(unit_lengthscales, float).reshape(-1)
        if self.ell.size != self.bounds.shape[0] or not (self.ell > 0).all():
            raise ValueError("one positive length scale per input")
        self.nugget = float(nugget)
        if not self.nugget > 0:
            raise ValueError("nugget > 0")
        R = _correlation_np(self.U, self.U, self.ell, kernel) + self.nugget * np.eye(n)
        try:
            self._cR = cho_factor(R, lower=True)
        except np.linalg.LinAlgError:
            raise ValueError("the correlation matrix is singular: duplicate points need noise='estimate'") from None
        self._Ri_F = cho_solve(self._cR, self.F)
        self._A = self.F.T @ self._Ri_F
        self._cA = cho_factor(self._A, lower=True)
        Ri_y = cho_solve(self._cR, self.ys)
        self.beta = cho_solve(self._cA, self.F.T @ Ri_y)
        e = self.ys - self.F @ self.beta
        self._alpha = cho_solve(self._cR, e)
        self.sigma2 = float(e @ self._alpha) / (n - p) if sigma2 is None else float(sigma2)
        self.log_likelihood = float(log_likelihood)

    # ---------------------------------------------------------------------------------------------- building
    def _trend_matrix(self, U: np.ndarray, F: Any) -> np.ndarray:
        if self.trend == "custom":
            if F is None:
                raise ValueError("trend='custom' needs the trend matrix F")
            M = np.asarray(F, float)
            if M.ndim == 1:
                M = M.reshape(-1, 1)
            if M.shape[0] != len(U) or not np.isfinite(M).all():
                raise ValueError(f"F must be a finite ({len(U)}, p) array")
            return M
        if F is not None:
            raise ValueError("F is only given with trend='custom'")
        return _trend(self.trend, U)

    @classmethod
    def fit(cls, X: Any, y: Any, bounds: Any, *, kernel: str = "matern52", trend: str = "constant", F: Any = None,
            noise: str | float = "estimate", n_starts: int = 8, seed: int = 0) -> GaussianProcess:
        """REML fit. ``noise``: "estimate" (nugget ratio in [1e-8, 1]), "none" (interpolation) or a fixed nugget
        ratio g (noise variance / signal variance)."""
        b = _as_bounds(bounds)
        U = _unit(X, b)
        yv = np.asarray(y, float).reshape(-1)
        if yv.size != len(U) or not np.isfinite(yv).all():
            raise ValueError("y: one finite value per point")
        if kernel not in KERNELS or trend not in TRENDS:
            raise ValueError(f"kernel: one of {KERNELS}; trend: one of {TRENDS}")
        m, s = float(yv.mean()), float(yv.std())
        scale = (m, s if s > 0 else 1.0)
        ys = (yv - scale[0]) / scale[1]
        proto = cls.__new__(cls)
        proto.trend, proto.bounds = trend, b
        Fm = proto._trend_matrix(U, F)
        n, p = Fm.shape
        if n < p + 2:
            raise ValueError(f"{n} points for a trend with {p} terms: at least {p + 2} are needed")
        d = b.shape[0]
        estimate = noise == "estimate"
        if estimate:
            fixed_g = None
        elif noise == "none":
            fixed_g = INTERPOLATION_NUGGET
        else:
            fixed_g = float(noise)
            if not fixed_g > 0:
                raise ValueError('noise: "estimate", "none" or a positive nugget ratio')
        if fixed_g == INTERPOLATION_NUGGET and _has_duplicates(U):
            raise ValueError("duplicate points cannot be interpolated: use noise='estimate'")
        lo = [math.log(LENGTH_BOUNDS[0])] * d
        hi = [math.log(LENGTH_BOUNDS[1] if estimate else 1e1)] * d
        if estimate:
            lo.append(math.log(NUGGET_BOUNDS[0]))
            hi.append(math.log(NUGGET_BOUNDS[1]))
        box = list(zip(lo, hi, strict=True))

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            t = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
            log_g = t[d] if estimate else torch.tensor(math.log(fixed_g), dtype=torch.float64)  # type: ignore[arg-type]
            try:
                val = -restricted_log_likelihood(U, ys, Fm, t[:d], log_g, kernel)
                if not torch.isfinite(val):
                    raise RuntimeError
                val.backward()
            except (RuntimeError, torch.linalg.LinAlgError):
                return 1e10, np.zeros_like(theta)
            grad = t.grad.detach().numpy().copy()  # type: ignore[union-attr]
            return float(val.detach()), grad

        starts = [np.array([math.log(0.3)] * d + ([math.log(1e-3)] if estimate else []))]
        if n_starts > 1:
            k = int(2 ** math.ceil(math.log2(max(n_starts - 1, 1))))
            pts = qmc.Sobol(len(box), scramble=True, seed=seed).random(k)[: n_starts - 1]
            starts += [np.array([a + (bb - a) * v for (a, bb), v in zip(box, row, strict=True)]) for row in pts]
        best: tuple[float, np.ndarray] | None = None
        for x0 in starts:
            res = minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=box, options={"maxiter": 300})
            val = float(res.fun)
            if best is None or val < best[0]:
                best = (val, np.asarray(res.x, float))
        assert best is not None
        if best[0] >= 1e10:
            raise RuntimeError("no hyperparameter start gave a positive definite correlation matrix")
        theta = best[1]
        g = math.exp(theta[d]) if estimate else float(fixed_g)  # type: ignore[arg-type]
        return cls(X, yv, b, unit_lengthscales=np.exp(theta[:d]), nugget=g, kernel=kernel, trend=trend, F=F,
                   log_likelihood=-best[0], _y_scale=scale)

    @classmethod
    def with_hyperparameters(cls, X: Any, y: Any, bounds: Any, *, unit_lengthscales: Any, nugget: float,
                             kernel: str = "matern52", trend: str = "constant", F: Any = None,
                             sigma2: float | None = None, y_scale: tuple[float, float] | None = None
                             ) -> GaussianProcess:
        """A model with given hyperparameters (σ² estimated when None; ``y_scale`` = (mean, sd) of the output
        standardisation, from the data when None)."""
        return cls(X, y, bounds, unit_lengthscales=unit_lengthscales, nugget=nugget, kernel=kernel, trend=trend,
                   F=F, sigma2=sigma2, _y_scale=y_scale)

    def condition(self, X_new: Any, y_new: Any, F_new: Any = None) -> GaussianProcess:
        """The same hyperparameters (length scales, nugget, σ², output scaling) with the points added."""
        X = np.vstack([self.X, np.asarray(X_new, float).reshape(-1, self.X.shape[1])])
        y = np.concatenate([self.y, np.asarray(y_new, float).reshape(-1)])
        F = None
        if self.trend == "custom":
            if F_new is None:
                raise ValueError("trend='custom': give the trend rows of the new points")
            F = np.vstack([self.F, np.asarray(F_new, float).reshape(-1, self.F.shape[1])])
        return GaussianProcess(X, y, self.bounds, unit_lengthscales=self.ell, nugget=self.nugget, kernel=self.kernel,
                               trend=self.trend, F=F, sigma2=self.sigma2, _y_scale=(self.y_mean, self.y_std))

    # ---------------------------------------------------------------------------------------------- using
    @property
    def dim(self) -> int:
        return int(self.bounds.shape[0])

    @property
    def lengthscales(self) -> np.ndarray:
        """Length scales in input units."""
        return self.ell * (self.bounds[:, 1] - self.bounds[:, 0])

    @property
    def signal_variance(self) -> float:
        return self.sigma2 * self.y_std**2

    @property
    def noise_variance(self) -> float:
        return self.sigma2 * self.nugget * self.y_std**2

    def predict(self, X: Any, F: Any = None, latent: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation (m,) at the points (m, d), in output units. Points outside the bounds are
        allowed (extrapolation: the standard deviation grows towards the prior)."""
        U = _unit(X, self.bounds, check=False)
        f = self._trend_matrix(U, F)
        if f.shape[1] != self.F.shape[1]:
            raise ValueError("trend rows of the wrong width")
        r = _correlation_np(U, self.U, self.ell, self.kernel)
        mean_s = f @ self.beta + r @ self._alpha
        Ri_r = cho_solve(self._cR, r.T)                                   # (n, m)
        u = f - (self._Ri_F.T @ r.T).T                                    # (m, p)
        Ai_u = cho_solve(self._cA, u.T)
        var = 1.0 - np.einsum("ij,ji->i", r, Ri_r) + np.einsum("ij,ji->i", u, Ai_u)
        if not latent:
            var = var + self.nugget
        var = np.maximum(var, 0.0) * self.sigma2
        return self.y_mean + self.y_std * mean_s, self.y_std * np.sqrt(var)

    def leave_one_out(self) -> LeaveOneOut:
        n = len(self.y)
        Linv = solve_triangular(self._cR[0], np.eye(n), lower=True)
        Ri = Linv.T @ Linv
        Q = Ri - self._Ri_F @ cho_solve(self._cA, self._Ri_F.T)
        qd = np.diag(Q)
        res_s = (Q @ self.ys) / qd
        sd_s = np.sqrt(self.sigma2 / qd)
        return LeaveOneOut(self.y - self.y_std * res_s, self.y_std * sd_s, self.y_std * res_s)

    def diagnostics(self) -> SurrogateDiagnostics:
        loo = self.leave_one_out()
        ss = float(((self.y - self.y.mean()) ** 2).sum())
        q2 = 1.0 - float((loo.residual**2).sum()) / ss if ss > 0 else math.nan
        cov = float(np.mean(np.abs(loo.standardised) <= 1.96))
        ok = bool(math.isfinite(q2) and q2 >= TRUST_Q2 and cov >= TRUST_COVERAGE)
        return SurrogateDiagnostics(len(self.y), q2, float(np.sqrt(np.mean(loo.residual**2))), cov,
                                    tuple(float(v) for v in self.lengthscales), math.sqrt(self.signal_variance),
                                    math.sqrt(self.noise_variance), ok)


def _has_duplicates(U: np.ndarray, tol: float = 1e-12) -> bool:
    if len(U) < 2:
        return False
    dist = np.abs(U[:, None, :] - U[None, :, :]).max(-1) + np.eye(len(U))
    return bool((dist <= tol).any())


class CoKriging:
    """Recursive two-fidelity co-Kriging (module notes). Build with :meth:`fit`."""

    def __init__(self, low: GaussianProcess, high: GaussianProcess, lo_scale: tuple[float, float]) -> None:
        self.low, self.high, self.lo_scale = low, high, lo_scale

    @classmethod
    def fit(cls, X_lo: Any, y_lo: Any, X_hi: Any, y_hi: Any, bounds: Any, *, kernel: str = "matern52",
            noise: str | float = "estimate", n_starts: int = 8, seed: int = 0) -> CoKriging:
        b = _as_bounds(bounds)
        U_lo, U_hi = _unit(X_lo, b), _unit(X_hi, b)
        ylo = np.asarray(y_lo, float).reshape(-1)
        idx = []
        for u in U_hi:
            dist = np.abs(U_lo - u).max(axis=1)
            j = int(np.argmin(dist))
            if dist[j] > 1e-10:
                raise ValueError("co-Kriging needs a nested design: every expensive point must also be a cheap point")
            idx.append(j)
        low = GaussianProcess.fit(X_lo, ylo, b, kernel=kernel, noise=noise, n_starts=n_starts, seed=seed)
        s = float(ylo.std()) or 1.0
        lo_scale = (float(ylo.mean()), s)
        F = np.column_stack([np.ones(len(idx)), (ylo[idx] - lo_scale[0]) / lo_scale[1]])
        high = GaussianProcess.fit(X_hi, y_hi, b, kernel=kernel, trend="custom", F=F, noise=noise,
                                   n_starts=n_starts, seed=seed + 1)
        return cls(low, high, lo_scale)

    @property
    def rho(self) -> float:
        """Scale factor ρ̂ between the fidelities, in output units."""
        return float(self.high.beta[1] * self.high.y_std / self.lo_scale[1])

    @property
    def bounds(self) -> np.ndarray:
        return self.low.bounds

    @property
    def dim(self) -> int:
        return self.low.dim

    def predict(self, X: Any, latent: bool = True) -> tuple[np.ndarray, np.ndarray]:
        m_lo, s_lo = self.low.predict(X, latent=latent)
        F = np.column_stack([np.ones(len(m_lo)), (m_lo - self.lo_scale[0]) / self.lo_scale[1]])
        m_hi, s_d = self.high.predict(X, F=F, latent=latent)
        return m_hi, np.sqrt(self.rho**2 * s_lo**2 + s_d**2)

    def diagnostics(self) -> SurrogateDiagnostics:
        """LOO diagnostics of the expensive level (the cheap value at each expensive point is observed)."""
        return self.high.diagnostics()
