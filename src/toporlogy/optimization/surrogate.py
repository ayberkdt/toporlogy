"""Gaussian-process surrogate models (Kriging) for few-parameter design studies, with closed-form leave-one-out
diagnostics and a recursive two-fidelity co-Kriging.

A surrogate is an **approximation** of an analysis, never its result: every prediction comes with a standard
deviation, and :meth:`GaussianProcess.diagnostics` says from the data alone (leave-one-out) how far it can be trusted.

Model
-----
Inputs are mapped to the unit cube by the given bounds; outputs are standardised (mean, standard deviation of the
training values). In those coordinates y = F β + Z(u) + ε with

* trend F β: ``"constant"`` (ordinary Kriging), ``"linear"`` (1, u) or ``"custom"`` (a matrix F given by the caller,
  used by :class:`CoKriging`); β by generalised least squares (universal Kriging; [Forrester2008], [Roustant2012]);
* Z a zero-mean process with variance σ² and an anisotropic (ARD) correlation, one length scale per input: Matérn
  5/2, (1 + √5 r + 5r²/3) e^(−√5 r) ([RasmussenWilliams2006] eq. 4.17), the default, because [Stein1999] finds the
  infinite smoothness of the squared exponential e^(−r²/2) unrealistic for physical processes (as reported in
  [RasmussenWilliams2006] §4.2.1); or that squared exponential;
* ε independent noise of variance g σ² ("nugget"). A topology-optimisation result is not a smooth function of its
  parameters (local optima), so ``noise="estimate"`` is the default; ``noise="none"`` interpolates (g = 1e-10).

Hyperparameters (log length scales, log g) maximise the restricted (REML) log-likelihood with σ² and β profiled out
([Harville1977]), by L-BFGS-B from several starts; the gradient comes from torch autograd. Prediction is the
universal-Kriging predictor; its variance includes the trend-estimation term. ``latent=True`` (default) gives the
variance of the noise-free response, ``latent=False`` that of a new observation.

Constant data (every training value equal) have no REML maximum (σ̂² = 0, the log-likelihood is unbounded): the
model is then the constant itself, with standard deviation 0 everywhere, zero leave-one-out residuals and Q² = 1;
its length scales and nugget are the first start's and carry no information.

Leave-one-out
-------------
With the hyperparameters fixed, the LOO residual and variance of observation i are (Qy)ᵢ / Qᵢᵢ and σ² / Qᵢᵢ with
Q = R⁻¹ − R⁻¹F (FᵀR⁻¹F)⁻¹ FᵀR⁻¹ ([Dubrule1983], record level; for F = 0 this is [RasmussenWilliams2006] eq. 5.12;
β is re-estimated without point i, σ² is not). ``diagnostics()`` reports Q² = 1 − Σeᵢ²/Σ(yᵢ − ȳ)², the LOO RMSE and
the share of standardised LOO residuals inside ±1.96. ``trustworthy`` is Q² ≥ :data:`TRUST_Q2` and coverage ≥
:data:`TRUST_COVERAGE`: a rule of thumb for preliminary design, not a statistical test.

Two fidelities
--------------
:class:`CoKriging` is the autoregressive model f_hi(x) = ρ f_lo(x) + δ(x) of [KennedyOHagan2000] in its recursive form
([LeGratietGarnier2014]; equations 11-12 of the preprint [LeGratiet2013]): a GP on the cheap data, then a GP for f_hi
on the expensive points with the trend (1, f_lo(x)). The preprint notes that a nested design is not needed for the
model but makes its estimation simple; this implementation requires it (every expensive point is also a cheap point).
Prediction: mean ρ̂ μ_lo + μ_δ, variance ρ̂² s²_lo + s²_δ; the uncertainty of ρ̂ itself is not added (stated, not
measured).

Verification: ``tests/toporlogy/test_surrogate.py`` (records S1-S9 of ``docs/olcumler/kesif_onkayit.md``; H8-H12, F1
and L1t of ``kesif_saglamlik_onkayit.md``). Sources: ``docs/olcumler/kesif_kaynakca.md``.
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
#: two-sided 95 % quantile of the standard normal, Φ⁻¹(0.975) = 1.95996… rounded as usual
Z95 = 1.96
#: length-scale search box in unit-cube coordinates; the nugget ratio box when it is estimated
LENGTH_BOUNDS = (1e-2, 2e1)
NUGGET_BOUNDS = (1e-8, 1.0)
#: largest unit length scale searched when the nugget is fixed (longer ones make R ill-conditioned)
FIXED_NOISE_LENGTH_MAX = 1e1
INTERPOLATION_NUGGET = 1e-10
#: the first optimiser start; also the hyperparameters of a model of constant data
START_LENGTH = 0.3
START_NUGGET = 1e-3
MAX_ITERATIONS = 300
#: objective value of a start whose correlation matrix is not positive definite
FAILED_START = 1e10
#: training points may lie this far (unit coordinates) outside the bounds (rounding)
BOUNDS_TOLERANCE = 1e-9
#: an expensive point and a cheap point closer than this (largest unit-coordinate difference) are the same point
NESTED_TOLERANCE = 1e-10
SQRT5 = math.sqrt(5.0)


# ==================================================================================================== data
def _as_bounds(bounds: Any) -> np.ndarray:
    b = np.asarray(bounds, float)
    if b.ndim != 2 or b.shape[1] != 2 or not np.isfinite(b).all() or not (b[:, 0] < b[:, 1]).all():
        raise ValueError("bounds: a finite (d, 2) array of (low, high) with low < high")
    return b


def _unit(X: Any, bounds: np.ndarray, check: bool = True, what: str = "X") -> np.ndarray:
    x = np.asarray(X, float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.ndim != 2 or x.shape[1] != bounds.shape[0]:
        raise ValueError(f"{what}: points must be (n, {bounds.shape[0]})")
    if not np.isfinite(x).all():
        raise ValueError(f"{what}: points must be finite")
    u = (x - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    if check and ((u < -BOUNDS_TOLERANCE).any() or (u > 1 + BOUNDS_TOLERANCE).any()):
        raise ValueError(f"{what}: training points must lie inside the bounds")
    return u


def _trend_matrix(trend: str, U: np.ndarray, F: Any) -> np.ndarray:
    """The trend rows of the unit points U: built for "constant" and "linear", checked for "custom"."""
    if trend == "custom":
        if F is None:
            raise ValueError("trend='custom' needs the trend matrix F")
        M = np.asarray(F, float)
        if M.ndim == 1:
            M = M.reshape(-1, 1)
        if M.ndim != 2 or M.shape[0] != len(U) or not np.isfinite(M).all():
            raise ValueError(f"F must be a finite ({len(U)}, p) array")
        return M
    if F is not None:
        raise ValueError("F is only given with trend='custom'")
    if trend == "constant":
        return np.ones((len(U), 1))
    return np.column_stack([np.ones(len(U)), U])


def _prepare(X: Any, y: Any, bounds: Any, kernel: str, trend: str, F: Any
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Checked bounds, unit points, output values and trend matrix of a training set."""
    if kernel not in KERNELS:
        raise ValueError(f"kernel {kernel!r}: one of {KERNELS}")
    if trend not in TRENDS:
        raise ValueError(f"trend {trend!r}: one of {TRENDS}")
    b = _as_bounds(bounds)
    U = _unit(X, b)
    yv = np.asarray(y, float).reshape(-1)
    if yv.size != len(U):
        raise ValueError(f"y: {yv.size} values for {len(U)} points")
    if not np.isfinite(yv).all():
        raise ValueError("y: output values must be finite (record failed analyses separately, do not pass NaN)")
    Fm = _trend_matrix(trend, U, F)
    n, p = Fm.shape
    if n < p + 2:
        raise ValueError(f"{n} points for a trend with {p} terms: at least {p + 2} are needed")
    if np.linalg.matrix_rank(Fm) < p:
        raise ValueError("F: the trend columns are linearly dependent on these points")
    return b, U, yv, Fm


def _standardisation(y: np.ndarray) -> tuple[float, float]:
    """(mean, standard deviation) of the values; standard deviation 1 for constant values."""
    m, s = float(y.mean()), float(y.std())
    return m, (s if s > 0 else 1.0)


def _fixed_nugget(noise: str | float) -> float | None:
    """None for an estimated nugget, otherwise the fixed nugget ratio."""
    if isinstance(noise, str):
        if noise == "estimate":
            return None
        if noise == "none":
            return INTERPOLATION_NUGGET
        raise ValueError(f'noise {noise!r}: "estimate", "none" or a positive nugget ratio')
    g = float(noise)
    if not (math.isfinite(g) and g > 0):
        raise ValueError('noise: "estimate", "none" or a positive finite nugget ratio')
    return g


def _has_duplicates(U: np.ndarray, tol: float = 1e-12) -> bool:
    """Two rows of U within ``tol`` (largest coordinate difference); U has at least p + 2 >= 3 rows here."""
    dist = np.abs(U[:, None, :] - U[None, :, :]).max(-1) + np.eye(len(U))
    return bool((dist <= tol).any())


# ============================================================================================== correlation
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


# ============================================================================================== results
@dataclass(frozen=True)
class LeaveOneOut:
    """Closed-form leave-one-out predictions of the training observations (original output units)."""

    mean: np.ndarray
    sd: np.ndarray
    residual: np.ndarray            # y_i − LOO mean_i

    @property
    def standardised(self) -> np.ndarray:
        """residual / sd; a zero residual with zero sd is 0, a non-zero one ±inf."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.sd > 0, self.residual / np.where(self.sd > 0, self.sd, 1.0),
                            np.where(self.residual == 0, 0.0, np.copysign(np.inf, self.residual)))


@dataclass(frozen=True)
class SurrogateDiagnostics:
    """Leave-one-out quality of a fitted surrogate and the verdict ``trustworthy`` (Q² >= TRUST_Q2 and coverage >=
    TRUST_COVERAGE)."""

    n: int
    q2: float                       # LOO predictivity coefficient
    rmse: float                     # LOO root mean square error (output units)
    coverage95: float               # share of |standardised LOO residual| <= Z95
    lengthscales: tuple[float, ...]  # in input units
    signal_sd: float
    noise_sd: float
    trustworthy: bool

    def as_dict(self) -> dict[str, Any]:
        """The fields as plain JSON values."""
        return {"n": self.n, "q2": self.q2, "rmse": self.rmse, "coverage95": self.coverage95,
                "lengthscales": list(self.lengthscales), "signal_sd": self.signal_sd, "noise_sd": self.noise_sd,
                "trustworthy": self.trustworthy}


def _finite(value: torch.Tensor) -> torch.Tensor:
    """``value`` when it is finite; RuntimeError otherwise, which the REML search counts as a failed start."""
    if not torch.isfinite(value):
        raise RuntimeError("non-finite restricted log-likelihood")
    return value


# ============================================================================================== model
class GaussianProcess:
    """A fitted Gaussian-process surrogate. Build with :meth:`fit` (hyperparameters by REML) or
    :meth:`with_hyperparameters` (given ones). Immutable: :meth:`condition` returns a new model."""

    def __init__(self, X: Any, y: Any, bounds: Any, *, unit_lengthscales: Any, nugget: float, kernel: str,
                 trend: str, F: Any = None, sigma2: float | None = None, log_likelihood: float = math.nan,
                 _y_scale: tuple[float, float] | None = None) -> None:
        """The model for given hyperparameters (unit-cube length scales, nugget ratio): Cholesky factors of R and
        of FᵀR⁻¹F, the GLS trend coefficients and, unless given, σ̂² = eᵀR⁻¹e / (n − p). Prefer :meth:`fit` or
        :meth:`with_hyperparameters`."""
        self.bounds, self.U, self.y, self.F = _prepare(X, y, bounds, kernel, trend, F)
        self.kernel, self.trend = kernel, trend
        self.X = np.asarray(X, float).reshape(len(self.U), -1).copy()
        self.y = self.y.copy()
        self.y_mean, self.y_std = _standardisation(self.y) if _y_scale is None else _y_scale
        self.ys = (self.y - self.y_mean) / self.y_std
        n, p = self.F.shape
        self.ell = np.asarray(unit_lengthscales, float).reshape(-1)
        if self.ell.size != self.bounds.shape[0] or not (np.isfinite(self.ell).all() and (self.ell > 0).all()):
            raise ValueError("unit_lengthscales: one positive finite length scale per input")
        self.nugget = float(nugget)
        if not (math.isfinite(self.nugget) and self.nugget > 0):
            raise ValueError("nugget: a positive finite ratio")
        if sigma2 is not None and not (math.isfinite(sigma2) and sigma2 >= 0):
            raise ValueError("sigma2: a non-negative finite variance")
        R = _correlation_np(self.U, self.U, self.ell, kernel) + self.nugget * np.eye(n)
        try:
            self._cR = cho_factor(R, lower=True)
        except np.linalg.LinAlgError:
            raise ValueError("the correlation matrix is singular: duplicate points need noise='estimate'") from None
        self._Ri_F = cho_solve(self._cR, self.F)
        self._A = self.F.T @ self._Ri_F
        try:
            self._cA = cho_factor(self._A, lower=True)
        except np.linalg.LinAlgError:
            raise ValueError("F: the trend columns are numerically dependent on these points") from None
        Ri_y = cho_solve(self._cR, self.ys)
        self.beta = cho_solve(self._cA, self.F.T @ Ri_y)
        e = self.ys - self.F @ self.beta
        self._alpha = cho_solve(self._cR, e)
        self.sigma2 = float(e @ self._alpha) / (n - p) if sigma2 is None else float(sigma2)
        self.log_likelihood = float(log_likelihood)

    # ---------------------------------------------------------------------------------------------- building
    @classmethod
    def fit(cls, X: Any, y: Any, bounds: Any, *, kernel: str = "matern52", trend: str = "constant", F: Any = None,
            noise: str | float = "estimate", n_starts: int = 8, seed: int = 0) -> GaussianProcess:
        """REML fit. ``noise``: "estimate" (nugget ratio in [1e-8, 1]), "none" (interpolation) or a fixed nugget
        ratio g (noise variance / signal variance)."""
        b, U, yv, Fm = _prepare(X, y, bounds, kernel, trend, F)
        fixed_g = _fixed_nugget(noise)
        if isinstance(n_starts, bool) or not isinstance(n_starts, (int, np.integer)) or n_starts < 1:
            raise ValueError("n_starts: an integer >= 1")
        if fixed_g == INTERPOLATION_NUGGET and _has_duplicates(U):
            raise ValueError("duplicate points cannot be interpolated: use noise='estimate'")
        scale = _standardisation(yv)
        d = b.shape[0]
        g0 = START_NUGGET if fixed_g is None else fixed_g
        if np.ptp(yv) == 0:                       # constant data: no REML maximum (module notes)
            return cls(X, yv, b, unit_lengthscales=np.full(d, START_LENGTH), nugget=g0, kernel=kernel, trend=trend,
                       F=F, _y_scale=scale)
        ys = (yv - scale[0]) / scale[1]
        estimate = fixed_g is None
        lo = [math.log(LENGTH_BOUNDS[0])] * d
        hi = [math.log(LENGTH_BOUNDS[1] if estimate else FIXED_NOISE_LENGTH_MAX)] * d
        if estimate:
            lo.append(math.log(NUGGET_BOUNDS[0]))
            hi.append(math.log(NUGGET_BOUNDS[1]))
        box = list(zip(lo, hi, strict=True))

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            t = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
            log_g = t[d] if estimate else torch.tensor(math.log(g0), dtype=torch.float64)
            try:
                val = _finite(-restricted_log_likelihood(U, ys, Fm, t[:d], log_g, kernel))
                val.backward()
            except (RuntimeError, torch.linalg.LinAlgError):
                return FAILED_START, np.zeros_like(theta)
            grad = t.grad.detach().numpy().copy()  # type: ignore[union-attr]
            return float(val.detach()), grad

        starts = [np.array([math.log(START_LENGTH)] * d + ([math.log(START_NUGGET)] if estimate else []))]
        if n_starts > 1:
            k = int(2 ** math.ceil(math.log2(max(n_starts - 1, 1))))
            pts = qmc.Sobol(len(box), scramble=True, seed=seed).random(k)[: n_starts - 1]
            starts += [np.array([a + (bb - a) * v for (a, bb), v in zip(box, row, strict=True)]) for row in pts]
        runs = [minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=box,
                         options={"maxiter": MAX_ITERATIONS}) for x0 in starts]
        best = min(runs, key=lambda r: float(r.fun))          # the first of equal ones
        if float(best.fun) >= FAILED_START:
            raise RuntimeError("no hyperparameter start gave a positive definite correlation matrix")
        theta = np.asarray(best.x, float)
        g = math.exp(theta[d]) if estimate else g0
        return cls(X, yv, b, unit_lengthscales=np.exp(theta[:d]), nugget=g, kernel=kernel, trend=trend, F=F,
                   log_likelihood=-float(best.fun), _y_scale=scale)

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
        """Number of input variables."""
        return int(self.bounds.shape[0])

    @property
    def lengthscales(self) -> np.ndarray:
        """Length scales in input units."""
        return self.ell * (self.bounds[:, 1] - self.bounds[:, 0])

    @property
    def signal_variance(self) -> float:
        """Process variance σ² in output units."""
        return self.sigma2 * self.y_std**2

    @property
    def noise_variance(self) -> float:
        """Observation-noise variance (nugget · σ²) in output units."""
        return self.sigma2 * self.nugget * self.y_std**2

    def predict(self, X: Any, F: Any = None, *, latent: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation (m,) at the points (m, d), in output units. Points outside the bounds are
        allowed (extrapolation: the standard deviation grows towards the prior). ``F``: the trend rows for a
        custom trend; ``latent``: module notes."""
        U = _unit(X, self.bounds, check=False)
        f = _trend_matrix(self.trend, U, F)
        if f.shape[1] != self.F.shape[1]:
            raise ValueError("F: trend rows of the wrong width")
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
        """Closed-form leave-one-out predictions with the hyperparameters kept [Dubrule1983] (module notes)."""
        n = len(self.y)
        Linv = solve_triangular(self._cR[0], np.eye(n), lower=True)
        Ri = Linv.T @ Linv
        Q = Ri - self._Ri_F @ cho_solve(self._cA, self._Ri_F.T)
        qd = np.diag(Q)
        res_s = (Q @ self.ys) / qd
        sd_s = np.sqrt(self.sigma2 / qd)
        return LeaveOneOut(self.y - self.y_std * res_s, self.y_std * sd_s, self.y_std * res_s)

    def diagnostics(self) -> SurrogateDiagnostics:
        """Q², RMSE and coverage of the leave-one-out predictions, length scales and the trust verdict."""
        loo = self.leave_one_out()
        ss = float(((self.y - self.y.mean()) ** 2).sum())
        sse = float((loo.residual**2).sum())
        q2 = 1.0 - sse / ss if ss > 0 else (1.0 if sse == 0 else -math.inf)
        cov = float(np.mean(np.abs(loo.standardised) <= Z95))
        ok = bool(math.isfinite(q2) and q2 >= TRUST_Q2 and cov >= TRUST_COVERAGE)
        return SurrogateDiagnostics(len(self.y), q2, float(np.sqrt(np.mean(loo.residual**2))), cov,
                                    tuple(float(v) for v in self.lengthscales), math.sqrt(self.signal_variance),
                                    math.sqrt(self.noise_variance), ok)


class CoKriging:
    """Recursive two-fidelity co-Kriging (module notes). Build with :meth:`fit`."""

    def __init__(self, low: GaussianProcess, high: GaussianProcess, lo_scale: tuple[float, float]) -> None:
        """The cheap model, the model of the expensive data with the scaled cheap mean as trend, and the (mean, sd)
        that scaled it; :meth:`fit` builds all three."""
        self.low, self.high, self.lo_scale = low, high, lo_scale

    @classmethod
    def fit(cls, X_lo: Any, y_lo: Any, X_hi: Any, y_hi: Any, bounds: Any, *, kernel: str = "matern52",
            noise: str | float = "estimate", n_starts: int = 8, seed: int = 0) -> CoKriging:
        """Fit the cheap model on all cheap points, then the expensive model on the expensive points (a subset of
        the cheap ones) with trend (1, scaled cheap value) [LeGratietGarnier2014]."""
        b = _as_bounds(bounds)
        U_hi = _unit(X_hi, b, what="X_hi")
        low = GaussianProcess.fit(X_lo, y_lo, b, kernel=kernel, noise=noise, n_starts=n_starts, seed=seed)
        idx = []
        for u in U_hi:
            dist = np.abs(low.U - u).max(axis=1)
            j = int(np.argmin(dist))
            if dist[j] > NESTED_TOLERANCE:
                raise ValueError("co-Kriging needs a nested design: every expensive point must also be a cheap point")
            idx.append(j)
        ylo = low.y
        if idx and np.ptp(ylo[idx]) == 0:
            raise ValueError("the cheap values at the expensive points are all equal: ρ cannot be estimated")
        lo_scale = _standardisation(ylo)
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
        """Bounds (d, 2) of the input variables."""
        return self.low.bounds

    @property
    def dim(self) -> int:
        """Number of input variables."""
        return self.low.dim

    def predict(self, X: Any, *, latent: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Expensive-fidelity mean and standard deviation: ρ̂ times the cheap prediction plus the discrepancy,
        variance ρ̂² s²_lo + s²_δ."""
        m_lo, s_lo = self.low.predict(X, latent=latent)
        F = np.column_stack([np.ones(len(m_lo)), (m_lo - self.lo_scale[0]) / self.lo_scale[1]])
        m_hi, s_d = self.high.predict(X, F=F, latent=latent)
        return m_hi, np.sqrt(self.rho**2 * s_lo**2 + s_d**2)

    def diagnostics(self) -> SurrogateDiagnostics:
        """LOO diagnostics of the expensive level (the cheap value at each expensive point is observed)."""
        return self.high.diagnostics()
