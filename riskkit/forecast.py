"""Volatility forecasting, evaluated out of sample.

Every model forecasts tomorrow's variance h_t using only returns up to t-1.
Models are re-fitted every `refit_every` days on all data before the refit
date (expanding window). Forecasts are scored against the squared return, a
noisy but unbiased proxy for the true variance. With such a proxy, only some
loss functions rank models correctly (Patton 2011): MSE and QLIKE do, so we use
those. QLIKE punishes under-forecasting risk more than over-forecasting, which
is the error a risk manager cares about most.

Models
  Long-run average   expanding sample variance          (naive baseline)
  Rolling 63-day     sample variance of the last quarter (naive baseline)
  EWMA (0.94)        RiskMetrics                         (industry baseline)
  GARCH(1,1)         Bollerslev (1986), Gaussian QMLE, fitted here with scipy
  HAR                Corsi (2009): daily, weekly and monthly averages of squared
                     returns, by least squares
  Gradient boosting  scikit-learn trees on lagged volatility and return features,
                     fitted to log squared returns and converted back with a
                     smearing correction so the forecast is a mean, not a median
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

TRADING_DAYS = 252
EWMA_LAMBDA = 0.94
MODELS = ["Long-run average", "Rolling 63-day", "EWMA (0.94)", "GARCH(1,1)", "HAR",
          "Gradient boosting"]
BASELINE = "EWMA (0.94)"


# ------------------------------------------------------------------ GARCH(1,1)

def _garch_filter(eps: np.ndarray, omega: float, alpha: float, beta: float,
                  h0: float) -> np.ndarray:
    """h[t] = variance of eps[t] given eps[:t]. Length len(eps) + 1: the last
    element is the forecast for the day after the sample."""
    from scipy.signal import lfilter
    x = omega + alpha * np.asarray(eps, dtype=float) ** 2          # drives h[1:]
    rest, _ = lfilter([1.0], [1.0, -beta], x, zi=[beta * h0])
    return np.r_[h0, rest]


def _backcast(eps: np.ndarray) -> float:
    """Starting variance: exponentially weighted mean of the first 75 squared
    residuals (the same convention as the `arch` package)."""
    tau = min(75, len(eps))
    w = 0.94 ** np.arange(tau)
    return float(np.sum(w / w.sum() * eps[:tau] ** 2))


def fit_garch(returns: np.ndarray | pd.Series) -> dict:
    """Gaussian quasi-maximum-likelihood GARCH(1,1) with a constant mean.

    Returns are scaled to percent internally for numerical stability; the
    reported omega is in decimal-return units. Stationarity alpha + beta < 1
    is enforced.
    """
    r = np.asarray(returns, dtype=float) * 100
    if len(r) < 100:
        raise ValueError("GARCH needs at least 100 observations.")
    var = r.var()

    def nll(p):
        mu, omega, alpha, beta = p
        eps = r - mu
        h = _garch_filter(eps, omega, alpha, beta, _backcast(eps))[:-1]
        if np.any(h <= 0):
            return 1e10
        return 0.5 * np.sum(np.log(2 * np.pi) + np.log(h) + eps ** 2 / h)

    best = None
    for a0, b0 in [(0.08, 0.90), (0.05, 0.93), (0.15, 0.80)]:
        x0 = [r.mean(), var * (1 - a0 - b0), a0, b0]
        res = minimize(nll, x0, method="SLSQP",
                       bounds=[(-10 * abs(r.mean()) - 1, 10 * abs(r.mean()) + 1),
                               (1e-8 * var, 10 * var), (0.0, 1.0), (0.0, 1.0)],
                       constraints=[{"type": "ineq", "fun": lambda p: 0.99999 - p[2] - p[3]}],
                       options={"ftol": 1e-10, "maxiter": 500})
        if best is None or res.fun < best.fun:
            best = res
    mu, omega, alpha, beta = best.x
    return {"mu": mu / 100, "omega": omega / 1e4, "alpha": alpha, "beta": beta,
            "loglik": float(-best.fun + len(r) * np.log(100)),   # in decimal-return units
            "persistence": alpha + beta,
            "long_run_vol": float(np.sqrt(omega / max(1 - alpha - beta, 1e-12) * TRADING_DAYS) / 100)}


def garch_variance_path(returns: np.ndarray, params: dict) -> np.ndarray:
    """One-step-ahead variances for every day of `returns` plus one beyond."""
    eps = np.asarray(returns, dtype=float) - params["mu"]
    return _garch_filter(eps, params["omega"], params["alpha"], params["beta"], _backcast(eps))


# --------------------------------------------------------------- feature models

def _har_features(r2: pd.Series) -> pd.DataFrame:
    """Information available at the end of day t, used to forecast day t+1."""
    return pd.DataFrame({
        "d": r2,
        "w": r2.rolling(5).mean(),
        "m": r2.rolling(22).mean(),
    })


def _ml_features(r: pd.Series) -> pd.DataFrame:
    r2 = r ** 2
    eps = 1e-10
    return pd.DataFrame({
        "log_r2_1": np.log(r2 + eps),
        "log_r2_2": np.log(r2.shift(1) + eps),
        "log_rv5": np.log(r2.rolling(5).mean() + eps),
        "log_rv22": np.log(r2.rolling(22).mean() + eps),
        "log_rv63": np.log(r2.rolling(63).mean() + eps),
        "ret_1": r,                                     # sign: falls raise vol (leverage effect)
        "ret_5": r.rolling(5).sum(),
        "ewma": np.log(r2.ewm(alpha=1 - EWMA_LAMBDA, adjust=False).mean() + eps),
    })


# --------------------------------------------------------------- walk-forward

def walk_forward_forecasts(returns: pd.Series, min_train: int = 750,
                           refit_every: int = 63, models: list[str] | None = None,
                           seed: int = 0) -> pd.DataFrame:
    """Out-of-sample one-day variance forecasts.

    Row t holds each model's forecast of Var(r_t) made at the close of t-1.
    Models with parameters are fitted on returns strictly before the start of
    each refit block, then rolled forward with those fixed parameters.
    """
    r = returns.dropna().astype(float)
    if len(r) < min_train + 50:
        raise ValueError(f"Forecasting needs at least {min_train + 50} days of history; "
                         f"only {len(r)} are available.")
    return _forecast(r, min_train, refit_every, models or MODELS, seed)


def next_day_forecast(returns: pd.Series, models: list[str] | None = None,
                      seed: int = 0) -> pd.Series:
    """Each model's variance forecast for the trading day after the sample,
    fitted on the whole sample."""
    r = returns.dropna().astype(float)
    if len(r) < 300:
        raise ValueError("Forecasting needs at least 300 days of history.")
    # Append a placeholder day. Row n is built from returns before it only (the
    # walk-forward tests check this), so the placeholder value is never used.
    ext = pd.concat([r, pd.Series([0.0], index=[r.index[-1] + pd.offsets.BDay(1)])])
    return _forecast(ext, len(r), 1, models or MODELS, seed).iloc[-1]


def _forecast(r: pd.Series, min_train: int, refit_every: int, models: list[str],
              seed: int) -> pd.DataFrame:
    n = len(r)
    r2 = r ** 2
    out = pd.DataFrame(index=r.index[min_train:], columns=models, dtype=float)

    # Models with no fitted parameters: shift(1) means "known at yesterday's close".
    if "Long-run average" in models:
        out["Long-run average"] = r.expanding(min_train // 2).var().shift(1)
    if "Rolling 63-day" in models:
        out["Rolling 63-day"] = r.rolling(63).var().shift(1)
    if "EWMA (0.94)" in models:
        seed_var = float(r2.iloc[:30].mean())
        ew = np.empty(n)
        ew[0] = seed_var
        for t in range(1, n):
            ew[t] = EWMA_LAMBDA * ew[t - 1] + (1 - EWMA_LAMBDA) * r2.iloc[t - 1]
        out["EWMA (0.94)"] = pd.Series(ew, index=r.index)

    har_x = _har_features(r2)
    ml_x = _ml_features(r)
    for start in range(min_train, n, refit_every):
        stop = min(start + refit_every, n)
        block = r.index[start:stop]
        train = r.iloc[:start]

        if "GARCH(1,1)" in models:
            p = fit_garch(train.to_numpy())
            # filter over everything up to stop-1; h[t] uses returns before t only
            h = garch_variance_path(r.iloc[:stop].to_numpy(), p)
            out.loc[block, "GARCH(1,1)"] = h[start:stop]

        # Feature row t-1 predicts r2[t]. Training pairs end at target index start-1.
        if "HAR" in models:
            X = har_x.iloc[:start - 1]
            y = r2.iloc[1:start].to_numpy()
            ok = X.notna().all(axis=1).to_numpy()
            A = np.column_stack([np.ones(ok.sum()), X[ok].to_numpy()])
            coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
            Xf = har_x.iloc[start - 1:stop - 1].to_numpy()
            pred = coef[0] + Xf @ coef[1:]
            floor = 0.01 * float(train.var())
            out.loc[block, "HAR"] = np.maximum(pred, floor)

        if "Gradient boosting" in models:
            from sklearn.ensemble import HistGradientBoostingRegressor
            X = ml_x.iloc[:start - 1]
            y = r2.iloc[1:start].to_numpy()
            ok = X.notna().all(axis=1).to_numpy()
            # Fit log(r^2): squared returns are so heavy-tailed that trees fitted on
            # the raw values chase a handful of crash days. Converting back with
            # exp() gives the median, not the mean, so rescale with Duan's (1983)
            # smearing factor, which is also the QLIKE-optimal constant.
            model = HistGradientBoostingRegressor(
                loss="squared_error", max_iter=100, learning_rate=0.05, max_leaf_nodes=7,
                min_samples_leaf=100, random_state=seed)
            Xt = X[ok].to_numpy()
            model.fit(Xt, np.log(y[ok] + 1e-10))
            smear = float(np.mean(y[ok] / np.exp(model.predict(Xt))))
            Xf = ml_x.iloc[start - 1:stop - 1].to_numpy()
            out.loc[block, "Gradient boosting"] = np.exp(model.predict(Xf)) * smear

    return out.astype(float)


# ------------------------------------------------------------------ evaluation

def qlike(proxy: np.ndarray, h: np.ndarray) -> np.ndarray:
    """QLIKE loss per day: proxy/h - log(proxy/h) - 1, written as
    proxy/h + log(h) minus a term that doesn't depend on the forecast, so a zero
    return (proxy = 0) is allowed. Lower is better; only differences matter."""
    return proxy / h + np.log(h)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int = 5) -> tuple[float, float]:
    """Diebold-Mariano (1995) test of equal predictive accuracy, with a
    Newey-West long-run variance. Returns (statistic, two-sided p-value).
    A negative statistic means model a has the lower loss."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[np.isfinite(d)]
    n = len(d)
    dc = d - d.mean()
    lrv = dc @ dc / n
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (dc[k:] @ dc[:-k]) / n
    if lrv <= 0:
        return 0.0, 1.0
    stat = d.mean() / np.sqrt(lrv / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def evaluate_forecasts(forecasts: pd.DataFrame, returns: pd.Series,
                       baseline: str = BASELINE) -> pd.DataFrame:
    """Score every model on exactly the same days."""
    f = forecasts.dropna()
    proxy = (returns.reindex(f.index) ** 2).to_numpy()
    losses = {m: qlike(proxy, f[m].to_numpy()) for m in f.columns}
    rows = {}
    for m in f.columns:
        h = f[m].to_numpy()
        row = {
            "QLIKE": float(losses[m].mean()),
            "MSE (x1e8)": float(np.mean((proxy - h) ** 2) * 1e8),
            "Avg forecast vol": float(np.sqrt(h.mean() * TRADING_DAYS)),
        }
        if m != baseline and baseline in losses:
            stat, p = diebold_mariano(losses[m], losses[baseline])
            row["QLIKE vs EWMA"] = float(losses[m].mean() - losses[baseline].mean())
            row["DM statistic"] = stat
            row["DM p-value"] = p
        else:
            row["QLIKE vs EWMA"] = 0.0
            row["DM statistic"] = np.nan
            row["DM p-value"] = np.nan
        rows[m] = row
    table = pd.DataFrame(rows).T
    table["Rank"] = table["QLIKE"].rank().astype(int)
    return table.sort_values("QLIKE")


def verdict(table: pd.DataFrame, baseline: str = BASELINE, level: float = 0.05) -> dict[str, str]:
    out = {}
    for m, row in table.iterrows():
        if m == baseline:
            out[m] = "Baseline"
        elif row["DM p-value"] < level:
            out[m] = "Better than EWMA" if row["DM statistic"] < 0 else "Worse than EWMA"
        else:
            out[m] = "No significant difference"
    return out
