"""Risk metrics for a fixed-weight portfolio.

Conventions:
- Returns are simple daily returns (P_t / P_{t-1} - 1).
- "Annualised" means scaled with 252 trading days (sqrt(252) for volatility).
- VaR and Expected Shortfall are reported as positive numbers meaning a loss.
- Portfolio returns assume the weights are held constant (rebalanced daily).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns, dropping dates where any asset is missing.

    This is a deliberate "complete case" choice: every statistic is computed
    on the same set of days, so the covariance matrix is always internally
    consistent (positive semi-definite). Pairwise estimates would use more
    data but can produce impossible correlation matrices. Use
    `data.coverage_report` to see which holding limits the sample.
    """
    return prices.sort_index().pct_change(fill_method=None).dropna(how="any")


def normalize_weights(weights: pd.Series) -> pd.Series:
    w = weights.astype(float)
    total = w.sum()
    if np.isclose(total, 0):
        raise ValueError("Weights sum to zero")
    return w / total


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    w = weights.reindex(returns.columns).fillna(0.0)
    return returns @ w


# ------------------------------------------------------------- basic statistics

def annualized_return(r: pd.Series) -> float:
    """Geometric (CAGR-style) annualised return."""
    growth = float((1 + r).prod())
    years = len(r) / TRADING_DAYS
    return growth ** (1 / years) - 1 if years > 0 else np.nan


def annualized_vol(r: pd.Series | pd.DataFrame):
    return r.std(ddof=1) * np.sqrt(TRADING_DAYS)


def daily_rate(annual_rate: float) -> float:
    """Convert an annual rate to the equivalent daily compounding rate."""
    return (1 + annual_rate) ** (1 / TRADING_DAYS) - 1


def sharpe_ratio(r: pd.Series, risk_free: float = 0.0) -> float:
    """Annualised Sharpe ratio: mean daily excess return / std of daily returns × √252."""
    excess = r - daily_rate(risk_free)
    sd = r.std(ddof=1)
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def beta(asset: pd.Series, market: pd.Series) -> float:
    """Cov(asset, market) / Var(market) over overlapping dates."""
    df = pd.concat([asset, market], axis=1).dropna()
    a, m = df.iloc[:, 0], df.iloc[:, 1]
    return float(np.cov(a, m, ddof=1)[0, 1] / np.var(m, ddof=1))


def correlation(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()


def average_pairwise_correlation(corr: pd.DataFrame) -> float:
    c = corr.to_numpy()
    n = c.shape[0]
    if n < 2:
        return np.nan
    return float((c.sum() - n) / (n * (n - 1)))


def diversification_ratio(weights: pd.Series, cov: pd.DataFrame) -> float:
    """Weighted average of asset vols / portfolio vol. 1.0 means no diversification."""
    w = weights.reindex(cov.index).to_numpy()
    asset_vols = np.sqrt(np.diag(cov.to_numpy()))
    port_vol = np.sqrt(w @ cov.to_numpy() @ w)
    return float(w @ asset_vols / port_vol)


# --------------------------------------------------------------------- drawdown

def drawdown_series(r: pd.Series) -> pd.Series:
    """Percent below the running peak of the growth-of-$1 curve (<= 0)."""
    wealth = (1 + r).cumprod()
    # include the starting value of 1.0 so a loss on day one counts
    peak = np.maximum(wealth.cummax(), 1.0)
    return wealth / peak - 1


@dataclass
class Drawdown:
    max_drawdown: float          # negative number, e.g. -0.34
    peak_date: pd.Timestamp | None
    trough_date: pd.Timestamp
    recovery_date: pd.Timestamp | None  # None if never recovered


def max_drawdown(r: pd.Series) -> Drawdown:
    dd = drawdown_series(r)
    trough = dd.idxmin()
    wealth = (1 + r).cumprod()
    before = wealth.loc[:trough]
    peak = before.idxmax() if before.max() >= 1.0 else None
    peak_level = max(before.max(), 1.0)
    after = wealth.loc[trough:]
    recovered = after[after >= peak_level]
    return Drawdown(float(dd.min()), peak, trough,
                    recovered.index[0] if len(recovered) else None)


# -------------------------------------------------------------- value at risk

def historical_var(r: pd.Series, alpha: float = 0.05, horizon_days: int = 1) -> float:
    """Loss threshold exceeded on the worst `alpha` share of past periods.

    For horizon > 1 we use overlapping compounded windows of past returns rather
    than sqrt-of-time scaling, so fat tails and autocorrelation are kept.
    """
    if horizon_days > 1:
        r = (1 + r).rolling(horizon_days).apply(np.prod, raw=True).dropna() - 1
    return float(-np.quantile(r, alpha))


def historical_es(r: pd.Series, alpha: float = 0.05, horizon_days: int = 1) -> float:
    """Expected Shortfall (CVaR): average loss on days worse than the VaR."""
    if horizon_days > 1:
        r = (1 + r).rolling(horizon_days).apply(np.prod, raw=True).dropna() - 1
    cutoff = np.quantile(r, alpha)
    return float(-r[r <= cutoff].mean())


def parametric_var(r: pd.Series, alpha: float = 0.05, horizon_days: int = 1) -> float:
    """Normal-distribution VaR. Included as a baseline to compare against."""
    from scipy.stats import norm
    mu, sigma = r.mean() * horizon_days, r.std(ddof=1) * np.sqrt(horizon_days)
    return float(-(mu + sigma * norm.ppf(alpha)))


def parametric_es(r: pd.Series, alpha: float = 0.05, horizon_days: int = 1) -> float:
    """Normal-distribution expected shortfall: sigma * pdf(z) / alpha - mu."""
    from scipy.stats import norm
    mu, sigma = r.mean() * horizon_days, r.std(ddof=1) * np.sqrt(horizon_days)
    return float(sigma * norm.pdf(norm.ppf(alpha)) / alpha - mu)


def simulate_portfolio_returns(returns: pd.DataFrame, weights: pd.Series,
                               n_sims: int = 10_000, horizon_days: int = 1,
                               dist: str = "normal", df: int = 5,
                               seed: int | None = 42, block_length: float = 5.0) -> np.ndarray:
    """Monte Carlo portfolio returns over `horizon_days`, one per scenario.

    - Asset **log** returns are drawn from a multivariate normal or Student-t
      with the historical mean and covariance of log returns. Converting back
      with exp(x) - 1 means no asset can lose more than 100%.
    - The portfolio is held at constant weights (rebalanced daily), the same
      assumption used for historical VaR, so the two are directly comparable.
    - dist="t" scales a multivariate t to the same covariance; it has fatter
      tails than the normal and is closer to real markets.
    - dist="bootstrap" resamples whole days of real history in blocks (no
      distribution assumed at all); see `bootstrap_portfolio_returns`.
    """
    if dist == "bootstrap":
        return bootstrap_portfolio_returns(returns, weights, n_sims, horizon_days,
                                           block_length=block_length, seed=seed)
    if dist not in ("normal", "t"):
        raise ValueError("dist must be 'normal', 't' or 'bootstrap'")
    if dist == "t" and df <= 2:
        raise ValueError("Student-t needs df > 2 for a finite variance")
    rng = np.random.default_rng(seed)
    w = weights.reindex(returns.columns).fillna(0.0).to_numpy()
    log_r = np.log1p(returns)
    mu = log_r.mean().to_numpy()
    cov = log_r.cov().to_numpy()
    n_assets = len(mu)
    chol = np.linalg.cholesky(cov + 1e-12 * np.eye(n_assets))

    z = rng.standard_normal((n_sims, horizon_days, n_assets))
    if dist == "t":
        chi = rng.chisquare(df, size=(n_sims, horizon_days, 1))
        z = z / np.sqrt(chi / df) * np.sqrt((df - 2) / df)

    asset_simple = np.expm1(mu + z @ chol.T)      # (sims, days, assets), each >= -1
    port_daily = asset_simple @ w                  # constant weights each day
    return np.prod(1 + port_daily, axis=1) - 1


def stationary_bootstrap_indices(n_obs: int, n_sims: int, horizon: int, block_length: float,
                                 rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap.

    Each path starts at a random day and walks forward through history; at
    every step it jumps to a new random day with probability 1/block_length.
    Blocks of consecutive days keep short-term dependence such as volatility
    clustering, which independent resampling destroys.
    """
    idx = np.empty((n_sims, horizon), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n_obs, n_sims)
    jump = rng.random((n_sims, horizon)) < 1 / block_length
    fresh = rng.integers(0, n_obs, (n_sims, horizon))
    for t in range(1, horizon):
        idx[:, t] = np.where(jump[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n_obs)
    return idx


def bootstrap_portfolio_returns(returns: pd.DataFrame, weights: pd.Series, n_sims: int = 10_000,
                                horizon_days: int = 1, block_length: float = 5.0,
                                seed: int | None = 42) -> np.ndarray:
    """Simulated horizon returns built from blocks of real historical days.
    Every asset is resampled on the same days, so cross-asset correlation and
    fat tails come straight from the data. Constant weights, like the others."""
    rng = np.random.default_rng(seed)
    w = weights.reindex(returns.columns).fillna(0.0).to_numpy()
    port_daily = returns.to_numpy() @ w
    idx = stationary_bootstrap_indices(len(port_daily), n_sims, horizon_days, block_length, rng)
    return np.prod(1 + port_daily[idx], axis=1) - 1


def quantile_confidence_interval(sims: np.ndarray, alpha: float, level: float = 0.95,
                                 n_batches: int = 20) -> tuple[float, float]:
    """Simulation-noise confidence interval for a Monte Carlo VaR estimate,
    using the batch-means method: split the scenarios into batches, estimate
    VaR in each, and use the spread of those estimates."""
    from scipy.stats import t as student_t
    batches = np.array_split(sims, n_batches)
    est = np.array([-np.quantile(b, alpha) for b in batches])
    centre = -np.quantile(sims, alpha)
    half = student_t.ppf(0.5 + level / 2, n_batches - 1) * est.std(ddof=1) / np.sqrt(n_batches)
    return float(centre - half), float(centre + half)


def monte_carlo_var(returns: pd.DataFrame, weights: pd.Series, alpha: float = 0.05,
                    **kwargs) -> tuple[float, float, np.ndarray]:
    """Returns (VaR, ES, simulated portfolio returns)."""
    sims = simulate_portfolio_returns(returns, weights, **kwargs)
    cutoff = np.quantile(sims, alpha)
    return float(-cutoff), float(-sims[sims <= cutoff].mean()), sims


# ----------------------------------------------------------- risk contribution

def risk_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.DataFrame:
    """Euler decomposition of portfolio volatility.

    marginal_i     = (Cov w)_i / sigma_p      -> how much vol rises per unit of w_i
    contribution_i = w_i * marginal_i         -> sums exactly to sigma_p
    pct_i          = contribution_i / sigma_p -> sums to 100%
    """
    w = weights.reindex(cov.index).fillna(0.0)
    c = cov.to_numpy()
    sigma = float(np.sqrt(w.to_numpy() @ c @ w.to_numpy()))
    marginal = (c @ w.to_numpy()) / sigma
    contrib = w.to_numpy() * marginal
    return pd.DataFrame({
        "weight": w.to_numpy(),
        "marginal_vol": marginal,
        "vol_contribution": contrib,
        "pct_of_risk": contrib / sigma,
    }, index=cov.index)


# ---------------------------------------------------------------- full report

def risk_report(prices: pd.DataFrame, weights: pd.Series, benchmark: pd.Series,
                portfolio_value: float = 100_000, alpha: float = 0.05,
                horizon_days: int = 1, n_sims: int = 10_000,
                mc_dist: str = "t") -> dict:
    """Compute every dashboard metric in one place."""
    weights = normalize_weights(weights)
    rets = to_returns(prices[weights.index])
    bench_r = benchmark.sort_index().pct_change(fill_method=None).reindex(rets.index)
    port_r = portfolio_returns(rets, weights)
    cov_annual = rets.cov() * TRADING_DAYS
    corr = correlation(rets)

    hvar = historical_var(port_r, alpha, horizon_days)
    hes = historical_es(port_r, alpha, horizon_days)
    pvar = parametric_var(port_r, alpha, horizon_days)
    pes = parametric_es(port_r, alpha, horizon_days)
    mvar, mes, sims = monte_carlo_var(rets, weights, alpha, n_sims=n_sims,
                                      horizon_days=horizon_days, dist=mc_dist)
    mc_ci = quantile_confidence_interval(sims, alpha)
    dd = max_drawdown(port_r)
    asset_betas = pd.Series({t: beta(rets[t], bench_r) for t in rets.columns})

    return {
        "returns": rets,
        "portfolio_returns": port_r,
        "benchmark_returns": bench_r,
        "ann_return": annualized_return(port_r),
        "ann_vol": float(annualized_vol(port_r)),
        "asset_vols": annualized_vol(rets),
        "sharpe": sharpe_ratio(port_r),
        "beta": beta(port_r, bench_r),
        "asset_betas": asset_betas,
        "corr": corr,
        "avg_corr": average_pairwise_correlation(corr),
        "diversification_ratio": diversification_ratio(weights, cov_annual),
        "drawdown": dd,
        "drawdown_series": drawdown_series(port_r),
        "hist_var": hvar, "hist_es": hes,
        "param_var": pvar, "param_es": pes,
        "mc_var": mvar, "mc_es": mes, "mc_sims": sims, "mc_var_ci": mc_ci,
        "var_dollars": {k: v * portfolio_value for k, v in
                        {"Historical": hvar, "Parametric (normal)": pvar,
                         f"Monte Carlo ({mc_dist})": mvar}.items()},
        "risk_contrib": risk_contributions(weights, cov_annual),
        "cov_annual": cov_annual,
    }


# ------------------------------------------------- performance vs benchmark

def sortino_ratio(r: pd.Series, risk_free: float = 0.0) -> float:
    """Like Sharpe, but divides by downside deviation (returns below the
    risk-free rate only), so upside volatility is not penalised."""
    excess = r - daily_rate(risk_free)
    downside_dev = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    return float(excess.mean() / downside_dev * np.sqrt(TRADING_DAYS)) if downside_dev > 0 else np.nan


def calmar_ratio(r: pd.Series) -> float:
    """Annual return divided by the size of the max drawdown."""
    mdd = max_drawdown(r).max_drawdown
    return annualized_return(r) / abs(mdd) if mdd < 0 else np.nan


def tracking_error(r: pd.Series, bench: pd.Series) -> float:
    active = (r - bench).dropna()
    return float(active.std(ddof=1) * np.sqrt(TRADING_DAYS))


def information_ratio(r: pd.Series, bench: pd.Series) -> float:
    df = pd.concat([r, bench], axis=1).dropna()
    te = tracking_error(df.iloc[:, 0], df.iloc[:, 1])
    excess = annualized_return(df.iloc[:, 0]) - annualized_return(df.iloc[:, 1])
    return excess / te if te > 0 else np.nan


def performance_table(port: pd.Series, bench: pd.Series, risk_free: float = 0.0,
                      names: tuple[str, str] = ("Portfolio", "Benchmark")) -> pd.DataFrame:
    """Side-by-side performance and risk statistics."""
    df = pd.concat([port, bench], axis=1).dropna()
    p, b = df.iloc[:, 0], df.iloc[:, 1]

    def stats(x, is_port):
        return {
            "Annual return": annualized_return(x),
            "Volatility": float(annualized_vol(x)),
            "Sharpe ratio": sharpe_ratio(x, risk_free),
            "Sortino ratio": sortino_ratio(x, risk_free),
            "Max drawdown": max_drawdown(x).max_drawdown,
            "Calmar ratio": calmar_ratio(x),
            "Beta": beta(x, b),
            "Correlation to benchmark": float(x.corr(b)),
            "Tracking error": tracking_error(x, b) if is_port else 0.0,
            "Information ratio": information_ratio(x, b) if is_port else np.nan,
            "Best day": float(x.max()),
            "Worst day": float(x.min()),
            "% positive days": float((x > 0).mean()),
        }
    return pd.DataFrame({names[0]: stats(p, True), names[1]: stats(b, False)})


def rolling_beta(r: pd.Series, bench: pd.Series, window: int = 126) -> pd.Series:
    df = pd.concat([r, bench], axis=1).dropna()
    cov = df.iloc[:, 0].rolling(window).cov(df.iloc[:, 1])
    var = df.iloc[:, 1].rolling(window).var()
    return (cov / var).dropna()


# --------------------------------------------------------- VaR backtesting

def kupiec_pof(n_obs: int, n_exceptions: int, alpha: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures test.

    H0: the true exception rate equals alpha. Returns (LR statistic, p-value).
    A small p-value (< 0.05) means the VaR model is miscalibrated.
    """
    from scipy.stats import chi2
    x, n, p = n_exceptions, n_obs, alpha
    if n == 0:
        return np.nan, np.nan
    phat = x / n

    def ll(prob):
        # log-likelihood of x exceptions in n trials, handling the 0/1 edge cases
        a = (n - x) * np.log(1 - prob) if x < n else 0.0
        b = x * np.log(prob) if x > 0 else 0.0
        return a + b

    lr = -2 * (ll(p) - ll(phat)) if 0 < phat < 1 else -2 * (ll(p) - 0.0)
    return float(lr), float(1 - chi2.cdf(lr, df=1))


def christoffersen_independence(exceptions: pd.Series) -> tuple[float, float]:
    """Christoffersen (1998) independence test.

    Checks whether a breach today makes a breach tomorrow more likely (breach
    clustering), which Kupiec cannot see. H0: breaches are independent.
    Returns (LR statistic, p-value), chi-square with 1 degree of freedom.
    """
    from scipy.stats import chi2
    e = np.asarray(exceptions, dtype=int)
    if len(e) < 2:
        return np.nan, np.nan
    prev, curr = e[:-1], e[1:]
    n00 = int(((prev == 0) & (curr == 0)).sum())
    n01 = int(((prev == 0) & (curr == 1)).sum())
    n10 = int(((prev == 1) & (curr == 0)).sum())
    n11 = int(((prev == 1) & (curr == 1)).sum())
    pi0 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi1 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    def xlogy(x, y):
        return x * np.log(y) if x > 0 else 0.0

    ll_null = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_alt = xlogy(n00, 1 - pi0) + xlogy(n01, pi0) + xlogy(n10, 1 - pi1) + xlogy(n11, pi1)
    lr = max(-2 * (ll_null - ll_alt), 0.0)
    return float(lr), float(1 - chi2.cdf(lr, df=1))


def rolling_var_forecasts(r: pd.Series, alpha: float = 0.05, window: int = 250,
                          t_df: int = 5, ewma_lambda: float = 0.94) -> pd.DataFrame:
    """One-day-ahead VaR forecasts (positive = loss) from several models.

    Every forecast for day t uses only returns up to day t-1.
      Historical       empirical quantile of the last `window` days
      Normal           rolling mean and std, normal quantile
      Student-t        rolling mean and std, t quantile scaled to unit variance
                       (the distribution used by the Monte Carlo engine,
                       evaluated in closed form so there is no simulation noise)
      EWMA (RiskMetrics) exponentially weighted variance, lambda = 0.94, normal
    """
    from scipy.stats import norm
    from scipy.stats import t as student_t
    mean = r.rolling(window).mean()
    sd = r.rolling(window).std(ddof=1)
    t_q = student_t.ppf(alpha, t_df) * np.sqrt((t_df - 2) / t_df)
    ewma_var = (r ** 2).ewm(alpha=1 - ewma_lambda, adjust=False).mean()
    out = pd.DataFrame({
        "Historical": -r.rolling(window).quantile(alpha),
        "Normal": -(mean + sd * norm.ppf(alpha)),
        "Student-t": -(mean + sd * t_q),
        "EWMA": -(np.sqrt(ewma_var) * norm.ppf(alpha)),
    })
    out.loc[out.index[:window], "EWMA"] = np.nan   # same burn-in for every model
    return out.shift(1).dropna()


def _verdict(n: int, x: int, alpha: float, p_uc: float, p_ind: float, p_cc: float) -> str:
    if n < 100:
        return "Not enough data"
    if p_uc < 0.05:
        return "Underestimates risk" if x > alpha * n else \
               "Overestimates risk"
    if p_ind < 0.05:
        return "Breaches cluster"
    if p_cc < 0.05:
        return "Borderline: fails joint test"
    return "Passes all tests"


def var_backtest(r: pd.Series, alpha: float = 0.05, window: int = 250) -> dict:
    """Backtest every VaR model in `rolling_var_forecasts` against what
    actually happened. Returns a summary table plus the series for charts."""
    from scipy.stats import chi2
    forecasts = rolling_var_forecasts(r, alpha, window)
    actual = r.reindex(forecasts.index)
    rows, exceptions = {}, {}
    for model in forecasts.columns:
        exc = actual < -forecasts[model]
        n, x = len(exc), int(exc.sum())
        lr_uc, p_uc = kupiec_pof(n, x, alpha)
        lr_ind, p_ind = christoffersen_independence(exc)
        lr_cc = lr_uc + lr_ind
        p_cc = float(1 - chi2.cdf(lr_cc, df=2))
        rows[model] = {
            "Breaches": x, "Expected": alpha * n, "Breach rate": x / n if n else np.nan,
            "Kupiec p-value": p_uc, "Independence p-value": p_ind,
            "Conditional coverage p-value": p_cc,
            "Verdict": _verdict(n, x, alpha, p_uc, p_ind, p_cc),
        }
        exceptions[model] = exc
    table = pd.DataFrame(rows).T
    hist = rows["Historical"]
    return {
        "table": table, "forecasts": forecasts, "actual": actual,
        "exceptions": pd.DataFrame(exceptions), "n_obs": len(actual),
        # convenience fields for the historical model (used by insights / summary)
        "var": forecasts["Historical"], "n_exceptions": hist["Breaches"],
        "expected": hist["Expected"], "exception_rate": hist["Breach rate"],
        "kupiec_pvalue": hist["Kupiec p-value"], "verdict": hist["Verdict"],
    }


# ------------------------------------------------------- factor risk model

def factor_risk_decomposition(asset_returns: pd.DataFrame, factor_returns: pd.DataFrame,
                              weights: pd.Series) -> dict:
    """Split portfolio variance into factor (systematic) and specific parts.

    Each asset is regressed on the factors (OLS with intercept):
        r_i = a_i + B_i . f + e_i
    Model covariance  Sigma = B Sigma_f B' + D,   D = diag(var(e_i)).
    Portfolio exposure b = B'w. Contributions (Euler, they sum to the total):
        factor k: b_k (Sigma_f b)_k        specific: sum_i w_i^2 D_ii
    """
    df = pd.concat([asset_returns, factor_returns], axis=1, join="inner").dropna()
    a_cols, f_cols = list(asset_returns.columns), list(factor_returns.columns)
    X = np.column_stack([np.ones(len(df)), df[f_cols].to_numpy()])
    Y = df[a_cols].to_numpy()
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    B = coef[1:].T                                    # assets x factors
    resid = Y - X @ coef
    D = resid.var(axis=0, ddof=X.shape[1])
    sigma_f = np.cov(df[f_cols].to_numpy(), rowvar=False, ddof=1).reshape(len(f_cols), len(f_cols))
    w = weights.reindex(a_cols).fillna(0.0).to_numpy()
    b = B.T @ w
    contrib_f = b * (sigma_f @ b)
    specific = float(np.sum(w ** 2 * D))
    total = float(contrib_f.sum() + specific)
    contrib = pd.Series(np.r_[contrib_f, specific], index=f_cols + ["Specific (stock-level)"])
    r2 = 1 - resid.var(axis=0) / Y.var(axis=0)
    return {
        "exposures": pd.Series(b, index=f_cols),
        "betas": pd.DataFrame(B, index=a_cols, columns=f_cols).assign(r_squared=r2),
        "variance_contrib": contrib * TRADING_DAYS,
        "pct_of_variance": contrib / total,
        "model_vol": float(np.sqrt(total * TRADING_DAYS)),
        "sample_vol": float((df[a_cols] @ w).std(ddof=1) * np.sqrt(TRADING_DAYS)),
    }
