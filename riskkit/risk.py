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
    """Simple daily returns, dropping dates where any asset is missing."""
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


def sharpe_ratio(r: pd.Series, risk_free: float = 0.0) -> float:
    vol = annualized_vol(r)
    return (annualized_return(r) - risk_free) / vol if vol > 0 else np.nan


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
                               seed: int | None = 42) -> np.ndarray:
    """Monte Carlo: draw daily asset returns with the historical mean and
    covariance, compound them over the horizon, and return simulated portfolio
    returns (one per scenario).

    dist="t" uses a multivariate Student-t with the same covariance, which gives
    fatter tails than the normal and is closer to real markets.
    """
    rng = np.random.default_rng(seed)
    w = weights.reindex(returns.columns).fillna(0.0).to_numpy()
    mu = returns.mean().to_numpy()
    cov = returns.cov().to_numpy()
    n_assets = len(mu)
    chol = np.linalg.cholesky(cov + 1e-12 * np.eye(n_assets))

    z = rng.standard_normal((n_sims, horizon_days, n_assets))
    if dist == "t":
        if df <= 2:
            raise ValueError("Student-t needs df > 2 for a finite variance")
        chi = rng.chisquare(df, size=(n_sims, horizon_days, 1))
        z = z / np.sqrt(chi / df) * np.sqrt((df - 2) / df)
    elif dist != "normal":
        raise ValueError("dist must be 'normal' or 't'")

    daily = mu + z @ chol.T                     # (sims, days, assets)
    asset_growth = np.prod(1 + daily, axis=1)   # buy-and-hold over the horizon
    return asset_growth @ w - 1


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
        "mc_var": mvar, "mc_es": mes, "mc_sims": sims,
        "var_dollars": {k: v * portfolio_value for k, v in
                        {"Historical": hvar, "Parametric (normal)": pvar,
                         f"Monte Carlo ({mc_dist})": mvar}.items()},
        "risk_contrib": risk_contributions(weights, cov_annual),
        "cov_annual": cov_annual,
    }


# ------------------------------------------------- performance vs benchmark

def sortino_ratio(r: pd.Series, risk_free: float = 0.0) -> float:
    """Like Sharpe, but only penalises downside volatility."""
    downside = np.minimum(r - risk_free / TRADING_DAYS, 0)
    dd = np.sqrt((downside ** 2).mean()) * np.sqrt(TRADING_DAYS)
    return (annualized_return(r) - risk_free) / dd if dd > 0 else np.nan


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


def var_backtest(r: pd.Series, alpha: float = 0.05, window: int = 250) -> dict:
    """Rolling 1-day historical VaR, re-estimated each day from the previous
    `window` days only, compared with the return that actually happened."""
    var = (-r.rolling(window).quantile(alpha)).shift(1).dropna()
    actual = r.reindex(var.index)
    exceptions = actual < -var
    n, x = len(var), int(exceptions.sum())
    lr, pval = kupiec_pof(n, x, alpha)
    return {
        "var": var, "actual": actual, "exceptions": exceptions,
        "n_obs": n, "n_exceptions": x, "expected": alpha * n,
        "exception_rate": x / n if n else np.nan,
        "kupiec_lr": lr, "kupiec_pvalue": pval,
        "verdict": ("Not enough data" if n < 100 else
                    "Model OK (exceptions consistent with the confidence level)" if pval >= 0.05 else
                    "Model underestimates risk (too many exceptions)" if x > alpha * n else
                    "Model overestimates risk (too few exceptions)"),
    }
