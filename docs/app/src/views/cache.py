"""Cached wrappers around the expensive calculations.

Streamlit re-runs the whole script on every widget change; caching keeps the
app responsive. Arguments must be hashable (DataFrames and Series are fine).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from riskkit import liquidity, risk, stress
from riskkit import optimize as opt
from riskkit.data import RATES_TICKER, get_prices, get_volumes


@st.cache_data(ttl=12 * 3600, show_spinner="Downloading prices...")
def load_prices(tickers: tuple[str, ...], start: str, source: str):
    return get_prices(list(tickers), start, None, source)


@st.cache_data(show_spinner="Calculating risk...", max_entries=32)
def cached_report(asset_prices, weights, bench, value, alpha, horizon, n_sims, dist):
    return risk.risk_report(asset_prices, weights, bench, value, alpha=alpha,
                            horizon_days=horizon, n_sims=n_sims, mc_dist=dist)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_var_backtest(port_r, alpha):
    return risk.var_backtest(port_r, alpha)


@st.cache_data(ttl=12 * 3600, show_spinner="Downloading volumes...")
def load_volumes(tickers: tuple[str, ...], start: str, prices, source: str):
    return get_volumes(list(tickers), start, prices, source)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_liquidity(weights, value, prices, volumes, participation):
    return liquidity.liquidity_profile(weights, value, prices, volumes, participation)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_factor_risk(asset_returns, factor_returns, weights):
    return risk.factor_risk_decomposition(asset_returns, factor_returns, weights)


OBJECTIVES = ["Max Sharpe", "Minimum variance", "Target volatility", "Risk parity",
              "Hierarchical risk parity", "Minimum CVaR", "Black-Litterman"]


@st.cache_data(show_spinner="Optimizing...", max_entries=32)
def cached_optimize(rets, method, target_vol, min_w, max_w, caps, sectors_t, shrink, mu_method, rf,
                    cov_method="sample", max_turnover=None, prev=(), views=(), risk_aversion=2.5,
                    cvar_alpha=0.05):
    """Returns (weights, frontier, mu, cov). For Black-Litterman, mu is the posterior.
    prev: current weights as ((ticker, w), ...), used by the turnover limit and as the
    Black-Litterman reference portfolio. views: ((asset, versus, value, confidence), ...)."""
    cons = opt.Constraints(min_weight=min_w, max_weight=max_w, sector_caps=dict(caps),
                           sectors=dict(sectors_t), max_turnover=max_turnover,
                           prev_weights=dict(prev) if max_turnover is not None else {})
    mu, cov = opt.estimate_inputs(rets, shrinkage=shrink, mu_method=mu_method, cov_method=cov_method)
    if method == "Black-Litterman":
        ref = pd.Series(dict(prev)).reindex(cov.index).fillna(0.0)
        pi = opt.implied_returns(cov, ref / ref.sum(), risk_aversion, rf)
        mu = opt.black_litterman(cov, pi, [opt.View(a, v, c, vs or None) for a, vs, v, c in views])
    if method in ("Max Sharpe", "Black-Litterman"):
        w = opt.max_sharpe(mu, cov, cons, rf=rf)
    elif method == "Minimum variance":
        w = opt.min_variance(cov, cons)
    elif method == "Target volatility":
        w = opt.max_return_for_vol(mu, cov, target_vol, cons)
    elif method == "Hierarchical risk parity":
        w = opt.hierarchical_risk_parity(rets, cov, cons=cons)
    elif method == "Minimum CVaR":
        w = opt.min_cvar(rets, cvar_alpha, cons)
    else:
        w = opt.risk_parity(cov, cons=cons)
    return w, opt.efficient_frontier(mu, cov, cons, n_points=25), mu, cov


@st.cache_data(show_spinner="Replaying crises...", max_entries=32)
def cached_stress(prices_all, weights, value, betas, benchmark):
    hist = stress.run_all_historical(prices_all, weights, value, betas,
                                     prices_all[benchmark], prices_all[RATES_TICKER])
    details = {sc.name: stress.historical_stress(prices_all, weights, sc, value, betas,
                                                 prices_all[benchmark], prices_all[RATES_TICKER])
               for sc in stress.HISTORICAL_SCENARIOS}
    return hist, details
