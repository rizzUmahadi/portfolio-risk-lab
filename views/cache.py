"""Cached wrappers around the expensive calculations.

Streamlit re-runs the whole script on every widget change; caching keeps the
app responsive. Arguments must be hashable (DataFrames and Series are fine).
"""

from __future__ import annotations

import streamlit as st

from riskkit import optimize as opt
from riskkit import risk, stress
from riskkit.data import RATES_TICKER, get_prices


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


@st.cache_data(show_spinner="Optimizing...", max_entries=32)
def cached_optimize(rets, method, target_vol, min_w, max_w, caps, sectors_t, shrink, mu_method, rf):
    cons = opt.Constraints(min_weight=min_w, max_weight=max_w, sector_caps=dict(caps),
                           sectors=dict(sectors_t))
    mu, cov = opt.estimate_inputs(rets, shrinkage=shrink, mu_method=mu_method)
    if method == "Max Sharpe":
        w = opt.max_sharpe(mu, cov, cons, rf=rf)
    elif method == "Minimum variance":
        w = opt.min_variance(cov, cons)
    elif method == "Target volatility":
        w = opt.max_return_for_vol(mu, cov, target_vol, cons)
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
