"""Turn sidebar settings into validated data and core results shared by all tabs."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from riskkit import risk
from riskkit.data import RATES_TICKER, clean_prices, coverage_report, sector_of
from views.cache import cached_report, cached_var_backtest, load_prices
from views.sidebar import Settings

HISTORY_START = "2006-01-01"   # far enough back for the 2008 stress scenario
MIN_DAYS = 60


@dataclass
class Context:
    weights: pd.Series
    sectors: dict[str, str]
    tickers: list[str]
    benchmark: str
    rf: float
    portfolio_value: float
    lookback_years: int
    confidence: float
    alpha: float
    horizon: int
    hz: str
    n_sims: int
    mc_dist: str
    used: str
    prices_all: pd.DataFrame
    prices: pd.DataFrame
    asset_prices: pd.DataFrame
    start_risk: pd.Timestamp
    coverage: pd.DataFrame
    rep: dict
    var_bt: dict
    perf: pd.DataFrame


def parse_holdings(holdings: pd.DataFrame) -> tuple[pd.Series, dict[str, str]]:
    """Clean the user's holdings table: upper-case tickers, merge duplicates,
    drop zero weights, rescale to 100%."""
    h = holdings.dropna(subset=["Ticker"]).copy()
    h["Ticker"] = h["Ticker"].astype(str).str.upper().str.strip()
    h["Weight %"] = pd.to_numeric(h["Weight %"], errors="coerce").fillna(0)
    if (h["Weight %"] < 0).any():
        raise ValueError("Weights can't be negative. This tool models long-only portfolios.")
    h = h[(h["Ticker"] != "") & (h["Weight %"] > 0)]
    h = h.groupby("Ticker", as_index=False).agg({"Weight %": "sum", "Sector": "first"})
    if h.empty:
        raise ValueError("Add at least one holding with a positive weight in the sidebar.")
    weights = pd.Series(h["Weight %"].to_numpy(dtype=float), index=h["Ticker"], name="weight")
    sectors = {t: (s if isinstance(s, str) and s.strip() else sector_of(t))
               for t, s in zip(h["Ticker"], h["Sector"], strict=True)}
    return weights / weights.sum(), sectors


def build(s: Settings) -> Context:
    """Validate inputs, load prices and compute the shared results.
    Shows an error and stops the app run if the inputs can't be used."""
    try:
        weights, sectors = parse_holdings(s.holdings)
    except ValueError as e:
        st.warning(str(e))
        st.stop()
    tickers = list(weights.index)
    benchmark = s.benchmark

    all_tickers = tuple(sorted(set(tickers) | {benchmark, RATES_TICKER}))
    raw, used = load_prices(all_tickers, HISTORY_START, s.source)
    prices_all = clean_prices(raw)

    missing = [t for t in tickers + [benchmark] if t not in prices_all or prices_all[t].dropna().empty]
    if missing:
        st.error(f"No price data for **{', '.join(missing)}**. Check the symbol on finance.yahoo.com "
                 "(e.g. class B shares use a dash: BRK-B).")
        st.stop()

    start_risk = pd.Timestamp.today().normalize() - pd.DateOffset(years=s.lookback_years)
    prices = prices_all.loc[prices_all.index >= start_risk]
    asset_prices = prices[tickers].dropna()
    if len(asset_prices) < MIN_DAYS:
        st.error("Not enough overlapping price history for these holdings. Try fewer years or other tickers.")
        st.stop()

    alpha = 1 - s.confidence
    rep = cached_report(asset_prices, weights, prices[benchmark], s.portfolio_value,
                        alpha, s.horizon, s.n_sims, s.mc_dist)
    var_bt = cached_var_backtest(rep["portfolio_returns"], alpha)
    perf = risk.performance_table(rep["portfolio_returns"], rep["benchmark_returns"], s.rf,
                                  ("Portfolio", benchmark))
    return Context(
        weights=weights, sectors=sectors, tickers=tickers, benchmark=benchmark, rf=s.rf,
        portfolio_value=s.portfolio_value, lookback_years=s.lookback_years, confidence=s.confidence,
        alpha=alpha, horizon=s.horizon, hz="1-day" if s.horizon == 1 else f"{s.horizon}-day",
        n_sims=s.n_sims, mc_dist=s.mc_dist, used=used, prices_all=prices_all, prices=prices,
        asset_prices=asset_prices, start_risk=start_risk,
        coverage=coverage_report(prices_all, tickers, start_risk),
        rep=rep, var_bt=var_bt, perf=perf)
