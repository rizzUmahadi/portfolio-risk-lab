"""Sidebar: portfolio input and global settings."""

from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from riskkit.data import sector_of

PRESETS = {
    "Apple / S&P 500 / Treasuries": {"AAPL": 40, "SPY": 30, "TLT": 30},
    "Diversified ETFs": {"SPY": 30, "EFA": 15, "EEM": 10, "IEF": 20, "TLT": 10, "GLD": 10, "VNQ": 5},
    "Tech heavy": {"AAPL": 15, "MSFT": 15, "NVDA": 15, "GOOGL": 10, "AMZN": 10, "SPY": 20, "TLT": 15},
    "Classic 60/40": {"SPY": 60, "AGG": 40},
}


# Set by the in-browser build (docs/app/), which runs on Pyodide with no network access.
WEB_DEMO = bool(os.environ.get("RISKKIT_WEB"))

MC_LABELS = {"t": "Student-t (fat tails)", "normal": "Normal", "bootstrap": "Block bootstrap (real days)"}


@dataclass(frozen=True)
class Settings:
    holdings: pd.DataFrame
    portfolio_value: float
    benchmark: str
    rf: float
    lookback_years: int
    confidence: float
    horizon: int
    n_sims: int
    mc_dist: str
    source: str


def render() -> Settings:
    with st.sidebar:
        st.markdown("### Portfolio")
        preset = st.selectbox("Start from a template", list(PRESETS))
        if st.session_state.get("_preset") != preset:
            st.session_state["_preset"] = preset
            st.session_state["holdings"] = pd.DataFrame(
                [{"Ticker": t, "Weight %": w, "Sector": sector_of(t)} for t, w in PRESETS[preset].items()])
        holdings = st.data_editor(
            st.session_state["holdings"], num_rows="dynamic", width="stretch", key=f"editor_{preset}",
            column_config={
                "Ticker": st.column_config.TextColumn(help="Yahoo Finance symbol, e.g. AAPL, SPY, BRK-B"),
                "Weight %": st.column_config.NumberColumn(min_value=0, max_value=100, step=1, format="%.1f"),
                "Sector": st.column_config.TextColumn(help="Used for sector caps in the optimizer"),
            })
        total_w = float(pd.to_numeric(holdings["Weight %"], errors="coerce").fillna(0).sum())
        if abs(total_w - 100) > 0.05:
            st.caption(f"⚠️ Weights add up to **{total_w:.1f}%**. They are rescaled to 100%.")
        else:
            st.caption("✓ Weights add up to 100%.")

        portfolio_value = st.number_input("Portfolio value ($)", 1_000, 100_000_000, 100_000, step=10_000,
                                          format="%d")
        c1, c2 = st.columns(2)
        benchmark = c1.text_input("Benchmark", "SPY", help="Market index ETF used for beta.").upper().strip()
        rf = c2.number_input("Risk-free rate %", 0.0, 10.0, 4.0, 0.25,
                             help="Annual T-bill yield, used in Sharpe and Sortino ratios.") / 100
        lookback_years = st.slider("History used for risk (years)", 1, 15, 5)

        with st.expander("VaR and simulation settings"):
            confidence = st.select_slider("Confidence level", [0.90, 0.95, 0.975, 0.99], value=0.95,
                                          format_func=lambda c: f"{c:.1%}")
            horizon = st.select_slider("Horizon (trading days)", [1, 5, 10, 21], value=1)
            n_sims = st.select_slider("Monte Carlo scenarios", [1_000, 5_000, 10_000, 50_000], value=10_000)
            mc_dist = st.radio("Simulated distribution", ["t", "normal", "bootstrap"],
                               format_func=lambda d: MC_LABELS[d],
                               help="Student-t and normal draw from a fitted distribution. Bootstrap "
                                    "resamples real past days in blocks, so it keeps fat tails, skew and "
                                    "volatility clustering without assuming any distribution.")

        if WEB_DEMO:
            # Browsers can't call Yahoo Finance directly (CORS), so the web build is sample-only.
            st.caption("Browser demo: prices are synthetic. Run the app locally for live "
                       "Yahoo Finance data.")
            source = "sample"
        else:
            with st.expander("Data source"):
                source_label = st.radio("Prices", ["Yahoo Finance (live)", "Sample data (offline)"],
                                        index=1 if os.environ.get("RISKKIT_OFFLINE") else 0)
                st.caption("Live prices are cached for 12 hours.")
            source = "auto" if source_label.startswith("Yahoo") else "sample"
    return Settings(holdings, float(portfolio_value), benchmark or "SPY", rf, lookback_years,
                    confidence, horizon, n_sims, mc_dist, source)
