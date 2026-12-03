"""Excel report assembled from every tab's results."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from riskkit.report import to_excel
from views.context import Context


def build_report(ctx: Context, risk_out: dict, opt_out: dict, stress_out: dict,
                 fc_out: dict | None = None) -> bytes:
    fc_out = fc_out or {}
    rep, pv = ctx.rep, ctx.portfolio_value
    lo, hi = rep["mc_var_ci"]
    summary = pd.Series({
        "Data source": "Yahoo Finance" if ctx.used == "live" else "Synthetic sample",
        "Period": f"{ctx.asset_prices.index[0]:%Y-%m-%d} to {ctx.asset_prices.index[-1]:%Y-%m-%d}",
        "Portfolio value": pv, "Benchmark": ctx.benchmark, "Risk-free rate": ctx.rf,
        "Annual volatility": rep["ann_vol"], "Beta": rep["beta"],
        "Max drawdown": rep["drawdown"].max_drawdown,
        f"Historical VaR {ctx.confidence:.0%} {ctx.hz} ($)": rep["hist_var"] * pv,
        f"Monte Carlo VaR {ctx.confidence:.0%} {ctx.hz} ($)": rep["mc_var"] * pv,
        "Monte Carlo VaR 95% CI low ($)": lo * pv, "Monte Carlo VaR 95% CI high ($)": hi * pv,
        "Expected shortfall ($)": rep["hist_es"] * pv,
    }, name="value")
    sheets = {
        "Summary": summary, "Performance": ctx.perf, "Holdings": risk_out.get("per"),
        "Data coverage": ctx.coverage, "Correlation": rep["corr"], "VaR methods": risk_out.get("var_tbl"),
        "VaR backtest": ctx.var_bt["table"], "Optimizer": opt_out.get("comp"),
        "Rebalance trades": opt_out.get("trades"), "Stress - historical": stress_out.get("hist"),
        "Factor risk": risk_out.get("factor"), "Liquidity": risk_out.get("liquidity"),
        "Stress - custom": stress_out.get("custom"), "Factor betas": stress_out.get("betas"),
        "Vol forecast next day": fc_out.get("next_day"),
        "Vol forecast evaluation": fc_out.get("forecast_eval"), "Regimes": fc_out.get("regimes"),
        "Daily returns": pd.DataFrame({"Portfolio": rep["portfolio_returns"],
                                       ctx.benchmark: rep["benchmark_returns"]}),
    }
    if "bt_table" in st.session_state and st.session_state.get("bt_key") == opt_out.get("bt_key"):
        sheets["Backtest"] = st.session_state["bt_table"]
    return to_excel(sheets)
