"""Portfolio Risk Lab: Streamlit entry point.

Run with:  streamlit run app.py

The maths lives in `riskkit/` (no Streamlit imports, fully unit tested).
Each tab is a module in `views/`; this file only wires them together.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from ui import inject_css, usd
from views import forecast_tab, optimizer_tab, research_tab, risk_tab, sidebar, stress_tab
from views.context import build
from views.export import build_report

st.set_page_config(page_title="Portfolio Risk Lab", page_icon="📉", layout="wide",
                   menu_items={"About": "Portfolio risk analytics, optimization and stress testing."})
inject_css()

settings = sidebar.render()
ctx = build(settings)

# ------------------------------------------------------------------ header
head_l, head_r = st.columns([4, 1], vertical_alignment="bottom")
with head_l:
    st.title("Portfolio Risk Lab")
    st.markdown('<div class="subtitle">Risk analytics, optimization and stress testing for a '
                'multi-asset portfolio.</div>', unsafe_allow_html=True)
    pill = ('<span class="pill live">● Live market data</span>' if ctx.used == "live"
            else '<span class="pill sample">● Synthetic sample data</span>')
    st.markdown(
        f'{pill}<span class="pill">{len(ctx.tickers)} holdings</span>'
        f'<span class="pill">{usd(ctx.portfolio_value)}</span>'
        f'<span class="pill">{ctx.asset_prices.index[0]:%d %b %Y} – {ctx.asset_prices.index[-1]:%d %b %Y}</span>'
        f'<span class="pill">Benchmark {ctx.benchmark}</span>', unsafe_allow_html=True)
download_slot = head_r.empty()

if ctx.used == "sample" and sidebar.WEB_DEMO:
    st.info("This copy runs entirely **in your browser** on **synthetic prices**, so it works offline and "
            "needs no server. Every calculation is the real code. For live Yahoo Finance prices, run it "
            "locally: [github.com/rizzUmahadi/portfolio-risk-lab]"
            "(https://github.com/rizzUmahadi/portfolio-risk-lab).", icon="ℹ️")
elif ctx.used == "sample":
    st.info("These are **synthetic prices**, not real ones. They show how the method works. "
            "Choose Yahoo Finance under *Data source* when you're online.", icon="ℹ️")

# Explain a shortened sample instead of hiding it (complete-case analysis).
requested_days = len(ctx.prices)
if len(ctx.asset_prices) < 0.9 * requested_days:
    limiting = ctx.coverage["First price"].astype("datetime64[ns]").idxmax()
    st.warning(
        f"Risk is measured on **{len(ctx.asset_prices):,} days** instead of the {requested_days:,} requested, "
        f"because **{limiting}** only has prices from {ctx.coverage.loc[limiting, 'First price']:%b %Y}. "
        "Every statistic uses the same days so they stay consistent. Remove that holding or shorten "
        "the history window to compare like with like.", icon="⚠️")

# The Ask tab calls the Claude API with a secret key, so the in-browser build
# (docs/app, RISKKIT_WEB=1) leaves it out: a browser can't keep a key secret.
# The Live tab needs network access from Python, so it is left out there too.
labels = [":material/monitoring: Risk dashboard", ":material/tune: Optimizer & rebalancer",
          ":material/thunderstorm: Stress tests", ":material/insights: Forecasts & regimes",
          ":material/science: Research"]
if not sidebar.WEB_DEMO:
    labels += [":material/bolt: Live", ":material/forum: Ask the Lab"]
tabs = st.tabs([*labels, ":material/menu_book: Methodology"])
tab_risk, tab_opt, tab_stress, tab_fc, tab_res, tab_about = *tabs[:5], tabs[-1]
with tab_risk:
    risk_out = risk_tab.render(ctx)
with tab_opt:
    opt_out = optimizer_tab.render(ctx)
with tab_stress:
    stress_out = stress_tab.render(ctx)
with tab_fc:
    fc_out = forecast_tab.render(ctx)
with tab_res:
    research_tab.render()
if not sidebar.WEB_DEMO:
    from views import ask_tab, live_tab  # imported here so the web build never loads them
    with tabs[5]:
        live_tab.render(ctx)
    with tabs[6]:
        ask_tab.render(ctx)
with tab_about:
    st.markdown((Path(__file__).parent / "docs" / "METHOD.md").read_text(encoding="utf-8"))

download_slot.download_button(
    "Download Excel report", build_report(ctx, risk_out, opt_out, stress_out, fc_out),
    file_name=f"portfolio_risk_report_{pd.Timestamp.today():%Y%m%d}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    icon=":material/download:", width="stretch")
