"""Research tab: results of the pre-registered allocation study (research/)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import NEUTRAL, C, show, style_fig, text_table

RESULTS = Path(__file__).resolve().parents[1] / "research" / "results"


@st.cache_data(show_spinner=False)
def _load(folder: str, stamp: float):
    d = Path(folder)
    return {
        "meta": json.loads((d / "meta.json").read_text()),
        "summary": pd.read_csv(d / "summary.csv", index_col=0),
        "tests": pd.read_csv(d / "tests.csv"),
        "crises": pd.read_csv(d / "crises.csv", index_col=0),
        "equity": pd.read_csv(d / "equity.csv", index_col=0, parse_dates=True),
        "exposure": pd.read_csv(d / "exposure.csv", index_col=0, parse_dates=True),
    }


def render() -> None:
    live, sample = RESULTS / "live", RESULTS / "sample"
    folder = live if (live / "meta.json").exists() else sample
    if not (folder / "meta.json").exists():
        st.info("No study results yet. Run `python -m research.run --source live` to create them.")
        return
    res = _load(str(folder), (folder / "meta.json").stat().st_mtime)
    meta = res["meta"]
    st.subheader("Does dynamic risk forecasting reduce drawdowns after costs?")
    if meta["source"] != "live":
        st.warning("These results come from **synthetic data**. They show that the pipeline works and "
                   "nothing about real markets. Run `python -m research.run --source live` on a machine "
                   "with internet access to produce real results.", icon="⚠️")
    cfg = meta["config"]
    st.caption(f"Pre-registered plan: docs/RESEARCH.md. Test period {meta['test_period'][0]} to "
               f"{meta['test_period'][1]}, monthly rebalancing, {cfg['cost_bps']:.0f} bps per trade, "
               f"{cfg['lookback']}-day walk-forward training window. Universe: "
               f"{', '.join(cfg['universe'])} and cash. Generated {meta['generated'][:10]}.")

    s = res["summary"]
    main = s[~s.index.str.contains("control for")]
    view, colcfg = text_table(main, {
        "CAGR": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}", "Sortino": "{:.2f}",
        "Max drawdown": "{:.1%}", "Calmar": "{:.2f}", "ES 95% (1-day)": "{:.2%}", "Worst month": "{:.1%}",
        "Cost drag (CAGR)": "{:.2%}", "Avg turnover / rebalance": "{:.1%}", "Avg invested": "{:.0%}"})
    st.dataframe(view, width="stretch", column_config=colcfg)

    eq = res["equity"]
    pick = st.multiselect("Strategies on the chart", list(eq.columns),
                          default=[c for c in [cfg["baseline"], "Vol target (GARCH)", "HMM regime",
                                               "Equal weight (buy & hold)"] if c in eq.columns],
                          key="rs_pick")
    fig = go.Figure()
    for i, name in enumerate(pick):
        fig.add_scatter(x=eq.index, y=eq[name], name=name, line=dict(width=1.8, color=C[i % len(C)]),
                        hovertemplate="%{y:.2f}")
    fig.update_layout(yaxis_type="log", yaxis_title="Growth of $1 (log)")
    show(style_fig(fig, 400, title="Growth of $1 after costs"))

    st.markdown("##### Did the overlays help, beyond just holding more cash?")
    t = res["tests"].copy()
    which = st.segmented_control("Compare with", list(dict.fromkeys(t["Compared with"])),
                                 default="vs exposure-matched control", key="rs_cmp") \
        or "vs exposure-matched control"
    t = t[t["Compared with"] == which].drop(columns=["Compared with"])
    t["Difference"] = [f"{d:+.2f}" if st_ == "Sharpe" else f"{d:+.2%}" for d, st_ in zip(t["Difference"], t["Statistic"], strict=True)]
    t["95% CI"] = [f"{a:+.2f} to {b:+.2f}" if st_ == "Sharpe" else f"{a:+.2%} to {b:+.2%}"
                   for a, b, st_ in zip(t["95% CI low"], t["95% CI high"], t["Statistic"], strict=True)]
    t = t[["Strategy", "Statistic", "Difference", "95% CI", "p-value", "Holm p-value (Sharpe)"]]
    tv, tcfg = text_table(t.set_index(["Strategy", "Statistic"]), {"p-value": "{:.3f}",
                                                                     "Holm p-value (Sharpe)": "{:.3f}"})
    st.dataframe(tv, width="stretch", column_config=tcfg)
    st.caption("Paired stationary block bootstrap. For max drawdown a positive difference is better; for "
               "expected shortfall a negative one is. The exposure-matched control holds the base portfolio "
               "at the overlay's average invested share: beating it means the overlay cut risk at the right "
               "times, not just more often.")

    c1, c2 = st.columns(2)
    cr = res["crises"]
    cv, ccfg = text_table(cr, dict.fromkeys(cr.columns, "{:.1%}"))
    c1.markdown("##### Returns in crisis windows")
    c1.dataframe(cv, width="stretch", column_config=ccfg)
    ex = res["exposure"]
    fig = go.Figure()
    for i, name in enumerate(ex.columns):
        fig.add_scatter(x=ex.index, y=ex[name], name=name, line=dict(width=1.4, color=C[i % len(C)]),
                        hovertemplate="%{y:.0%}")
    fig.add_hline(y=1, line=dict(color=NEUTRAL, dash="dot"))
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1.05])
    show(style_fig(fig, 340, title="Invested share chosen by each overlay"), c2)
