"""Stress-test tab."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from riskkit import stress
from riskkit.data import RATES_TICKER
from ui import GAIN, LOSS, NEUTRAL, C, fmt, pct, show, style_fig, text_table, usd
from views.cache import cached_stress
from views.context import Context


def render(ctx: Context) -> dict:
    rep = ctx.rep
    weights = ctx.weights
    benchmark = ctx.benchmark
    portfolio_value = ctx.portfolio_value
    prices = ctx.prices
    prices_all = ctx.prices_all

    eq_r = prices[benchmark].pct_change(fill_method=None)
    dy = prices[RATES_TICKER].diff()
    betas = stress.factor_betas(rep["returns"], eq_r, dy)
    hist, details = cached_stress(prices_all, weights, portfolio_value, betas, benchmark)

    worst = hist["pnl"].idxmin()
    k = st.columns(3)
    k[0].metric("Worst historical scenario", worst)
    k[1].metric("Loss in that scenario", usd(hist.loc[worst, "pnl"]), pct(hist.loc[worst, "portfolio_return"]),
                delta_color="off")
    k[2].metric(f"Avg. outperformance vs {benchmark} in crises",
                f"{(hist['portfolio_return'] - hist['benchmark_return']).mean():+.1%}",
                help="Positive means the portfolio lost less than the benchmark on average.")

    st.subheader("Historical crises replayed on today's portfolio")
    fig = go.Figure()
    fig.add_bar(y=hist.index, x=hist["portfolio_return"], orientation="h", name="Your portfolio",
                marker_color=C[0], hovertemplate="%{y}: %{x:.1%}<extra>Portfolio</extra>")
    fig.add_bar(y=hist.index, x=hist["benchmark_return"], orientation="h", name=benchmark,
                marker_color=NEUTRAL, hovertemplate="%{y}: %{x:.1%}<extra>" + benchmark + "</extra>")
    fig.update_layout(xaxis_tickformat=".0%", barmode="group", yaxis=dict(autorange="reversed"),
                      bargap=0.3, bargroupgap=0.08)
    show(style_fig(fig, 380, title="Return over each crisis window", hover="closest"))
    hist_view = hist.rename(columns={"start": "Start", "end": "End", "portfolio_return": "Portfolio return",
                                     "pnl": "Profit / loss", "benchmark_return": f"{benchmark} return",
                                     "proxied_assets": "Estimated (no history)"})
    hist_view.index.name = "Scenario"
    hist_txt, hist_cfg = text_table(hist_view, {"Portfolio return": "{:.1%}", "Profit / loss": usd,
                                                f"{benchmark} return": "{:.1%}"})
    st.dataframe(hist_txt, width="stretch", column_config=hist_cfg)
    if (hist["proxied_assets"] != "").any():
        st.caption("Estimated holdings had no price history in that window, so their move comes from "
                   f"their sensitivity to {benchmark} and to interest rates.")

    def position_chart(tbl, title):
        t = tbl.sort_values("pnl")
        fig = go.Figure(go.Bar(y=t.index, x=t["pnl"], orientation="h",
                               marker_color=[LOSS if v < 0 else GAIN for v in t["pnl"]],
                               customdata=np.c_[t["asset_return"], t["method"]],
                               hovertemplate="%{y}: %{x:$,.0f}<br>asset move %{customdata[0]:.1%}"
                                             "<br>%{customdata[1]}<extra></extra>"))
        fig.update_layout(xaxis_tickformat="$,.0f", showlegend=False)
        return style_fig(fig, 110 + 42 * len(t), title=title, hover="closest")

    def position_table(tbl):
        return tbl[["asset_return", "pnl", "method"]].rename(
            columns={"asset_return": "Move", "pnl": "Profit / loss", "method": "Source"}).style.format(
            {"Move": fmt("{:.1%}"), "Profit / loss": usd})

    sc_name = st.selectbox("Drill into one scenario", list(stress.SCENARIOS_BY_NAME),
                           index=list(stress.SCENARIOS_BY_NAME).index(worst))
    sc = stress.SCENARIOS_BY_NAME[sc_name]
    st.caption(f"{sc.start} to {sc.end}. {sc.description}")
    detail = details[sc_name]
    c1, c2 = st.columns([2, 1])
    show(position_chart(detail, f"Profit / loss by position: {sc_name}"), c1)
    c2.metric("Estimated portfolio loss", usd(detail["pnl"].sum()), pct(detail["pnl"].sum() / portfolio_value),
              delta_color="off")
    c2.dataframe(position_table(detail), width="stretch")

    st.divider()
    st.subheader("Custom scenario")
    preset_sc = st.selectbox("Preset", ["(set your own)"] + list(stress.PRESET_SHOCKS))
    d_eq, d_rt = stress.PRESET_SHOCKS.get(preset_sc, (-0.20, 2.0))
    s1, s2 = st.columns(2)
    eq_shock = s1.slider(f"Stock market move ({benchmark})", -0.6, 0.3, d_eq, 0.01, format="%.2f",
                         key=f"eq_{preset_sc}")
    rate_shock = s2.slider("Change in 10-year Treasury yield (percentage points)", -3.0, 4.0, d_rt, 0.25,
                           key=f"rt_{preset_sc}")
    model = stress.custom_stress(weights, betas, portfolio_value, eq_shock, rate_shock)
    with st.expander("Override individual moves (optional)"):
        st.caption("The model fills each holding's move from its betas. Type a number to override it "
                   "(e.g. -0.5 for a 50% drop).")
        ov_df = st.data_editor(pd.DataFrame({"Ticker": weights.index, "Model estimate": model["asset_return"].round(4),
                                             "Override": [None] * len(weights)}),
                               hide_index=True, disabled=["Ticker", "Model estimate"],
                               key=f"ov_{preset_sc}_{eq_shock}_{rate_shock}",
                               column_config={"Override": st.column_config.NumberColumn(format="%.3f")})
    overrides = {r.Ticker: float(r.Override) for r in ov_df.itertuples() if pd.notna(r.Override)}
    custom = stress.custom_stress(weights, betas, portfolio_value, eq_shock, rate_shock, overrides)

    c1, c2 = st.columns([2, 1])
    show(position_chart(custom, f"Stocks {eq_shock:+.0%}, rates {rate_shock:+.2f}pp"), c1)
    c2.metric("Estimated portfolio loss", usd(custom["pnl"].sum()), pct(custom["pnl"].sum() / portfolio_value),
              delta_color="off")
    if custom["pnl"].sum() < 0:
        w_ = custom["pnl"].idxmin()
        c2.caption(f"**{w_}** drives {pct(custom.loc[w_, 'share_of_loss'], 0)} of the loss.")
    c2.dataframe(position_table(custom), width="stretch")

    with st.expander("Factor model behind the custom scenarios"):
        st.markdown(f"Each holding's daily return is regressed on {benchmark}'s return and the daily change "
                    "in the 10-year Treasury yield over your history window. `rate_beta` is the move per "
                    "1 percentage point rise in yields (bonds are negative). A low R² means the two factors "
                    "explain little of that holding, so treat its estimate with care.")
        st.dataframe(betas.style.format({"equity_beta": fmt("{:.2f}"), "rate_beta": fmt("{:.3f}"),
                                         "r_squared": fmt("{:.2f}")}),
                     width="stretch")
    return {"hist": hist, "custom": custom, "betas": betas}
