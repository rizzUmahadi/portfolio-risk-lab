"""Risk dashboard tab."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from riskkit import risk
from riskkit.insights import portfolio_insights
from ui import DIVERGING, LOSS, NEUTRAL, C, fmt, insight_box, num, pct, show, style_fig, usd
from views.context import Context


def render(ctx: Context) -> dict:
    rep = ctx.rep
    weights = ctx.weights
    sectors = ctx.sectors
    benchmark = ctx.benchmark
    rf = ctx.rf
    portfolio_value = ctx.portfolio_value
    confidence = ctx.confidence
    alpha = ctx.alpha
    horizon = ctx.horizon
    hz = ctx.hz
    n_sims = ctx.n_sims
    mc_dist = ctx.mc_dist
    var_bt = ctx.var_bt
    perf = ctx.perf

    k = st.columns(6)
    k[0].metric("Volatility", pct(rep["ann_vol"]),
                help="Annualised: standard deviation of daily returns × √252.")
    k[1].metric(f"Beta vs {benchmark}", num(rep["beta"]),
                help="1.2 means the portfolio moves about 20% more than the market.")
    k[2].metric("Sharpe ratio", num(perf.loc["Sharpe ratio", "Portfolio"]),
                f"{perf.loc['Sharpe ratio', 'Portfolio'] - perf.loc['Sharpe ratio', benchmark]:+.2f} vs {benchmark}",
                help=f"Average daily return above the {rf:.1%} risk-free rate, divided by daily volatility, "
                     "annualised with √252.")
    k[3].metric("Max drawdown", pct(rep["drawdown"].max_drawdown),
                help="Worst fall from a peak to a later low in this period.")
    k[4].metric(f"VaR {confidence:.0%} · {horizon}d", usd(rep["hist_var"] * portfolio_value),
                help=f"Historical VaR: on the worst {alpha:.1%} of past {hz} periods, "
                     "losses were at least this much.")
    k[5].metric(f"CVaR {confidence:.0%} · {horizon}d", usd(rep["hist_es"] * portfolio_value),
                help="Expected shortfall (CVaR): average loss on the periods that were worse than the VaR.")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("##### In plain English")
        st.markdown(
            f"On a bad {hz.replace('-', ' ')} (the worst {alpha:.0%}), this portfolio could lose about "
            f"**{usd(rep['hist_var'] * portfolio_value)}** based on history "
            f"(**{usd(rep['mc_var'] * portfolio_value)}** in {n_sims:,} simulations). When it goes past "
            f"that line, the average loss is about **{usd(rep['hist_es'] * portfolio_value)}**. "
            f"The worst fall in the period was **{pct(rep['drawdown'].max_drawdown)}**"
            + (f", recovered by {rep['drawdown'].recovery_date:%b %Y}." if rep["drawdown"].recovery_date
               is not None else ", and it has not fully recovered yet."))
    with right:
        st.markdown("##### Key takeaways")
        insight_box(portfolio_insights(rep, weights, sectors, benchmark, var_bt))

    # ---------------------------------------------------------- performance
    st.subheader("Performance")
    c1, c2 = st.columns(2)
    growth = pd.DataFrame({"Portfolio": (1 + rep["portfolio_returns"]).cumprod() * portfolio_value,
                           benchmark: (1 + rep["benchmark_returns"].fillna(0)).cumprod() * portfolio_value})
    fig = go.Figure()
    for i, col in enumerate(growth.columns):
        fig.add_scatter(x=growth.index, y=growth[col], name=col, line=dict(width=2, color=C[i]),
                        hovertemplate="%{y:$,.0f}")
    fig.update_layout(yaxis_tickformat="$,.0f")
    show(style_fig(fig, title=f"Growth of {usd(portfolio_value)}"), c1)

    dd = rep["drawdown_series"]
    d = rep["drawdown"]
    fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", name="Drawdown",
                               line=dict(color=LOSS, width=1.5), fillcolor="rgba(236,70,71,0.25)",
                               hovertemplate="%{y:.1%}"))
    fig.add_scatter(x=[d.trough_date], y=[d.max_drawdown], mode="markers+text", showlegend=False,
                    marker=dict(color=LOSS, size=9, line=dict(color="white", width=2)),
                    text=[f"  Max {pct(d.max_drawdown)} ({d.trough_date:%b %Y})"],
                    textposition="middle right", hoverinfo="skip")
    fig.update_layout(yaxis_tickformat=".0%", showlegend=False,
                      yaxis_range=[d.max_drawdown * 1.15, 0.005])
    show(style_fig(fig, title="Drawdown from previous peak"), c2)

    with st.expander("Full performance statistics vs benchmark", expanded=False):
        fmt_pct = ["Annual return", "Volatility", "Max drawdown", "Tracking error", "Best day",
                   "Worst day", "% positive days"]
        perf_view = perf.copy().astype(object)
        for r_ in perf.index:
            f = pct if r_ in fmt_pct else num
            perf_view.loc[r_] = [f(v) for v in perf.loc[r_]]
        st.dataframe(perf_view, width="stretch")
        st.caption(f"Ratios use a {rf:.2%} risk-free rate. Information ratio = excess return over "
                   f"{benchmark} / tracking error.")

    # ------------------------------------------------- risk decomposition
    st.subheader("Where the risk comes from")
    c1, c2 = st.columns(2)
    rc = rep["risk_contrib"].sort_values("pct_of_risk", ascending=False)
    fig = go.Figure()
    fig.add_bar(x=rc.index, y=rc["weight"], name="Share of money", marker_color=C[0],
                hovertemplate="%{x}: %{y:.1%} of money<extra></extra>")
    fig.add_bar(x=rc.index, y=rc["pct_of_risk"], name="Share of risk", marker_color=C[1],
                hovertemplate="%{x}: %{y:.1%} of risk<extra></extra>")
    fig.update_layout(barmode="group", yaxis_tickformat=".0%", bargap=0.3, bargroupgap=0.08)
    show(style_fig(fig, title="Share of money vs share of risk", hover="closest"), c1)

    corr = rep["corr"]
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale=DIVERGING,
                    aspect="auto")
    fig.update_traces(hovertemplate="%{x} / %{y}: %{z:.2f}<extra></extra>")
    fig.update_layout(coloraxis_colorbar=dict(thickness=10, len=0.8))
    show(style_fig(fig, title="Correlation of daily returns", hover="closest"), c2)
    st.markdown(f'<div class="section-note">Average pairwise correlation <b>{rep["avg_corr"]:.2f}</b> · '
                f'diversification ratio <b>{rep["diversification_ratio"]:.2f}</b> '
                '(1.0 = no diversification benefit).</div>', unsafe_allow_html=True)

    # ----------------------------------------------------------- VaR
    st.subheader("Value at Risk")
    c1, c2 = st.columns(2)
    pr = rep["portfolio_returns"]
    if horizon > 1:
        pr = ((1 + pr).rolling(horizon).apply(np.prod, raw=True) - 1).dropna()
    for col, data, color, title, v in [
        (c1, pr, C[0], f"Historical {hz} returns", rep["hist_var"]),
        (c2, rep["mc_sims"], C[2], f"Simulated {hz} returns ({n_sims:,} scenarios)", rep["mc_var"]),
    ]:
        fig = go.Figure(go.Histogram(x=data, nbinsx=80, marker_color=color, name="Returns",
                                     hovertemplate="%{x}: %{y} periods<extra></extra>"))
        fig.add_vline(x=-v, line=dict(color=LOSS, dash="dash", width=2),
                      annotation_text=f"VaR {pct(-v)}", annotation_position="top left")
        lo, hi = np.quantile(data, [0.002, 0.998])
        fig.update_layout(xaxis_tickformat=".1%", showlegend=False, bargap=0.02,
                          xaxis_range=[lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)])
        show(style_fig(fig, title=title, hover="closest"), col)

    ci_lo, ci_hi = rep["mc_var_ci"]
    var_tbl = pd.DataFrame({
        "VaR": [rep["hist_var"], rep["param_var"], rep["mc_var"]],
        "Expected shortfall": [rep["hist_es"], rep["param_es"], rep["mc_es"]],
        "Simulation 95% CI": ["–", "–", f"{usd(ci_lo * portfolio_value)} to {usd(ci_hi * portfolio_value)}"],
    }, index=["Historical", "Parametric (normal)",
              f"Monte Carlo ({'Student-t' if mc_dist == 't' else 'normal'})"])
    var_tbl["VaR ($)"] = var_tbl["VaR"] * portfolio_value
    var_tbl["Expected shortfall ($)"] = var_tbl["Expected shortfall"] * portfolio_value
    var_tbl = var_tbl[["VaR", "VaR ($)", "Expected shortfall", "Expected shortfall ($)", "Simulation 95% CI"]]
    st.dataframe(var_tbl.style.format({"VaR": fmt("{:.2%}"), "Expected shortfall": fmt("{:.2%}"),
                                       "VaR ($)": usd, "Expected shortfall ($)": usd}),
                 width="stretch")
    st.caption("All three use the same holding assumption (weights reset daily), so they are directly "
               "comparable. The confidence interval shows how much the Monte Carlo figure would move "
               "with a different random seed; more scenarios make it narrower.")

    st.markdown("##### Does each VaR model hold up? (backtest)")
    st.markdown('<div class="section-note">Each day, every model forecasts tomorrow\'s 1-day VaR from past '
                'data only. A breach is a day that lost more than the forecast. <b>Kupiec</b> checks the '
                'number of breaches; <b>Christoffersen</b> checks whether they cluster together.</div>',
                unsafe_allow_html=True)
    if var_bt["n_obs"] >= 100:
        tbl = var_bt["table"].copy()
        st.dataframe(tbl, width="stretch", column_config={
            "Breaches": st.column_config.NumberColumn(format="%d"),
            "Expected": st.column_config.NumberColumn(format="%.0f"),
            "Breach rate": st.column_config.NumberColumn(format="percent"),
            "Kupiec p-value": st.column_config.NumberColumn(
                format="%.3f", help="Below 0.05: the breach count doesn't match the confidence level."),
            "Independence p-value": st.column_config.NumberColumn(
                format="%.3f", help="Below 0.05: breaches cluster, so the model reacts too slowly."),
            "Conditional coverage p-value": st.column_config.NumberColumn(
                format="%.3f", help="Joint test of both properties."),
        })
        st.caption(f"{var_bt['n_obs']:,} days tested at {confidence:.0%} confidence. The Student-t row is the "
                   "distribution used by the Monte Carlo engine, evaluated exactly rather than simulated, "
                   "so the test isn't blurred by simulation noise.")
        model = st.segmented_control("Show model", list(tbl.index), default="Historical",
                                     key="var_bt_model") or "Historical"
        actual = var_bt["actual"]
        f = var_bt["forecasts"][model]
        fig = go.Figure()
        fig.add_scatter(x=actual.index, y=actual, mode="lines", name="Daily return",
                        line=dict(color=NEUTRAL, width=1), hovertemplate="%{y:.2%}")
        fig.add_scatter(x=f.index, y=-f, mode="lines", name=f"−VaR {confidence:.0%} ({model})",
                        line=dict(color=C[0], width=2), hovertemplate="%{y:.2%}")
        br = actual[var_bt["exceptions"][model]]
        fig.add_scatter(x=br.index, y=br, mode="markers", name="Breach",
                        marker=dict(color=LOSS, size=7), hovertemplate="%{y:.2%}")
        fig.update_layout(yaxis_tickformat=".1%")
        show(style_fig(fig, 340, title=f"Daily returns vs rolling VaR: {model}"))
    else:
        st.caption("Needs at least 350 trading days of history. Increase the history window.")

    # --------------------------------------------------- risk over time
    st.subheader("Risk over time")
    c1, c2 = st.columns(2)
    roll = rep["portfolio_returns"].rolling(63).std() * np.sqrt(252)
    fig = go.Figure(go.Scatter(x=roll.index, y=roll, line=dict(color=C[0], width=2), name="Volatility",
                               hovertemplate="%{y:.1%}"))
    fig.add_hline(y=rep["ann_vol"], line=dict(color=NEUTRAL, dash="dot"), annotation_text="period average")
    fig.update_layout(yaxis_tickformat=".0%", showlegend=False)
    show(style_fig(fig, 300, title="Rolling 3-month volatility"), c1)

    rb = risk.rolling_beta(rep["portfolio_returns"], rep["benchmark_returns"], 126)
    fig = go.Figure(go.Scatter(x=rb.index, y=rb, line=dict(color=C[1], width=2), name="Beta",
                               hovertemplate="%{y:.2f}"))
    fig.add_hline(y=1, line=dict(color=NEUTRAL, dash="dot"), annotation_text="market")
    fig.update_layout(showlegend=False)
    show(style_fig(fig, 300, title=f"Rolling 6-month beta vs {benchmark}"), c2)

    st.subheader("Holdings")
    per = pd.DataFrame({
        "Sector": pd.Series(sectors), "Weight": weights, "Value": weights * portfolio_value,
        "Volatility": rep["asset_vols"], f"Beta vs {benchmark}": rep["asset_betas"],
        "Share of risk": rep["risk_contrib"]["pct_of_risk"],
        "Marginal risk": rep["risk_contrib"]["marginal_vol"],
    }).sort_values("Share of risk", ascending=False)
    st.dataframe(per, width="stretch", column_config={
        "Weight": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "Share of risk": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "Value": st.column_config.NumberColumn(format="$%.0f"),
        "Volatility": st.column_config.NumberColumn(format="percent"),
        f"Beta vs {benchmark}": st.column_config.NumberColumn(format="%.2f"),
        "Marginal risk": st.column_config.NumberColumn(
            format="%.3f", help="How much portfolio volatility rises per extra unit of weight."),
    })
    return {"per": per, "var_tbl": var_tbl}
