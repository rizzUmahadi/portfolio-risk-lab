"""Volatility forecasting and market regimes tab."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from riskkit import forecast as fc
from riskkit import regimes as rg
from ui import LOSS, NEUTRAL, C, pct, show, style_fig, text_table
from views.context import Context

MIN_DAYS = 800
TD = 252


@st.cache_data(show_spinner="Fitting models...", max_entries=16)
def _next_day(port_r):
    return fc.next_day_forecast(port_r), fc.fit_garch(port_r.to_numpy())


@st.cache_data(show_spinner="Running walk-forward forecasts...", max_entries=8)
def _walk_forward(port_r):
    f = fc.walk_forward_forecasts(port_r)
    return f, fc.evaluate_forecasts(f, port_r)


@st.cache_data(show_spinner="Fitting regime model...", max_entries=16)
def _regimes(port_r, asset_r, n_states):
    p = rg.fit_hmm(port_r, n_states)
    filt, smooth = rg.state_probabilities(port_r, p)
    return p, filt, smooth, rg.regime_summary(port_r, asset_r, smooth)


@st.cache_data(show_spinner="Re-fitting regimes year by year...", max_entries=8)
def _regimes_wf(port_r, n_states):
    return rg.walk_forward_filtered(port_r, n_states)


def _history(ctx: Context) -> tuple[pd.Series, pd.DataFrame]:
    """All shared history of the holdings (not just the risk window): models
    need years of data to fit and to be tested out of sample."""
    px = ctx.prices_all[ctx.tickers].dropna()
    asset_r = px.pct_change(fill_method=None).dropna()
    port_r = (asset_r @ ctx.weights.reindex(asset_r.columns)).rename("Portfolio")
    return port_r, asset_r


def render(ctx: Context) -> dict:
    port_r, asset_r = _history(ctx)
    if len(port_r) < MIN_DAYS:
        st.info(f"Forecasting and regime models need at least {MIN_DAYS} days of shared history "
                f"(about 3 years). These holdings share {len(port_r)}.")
        return {}
    st.caption(f"Uses all {len(port_r):,} days of shared history ({port_r.index[0]:%b %Y} to "
               f"{port_r.index[-1]:%b %Y}), with today's weights held constant.")

    # ------------------------------------------------------------ forecasts
    st.subheader("Volatility forecast: how risky is tomorrow?")
    nd, garch = _next_day(port_r)
    k = st.columns(4)
    k[0].metric("EWMA forecast", pct(np.sqrt(nd["EWMA (0.94)"] * TD)), help="Annualised.")
    k[1].metric("GARCH(1,1) forecast", pct(np.sqrt(nd["GARCH(1,1)"] * TD)), help="Annualised.")
    k[2].metric("GARCH long-run level", pct(garch["long_run_vol"]),
                help="Where GARCH expects volatility to drift back to.")
    half_life = np.log(0.5) / np.log(garch["persistence"]) if 0 < garch["persistence"] < 1 else np.inf
    k[3].metric("Shock half-life", f"{half_life:,.0f} days" if np.isfinite(half_life) else "n/a",
                help="How long until half of a volatility shock has faded, from GARCH persistence "
                     f"α + β = {garch['persistence']:.3f}.")
    nd_tbl = pd.DataFrame({"Next-day volatility (annualised)": np.sqrt(nd * TD)})
    with st.expander("All models' forecasts for the next trading day"):
        view, cfg = text_table(nd_tbl, {"Next-day volatility (annualised)": "{:.1%}"})
        st.dataframe(view, width="stretch", column_config=cfg)

    st.markdown("##### Which model forecasts best? (out of sample)")
    st.markdown('<div class="section-note">Each model forecasts every day\'s variance using only earlier '
                'data, re-fitted every quarter on an expanding window. Forecasts are scored against the '
                'squared return with <b>QLIKE</b>, the loss that ranks models correctly when the truth '
                'is only observed with noise. <b>Diebold-Mariano</b> tests whether a gap to EWMA is real '
                'or luck.</div>', unsafe_allow_html=True)
    wf_key = (tuple(ctx.tickers), tuple(ctx.weights.round(4)), ctx.used, len(port_r))
    run = st.button("Run out-of-sample comparison", type="primary", icon=":material/play_arrow:",
                    help="Fits each model about 60 times, so it takes 10-30 seconds.")
    out: dict = {"next_day": nd_tbl}
    if run or st.session_state.get("fc_key") == wf_key:
        try:
            f, table = _walk_forward(port_r)
        except ValueError as e:
            st.error(str(e))
            return out
        st.session_state["fc_key"] = wf_key
        verdicts = fc.verdict(table)
        table = table.assign(Verdict=pd.Series(verdicts))
        view, cfg = text_table(table, {
            "QLIKE": "{:.4f}", "MSE (x1e8)": "{:.3f}", "Avg forecast vol": "{:.1%}",
            "QLIKE vs EWMA": "{:+.4f}", "DM statistic": "{:+.2f}", "DM p-value": "{:.3f}", "Rank": "{:.0f}"})
        st.dataframe(view, width="stretch", column_config=cfg)
        best = table.index[0]
        st.caption(f"{len(f.dropna()):,} days scored, from {f.dropna().index[0]:%b %Y}. Lower QLIKE is better. "
                   f"A negative DM statistic with p < 0.05 means the model beat EWMA beyond chance. "
                   f"Best here: **{best}**." + (
                       " On synthetic data, volatility only changes in a few scripted crises, so "
                       "GARCH-style models have little to find. Use live prices to see real differences."
                       if ctx.used == "sample" else ""))
        realised = np.sqrt((port_r ** 2).rolling(21).mean().shift(-20) * TD)
        models = st.multiselect("Models on the chart", list(f.columns),
                                default=list(dict.fromkeys(["EWMA (0.94)", "GARCH(1,1)", best])),
                                key="fc_models")
        fig = go.Figure()
        fig.add_scatter(x=realised.index, y=realised, name="Realised next 21 days (hindsight)",
                        line=dict(color=NEUTRAL, width=1), hovertemplate="%{y:.1%}")
        for i, m in enumerate(models):
            fig.add_scatter(x=f.index, y=np.sqrt(f[m] * TD), name=m, line=dict(color=C[i % len(C)], width=1.6),
                            hovertemplate="%{y:.1%}")
        fig.update_layout(yaxis_tickformat=".0%")
        fig.update_xaxes(range=[f.index[0], f.index[-1]])
        show(style_fig(fig, 380, title="Forecast vs realised volatility (annualised)"))
        out["forecast_eval"] = table
    else:
        st.caption("Press the button to run the comparison.")

    # -------------------------------------------------------------- regimes
    st.divider()
    st.subheader("Market regimes: calm or stressed?")
    n_states = st.radio("Number of regimes", [2, 3], horizontal=True, key="n_states",
                        help="A hidden Markov model with 2 or 3 states, each with its own mean and "
                             "volatility. The market switches between them with fixed probabilities.")
    try:
        p, filt, smooth, summary = _regimes(port_r, asset_r, n_states)
    except ValueError as e:
        st.error(str(e))
        return out
    names = rg.state_names(n_states)
    now = filt.iloc[-1]
    k = st.columns(4)
    k[0].metric("Most likely regime today", now.idxmax(), f"{now.max():.0%} probability", delta_color="off",
                delta_arrow="off")
    k[1].metric(f"Volatility when {names[0].lower()}", pct(p["vols"][0] * np.sqrt(TD)))
    k[2].metric(f"Volatility when {names[-1].lower()}", pct(p["vols"][-1] * np.sqrt(TD)))
    k[3].metric(f"Typical {names[-1].lower()} spell", f"{p['expected_duration'][-1]:,.0f} days",
                help="Expected length of a stay in the regime: 1 / (1 − probability of staying).")

    stressed = names[-1]
    fig = go.Figure()
    growth = (1 + port_r).cumprod()
    fig.add_scatter(x=smooth.index, y=smooth[stressed], name=f"P({stressed}), hindsight", yaxis="y2",
                    fill="tozeroy", line=dict(color=LOSS, width=0), fillcolor="rgba(214,69,65,0.18)",
                    hovertemplate="%{y:.0%}")
    fig.add_scatter(x=growth.index, y=growth, name="Portfolio growth", line=dict(color=C[0], width=1.8),
                    hovertemplate="%{y:.2f}")
    fig.update_layout(yaxis=dict(title="Growth of $1", type="log"),
                      yaxis2=dict(overlaying="y", side="right", range=[0, 1], tickformat=".0%",
                                  tickmode="array", tickvals=[0, 0.5, 1], showgrid=False,
                                  title=f"P({stressed})"))
    show(style_fig(fig, 380, title=f"Portfolio growth with {stressed.lower()} periods shaded"))

    view, cfg = text_table(summary, {
        "Share of days": "{:.0%}", "Annual return": "{:.1%}", "Volatility": "{:.1%}",
        "VaR 95% (1-day)": "{:.2%}", "Worst day": "{:.2%}", "Avg correlation": "{:.2f}"})
    st.dataframe(view, width="stretch", column_config=cfg)
    trans = pd.DataFrame(p["A"], index=[f"From {n}" for n in names], columns=[f"To {n}" for n in names])
    tv, tcfg = text_table(trans, dict.fromkeys(trans.columns, "{:.1%}"))
    c1, c2 = st.columns([2, 3])
    c1.dataframe(tv, width="stretch", column_config=tcfg)
    c2.caption("The table above labels each day with its most likely regime, using all the data "
               "(hindsight), to describe what each regime looks like. Correlations between holdings "
               "usually rise in the stressed regime, which is when diversification is needed most. "
               "The matrix on the left gives the daily chance of switching. The figure for today uses "
               "only data up to today.")

    if st.session_state.get("fc_key") == wf_key:
        wf = _regimes_wf(port_r, n_states)
        fig = go.Figure()
        fig.add_scatter(x=wf.index, y=wf[stressed], name="Known at the time (walk-forward)",
                        line=dict(color=LOSS, width=1.4), hovertemplate="%{y:.0%}")
        fig.add_scatter(x=smooth.index, y=smooth[stressed], name="Hindsight",
                        line=dict(color=NEUTRAL, width=1, dash="dot"), hovertemplate="%{y:.0%}")
        fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1])
        fig.update_xaxes(range=[wf.index[0], wf.index[-1]])
        show(style_fig(fig, 300, title=f"P({stressed}): what you'd have known vs hindsight"))
        st.caption("The red line re-fits the model once a year using only past data, then updates "
                   "day by day. It reacts later than the hindsight line. That lag is the honest cost "
                   "of not knowing the future, and a backtest that uses the hindsight line is cheating.")
    out["regimes"] = summary
    return out
