"""Portfolio Risk Lab: Streamlit front end.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from riskkit import backtest as bt
from riskkit import optimize as opt
from riskkit import risk, stress
from riskkit.data import RATES_TICKER, get_prices, sector_of
from riskkit.insights import portfolio_insights
from riskkit.report import to_excel
from ui import (
    DIVERGING,
    GAIN,
    LOSS,
    NEUTRAL,
    C,
    fmt,
    inject_css,
    insight_box,
    num,
    pct,
    show,
    style_fig,
    usd,
    usd_signed,
)

st.set_page_config(page_title="Portfolio Risk Lab", page_icon="📉", layout="wide",
                   menu_items={"About": "Portfolio risk analytics, optimization and stress testing."})
inject_css()

PRESETS = {
    "Apple / S&P 500 / Treasuries": {"AAPL": 40, "SPY": 30, "TLT": 30},
    "Diversified ETFs": {"SPY": 30, "EFA": 15, "EEM": 10, "IEF": 20, "TLT": 10, "GLD": 10, "VNQ": 5},
    "Tech heavy": {"AAPL": 15, "MSFT": 15, "NVDA": 15, "GOOGL": 10, "AMZN": 10, "SPY": 20, "TLT": 15},
    "Classic 60/40": {"SPY": 60, "AGG": 40},
}
HISTORY_START = "2006-01-01"   # far enough back for the 2008 stress scenario


# ============================================================ cached work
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
        w = opt.risk_parity(cov)
    return w, opt.efficient_frontier(mu, cov, cons, n_points=25), mu, cov


@st.cache_data(show_spinner="Replaying crises...", max_entries=32)
def cached_stress(prices_all, weights, value, betas, benchmark):
    hist = stress.run_all_historical(prices_all, weights, value, betas,
                                     prices_all[benchmark], prices_all[RATES_TICKER])
    details = {sc.name: stress.historical_stress(prices_all, weights, sc, value, betas,
                                                 prices_all[benchmark], prices_all[RATES_TICKER])
               for sc in stress.HISTORICAL_SCENARIOS}
    return hist, details


# ================================================================ sidebar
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
        mc_dist = st.radio("Simulated distribution", ["t", "normal"], horizontal=True,
                           format_func=lambda d: "Student-t (fat tails)" if d == "t" else "Normal")

    with st.expander("Data source"):
        source_label = st.radio("Prices", ["Yahoo Finance (live)", "Sample data (offline)"],
                                index=1 if os.environ.get("RISKKIT_OFFLINE") else 0)
        st.caption("Live prices are cached for 12 hours.")
    source = "auto" if source_label.startswith("Yahoo") else "sample"

# ============================================================== validation
h = holdings.dropna(subset=["Ticker"]).copy()
h["Ticker"] = h["Ticker"].astype(str).str.upper().str.strip()
h["Weight %"] = pd.to_numeric(h["Weight %"], errors="coerce").fillna(0)
h = h[(h["Ticker"] != "") & (h["Weight %"] > 0)]
h = h.groupby("Ticker", as_index=False).agg({"Weight %": "sum", "Sector": "first"})
if h.empty:
    st.warning("Add at least one holding with a positive weight in the sidebar.")
    st.stop()
weights = pd.Series(h["Weight %"].to_numpy(dtype=float), index=h["Ticker"], name="weight")
weights = weights / weights.sum()
sectors = {t: (s if isinstance(s, str) and s.strip() else sector_of(t))
           for t, s in zip(h["Ticker"], h["Sector"], strict=True)}
tickers = list(weights.index)
if not benchmark:
    benchmark = "SPY"

all_tickers = tuple(sorted(set(tickers) | {benchmark, RATES_TICKER}))
prices_all, used = load_prices(all_tickers, HISTORY_START, source)

missing = [t for t in tickers + [benchmark] if t not in prices_all or prices_all[t].dropna().empty]
if missing:
    st.error(f"No price data for **{', '.join(missing)}**. Check the symbol on finance.yahoo.com "
             "(e.g. class B shares use a dash: BRK-B).")
    st.stop()

start_risk = pd.Timestamp.today().normalize() - pd.DateOffset(years=lookback_years)
prices = prices_all.loc[prices_all.index >= start_risk]
asset_prices = prices[tickers].dropna()
if len(asset_prices) < 60:
    st.error("Not enough overlapping price history for these holdings. Try fewer years or other tickers.")
    st.stop()

alpha = 1 - confidence
hz = "1-day" if horizon == 1 else f"{horizon}-day"
rep = cached_report(asset_prices, weights, prices[benchmark], portfolio_value,
                    alpha, horizon, n_sims, mc_dist)
var_bt = cached_var_backtest(rep["portfolio_returns"], alpha)
perf = risk.performance_table(rep["portfolio_returns"], rep["benchmark_returns"], rf,
                              ("Portfolio", benchmark))

# ================================================================= header
head_l, head_r = st.columns([4, 1], vertical_alignment="bottom")
with head_l:
    st.title("Portfolio Risk Lab")
    st.markdown('<div class="subtitle">Risk analytics, optimization and stress testing for a '
                'multi-asset portfolio.</div>', unsafe_allow_html=True)
    pill = ('<span class="pill live">● Live market data</span>' if used == "live"
            else '<span class="pill sample">● Synthetic sample data</span>')
    st.markdown(
        f'{pill}<span class="pill">{len(tickers)} holdings</span>'
        f'<span class="pill">{usd(portfolio_value)}</span>'
        f'<span class="pill">{asset_prices.index[0]:%d %b %Y} – {asset_prices.index[-1]:%d %b %Y}</span>'
        f'<span class="pill">Benchmark {benchmark}</span>', unsafe_allow_html=True)
download_slot = head_r.empty()

if used == "sample":
    st.info("These are **synthetic prices**, not real ones. They show how the method works. "
            "Choose Yahoo Finance under *Data source* when you're online.", icon="ℹ️")
first_common = asset_prices.index[0]
if first_common > start_risk + pd.Timedelta(days=10):
    young = prices[tickers].apply(lambda s: s.first_valid_index()).idxmax()
    st.caption(f"{young} only has history from {first_common:%b %Y}, so risk is measured from then.")

tab_risk, tab_opt, tab_stress, tab_about = st.tabs([
    ":material/monitoring: Risk dashboard", ":material/tune: Optimizer & rebalancer",
    ":material/thunderstorm: Stress tests", ":material/menu_book: Methodology"])

# ============================================================== RISK TAB
with tab_risk:
    k = st.columns(6)
    k[0].metric("Volatility", pct(rep["ann_vol"]),
                help="Annualised: standard deviation of daily returns × √252.")
    k[1].metric(f"Beta vs {benchmark}", num(rep["beta"]),
                help="1.2 means the portfolio moves about 20% more than the market.")
    k[2].metric("Sharpe ratio", num(perf.loc["Sharpe ratio", "Portfolio"]),
                f"{perf.loc['Sharpe ratio', 'Portfolio'] - perf.loc['Sharpe ratio', benchmark]:+.2f} vs {benchmark}",
                help=f"(Annual return − {rf:.1%} risk-free) / volatility.")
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

    var_tbl = pd.DataFrame({
        "VaR": [rep["hist_var"], rep["param_var"], rep["mc_var"]],
        "Expected shortfall": [rep["hist_es"], rep["param_es"], rep["mc_es"]],
    }, index=["Historical", "Parametric (normal)",
              f"Monte Carlo ({'Student-t' if mc_dist == 't' else 'normal'})"])
    var_tbl["VaR ($)"] = var_tbl["VaR"] * portfolio_value
    var_tbl["Expected shortfall ($)"] = var_tbl["Expected shortfall"] * portfolio_value
    st.dataframe(var_tbl.style.format({"VaR": fmt("{:.2%}"), "Expected shortfall": fmt("{:.2%}"),
                                       "VaR ($)": usd, "Expected shortfall ($)": usd}, na_rep="–"),
                 width="stretch")

    st.markdown("##### Does the VaR model hold up? (backtest)")
    st.markdown('<div class="section-note">Each day, 1-day historical VaR is re-estimated from the '
                'previous 250 days only, then compared with what actually happened. A breach is a '
                'day that lost more than the VaR.</div>', unsafe_allow_html=True)
    if var_bt["n_obs"] >= 100:
        b = st.columns(4)
        b[0].metric("Days tested", f"{var_bt['n_obs']:,}")
        b[1].metric(f"Breaches (expected {var_bt['expected']:.0f})", f"{var_bt['n_exceptions']}")
        b[2].metric(f"Breach rate (target {alpha:.1%})", pct(var_bt["exception_rate"]))
        b[3].metric("Kupiec test p-value", num(var_bt["kupiec_pvalue"], 3),
                    help="Tests whether the breach rate matches the confidence level. Below 0.05 means "
                         "the model is miscalibrated.")
        (st.success if var_bt["kupiec_pvalue"] >= 0.05 else st.warning)(var_bt["verdict"])
        fig = go.Figure()
        fig.add_scatter(x=var_bt["actual"].index, y=var_bt["actual"], mode="lines", name="Daily return",
                        line=dict(color=NEUTRAL, width=1), hovertemplate="%{y:.2%}")
        fig.add_scatter(x=var_bt["var"].index, y=-var_bt["var"], mode="lines", name=f"−VaR {confidence:.0%}",
                        line=dict(color=C[0], width=2), hovertemplate="%{y:.2%}")
        br = var_bt["actual"][var_bt["exceptions"]]
        fig.add_scatter(x=br.index, y=br, mode="markers", name="Breach",
                        marker=dict(color=LOSS, size=7), hovertemplate="%{y:.2%}")
        fig.update_layout(yaxis_tickformat=".1%")
        show(style_fig(fig, 340, title="Daily returns vs rolling VaR"))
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

# ========================================================= OPTIMIZER TAB
with tab_opt:
    st.subheader("1 · Find a better mix")
    o1, o2, o3 = st.columns(3)
    method = o1.selectbox("Objective", ["Max Sharpe", "Minimum variance", "Target volatility", "Risk parity"],
                          help="Max Sharpe: best return per unit of risk. Minimum variance: lowest risk. "
                               "Target volatility: most return at a chosen risk. Risk parity: equal risk "
                               "from every holding.")
    target_vol = o1.slider("Target volatility", 0.03, 0.40, 0.12, 0.01, format="%.2f",
                           disabled=method != "Target volatility")
    default_cap = float(min(1.0, max(0.35, np.ceil(1.5 / len(tickers) * 20) / 20)))
    max_w = o2.slider("Max weight per holding", 0.05, 1.0, default_cap, 0.05,
                      format="%.2f")
    min_w = o2.slider("Min weight per holding", 0.0, 0.2, 0.0, 0.01, format="%.2f")
    shrink = o3.slider("Covariance shrinkage", 0.0, 1.0, 0.2, 0.05,
                       help="Blend correlations toward zero. Reduces overreaction to noisy estimates.")
    mu_method = o3.radio("Expected returns", ["historical", "equal"], horizontal=True,
                         format_func=lambda m: "Past average" if m == "historical" else "Same for all")

    sector_list = sorted(set(sectors.values()))
    with st.expander("Sector caps (e.g. Tech under 30%)"):
        caps_df = st.data_editor(pd.DataFrame({"Sector": sector_list, "Max %": [100] * len(sector_list)}),
                                 hide_index=True, key=f"caps_{'-'.join(sector_list)}", disabled=["Sector"])
    sector_caps = {row["Sector"]: row["Max %"] / 100 for _, row in caps_df.iterrows() if row["Max %"] < 100}
    cons = opt.Constraints(min_weight=min_w, max_weight=max_w, sector_caps=sector_caps, sectors=sectors)

    try:
        w_opt, frontier, mu, cov = cached_optimize(
            rep["returns"], method, target_vol, min_w, max_w, tuple(sorted(sector_caps.items())),
            tuple(sorted(sectors.items())), shrink, mu_method, rf)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    if method == "Risk parity" and (sector_caps or max_w < 1 or min_w > 0):
        st.caption("Risk parity ignores weight and sector caps: the risk budgets fully determine it.")

    s_cur = opt.portfolio_stats(weights, mu, cov, rf)
    s_opt = opt.portfolio_stats(w_opt, mu, cov, rf)
    m = st.columns(4)
    m[0].metric("Expected return", pct(s_opt["return"]), f"{(s_opt['return'] - s_cur['return']) * 100:+.1f} pts")
    m[1].metric("Volatility", pct(s_opt["vol"]), f"{(s_opt['vol'] - s_cur['vol']) * 100:+.1f} pts",
                delta_color="inverse")
    m[2].metric("Sharpe ratio", num(s_opt["sharpe"]), f"{s_opt['sharpe'] - s_cur['sharpe']:+.2f}")
    m[3].metric("Largest holding", f"{w_opt.idxmax()} {pct(w_opt.max(), 0)}")

    c1, c2 = st.columns(2)
    comp = pd.DataFrame({"Current": weights, "Suggested": w_opt}).fillna(0)
    fig = go.Figure()
    fig.add_bar(x=comp.index, y=comp["Current"], name="Current", marker_color=C[0],
                hovertemplate="%{x}: %{y:.1%}<extra>Current</extra>")
    fig.add_bar(x=comp.index, y=comp["Suggested"], name="Suggested", marker_color=C[1],
                hovertemplate="%{x}: %{y:.1%}<extra>Suggested</extra>")
    fig.update_layout(barmode="group", yaxis_tickformat=".0%", bargap=0.3, bargroupgap=0.08)
    show(style_fig(fig, title="Current vs suggested weights", hover="closest"), c1)

    fig = go.Figure()
    fig.add_scatter(x=frontier["vol"], y=frontier["return"], mode="lines", name="Efficient frontier",
                    line=dict(color=C[0], width=2), hovertemplate="vol %{x:.1%}, return %{y:.1%}")
    av = np.sqrt(np.diag(cov))
    fig.add_scatter(x=av, y=mu, mode="markers+text", text=list(cov.index), textposition="top center",
                    name="Single holdings", marker=dict(color=NEUTRAL, size=9),
                    hovertemplate="%{text}: vol %{x:.1%}, return %{y:.1%}<extra></extra>")
    fig.add_scatter(x=[s_cur["vol"]], y=[s_cur["return"]], mode="markers", name="Current",
                    marker=dict(color=C[0], size=14, line=dict(width=2, color="white")),
                    hovertemplate="Current: vol %{x:.1%}, return %{y:.1%}<extra></extra>")
    fig.add_scatter(x=[s_opt["vol"]], y=[s_opt["return"]], mode="markers", name="Suggested",
                    marker=dict(color=C[1], size=17, symbol="star", line=dict(width=2, color="white")),
                    hovertemplate="Suggested: vol %{x:.1%}, return %{y:.1%}<extra></extra>")
    fig.update_layout(xaxis_title="Volatility", yaxis_title="Expected return",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    fig = style_fig(fig, title="Risk vs expected return", hover="closest")
    fig.update_layout(legend_y=-0.25)
    show(fig, c2)
    st.caption("Expected returns from past averages are very noisy, and small changes can swing the "
               "suggested weights a lot. That's why the caps, shrinkage and the walk-forward backtest "
               "below matter.")

    # ---------------------------------------------------------- rebalancer
    st.divider()
    st.subheader("2 · Rebalance: which trades get you back on target?")
    last_px = asset_prices.iloc[-1]
    year_ago = asset_prices.iloc[max(0, len(asset_prices) - 253)]
    default_shares = (weights * portfolio_value / year_ago).round()
    st.caption("The default holdings assume you bought your target mix a year ago and let it drift. "
               "Edit the share counts to match your real account.")
    r1, r2 = st.columns([2, 1])
    with r1:
        shares_df = st.data_editor(pd.DataFrame({"Ticker": tickers, "Shares": default_shares.to_numpy()}),
                                   hide_index=True, key=f"shares_{'-'.join(tickers)}", disabled=["Ticker"],
                                   width="stretch")
    with r2:
        target_choice = st.radio("Rebalance to", ["Your target weights", "Suggested weights"], horizontal=True)
        band = st.slider("Tolerance band", 0.0, 0.10, 0.03, 0.01, format="%.2f",
                         help="Only trade when some holding is this far off target.")
        cost_bps = st.number_input("Trading cost (basis points)", 0.0, 100.0, 5.0, 1.0)
        cash = st.number_input("Extra cash to invest ($)", 0.0, 1e9, 0.0, 1000.0)
    target_w = weights if target_choice.startswith("Your") else w_opt
    shares = pd.Series(pd.to_numeric(shares_df["Shares"], errors="coerce").fillna(0).to_numpy(dtype=float),
                       index=shares_df["Ticker"])
    table, summ = opt.rebalance_trades(shares, last_px, target_w, cash=cash, band=band, cost_bps=cost_bps)
    if summ["rebalance_needed"]:
        st.success(f"Rebalance recommended. The largest drift is {pct(summ['max_drift'])} against a "
                   f"{pct(band, 0)} band. Turnover is {pct(summ['turnover'])}, with an estimated cost of "
                   f"{usd(summ['est_cost'])}.")
    else:
        st.info(f"No trade needed. The largest drift ({pct(summ['max_drift'])}) is inside the {pct(band, 0)} band.")
    trades_view = table[["action", "trade_shares", "trade_value", "price", "current_weight",
                         "target_weight", "new_weight"]].rename(columns={
        "action": "Action", "trade_shares": "Shares to trade", "trade_value": "Trade value",
        "price": "Last price", "current_weight": "Weight now", "target_weight": "Target",
        "new_weight": "Weight after"})
    st.dataframe(trades_view.style.format({
        "Shares to trade": fmt("{:+,.0f}"), "Trade value": usd_signed, "Last price": "${:,.2f}",
        "Weight now": fmt("{:.1%}"), "Target": fmt("{:.1%}"), "Weight after": fmt("{:.1%}")}), width="stretch")

    # ------------------------------------------------------------ backtest
    st.divider()
    st.subheader("3 · Backtest: would it have worked?")
    st.caption("Walk-forward: on each rebalance date the optimizer only sees the previous 12 months. "
               "Costs are charged on every trade. The dotted *in-sample* line is the cheat: weights "
               "picked with knowledge of the whole period.")
    b1, b2, b3 = st.columns(3)
    strategies = b1.multiselect("Strategies", bt.STRATEGIES,
                                default=["Fixed weights", "Minimum variance", "Risk parity", "Max Sharpe"])
    freq_label = b2.selectbox("Rebalance", list(bt.REBALANCE_FREQ), index=1)
    bt_cost = b2.number_input("Cost per trade (bps)", 0.0, 200.0, 10.0, 1.0, key="bt_cost")
    show_insample = b3.checkbox("Show in-sample Max Sharpe (look-ahead bias)", value=True)
    bt_years = b3.slider("Backtest years", 3, 18, min(10, lookback_years + 5))

    bt_key = (tuple(tickers), tuple(weights.round(4)), tuple(strategies), freq_label, bt_cost, show_insample,
              bt_years, method, max_w, min_w, shrink, target_vol, tuple(sorted(sector_caps.items())), used, rf)
    run_now = st.button("Run backtest", type="primary", icon=":material/play_arrow:")
    if not run_now and st.session_state.get("bt_key") == bt_key:
        show(st.session_state["bt_fig"])
        st.dataframe(st.session_state["bt_stats"], width="stretch")
    elif not run_now and "bt_key" in st.session_state:
        st.caption("Settings changed. Press **Run backtest** to update.")
    if run_now:
        bt_start = pd.Timestamp.today().normalize() - pd.DateOffset(years=bt_years + 1)
        bt_prices = prices_all.loc[prices_all.index >= bt_start, tickers].dropna()
        bench_px = prices_all.loc[bt_prices.index, [benchmark]].dropna()
        if len(bt_prices) < 300:
            st.error("Not enough shared history for a backtest. Reduce the years or change holdings.")
        else:
            freq = bt.REBALANCE_FREQ[freq_label]
            curves, stats = {}, {}

            def record(name, res, gross=None):
                curves[name] = res["equity"]
                s_ = bt.summarize(res["daily_returns"])
                s_["Sharpe ratio"] = risk.sharpe_ratio(res["daily_returns"], rf)
                s_["Avg turnover / rebalance"] = res["avg_turnover"]
                s_["Cost drag (CAGR pts)"] = (bt.summarize(gross["daily_returns"])["CAGR"] - s_["CAGR"]
                                              if gross else np.nan)
                stats[name] = s_

            with st.spinner("Running walk-forward backtests..."):
                for name in strategies:
                    fn = bt.strategy(name, fixed_weights=weights, cons=cons, shrinkage=shrink,
                                     target_vol=target_vol)
                    record(name, bt.run_backtest(bt_prices, fn, freq, cost_bps=bt_cost),
                           bt.run_backtest(bt_prices, fn, freq, cost_bps=0))
                if show_insample:
                    full = bt_prices.pct_change().dropna()
                    mu_f, cov_f = opt.estimate_inputs(full, shrink)
                    w_cheat = opt.max_sharpe(mu_f, cov_f, cons, rf=rf)
                    record("In-sample Max Sharpe (cheat)",
                           bt.run_backtest(bt_prices, lambda h_: w_cheat, freq, cost_bps=bt_cost))
                record(f"{benchmark} buy & hold",
                       bt.run_backtest(bench_px, lambda h_: pd.Series({benchmark: 1.0}), None, cost_bps=bt_cost))

            fig = go.Figure()
            for i, (name, eq) in enumerate(curves.items()):
                dash = "dot" if "cheat" in name else ("dash" if "buy & hold" in name else "solid")
                color = NEUTRAL if "buy & hold" in name else C[i % len(C)]
                fig.add_scatter(x=eq.index, y=eq * portfolio_value, name=name,
                                line=dict(width=2, dash=dash, color=color), hovertemplate="%{y:$,.0f}")
            fig.update_layout(yaxis_tickformat="$,.0f")
            fig = style_fig(fig, 440, title=f"Growth of {usd(portfolio_value)}, after costs")
            show(fig)
            stats_df = pd.DataFrame(stats).T.drop(columns=["Sharpe (rf=0)"], errors="ignore")
            stats_view = stats_df.style.format({
                "CAGR": fmt("{:.2%}"), "Volatility": fmt("{:.2%}"), "Sharpe ratio": fmt("{:.2f}"),
                "Max drawdown": fmt("{:.1%}"),
                "Total return": fmt("{:.1%}"), "Avg turnover / rebalance": fmt("{:.1%}"),
                "Cost drag (CAGR pts)": fmt("{:.2%}")}, na_rep="–")
            st.dataframe(stats_view, width="stretch")
            st.session_state.update(bt_key=bt_key, bt_fig=fig, bt_stats=stats_view, bt_table=stats_df)
            st.caption("If the in-sample line beats every walk-forward line, that gap is overfitting you "
                       "would never have earned in real life.")

# ============================================================ STRESS TAB
with tab_stress:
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
    st.dataframe(hist_view.style.format({"Portfolio return": fmt("{:.1%}"), "Profit / loss": usd,
                                         f"{benchmark} return": fmt("{:.1%}")}, na_rep="–"), width="stretch")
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

# ============================================================== ABOUT TAB
with tab_about:
    st.markdown((Path(__file__).parent / "docs" / "METHOD.md").read_text(encoding="utf-8"))

# ================================================================ export
summary = pd.Series({
    "Data source": "Yahoo Finance" if used == "live" else "Synthetic sample",
    "Period": f"{asset_prices.index[0]:%Y-%m-%d} to {asset_prices.index[-1]:%Y-%m-%d}",
    "Portfolio value": portfolio_value, "Benchmark": benchmark, "Risk-free rate": rf,
    "Annual volatility": rep["ann_vol"], "Beta": rep["beta"],
    "Max drawdown": rep["drawdown"].max_drawdown,
    f"Historical VaR {confidence:.0%} {hz} ($)": rep["hist_var"] * portfolio_value,
    f"Monte Carlo VaR {confidence:.0%} {hz} ($)": rep["mc_var"] * portfolio_value,
    "Expected shortfall ($)": rep["hist_es"] * portfolio_value,
    "VaR backtest breaches": var_bt["n_exceptions"], "Kupiec p-value": var_bt["kupiec_pvalue"],
}, name="value")
sheets = {
    "Summary": summary, "Performance": perf, "Holdings": per, "Correlation": rep["corr"],
    "VaR methods": var_tbl, "Optimizer": comp, "Rebalance trades": table, "Stress - historical": hist,
    "Stress - custom": custom, "Factor betas": betas,
    "Daily returns": pd.DataFrame({"Portfolio": rep["portfolio_returns"], benchmark: rep["benchmark_returns"]}),
}
if "bt_table" in st.session_state and st.session_state.get("bt_key") == bt_key:
    sheets["Backtest"] = st.session_state["bt_table"]
download_slot.download_button("Download Excel report", to_excel(sheets),
                              file_name=f"portfolio_risk_report_{pd.Timestamp.today():%Y%m%d}.xlsx",
                              mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                              icon=":material/download:", width="stretch")
