"""Portfolio Risk Lab: Streamlit front end.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import date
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

st.set_page_config(page_title="Portfolio Risk Lab", page_icon="📉", layout="wide")

# Categorical palette (fixed order, colorblind-checked) and roles.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LOSS, GAIN, NEUTRAL = "#ec4647", "#257de0", "#9c9c9c"
DIVERGING = [[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]]

PRESETS = {
    "Your example: Apple / S&P 500 / Treasuries": {"AAPL": 40, "SPY": 30, "TLT": 30},
    "Diversified ETFs": {"SPY": 30, "EFA": 15, "EEM": 10, "IEF": 20, "TLT": 10, "GLD": 10, "VNQ": 5},
    "Tech heavy": {"AAPL": 15, "MSFT": 15, "NVDA": 15, "GOOGL": 10, "AMZN": 10, "SPY": 20, "TLT": 15},
    "Classic 60/40": {"SPY": 60, "AGG": 40},
}
HISTORY_START = "2006-01-01"   # far enough back for the 2008 stress scenario

st.markdown("<style>section[data-testid='stSidebar']{min-width:380px}</style>", unsafe_allow_html=True)


def pct(x, d=1):
    return "n/a" if x is None or pd.isna(x) else f"{x:.{d}%}"


def usd(x):
    if x is None or pd.isna(x):
        return "n/a"
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def usd_signed(x):
    return usd(x) if x < 0 else "+" + usd(x)


def style_fig(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.15), hovermode="x unified",
                      font=dict(size=13))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zerolinecolor="rgba(128,128,128,0.4)")
    return fig


@st.cache_data(ttl=12 * 3600, show_spinner="Downloading prices...")
def load_prices(tickers: tuple[str, ...], start: str, source: str):
    return get_prices(list(tickers), start, None, source)


# =================================================================== sidebar
with st.sidebar:
    st.header("Your portfolio")
    preset = st.selectbox("Start from", list(PRESETS))
    if st.session_state.get("_preset") != preset:
        st.session_state["_preset"] = preset
        st.session_state["holdings"] = pd.DataFrame(
            [{"Ticker": t, "Weight %": w, "Sector": sector_of(t)} for t, w in PRESETS[preset].items()])
    holdings = st.data_editor(st.session_state["holdings"], num_rows="dynamic", width="stretch",
                              key=f"editor_{preset}",
                              column_config={"Weight %": st.column_config.NumberColumn(min_value=0, max_value=100, step=1)})
    portfolio_value = st.number_input("Portfolio value ($)", 1_000, 100_000_000, 100_000, step=10_000)
    benchmark = st.text_input("Benchmark (market)", "SPY").upper().strip()
    lookback_years = st.slider("History used for risk (years)", 1, 15, 5)

    st.header("VaR settings")
    confidence = st.select_slider("Confidence", [0.90, 0.95, 0.975, 0.99], value=0.95,
                                  format_func=lambda c: f"{c:.1%}")
    horizon = st.select_slider("Horizon (trading days)", [1, 5, 10, 21], value=1)
    n_sims = st.select_slider("Monte Carlo scenarios", [1_000, 5_000, 10_000, 50_000], value=10_000)
    mc_dist = st.radio("Monte Carlo distribution", ["t", "normal"], horizontal=True,
                       format_func=lambda d: "Student-t (fat tails)" if d == "t" else "Normal")

    st.header("Data")
    source_label = st.radio("Price source", ["Yahoo Finance (live)", "Sample data (offline)"],
                            index=1 if os.environ.get("RISKKIT_OFFLINE") else 0)
    source = "auto" if source_label.startswith("Yahoo") else "sample"

# --------------------------------------------------------------- validate
h = holdings.dropna(subset=["Ticker"]).copy()
h["Ticker"] = h["Ticker"].astype(str).str.upper().str.strip()
h = h[(h["Ticker"] != "") & (h["Weight %"].fillna(0) > 0)]
h = h.groupby("Ticker", as_index=False).agg({"Weight %": "sum", "Sector": "first"})
if h.empty:
    st.warning("Add at least one holding with a positive weight.")
    st.stop()
weights = pd.Series(h["Weight %"].to_numpy(dtype=float), index=h["Ticker"])
weights = weights / weights.sum()
sectors = dict(zip(h["Ticker"], h["Sector"].fillna("Other")))
tickers = list(weights.index)

all_tickers = tuple(sorted(set(tickers) | {benchmark, RATES_TICKER}))
prices_all, used = load_prices(all_tickers, HISTORY_START, source)

st.title("Portfolio Risk Lab")
if used == "sample":
    st.info("Showing **synthetic sample data**, not real prices. Results illustrate the method only. "
            "Switch the price source to Yahoo Finance when you're online.", icon="ℹ️")

missing = [t for t in tickers + [benchmark] if t not in prices_all or prices_all[t].dropna().empty]
if missing:
    st.error(f"No price data for: {', '.join(missing)}. Check the ticker symbols.")
    st.stop()

start_risk = pd.Timestamp.today().normalize() - pd.DateOffset(years=lookback_years)
prices = prices_all.loc[prices_all.index >= start_risk]
asset_prices = prices[tickers].dropna()
if len(asset_prices) < 60:
    st.error("Not enough overlapping price history for these holdings. Try fewer years or other tickers.")
    st.stop()
first_common = asset_prices.index[0]
if first_common > start_risk + pd.Timedelta(days=10):
    young = prices[tickers].apply(lambda s: s.first_valid_index()).idxmax()
    st.caption(f"Note: {young} has history only from {first_common:%b %Y}, "
               "so risk is measured from that date.")

st.caption(f"{len(tickers)} holdings · {usd(portfolio_value)} · data {asset_prices.index[0]:%d %b %Y} "
           f"to {asset_prices.index[-1]:%d %b %Y} · benchmark {benchmark}")

tab_risk, tab_opt, tab_stress, tab_about = st.tabs(
    ["📊 Risk dashboard", "⚙️ Optimizer & rebalancer", "🌪️ Stress tests", "📘 Method notes"])

alpha = 1 - confidence
rep = risk.risk_report(asset_prices, weights, prices[benchmark], portfolio_value,
                       alpha=alpha, horizon_days=horizon, n_sims=n_sims, mc_dist=mc_dist)

# ============================================================ RISK TAB
with tab_risk:
    hz = "1-day" if horizon == 1 else f"{horizon}-day"
    k = st.columns(6)
    k[0].metric("Volatility (annual)", pct(rep["ann_vol"]),
                help="Standard deviation of daily returns x sqrt(252).")
    k[1].metric(f"Beta vs {benchmark}", f"{rep['beta']:.2f}",
                help="1.2 means the portfolio moves about 20% more than the market.")
    k[2].metric("Max drawdown", pct(rep["drawdown"].max_drawdown),
                help="Worst fall from a peak to a later low in this period.")
    k[3].metric(f"VaR {confidence:.0%} · history", usd(rep["hist_var"] * portfolio_value),
                help=f"{hz} Value at Risk: on the worst {alpha:.1%} of past {hz} periods, losses were at least this much.")
    k[4].metric(f"VaR {confidence:.0%} · simulated", usd(rep["mc_var"] * portfolio_value),
                help=f"{hz} Value at Risk from {n_sims:,} Monte Carlo scenarios.")
    k[5].metric("Expected shortfall", usd(rep["hist_es"] * portfolio_value),
                help="Average loss on the days that were worse than the VaR (historical).")

    st.markdown(
        f"**In plain English:** on a bad {hz.replace('-', ' ')} (the worst {alpha:.0%}), this portfolio "
        f"could lose about **{usd(rep['hist_var'] * portfolio_value)}** based on history, or "
        f"**{usd(rep['mc_var'] * portfolio_value)}** in the simulation. When it does go past that line, "
        f"the average loss is about **{usd(rep['hist_es'] * portfolio_value)}**.")

    # ---- growth and drawdown
    c1, c2 = st.columns(2)
    growth = pd.DataFrame({"Portfolio": (1 + rep["portfolio_returns"]).cumprod() * portfolio_value,
                           benchmark: (1 + rep["benchmark_returns"].fillna(0)).cumprod() * portfolio_value})
    fig = go.Figure()
    for i, col in enumerate(growth.columns):
        fig.add_scatter(x=growth.index, y=growth[col], name=col, line=dict(width=2, color=C[i]))
    fig.update_layout(title="Growth of your portfolio vs the market", yaxis_tickprefix="$")
    c1.plotly_chart(style_fig(fig), width="stretch")

    dd = rep["drawdown_series"]
    fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", name="Drawdown",
                               line=dict(color=LOSS, width=1.5)))
    d = rep["drawdown"]
    fig.add_annotation(x=d.trough_date, y=d.max_drawdown, text=f"Max {pct(d.max_drawdown)}",
                       showarrow=True, arrowhead=2)
    fig.update_layout(title="Drawdown: how far below the last peak", yaxis_tickformat=".0%")
    c2.plotly_chart(style_fig(fig), width="stretch")

    # ---- risk contribution and correlation
    c1, c2 = st.columns(2)
    rc = rep["risk_contrib"].sort_values("pct_of_risk", ascending=False)
    fig = go.Figure()
    fig.add_bar(x=rc.index, y=rc["weight"], name="Share of money", marker_color=C[0])
    fig.add_bar(x=rc.index, y=rc["pct_of_risk"], name="Share of risk", marker_color=C[1])
    fig.update_layout(title="Where your risk comes from", barmode="group", yaxis_tickformat=".0%",
                      bargap=0.3, bargroupgap=0.08, hovermode="closest")
    c1.plotly_chart(style_fig(fig), width="stretch")
    top = rc.index[0]
    c1.caption(f"**{top}** is {pct(rc.loc[top, 'weight'], 0)} of your money but "
               f"{pct(rc.loc[top, 'pct_of_risk'], 0)} of your risk.")

    corr = rep["corr"]
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale=DIVERGING,
                    aspect="auto")
    fig.update_layout(title="Correlation of daily returns", hovermode="closest")
    c2.plotly_chart(style_fig(fig), width="stretch")
    c2.caption(f"Average pairwise correlation {rep['avg_corr']:.2f}. Diversification ratio "
               f"{rep['diversification_ratio']:.2f} (1.0 = no diversification benefit).")

    # ---- VaR distributions
    c1, c2 = st.columns(2)
    pr = rep["portfolio_returns"]
    if horizon > 1:
        pr = ((1 + pr).rolling(horizon).apply(np.prod, raw=True) - 1).dropna()
    fig = go.Figure(go.Histogram(x=pr, nbinsx=80, marker_color=C[0], name="Past returns"))
    fig.add_vline(x=-rep["hist_var"], line=dict(color=LOSS, dash="dash", width=2),
                  annotation_text=f"VaR {pct(-rep['hist_var'])}", annotation_position="top left")
    fig.update_layout(title=f"Historical {hz} returns", xaxis_tickformat=".1%", hovermode="closest",
                      showlegend=False)
    c1.plotly_chart(style_fig(fig), width="stretch")

    fig = go.Figure(go.Histogram(x=rep["mc_sims"], nbinsx=80, marker_color=C[2], name="Simulated"))
    fig.add_vline(x=-rep["mc_var"], line=dict(color=LOSS, dash="dash", width=2),
                  annotation_text=f"VaR {pct(-rep['mc_var'])}", annotation_position="top left")
    fig.update_layout(title=f"Monte Carlo {hz} returns ({n_sims:,} scenarios)",
                      xaxis_tickformat=".1%", hovermode="closest", showlegend=False)
    c2.plotly_chart(style_fig(fig), width="stretch")

    var_tbl = pd.DataFrame({
        "VaR": [rep["hist_var"], rep["param_var"], rep["mc_var"]],
        "Expected shortfall": [rep["hist_es"], np.nan, rep["mc_es"]],
    }, index=["Historical", "Parametric (normal)", f"Monte Carlo ({mc_dist})"])
    var_tbl["VaR $"] = var_tbl["VaR"] * portfolio_value
    var_tbl["ES $"] = var_tbl["Expected shortfall"] * portfolio_value
    st.subheader("VaR methods compared")
    st.dataframe(var_tbl.style.format({"VaR": "{:.2%}", "Expected shortfall": "{:.2%}",
                                       "VaR $": "${:,.0f}", "ES $": "${:,.0f}"}, na_rep="–"),
                 width="stretch")
    st.caption("If the historical VaR is well above the normal (parametric) VaR, returns have "
               "fatter tails than a bell curve assumes.")

    # ---- rolling vol and per-asset table
    roll = rep["portfolio_returns"].rolling(63).std() * np.sqrt(252)
    fig = go.Figure(go.Scatter(x=roll.index, y=roll, line=dict(color=C[0], width=2), name="Rolling vol"))
    fig.add_hline(y=rep["ann_vol"], line=dict(color=NEUTRAL, dash="dot"),
                  annotation_text="full-period average")
    fig.update_layout(title="Rolling 3-month volatility: risk is not constant", yaxis_tickformat=".0%",
                      showlegend=False)
    st.plotly_chart(style_fig(fig, 300), width="stretch")

    st.subheader("Per holding")
    per = pd.DataFrame({
        "Weight": weights, "Volatility": rep["asset_vols"], f"Beta vs {benchmark}": rep["asset_betas"],
        "Share of risk": rep["risk_contrib"]["pct_of_risk"], "Sector": pd.Series(sectors),
    })
    st.dataframe(per.style.format({"Weight": "{:.1%}", "Volatility": "{:.1%}",
                                   f"Beta vs {benchmark}": "{:.2f}", "Share of risk": "{:.1%}"}),
                 width="stretch")

# ========================================================= OPTIMIZER TAB
with tab_opt:
    st.subheader("1. Find a better mix")
    o1, o2, o3 = st.columns(3)
    method = o1.selectbox("Objective", ["Max Sharpe", "Minimum variance", "Target volatility", "Risk parity"])
    target_vol = o1.slider("Target volatility", 0.03, 0.40, 0.12, 0.01, format="%.2f",
                           disabled=method != "Target volatility")
    max_w = o2.slider("Max weight per holding", 0.05, 1.0, 1.0 if len(tickers) <= 3 else 0.35, 0.05,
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

    mu, cov = opt.estimate_inputs(rep["returns"], shrinkage=shrink, mu_method=mu_method)
    try:
        if method == "Max Sharpe":
            w_opt = opt.max_sharpe(mu, cov, cons)
        elif method == "Minimum variance":
            w_opt = opt.min_variance(cov, cons)
        elif method == "Target volatility":
            w_opt = opt.max_return_for_vol(mu, cov, target_vol, cons)
        else:
            w_opt = opt.risk_parity(cov)
            if sector_caps or max_w < 1 or min_w > 0:
                st.caption("Risk parity ignores weight and sector caps: it is fully set by the risk budgets.")
        frontier = opt.efficient_frontier(mu, cov, cons, n_points=25)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    s_cur = opt.portfolio_stats(weights, mu, cov)
    s_opt = opt.portfolio_stats(w_opt, mu, cov)
    m = st.columns(3)
    m[0].metric("Expected return", pct(s_opt["return"]), f"{(s_opt['return'] - s_cur['return']) * 100:+.1f} pts")
    m[1].metric("Volatility", pct(s_opt["vol"]), f"{(s_opt['vol'] - s_cur['vol']) * 100:+.1f} pts",
                delta_color="inverse")
    m[2].metric("Sharpe (rf=0)", f"{s_opt['sharpe']:.2f}", f"{s_opt['sharpe'] - s_cur['sharpe']:+.2f}")

    c1, c2 = st.columns(2)
    comp = pd.DataFrame({"Current": weights, "Suggested": w_opt}).fillna(0)
    fig = go.Figure()
    fig.add_bar(x=comp.index, y=comp["Current"], name="Current", marker_color=C[0])
    fig.add_bar(x=comp.index, y=comp["Suggested"], name="Suggested", marker_color=C[1])
    fig.update_layout(title="Current vs suggested weights", barmode="group", yaxis_tickformat=".0%",
                      hovermode="closest", bargap=0.3, bargroupgap=0.08)
    c1.plotly_chart(style_fig(fig), width="stretch")

    fig = go.Figure()
    fig.add_scatter(x=frontier["vol"], y=frontier["return"], mode="lines", name="Efficient frontier",
                    line=dict(color=C[0], width=2))
    av = np.sqrt(np.diag(cov))
    fig.add_scatter(x=av, y=mu, mode="markers+text", text=list(cov.index), textposition="top center",
                    name="Single holdings", marker=dict(color=NEUTRAL, size=9))
    fig.add_scatter(x=[s_cur["vol"]], y=[s_cur["return"]], mode="markers", name="Current",
                    marker=dict(color=C[0], size=14, symbol="circle", line=dict(width=2, color="white")))
    fig.add_scatter(x=[s_opt["vol"]], y=[s_opt["return"]], mode="markers", name="Suggested",
                    marker=dict(color=C[1], size=16, symbol="star", line=dict(width=2, color="white")))
    fig.update_layout(title="Risk vs expected return", xaxis_title="Volatility", yaxis_title="Expected return",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%", hovermode="closest")
    c2.plotly_chart(style_fig(fig), width="stretch")
    st.caption("Expected returns from past averages are very noisy. Small changes in them can swing the "
               "suggested weights a lot, which is why the caps and shrinkage above matter.")

    # ---------------------------------------------------------- rebalancer
    st.divider()
    st.subheader("2. Rebalance: which trades get you back on target?")
    last_px = asset_prices.iloc[-1]
    year_ago = asset_prices.iloc[max(0, len(asset_prices) - 253)]
    default_shares = (weights * portfolio_value / year_ago).round()
    st.caption("Default holdings assume you bought your target mix one year ago and let it drift. "
               "Edit the share counts to match your real account.")
    r1, r2 = st.columns([2, 1])
    with r1:
        shares_df = st.data_editor(pd.DataFrame({"Ticker": tickers, "Shares": default_shares.to_numpy()}),
                                   hide_index=True, key=f"shares_{'-'.join(tickers)}", disabled=["Ticker"])
    with r2:
        target_choice = st.radio("Rebalance to", ["Your target weights", "Suggested weights"])
        band = st.slider("Tolerance band", 0.0, 0.10, 0.03, 0.01, format="%.2f",
                         help="Only trade when some holding is this far off target.")
        cost_bps = st.number_input("Trading cost (basis points)", 0.0, 100.0, 5.0, 1.0)
        cash = st.number_input("Extra cash to invest ($)", 0.0, 1e9, 0.0, 1000.0)
    target_w = weights if target_choice.startswith("Your") else w_opt
    shares = pd.Series(shares_df["Shares"].to_numpy(dtype=float), index=shares_df["Ticker"])
    table, summ = opt.rebalance_trades(shares, last_px, target_w, cash=cash, band=band, cost_bps=cost_bps)
    if summ["rebalance_needed"]:
        st.success(f"Rebalance: largest drift is {pct(summ['max_drift'])} (band {pct(band, 0)}). "
                   f"Turnover {pct(summ['turnover'])}, estimated cost {usd(summ['est_cost'])}.")
    else:
        st.info(f"No trade needed: largest drift {pct(summ['max_drift'])} is inside the {pct(band, 0)} band.")
    trades_view = table[["action", "trade_shares", "trade_value", "price", "current_weight",
                         "target_weight", "new_weight"]].rename(columns={
        "action": "Action", "trade_shares": "Shares to trade", "trade_value": "Trade value", "price": "Last price",
        "current_weight": "Weight now", "target_weight": "Target", "new_weight": "Weight after"})
    st.dataframe(trades_view.style.format({
        "Shares to trade": "{:+,.0f}", "Trade value": usd_signed, "Last price": "${:,.2f}",
        "Weight now": "{:.1%}", "Target": "{:.1%}", "Weight after": "{:.1%}"}), width="stretch")

    # ------------------------------------------------------------ backtest
    st.divider()
    st.subheader("3. Backtest: would this have worked?")
    st.caption("Walk-forward: on each rebalance date, the optimizer only sees the past 12 months. "
               "Costs are charged on every trade. The 'in-sample' line shows the cheat: weights chosen "
               "with knowledge of the whole period.")
    b1, b2, b3 = st.columns(3)
    strategies = b1.multiselect("Strategies", bt.STRATEGIES,
                                default=["Fixed weights", "Minimum variance", "Risk parity", "Max Sharpe"])
    freq_label = b2.selectbox("Rebalance", list(bt.REBALANCE_FREQ), index=1)
    bt_cost = b2.number_input("Cost per trade (bps)", 0.0, 200.0, 10.0, 1.0, key="bt_cost")
    show_insample = b3.checkbox("Show in-sample Max Sharpe (look-ahead bias)", value=True)
    bt_years = b3.slider("Backtest years", 3, 18, min(10, lookback_years + 5))

    bt_key = (tuple(tickers), tuple(weights.round(4)), tuple(strategies), freq_label, bt_cost, show_insample,
              bt_years, method, max_w, min_w, shrink, target_vol, tuple(sorted(sector_caps.items())), used)
    run_now = st.button("Run backtest", type="primary")
    if not run_now and st.session_state.get("bt_key") == bt_key:
        st.plotly_chart(st.session_state["bt_fig"], width="stretch")
        st.dataframe(st.session_state["bt_stats"], width="stretch")
    elif not run_now and "bt_key" in st.session_state:
        st.caption("Settings changed. Press Run backtest to update.")
    if run_now:
        bt_start = pd.Timestamp.today().normalize() - pd.DateOffset(years=bt_years + 1)
        bt_prices = prices_all.loc[prices_all.index >= bt_start, tickers].dropna()
        bench_px = prices_all.loc[bt_prices.index, [benchmark]].dropna()
        if len(bt_prices) < 300:
            st.error("Not enough shared history for a backtest. Reduce years or change holdings.")
        else:
            freq = bt.REBALANCE_FREQ[freq_label]
            curves, stats, net_gross = {}, {}, []
            with st.spinner("Running walk-forward backtests..."):
                for name in strategies:
                    fn = bt.strategy(name, fixed_weights=weights, cons=cons, shrinkage=shrink,
                                     target_vol=target_vol)
                    res = bt.run_backtest(bt_prices, fn, freq, cost_bps=bt_cost)
                    gross = bt.run_backtest(bt_prices, fn, freq, cost_bps=0)
                    curves[name] = res["equity"]
                    stats[name] = {**bt.summarize(res["daily_returns"]),
                                   "Avg turnover / rebalance": res["avg_turnover"],
                                   "Cost drag (CAGR pts)": bt.summarize(gross["daily_returns"])["CAGR"]
                                   - bt.summarize(res["daily_returns"])["CAGR"]}
                if show_insample:
                    full = bt_prices.pct_change().dropna()
                    mu_f, cov_f = opt.estimate_inputs(full, shrink)
                    w_cheat = opt.max_sharpe(mu_f, cov_f, cons)
                    res = bt.run_backtest(bt_prices, lambda h_: w_cheat, freq, cost_bps=bt_cost)
                    curves["In-sample Max Sharpe (cheat)"] = res["equity"]
                    stats["In-sample Max Sharpe (cheat)"] = {**bt.summarize(res["daily_returns"]),
                                                            "Avg turnover / rebalance": res["avg_turnover"],
                                                            "Cost drag (CAGR pts)": np.nan}
                bres = bt.run_backtest(bench_px, lambda h_: pd.Series({benchmark: 1.0}), None, cost_bps=bt_cost)
                curves[f"{benchmark} buy & hold"] = bres["equity"]
                stats[f"{benchmark} buy & hold"] = {**bt.summarize(bres["daily_returns"]),
                                                    "Avg turnover / rebalance": 0.0, "Cost drag (CAGR pts)": np.nan}

            fig = go.Figure()
            for i, (name, eq) in enumerate(curves.items()):
                dash = "dot" if "cheat" in name else ("dash" if "buy & hold" in name else "solid")
                color = NEUTRAL if "buy & hold" in name else C[i % len(C)]
                fig.add_scatter(x=eq.index, y=eq * portfolio_value, name=name,
                                line=dict(width=2, dash=dash, color=color))
            fig.update_layout(title="Growth of your money, after costs", yaxis_tickprefix="$")
            st.plotly_chart(style_fig(fig, 420), width="stretch")
            stats_view = pd.DataFrame(stats).T.style.format({
                "CAGR": "{:.2%}", "Volatility": "{:.2%}", "Sharpe (rf=0)": "{:.2f}", "Max drawdown": "{:.1%}",
                "Total return": "{:.1%}", "Avg turnover / rebalance": "{:.1%}",
                "Cost drag (CAGR pts)": "{:.2%}"}, na_rep="–")
            st.dataframe(stats_view, width="stretch")
            st.session_state.update(bt_key=bt_key, bt_fig=fig, bt_stats=stats_view)
            st.caption("If the in-sample line beats every walk-forward line, that gap is the overfitting "
                       "you would not get in real life.")

# ============================================================ STRESS TAB
with tab_stress:
    eq_r = prices[benchmark].pct_change(fill_method=None)
    dy = prices[RATES_TICKER].diff()
    betas = stress.factor_betas(rep["returns"], eq_r, dy)

    st.subheader("Historical crises replayed on today's portfolio")
    hist = stress.run_all_historical(prices_all, weights, portfolio_value, betas,
                                     prices_all[benchmark], prices_all[RATES_TICKER])
    fig = go.Figure()
    fig.add_bar(y=hist.index, x=hist["portfolio_return"], orientation="h", name="Your portfolio",
                marker_color=C[0])
    fig.add_bar(y=hist.index, x=hist["benchmark_return"], orientation="h", name=benchmark,
                marker_color=NEUTRAL)
    fig.update_layout(title="Return over each crisis window", xaxis_tickformat=".0%", barmode="group",
                      hovermode="closest", yaxis=dict(autorange="reversed"), bargap=0.3, bargroupgap=0.08)
    st.plotly_chart(style_fig(fig, 380), width="stretch")
    show = hist.rename(columns={"start": "Start", "end": "End", "portfolio_return": "Portfolio return",
                                "pnl": "Profit / loss", "benchmark_return": f"{benchmark} return",
                                "proxied_assets": "Estimated (no history)"})
    show.index.name = "Scenario"
    st.dataframe(show.style.format({"Portfolio return": "{:.1%}", "Profit / loss": usd,
                                    f"{benchmark} return": "{:.1%}"}, na_rep="–"), width="stretch")
    if (hist["proxied_assets"] != "").any():
        st.caption("Proxied assets had no price history in that window, so their move was estimated "
                   f"from their sensitivity to {benchmark} and to interest rates.")

    sc_name = st.selectbox("Look at one scenario", list(stress.SCENARIOS_BY_NAME))
    sc = stress.SCENARIOS_BY_NAME[sc_name]
    st.caption(f"{sc.start} to {sc.end}. {sc.description}")
    detail = stress.historical_stress(prices_all, weights, sc, portfolio_value, betas,
                                      prices_all[benchmark], prices_all[RATES_TICKER])

    def position_chart(tbl, title):
        t = tbl.sort_values("pnl")
        fig = go.Figure(go.Bar(y=t.index, x=t["pnl"], orientation="h",
                               marker_color=[LOSS if v < 0 else GAIN for v in t["pnl"]],
                               customdata=np.c_[t["asset_return"], t["method"]],
                               hovertemplate="%{y}: $%{x:,.0f}<br>asset move %{customdata[0]:.1%}"
                                             "<br>%{customdata[1]}<extra></extra>"))
        fig.update_layout(title=title, xaxis_tickprefix="$", hovermode="closest", showlegend=False)
        return style_fig(fig, 80 + 45 * len(t))

    c1, c2 = st.columns([2, 1])
    c1.plotly_chart(position_chart(detail, f"Profit / loss by position: {sc_name}"), width="stretch")
    c2.metric("Estimated portfolio loss", usd(detail["pnl"].sum()), pct(detail["pnl"].sum() / portfolio_value))
    c2.dataframe(detail[["asset_return", "pnl", "method"]].rename(
        columns={"asset_return": "Move", "pnl": "Profit / loss", "method": "Source"}).style.format(
        {"Move": "{:.1%}", "Profit / loss": usd}), width="stretch")

    st.divider()
    st.subheader("Custom scenario")
    preset_sc = st.selectbox("Preset", ["(set your own)"] + list(stress.PRESET_SHOCKS))
    d_eq, d_rt = stress.PRESET_SHOCKS.get(preset_sc, (-0.20, 2.0))
    s1, s2 = st.columns(2)
    eq_shock = s1.slider(f"Stock market move ({benchmark})", -0.6, 0.3, d_eq, 0.01, format="%.2f",
                         key=f"eq_{preset_sc}")
    rate_shock = s2.slider("Change in 10-year yield (percentage points)", -3.0, 4.0, d_rt, 0.25,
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
    c1.plotly_chart(position_chart(custom, f"Stocks {eq_shock:+.0%}, rates {rate_shock:+.2f}pp"),
                    width="stretch")
    c2.metric("Estimated portfolio loss", usd(custom["pnl"].sum()), pct(custom["pnl"].sum() / portfolio_value))
    worst = custom["pnl"].idxmin()
    if custom["pnl"].sum() < 0:
        c2.caption(f"**{worst}** drives {pct(custom.loc[worst, 'share_of_loss'], 0)} of the loss.")
    c2.dataframe(custom[["asset_return", "pnl", "method"]].rename(
        columns={"asset_return": "Move", "pnl": "Profit / loss", "method": "Source"}).style.format(
        {"Move": "{:.1%}", "Profit / loss": usd}), width="stretch")

    with st.expander("Factor model behind the custom scenarios"):
        st.markdown(f"Each holding's daily return is regressed on {benchmark}'s return and the daily change "
                    "in the 10-year Treasury yield, over the history window you picked. "
                    "`rate_beta` is the % move per 1 percentage point rise in yields (bonds are negative). "
                    "Low R² means the two factors explain little of that asset, so treat its estimate with care.")
        st.dataframe(betas.style.format({"equity_beta": "{:.2f}", "rate_beta": "{:.3f}", "r_squared": "{:.2f}"}),
                     width="stretch")

# ============================================================== ABOUT TAB
with tab_about:
    st.markdown((Path(__file__).parent / "docs" / "METHOD.md").read_text(encoding="utf-8"))

st.caption(f"Built with yfinance, pandas, NumPy, cvxpy and Streamlit · {date.today():%Y}")
