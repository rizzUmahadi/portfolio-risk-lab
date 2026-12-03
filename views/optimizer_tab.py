"""Optimizer, rebalancer and backtest tab."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from riskkit import backtest as bt
from riskkit import optimize as opt
from riskkit import risk
from ui import NEUTRAL, C, fmt, num, pct, show, style_fig, text_table, usd, usd_signed
from views.cache import cached_optimize
from views.context import Context


def render(ctx: Context) -> dict:
    rep = ctx.rep
    weights = ctx.weights
    sectors = ctx.sectors
    tickers = ctx.tickers
    benchmark = ctx.benchmark
    rf = ctx.rf
    portfolio_value = ctx.portfolio_value
    lookback_years = ctx.lookback_years
    asset_prices = ctx.asset_prices
    prices_all = ctx.prices_all
    used = ctx.used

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
        return {"comp": None, "trades": None, "bt_key": None}
    if method == "Risk parity":
        err = opt.risk_parity_error(w_opt, cov)
        if err > 0.005:
            st.caption(f"The caps make exact risk parity impossible. This is the closest feasible mix: "
                       f"every holding's risk share is within {err:.1%} of equal.")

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
                   f"{usd(summ['est_cost'])}. Cash left after trades and costs: {usd(summ['cash_after'])}.")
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
    st.caption("Walk-forward: on each rebalance date the optimizer only sees the previous 12 months, "
               "and costs are charged on every trade. The dotted line is the best *fixed* mix chosen "
               "with hindsight (look-ahead bias), for reference.")
    b1, b2, b3 = st.columns(3)
    strategies = b1.multiselect("Strategies", bt.STRATEGIES,
                                default=["Fixed weights", "Minimum variance", "Risk parity", "Max Sharpe"])
    freq_label = b2.selectbox("Rebalance", list(bt.REBALANCE_FREQ), index=1)
    bt_cost = b2.number_input("Cost per trade (bps)", 0.0, 200.0, 10.0, 1.0, key="bt_cost")
    show_insample = b3.checkbox("Show best fixed mix in hindsight", value=True)
    bt_years = b3.slider("Backtest years", 3, 18, min(10, lookback_years + 5))

    bt_key = (tuple(tickers), tuple(weights.round(4)), tuple(strategies), freq_label, bt_cost, show_insample,
              bt_years, method, max_w, min_w, shrink, target_vol, tuple(sorted(sector_caps.items())), used, rf)
    run_now = st.button("Run backtest", type="primary", icon=":material/play_arrow:")
    if not run_now and st.session_state.get("bt_key") == bt_key:
        show(st.session_state["bt_fig"])
        st.dataframe(st.session_state["bt_stats"], width="stretch",
                     column_config=st.session_state.get("bt_cfg"))
    elif not run_now and "bt_key" in st.session_state:
        st.caption("Settings changed. Press **Run backtest** to update.")
    if run_now:
        bt_start = pd.Timestamp.today().normalize() - pd.DateOffset(years=bt_years + 1)
        bt_prices = prices_all.loc[prices_all.index >= bt_start, tickers].dropna()
        bench_px = prices_all.loc[bt_prices.index, [benchmark]].dropna()
        if len(bt_prices) < 252 + 60:
            st.error("Not enough shared history for a backtest: it needs a full 12-month training window "
                     "plus a test period. Reduce the years or change holdings.")
        else:
            freq = bt.REBALANCE_FREQ[freq_label]
            curves, stats = {}, {}

            def record(name, res, gross=None, promised=None):
                curves[name] = res["equity"]
                s_ = bt.summarize(res["daily_returns"])
                s_["Promised Sharpe"] = float(np.mean(promised)) if promised else np.nan
                s_["Sharpe ratio"] = risk.sharpe_ratio(res["daily_returns"], rf)
                s_["Avg turnover / rebalance"] = res["avg_turnover"]
                s_["Cost drag (CAGR pts)"] = (bt.summarize(gross["daily_returns"])["CAGR"] - s_["CAGR"]
                                              if gross else np.nan)
                stats[name] = s_

            try:
                with st.spinner("Running walk-forward backtests..."):
                    for name in strategies:
                        base = bt.strategy(name, fixed_weights=weights, cons=cons, shrinkage=shrink,
                                           target_vol=target_vol)
                        promised = []

                        def fn(hist, base=base, promised=promised):
                            # what the optimizer expected, judged on its own training window
                            w_ = base(hist)
                            mu_h, cov_h = opt.estimate_inputs(hist, shrink)
                            promised.append(opt.portfolio_stats(w_, mu_h, cov_h, rf)["sharpe"])
                            return w_

                        res_net = bt.run_backtest(bt_prices, fn, freq, cost_bps=bt_cost)
                        n_promised = len(promised)
                        res_gross = bt.run_backtest(bt_prices, fn, freq, cost_bps=0)
                        record(name, res_net, res_gross, promised[:n_promised])
                    if show_insample:
                        # look-ahead on purpose: estimated on exactly the days being tested
                        test_rets = bt_prices.pct_change().dropna().iloc[252:]
                        mu_f, cov_f = opt.estimate_inputs(test_rets, shrink)
                        w_hindsight = opt.max_sharpe(mu_f, cov_f, cons, rf=rf)
                        record("Best fixed mix in hindsight",
                               bt.run_backtest(bt_prices, lambda h_: w_hindsight, freq, cost_bps=bt_cost))
                    record(f"{benchmark} buy & hold",
                           bt.run_backtest(bench_px, lambda h_: pd.Series({benchmark: 1.0}), None, cost_bps=bt_cost))
            except ValueError as e:
                st.error(f"Backtest failed: {e}")
                return {"comp": comp, "trades": table, "bt_key": bt_key}
            test_start = next(iter(curves.values())).index[0]
            st.caption(f"Training starts {bt_prices.index[0]:%b %Y}; the test period runs "
                       f"{test_start:%d %b %Y} to {bt_prices.index[-1]:%d %b %Y}.")

            fig = go.Figure()
            for i, (name, eq) in enumerate(curves.items()):
                dash = "dot" if "hindsight" in name else ("dash" if "buy & hold" in name else "solid")
                color = NEUTRAL if "buy & hold" in name else C[i % len(C)]
                fig.add_scatter(x=eq.index, y=eq * portfolio_value, name=name,
                                line=dict(width=2, dash=dash, color=color), hovertemplate="%{y:$,.0f}")
            fig.update_layout(yaxis_tickformat="$,.0f")
            fig = style_fig(fig, 440, title=f"Growth of {usd(portfolio_value)}, after costs")
            show(fig)
            stats_df = pd.DataFrame(stats).T.drop(columns=["Sharpe (rf=0)"], errors="ignore").astype(float)
            stats_view, stats_cfg = text_table(stats_df, {
                "CAGR": "{:.2%}", "Volatility": "{:.2%}", "Max drawdown": "{:.1%}", "Total return": "{:.1%}",
                "Promised Sharpe": "{:.2f}", "Sharpe ratio": "{:.2f}", "Avg turnover / rebalance": "{:.1%}",
                "Cost drag (CAGR pts)": "{:.2%}"})
            st.dataframe(stats_view, width="stretch", column_config=stats_cfg)
            st.session_state.update(bt_key=bt_key, bt_fig=fig, bt_stats=stats_view, bt_table=stats_df,
                                    bt_cfg=stats_cfg)
            st.caption("**Promised Sharpe** is what the optimizer expected each time it ran, measured on "
                       "its own training data. **Sharpe ratio** is what it delivered on the following, "
                       "unseen months. The gap between the two is estimation error and overfitting. "
                       "It's usually large for Max Sharpe, which relies most on noisy expected returns.")
    return {"comp": comp, "trades": table, "bt_key": bt_key}
