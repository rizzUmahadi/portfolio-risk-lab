"""Walk-forward backtest with periodic rebalancing and transaction costs.

Honesty rules this module follows:
1. No look-ahead. On each rebalance date the strategy only sees prices up to
   the previous trading day.
2. Costs are charged on every trade (cost_bps per dollar traded).
3. Between rebalances the portfolio drifts with prices (it is not magically
   kept at target weights).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from . import optimize as opt
from .risk import annualized_return, annualized_vol, max_drawdown, sharpe_ratio

WeightFn = Callable[[pd.DataFrame], pd.Series]  # past returns -> target weights

REBALANCE_FREQ = {"Monthly": "ME", "Quarterly": "QE", "Yearly": "YE", "Never": None}


def rebalance_dates(index: pd.DatetimeIndex, freq: str | None) -> pd.DatetimeIndex:
    """First trading day of each period (plus the first day of the sample)."""
    if freq is None:
        return index[:1]
    periods = index.to_period(freq.rstrip("E"))
    firsts = index[~periods.duplicated()]
    return firsts


def run_backtest(prices: pd.DataFrame, weight_fn: WeightFn, freq: str | None = "ME",
                 cost_bps: float = 10.0, lookback_days: int = 252,
                 initial_value: float = 1.0, max_turnover: float | None = None) -> dict:
    """Simulate a strategy day by day.

    weight_fn receives the trailing `lookback_days` of returns available before
    the rebalance date and returns target weights.

    max_turnover caps one-way turnover (half the sum of absolute weight changes)
    per rebalance. If the full move to target would exceed it, the portfolio
    trades only part of the way: w + k (target - w) with k chosen so turnover
    equals the cap. The first purchase is not capped.
    """
    if max_turnover is not None and not 0 < max_turnover <= 1:
        raise ValueError("max_turnover must be between 0 and 1.")
    prices = prices.dropna()
    rets = prices.pct_change(fill_method=None).dropna()
    if len(rets) <= lookback_days + 20:
        raise ValueError(
            f"Backtest needs more than {lookback_days} days of training data plus a test period, "
            f"but only {len(rets)} days of shared history are available.")
    start_pos = lookback_days
    trade_days = rets.index[start_pos:]
    rb_dates = set(rebalance_dates(trade_days, freq))

    tickers = list(prices.columns)
    w = pd.Series(0.0, index=tickers)    # current weights (drifting)
    value = initial_value
    values, costs, turnovers, weights_hist = [], [], [], {}

    for day in trade_days:
        cost_today = 0.0
        if day in rb_dates:
            pos = rets.index.get_loc(day)
            history = rets.iloc[max(0, pos - lookback_days):pos]   # strictly before today
            target = weight_fn(history).reindex(tickers).fillna(0.0)
            target = target / target.sum()
            if max_turnover is not None and weights_hist:
                one_way = float((target - w).abs().sum()) / 2
                if one_way > max_turnover:
                    target = w + (max_turnover / one_way) * (target - w)
            traded = float((target - w).abs().sum())             # fraction of value traded
            cost_today = traded * cost_bps / 1e4
            value *= 1 - cost_today
            if weights_hist:          # the initial purchase is not "turnover"
                turnovers.append(traded / 2)
            w = target
            weights_hist[day] = target
        # apply today's returns and let weights drift
        r = rets.loc[day]
        growth = float((w * (1 + r)).sum())
        value *= growth
        w = w * (1 + r) / growth
        values.append(value)
        costs.append(cost_today)

    equity = pd.Series(values, index=trade_days, name="strategy")
    daily = equity.pct_change(fill_method=None).fillna(equity.iloc[0] / initial_value - 1)
    return {
        "equity": equity,
        "daily_returns": daily,
        "cost_drag": pd.Series(costs, index=trade_days),
        "weights": pd.DataFrame(weights_hist).T,
        "avg_turnover": float(np.mean(turnovers)) if turnovers else 0.0,
        "n_rebalances": len(turnovers),
    }


def summarize(daily: pd.Series) -> dict:
    dd = max_drawdown(daily)
    return {
        "CAGR": annualized_return(daily),
        "Volatility": float(annualized_vol(daily)),
        "Sharpe (rf=0)": sharpe_ratio(daily),
        "Max drawdown": dd.max_drawdown,
        "Total return": float((1 + daily).prod() - 1),
    }


# ------------------------------------------------------------ strategy library

def strategy(name: str, fixed_weights: pd.Series | None = None,
             cons: opt.Constraints | None = None, shrinkage: float = 0.2,
             target_vol: float | None = None, cov_method: str = "sample") -> WeightFn:
    """Build a weight function by name. Optimizers are re-run on each rebalance
    using only the trailing window, which is what makes this walk-forward."""
    def est(hist):
        return opt.estimate_inputs(hist, shrinkage, cov_method=cov_method)

    if name == "Fixed weights":
        if fixed_weights is None:
            raise ValueError("Fixed weights strategy needs weights")
        return lambda hist: fixed_weights
    if name == "Equal weight":
        return lambda hist: pd.Series(1 / hist.shape[1], index=hist.columns)
    if name == "Minimum variance":
        return lambda hist: opt.min_variance(est(hist)[1], cons)
    if name == "Risk parity":
        return lambda hist: opt.risk_parity(est(hist)[1], cons=cons)
    if name == "Minimum CVaR":
        return lambda hist: opt.min_cvar(hist, alpha=0.05, cons=cons)
    if name == "Hierarchical risk parity":
        return lambda hist: opt.hierarchical_risk_parity(
            hist, est(hist)[1], cons=cons)
    if name == "Max Sharpe":
        def fn(hist):
            mu, cov = est(hist)
            return opt.max_sharpe(mu, cov, cons, n_points=20)
        return fn
    if name == "Target volatility":
        def fn(hist):
            mu, cov = est(hist)
            try:
                return opt.max_return_for_vol(mu, cov, target_vol or 0.10, cons)
            except ValueError:   # target below the minimum achievable vol
                return opt.min_variance(cov, cons)
        return fn
    raise ValueError(f"Unknown strategy {name}")


STRATEGIES = ["Fixed weights", "Equal weight", "Minimum variance", "Risk parity",
              "Hierarchical risk parity", "Minimum CVaR", "Max Sharpe", "Target volatility"]
