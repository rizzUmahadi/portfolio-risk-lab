"""Stress testing: replay historical crises and apply custom shocks.

Historical replay
    For each crisis window we take each asset's actual return from the start to
    the end date and apply it to today's weights. If an asset did not exist yet
    (e.g. an ETF launched in 2012) we estimate its crisis return from its
    factor exposures (see below) and flag it as "proxied".

Custom scenarios
    A two-factor linear model fitted on recent daily data:
        r_asset = a + b_eq * r_equity + b_rate * d_yield + noise
    where r_equity is the benchmark's return and d_yield the daily change in
    the 10-year Treasury yield, in percentage points. A scenario such as
    "stocks -20%, rates +2pp" then maps to b_eq * -0.20 + b_rate * 2.0.
    This is a first-order approximation: real crises are non-linear and
    correlations jump, which is exactly why the historical replays matter too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scenario:
    name: str
    start: str
    end: str
    description: str


HISTORICAL_SCENARIOS = [
    Scenario("Global Financial Crisis", "2007-10-09", "2009-03-09",
             "S&P 500 peak to trough after the housing and credit collapse; "
             "Treasuries rallied as investors fled to safety."),
    Scenario("Lehman collapse", "2008-09-12", "2008-11-20",
             "The most violent phase of 2008, after Lehman Brothers failed."),
    Scenario("2011 US downgrade", "2011-07-22", "2011-10-03",
             "US credit rating downgrade and euro debt crisis."),
    Scenario("Q4 2018 selloff", "2018-09-20", "2018-12-24",
             "Fed tightening and trade-war fears; stocks fell about 20%."),
    Scenario("Covid crash", "2020-02-19", "2020-03-23",
             "Fastest 30%+ fall in S&P 500 history, in about five weeks."),
    Scenario("2022 rate hikes", "2022-01-03", "2022-10-12",
             "Inflation and rapid Fed hikes. Stocks and bonds fell together, "
             "so the usual 60/40 hedge failed."),
]

SCENARIOS_BY_NAME = {s.name: s for s in HISTORICAL_SCENARIOS}


def _window_return(series: pd.Series, start: str, end: str) -> float | None:
    s = series.dropna()
    s = s[(s.index >= pd.Timestamp(start) - pd.Timedelta(days=5)) &
          (s.index <= pd.Timestamp(end) + pd.Timedelta(days=5))]
    if s.empty:
        return None
    first = s[s.index >= pd.Timestamp(start)]
    last = s[s.index <= pd.Timestamp(end)]
    # require the asset to have traded at the start of the window
    if first.empty or last.empty or first.index[0] > pd.Timestamp(start) + pd.Timedelta(days=5):
        return None
    return float(last.iloc[-1] / first.iloc[0] - 1)


def _window_yield_change(yields: pd.Series, start: str, end: str) -> float | None:
    s = yields.dropna()
    a, b = s[s.index >= pd.Timestamp(start)], s[s.index <= pd.Timestamp(end)]
    if a.empty or b.empty:
        return None
    return float(b.iloc[-1] - a.iloc[0])


# ---------------------------------------------------------------- factor model

def factor_betas(asset_returns: pd.DataFrame, equity_returns: pd.Series,
                 yield_changes: pd.Series) -> pd.DataFrame:
    """OLS of each asset's daily return on equity return and yield change."""
    df = pd.concat([asset_returns, equity_returns.rename("_eq"),
                    yield_changes.rename("_dy")], axis=1, sort=True).dropna()
    X = np.column_stack([np.ones(len(df)), df["_eq"], df["_dy"]])
    rows = {}
    for t in asset_returns.columns:
        y = df[t].to_numpy()
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        r2 = 1 - resid.var() / y.var() if y.var() > 0 else np.nan
        rows[t] = {"equity_beta": coef[1], "rate_beta": coef[2], "r_squared": r2}
    return pd.DataFrame(rows).T


def _apply(weights: pd.Series, asset_shock: pd.Series, portfolio_value: float,
           extra: dict | None = None) -> pd.DataFrame:
    w = weights / weights.sum()
    table = pd.DataFrame({
        "weight": w,
        "position_value": w * portfolio_value,
        "asset_return": asset_shock.reindex(w.index),
    })
    table["pnl"] = table["position_value"] * table["asset_return"]
    total_loss = table["pnl"].sum()
    table["share_of_loss"] = table["pnl"] / total_loss if total_loss < 0 else np.nan
    for k, v in (extra or {}).items():
        table[k] = v
    return table


# ------------------------------------------------------------ historical replay

def historical_stress(prices: pd.DataFrame, weights: pd.Series, scenario: Scenario,
                      portfolio_value: float, betas: pd.DataFrame | None = None,
                      equity: pd.Series | None = None,
                      yields: pd.Series | None = None) -> pd.DataFrame:
    """Apply each asset's actual crisis-window return to today's weights.

    prices must cover the crisis window. Assets without data in the window are
    estimated from `betas` and the factor moves in that window (if given).
    """
    eq_move = _window_return(equity, scenario.start, scenario.end) if equity is not None else None
    dy_move = _window_yield_change(yields, scenario.start, scenario.end) if yields is not None else None

    shocks, method = {}, {}
    for t in weights.index:
        r = _window_return(prices[t], scenario.start, scenario.end) if t in prices else None
        if r is not None:
            shocks[t], method[t] = r, "actual"
        elif betas is not None and t in betas.index and eq_move is not None:
            b = betas.loc[t]
            shocks[t] = b["equity_beta"] * eq_move + b["rate_beta"] * (dy_move or 0.0)
            method[t] = "proxied (factor model)"
        else:
            shocks[t], method[t] = np.nan, "no data"
    return _apply(weights, pd.Series(shocks), portfolio_value, {"method": pd.Series(method)})


def run_all_historical(prices, weights, portfolio_value, betas=None, equity=None,
                       yields=None) -> pd.DataFrame:
    rows = []
    for sc in HISTORICAL_SCENARIOS:
        t = historical_stress(prices, weights, sc, portfolio_value, betas, equity, yields)
        rows.append({
            "scenario": sc.name, "start": sc.start, "end": sc.end,
            "portfolio_return": t["pnl"].sum() / portfolio_value,
            "pnl": t["pnl"].sum(),
            "benchmark_return": _window_return(equity, sc.start, sc.end) if equity is not None else np.nan,
            "proxied_assets": ", ".join(t.index[t["method"] != "actual"]),
        })
    return pd.DataFrame(rows).set_index("scenario")


# --------------------------------------------------------------- custom shocks

def custom_stress(weights: pd.Series, betas: pd.DataFrame, portfolio_value: float,
                  equity_shock: float, rate_shock_pp: float,
                  overrides: dict[str, float] | None = None) -> pd.DataFrame:
    """equity_shock: e.g. -0.20 for stocks down 20%.
    rate_shock_pp: e.g. 2.0 for yields up 2 percentage points.
    overrides: per-asset returns that replace the model estimate.
    """
    b = betas.reindex(weights.index)
    shock = b["equity_beta"] * equity_shock + b["rate_beta"] * rate_shock_pp
    method = pd.Series("factor model", index=weights.index)
    for t, r in (overrides or {}).items():
        if t in shock.index and r is not None and not np.isnan(r):
            shock[t] = r
            method[t] = "override"
    # a long position can't lose more than 100%
    shock = shock.clip(lower=-1.0)
    return _apply(weights, shock, portfolio_value, {"method": method})


PRESET_SHOCKS = {
    "Equity crash (stocks -30%)": (-0.30, -1.0),
    "Stagflation (stocks -20%, rates +2pp)": (-0.20, 2.0),
    "Rate shock (rates +1.5pp)": (-0.05, 1.5),
    "Mild correction (stocks -10%)": (-0.10, -0.25),
}
