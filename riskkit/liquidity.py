"""Liquidity risk: how long it would take to sell the portfolio, and what it would cost.

Two standard desk measures:

* **Days to liquidate.** Sell no more than a fixed share (the *participation
  rate*, e.g. 20%) of each asset's average daily volume, so the market isn't
  moved too much. Days = position value / (participation x ADV in dollars).
* **Market impact (square-root law).** The price moves against a large order
  roughly in proportion to the square root of its size relative to daily volume:
  ``cost ~ Y x sigma_daily x sqrt(Q / ADV)``. Y is of order 1 empirically (Torre
  1997; Almgren et al. 2005; Toth et al. 2011). It is a rule of thumb, accurate to
  maybe a factor of two, so the app shows it as an estimate, not a quote.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LIQUIDITY_HORIZONS = (1, 5, 20)


def dollar_adv(prices: pd.DataFrame, volumes: pd.DataFrame, window: int = 60) -> pd.Series:
    """Average daily traded value (price x shares) over the last `window` days
    on which the asset traded. Zero-volume days count; missing days don't."""
    common = prices.columns.intersection(volumes.columns)
    dv = (prices[common] * volumes[common].reindex(prices.index)).dropna(how="all")
    return dv.apply(lambda s: s.dropna().tail(window).mean())


def sqrt_impact(trade_dollars, adv_dollars, daily_vol, coef: float = 1.0):
    """Square-root impact as a fraction of the traded amount."""
    trade = np.abs(np.asarray(trade_dollars, dtype=float))
    adv = np.asarray(adv_dollars, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(adv > 0, trade / adv, np.inf)
    return coef * np.asarray(daily_vol, dtype=float) * np.sqrt(frac)


def liquidity_profile(weights: pd.Series, portfolio_value: float, prices: pd.DataFrame,
                      volumes: pd.DataFrame, participation: float = 0.20,
                      adv_window: int = 60, vol_window: int = 60,
                      impact_coef: float = 1.0) -> dict:
    """Per-holding liquidity table plus portfolio-level summary.

    Returns a dict with
      table: Position $, ADV $, % of ADV, Days to liquidate, Daily vol,
             Impact (bps), Impact $   (indexed by ticker)
      liquidated: share of portfolio value that can be sold within each horizon
      total_impact: estimated cost in dollars of selling everything
      days_all: days until the whole portfolio is sold
    """
    if not 0 < participation <= 1:
        raise ValueError("Participation rate must be between 0 and 1.")
    tickers = list(weights.index)
    missing = [t for t in tickers if t not in volumes.columns or volumes[t].dropna().empty]
    if missing:
        raise ValueError(f"No volume data for: {', '.join(missing)}")

    adv = dollar_adv(prices[tickers], volumes[tickers], adv_window)
    vol = prices[tickers].pct_change(fill_method=None).tail(vol_window).std()
    pos = weights * portfolio_value
    with np.errstate(divide="ignore"):
        days = pos / (participation * adv.replace(0, np.nan))
    days = days.fillna(np.inf)
    impact = pd.Series(sqrt_impact(pos, adv, vol, impact_coef), index=tickers)

    table = pd.DataFrame({
        "Position $": pos,
        "ADV $": adv,
        "% of ADV": pos / adv,
        "Days to liquidate": days,
        "Daily vol": vol,
        "Impact (bps)": impact * 1e4,
        "Impact $": impact * pos,
    })

    liquidated = {}
    for h in LIQUIDITY_HORIZONS:
        sold = np.minimum(pos, h * participation * adv.fillna(0))
        liquidated[h] = float(sold.sum() / portfolio_value)

    return {
        "table": table,
        "liquidated": liquidated,
        "total_impact": float(table["Impact $"].sum()),
        "days_all": float(np.ceil(days.max())) if np.isfinite(days.max()) else np.inf,
        "participation": participation,
    }
