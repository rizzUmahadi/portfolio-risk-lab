"""Supplementary checks run AFTER the pre-registered study (not part of it).

Uses the same live prices and test period as research.run, and only library
defaults (no settings chosen after seeing results):
  1. S&P 500 (SPY buy & hold) as a descriptive reference for the study strategies.
  2. VaR backtest (95%, 250-day window) of every VaR model in riskkit.
  3. Out-of-sample volatility forecast accuracy (QLIKE + Diebold-Mariano vs EWMA).

    python -m research.supplementary
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from riskkit.forecast import evaluate_forecasts, verdict, walk_forward_forecasts
from riskkit.risk import beta, var_backtest

from .run import load
from .study import StudyConfig, metrics

LIVE = Path(__file__).parent / "results" / "live"
OUT = LIVE / "supplementary"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = StudyConfig()
    prices, cash_r, used = load(cfg, "live")
    assert used == "live", used
    rets = prices.pct_change().dropna(how="all")

    equity = pd.read_csv(LIVE / "equity.csv", index_col=0, parse_dates=True)
    first = equity.iloc[0] - 1.0
    strat = equity.pct_change()
    strat.iloc[0] = first
    idx = strat.index

    spy = rets["SPY"].reindex(idx).fillna(0.0)
    cash = cash_r.reindex(idx).fillna(0.0)

    # 1. Reference table: study strategies vs SPY on identical days
    rows = {name: metrics(strat[name], cash) for name in strat.columns}
    rows["S&P 500 (SPY buy & hold)"] = metrics(spy, cash)
    ref = pd.DataFrame(rows).T
    ref["Beta to SPY"] = [beta(strat[c], spy) if c in strat else 1.0 for c in ref.index]
    ref["Total return"] = [float((1 + (strat[c] if c in strat else spy)).prod() - 1) for c in ref.index]
    ref.to_csv(OUT / "vs_spy.csv")

    # 2. VaR backtest on the base portfolio and on SPY
    var_tables = {}
    for name, r in {"Risk parity": strat["Risk parity"], "SPY": spy}.items():
        vb = var_backtest(r, alpha=0.05, window=250)
        t = vb["table"]
        t.to_csv(OUT / f"var_backtest_{name.replace(' ', '_').lower()}.csv")
        var_tables[name] = t

    # 3. Vol forecast accuracy (library defaults: 750-day burn-in, refit every 63 days)
    fc_tables = {}
    for name, r in {"Risk parity": strat["Risk parity"], "SPY": spy}.items():
        f = walk_forward_forecasts(r, seed=0)
        t = evaluate_forecasts(f, r)
        t["Verdict"] = pd.Series(verdict(t))
        t.to_csv(OUT / f"vol_forecast_{name.replace(' ', '_').lower()}.csv")
        fc_tables[name] = t

    (OUT / "meta.json").write_text(json.dumps({
        "note": "Supplementary analysis run after the pre-registered study; library defaults only.",
        "test_period": [str(idx[0].date()), str(idx[-1].date())],
        "n_days": len(idx),
    }, indent=2))

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(ref.round(4).to_string())
    for k, t in var_tables.items():
        print(f"\nVaR backtest: {k}\n", t.to_string())
    for k, t in fc_tables.items():
        print(f"\nVol forecasts: {k}\n", t.round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
