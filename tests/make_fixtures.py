"""Regenerate the frozen regression fixtures.

Run only when a change to the numbers is intended:
    python tests/make_fixtures.py
then review the diff of tests/fixtures/golden.json before committing.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from riskkit.data import sample_prices

HERE = Path(__file__).parent / "fixtures"
TICKERS = ["AAPL", "SPY", "TLT", "GLD", "^TNX"]


def compute(prices: pd.DataFrame) -> dict:
    """The headline numbers a refactor must not change by accident."""
    from riskkit import optimize as opt
    from riskkit import risk

    w = pd.Series({"AAPL": 0.4, "SPY": 0.3, "TLT": 0.2, "GLD": 0.1})
    rep = risk.risk_report(prices[list(w.index)], w, prices["SPY"], 100_000, alpha=0.05,
                           horizon_days=1, n_sims=20_000, mc_dist="t")
    vb = risk.var_backtest(rep["portfolio_returns"], 0.05)
    mu, cov = opt.estimate_inputs(rep["returns"], shrinkage=0.2)
    cons = opt.Constraints(max_weight=0.5)
    out = {
        "ann_vol": rep["ann_vol"], "beta": rep["beta"], "sharpe": rep["sharpe"],
        "max_drawdown": rep["drawdown"].max_drawdown, "hist_var": rep["hist_var"],
        "hist_es": rep["hist_es"], "param_var": rep["param_var"], "mc_var": rep["mc_var"],
        "risk_share": rep["risk_contrib"]["pct_of_risk"].round(10).to_dict(),
        "breaches": {k: int(v) for k, v in vb["table"]["Breaches"].items()},
        "min_variance": opt.min_variance(cov, cons).round(6).to_dict(),
        "risk_parity": opt.risk_parity(cov).round(6).to_dict(),
    }
    return json.loads(json.dumps(out, default=float))


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    prices = sample_prices(TICKERS, "2015-01-01", "2024-12-31")
    prices.round(6).to_csv(HERE / "prices.csv")
    frozen = pd.read_csv(HERE / "prices.csv", index_col=0, parse_dates=True)
    (HERE / "golden.json").write_text(json.dumps(compute(frozen), indent=2, sort_keys=True))
    print("wrote", HERE)
    _ = np  # keep numpy import for interactive use
