"""Freeze the three eval portfolios' risk results to evals/portfolios/*.json.

Every eval run must see the same numbers, so the eval never recomputes risk:
it reads these files. They are built from the synthetic sample prices with a
fixed end date and fixed seeds, so anyone can rebuild them. A rebuild matches the
files exactly except for the last bits of a float: different CPUs (and BLAS builds)
round sums in a different order, so --check allows a relative difference of 1e-9,
far below the 2-4 digits any answer shows:

    python evals/make_snapshots.py           # (re)write the files
    python evals/make_snapshots.py --check   # exit 1 if they would change (run in tests)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskkit import risk  # noqa: E402
from riskkit.assistant.facts import risk_payload, to_json  # noqa: E402
from riskkit.data import RATES_TICKER, clean_prices, sample_prices  # noqa: E402

OUT = ROOT / "evals" / "portfolios"
END = "2026-12-15"            # fixed, so the snapshot never depends on today's date
LOOKBACK_YEARS = 5
SETTINGS = {"confidence": 0.95, "horizon_days": 1, "n_sims": 10_000, "mc_dist": "t",
            "benchmark": "SPY", "portfolio_value": 100_000}
PORTFOLIOS = {
    "p1": {"name": "Classic stocks and bonds", "holdings": {"SPY": 60, "TLT": 40}},
    "p2": {"name": "Apple / S&P 500 / Treasuries", "holdings": {"AAPL": 40, "SPY": 30, "TLT": 30}},
    "p3": {"name": "Diversified ETFs",
           "holdings": {"SPY": 30, "EFA": 15, "EEM": 10, "IEF": 20, "TLT": 10, "GLD": 10, "VNQ": 5}},
}


def snapshot(pid: str) -> dict:
    spec = PORTFOLIOS[pid]
    w = pd.Series(spec["holdings"], dtype=float)
    w = w / w.sum()
    s = SETTINGS
    tickers = sorted(set(w.index) | {s["benchmark"], RATES_TICKER})
    prices = clean_prices(sample_prices(tickers, "2006-01-01", END))
    start = pd.Timestamp(END) - pd.DateOffset(years=LOOKBACK_YEARS)
    window = prices.loc[prices.index >= start]
    assets = window[list(w.index)].dropna()
    rep = risk.risk_report(assets, w, window[s["benchmark"]], s["portfolio_value"], alpha=1 - s["confidence"],
                           horizon_days=s["horizon_days"], n_sims=s["n_sims"], mc_dist=s["mc_dist"])
    meta = {"source": "sample", "start": assets.index[0].date().isoformat(),
            "end": assets.index[-1].date().isoformat(), "days": len(assets), "weights": w.to_dict()}
    return {"id": pid, "name": spec["name"], "portfolio": {**s, "holdings": spec["holdings"]},
            "risk": to_json({"meta": meta, **risk_payload(rep, s["confidence"], s["horizon_days"], s["mc_dist"])})}


def render(pid: str) -> str:
    return json.dumps(snapshot(pid), indent=1) + "\n"


REL_TOL = 1e-9


def same(a, b, rel: float = REL_TOL) -> bool:
    """Equal JSON, except that floats may differ by `rel` (CPU rounding noise)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], rel) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, rel) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) \
                or not isinstance(b, (int, float)):
            return False
        return math.isclose(a, b, rel_tol=rel, abs_tol=1e-15)
    return a == b


def is_current(pid: str) -> bool:
    path = OUT / f"{pid}.json"
    return path.exists() and same(json.loads(path.read_text()), snapshot(pid))


def load(pid: str) -> dict:
    return json.loads((OUT / f"{pid}.json").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    check = ap.parse_args().check
    stale = []
    for pid in PORTFOLIOS:
        path = OUT / f"{pid}.json"
        if check:
            if not is_current(pid):
                stale.append(str(path.relative_to(ROOT)))
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_text(render(pid))
            print(f"wrote {path.relative_to(ROOT)}")
    if stale:
        print("Snapshots would change: " + ", ".join(stale))
        sys.exit(1)
