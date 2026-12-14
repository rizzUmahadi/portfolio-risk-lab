"""The in-browser build (docs/app/) has no cvxpy, so the optimizers fall back to
SciPy there. These tests pin the two backends together and keep the copied
sources in docs/app/src in sync with the real ones."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import riskkit.optimize as o
from riskkit.data import sample_prices, sector_of

ROOT = Path(__file__).resolve().parents[1]
TICKERS = ["AAPL", "MSFT", "NVDA", "SPY", "EFA", "TLT", "IEF", "GLD", "VNQ", "JPM"]


@pytest.fixture(scope="module")
def inputs():
    r = sample_prices(TICKERS, "2019-01-01").pct_change().dropna().tail(1260)
    mu, cov = o.estimate_inputs(r, shrinkage=0.2)
    return r, mu, cov


CASES = {
    "caps": lambda: o.Constraints(max_weight=0.3),
    "sector+turnover": lambda: o.Constraints(
        max_weight=0.25, sector_caps={"Tech": 0.3}, sectors={t: sector_of(t) for t in TICKERS},
        max_turnover=0.15, prev_weights={t: 0.1 for t in TICKERS}),
}
METHODS = {
    "min_variance": lambda r, mu, cov, c: o.min_variance(cov, c),
    "max_sharpe": lambda r, mu, cov, c: o.max_sharpe(mu, cov, c, rf=0.02),
    "target_vol": lambda r, mu, cov, c: o.max_return_for_vol(mu, cov, 0.12, c),
    "min_cvar": lambda r, mu, cov, c: o.min_cvar(r, 0.05, c),
    "project": lambda r, mu, cov, c: o.project_to_constraints(o.inverse_volatility(cov), c),
}


@pytest.mark.skipif(o.cp is None, reason="needs cvxpy as the reference")
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("method", METHODS)
def test_scipy_backend_matches_cvxpy(inputs, monkeypatch, case, method):
    r, mu, cov = inputs
    monkeypatch.setattr(o, "USE_SCIPY", False)
    ref = METHODS[method](r, mu, cov, CASES[case]())
    monkeypatch.setattr(o, "USE_SCIPY", True)
    got = METHODS[method](r, mu, cov, CASES[case]())
    assert np.abs(ref - got).max() < 1e-4
    assert abs(got.sum() - 1) < 1e-9


def test_scipy_backend_reports_infeasible(inputs, monkeypatch):
    _, mu, cov = inputs
    monkeypatch.setattr(o, "USE_SCIPY", True)
    with pytest.raises(ValueError):
        o.max_return_for_vol(mu, cov, 0.001, o.Constraints(max_weight=0.3))


def test_web_copy_is_up_to_date():
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_web_app.py"), "--check"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout
