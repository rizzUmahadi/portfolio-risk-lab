"""The allocation study: no look-ahead, correct statistics, honest controls."""
import numpy as np
import pandas as pd
import pytest

from research import study as rs
from riskkit.data import sample_prices

SMALL = rs.StudyConfig(universe=("SPY", "TLT", "GLD"), start="2012-01-01", lookback=504, n_boot=100,
                       overlays=("Vol target (EWMA)", "HMM regime"),
                       statics=("Equal weight (buy & hold)", "Risk parity"))


@pytest.fixture(scope="module")
def data():
    p = sample_prices(list(SMALL.universe), SMALL.start, "2019-12-31")
    return p, rs.cash_returns(p.index[1:], None, 0.01)


@pytest.fixture(scope="module")
def result(data):
    return rs.run_study(*data, SMALL)


def test_cash_earns_yesterdays_tbill_yield():
    idx = pd.bdate_range("2024-01-01", periods=5)
    y = pd.Series([5.0, 5.0, 2.0, 2.0, 2.0], index=idx)
    c = rs.cash_returns(idx, y)
    assert c.iloc[2] == pytest.approx(5.0 / 100 / 252)     # the drop shows up a day later
    assert c.iloc[3] == pytest.approx(2.0 / 100 / 252)


def test_every_strategy_and_control_is_reported(result):
    names = set(result["summary"].index)
    assert {"Equal weight (buy & hold)", "Risk parity", "Vol target (EWMA)", "HMM regime"} <= names
    assert sum("control for" in n for n in names) == 2
    assert result["summary"]["Avg invested"].between(0, 1 + 1e-9).all()
    assert result["summary"].loc["Equal weight (buy & hold)", "Avg turnover / rebalance"] == 0


def test_overlays_never_lever_or_short(result):
    ex = result["exposure"]
    assert ((ex >= 0) & (ex <= 1 + 1e-12)).all().all()


def test_controls_match_overlay_exposure(result):
    s = result["summary"]
    for ov in SMALL.overlays:
        ctrl = next(n for n in s.index if n.endswith(f"(control for {ov})"))
        assert s.loc[ctrl, "Avg invested"] == pytest.approx(s.loc[ov, "Avg invested"], abs=1e-4)


def test_tests_table_has_both_comparisons(result):
    t = result["tests"]
    assert set(t["Compared with"]) == {"vs Risk parity", "vs exposure-matched control"}
    assert t["p-value"].between(0, 1).all()
    assert (t["95% CI low"] <= t["95% CI high"]).all()


def test_no_lookahead_future_crash_does_not_change_past_decisions(data):
    p, c = data
    cfg = rs.StudyConfig(**{**SMALL.__dict__, "overlays": ("Vol target (EWMA)", "HMM regime")})
    a = rs.run_study(p, c, cfg)["exposure"]
    p2 = p.copy()
    cut = p.index[-200]
    p2.loc[p2.index >= cut] = p2.loc[p2.index >= cut] * np.linspace(1, 0.4, (p2.index >= cut).sum())[:, None]
    b = rs.run_study(p2, c, cfg)["exposure"]
    before = a.index[a.index <= cut]
    pd.testing.assert_frame_equal(a.loc[before], b.loc[before])


def test_bootstrap_finds_a_real_difference_and_not_noise():
    idx = pd.bdate_range("2010-01-01", periods=2000)
    rng = np.random.default_rng(1)
    base = pd.Series(rng.normal(0.0003, 0.01, len(idx)), index=idx)
    cash = pd.Series(0.0, index=idx)
    cfg = rs.StudyConfig(n_boot=400)
    better = base + 0.0006           # same risk, clearly higher return
    t = rs.paired_bootstrap(better, base, cash, cfg)
    assert t["Sharpe"]["diff"] > 0 and t["Sharpe"]["p_value"] < 0.01
    same = base + rng.normal(0, 1e-5, len(idx))
    assert rs.paired_bootstrap(same, base, cash, cfg)["Sharpe"]["p_value"] > 0.05


def test_holm_adjustment():
    adj = rs.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_garch_average_variance_reverts_to_long_run():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.01, 1500))
    r.iloc[-5:] = 0.05                       # a shock: next-day variance far above normal
    h1 = rs.garch_avg_variance(r, 1)
    h21 = rs.garch_avg_variance(r, 21)
    assert h1 > h21 > 0.01 ** 2 * 0.5


def test_runner_writes_report(tmp_path, monkeypatch):
    from research import run
    monkeypatch.setattr(run, "StudyConfig", lambda **k: rs.StudyConfig(**{**SMALL.__dict__, **k}))
    assert run.main(["--source", "sample", "--out", str(tmp_path), "--n-boot", "50"]) == 0
    text = (tmp_path / "REPORT.md").read_text()
    assert "SYNTHETIC DATA" in text and "exposure-matched control" in text
    for f in ("summary.csv", "tests.csv", "crises.csv", "equity.csv", "exposure.csv", "meta.json"):
        assert (tmp_path / f).exists()
