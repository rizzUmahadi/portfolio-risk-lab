"""Smoke test: the whole Streamlit app runs end to end on offline sample data."""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("RISKKIT_OFFLINE", "1")
    monkeypatch.chdir(Path(APP).parent)


@pytest.mark.parametrize("preset", [0, 1, 2, 3])
def test_app_runs_for_each_preset(preset):
    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.sidebar.selectbox[0].select_index(preset).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert len(at.metric) >= 6


def test_backtest_button():
    at = st_testing.AppTest.from_file(APP, default_timeout=300)
    at.run()
    next(b for b in at.button if b.label == "Run backtest").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("objective", ["Hierarchical risk parity", "Minimum CVaR", "Black-Litterman",
                                       "Risk parity"])
def test_each_new_objective_runs(objective):
    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.run()
    next(s for s in at.selectbox if s.label == "Objective").select(objective).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_estimator_turnover_and_bootstrap_options():
    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.run()
    next(r for r in at.radio if r.label == "Simulated distribution").set_value("bootstrap").run()
    next(s for s in at.selectbox if s.label == "Covariance estimate").select("lw_identity").run()
    next(c for c in at.checkbox if c.label == "Limit turnover from current weights").check().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any("Turnover from current weights" in c.value for c in at.caption)
    assert any(m.label == "Sellable in 1 day" for m in at.metric)
    assert any("factor model" in m.value for m in at.markdown)


def test_backtest_with_new_strategies_and_turnover_cap():
    at = st_testing.AppTest.from_file(APP, default_timeout=300)
    at.run()
    next(m for m in at.multiselect if m.label == "Strategies").set_value(
        ["Fixed weights", "Hierarchical risk parity", "Minimum CVaR"]).run()
    next(s for s in at.slider if s.label == "Max turnover per rebalance").set_value(0.2).run()
    next(b for b in at.button if b.label == "Run backtest").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_forecast_tab_out_of_sample_comparison():
    at = st_testing.AppTest.from_file(APP, default_timeout=600)
    at.run()
    next(b for b in at.button if b.label == "Run out-of-sample comparison").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any(m.label == "GARCH(1,1) forecast" for m in at.metric)
    assert any(m.label == "Most likely regime today" for m in at.metric)
    next(r for r in at.radio if r.label == "Number of regimes").set_value(3).run()
    assert not at.exception, [e.value for e in at.exception]


def test_research_tab_renders_results():
    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Does dynamic risk forecasting" in s.value for s in at.subheader)
