"""Smoke test: the whole Streamlit app runs end to end on offline sample data."""
import os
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
