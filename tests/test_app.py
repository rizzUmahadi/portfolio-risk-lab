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


def test_ask_tab_with_fake_client(monkeypatch):
    """The Ask tab answers, shows cited facts, and shows a warning for a made-up number."""
    from tests.assistant_fakes import FakeClient, reply
    from views import ask_tab

    def answer(system, user):
        if "made up" in user:
            return reply("Volatility is 99.9% [F2].", ["F2"])
        line = next(ln for ln in user.splitlines() if ln.startswith("F2:"))
        return reply(f"Volatility is {line.split(' = ')[1]} [F2].", ["F2"])

    monkeypatch.setattr(ask_tab, "_client", lambda model=None: FakeClient(answer))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-key-for-test")    # "this computer's" key path
    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.run()
    q = next(t for t in at.text_input if t.label == "Question")
    q.set_value("How volatile is it?")
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Volatility is" in m.value for m in at.markdown)
    assert not at.warning
    next(t for t in at.text_input if t.label == "Question").set_value("made up please")
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    assert any("could not be verified" in w.value for w in at.warning)


def test_web_build_has_no_ask_tab(monkeypatch):
    monkeypatch.setenv("RISKKIT_WEB", "1")
    import importlib

    from views import sidebar
    importlib.reload(sidebar)
    try:
        at = st_testing.AppTest.from_file(APP, default_timeout=180)
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        assert not any("Ask the Lab" in t.label for t in at.tabs)
    finally:
        monkeypatch.delenv("RISKKIT_WEB")
        importlib.reload(sidebar)


def test_ask_tab_visitor_brings_their_own_key(monkeypatch):
    """Public mode: only visitor keys, the key reaches the client but never the page, and it can be forgotten."""
    from tests.assistant_fakes import FakeClient, reply
    from views import ask_tab

    seen = []

    def visitor_client(model, key):
        seen.append((model, key))
        return FakeClient([reply("Beta is low.")])

    monkeypatch.setattr(ask_tab, "_visitor_client", visitor_client)
    monkeypatch.setattr(ask_tab, "_client", lambda model=None: pytest.fail("server credentials used"))
    monkeypatch.setenv("RISKKIT_PUBLIC", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "owner-key-must-not-be-used")
    secret = "AIzaVisitorSecretKey123456"
    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.run()
    radio = next(r for r in at.radio if r.label == "Which AI should answer?")
    assert "local" not in radio.options and len(radio.options) == 3
    # asking without a key asks for one
    next(t for t in at.text_input if t.label == "Question").set_value("What is beta?")
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    assert any("Paste your API key" in w.value for w in at.warning) and not seen
    radio = next(r for r in at.radio if r.label == "Which AI should answer?")
    radio.set_value("gemini").run()
    assert not any("own key instead" in t.label for t in at.toggle)     # owner's key never offered
    next(t for t in at.text_input if "API key" in t.label).set_value(secret)
    next(t for t in at.text_input if t.label == "Question").set_value("What is beta?")
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert seen == [("gemini-3.8-flash", secret)]
    page = " ".join(str(getattr(e, "value", "")) for e in [*at.markdown, *at.caption, *at.error, *at.warning,
                                                           *at.info])
    assert secret not in page and "Beta is low." in page
    assert any("no numbers to check" in c.value for c in at.caption)
    # a model that isn't in the list can be typed in
    next(s for s in at.selectbox if s.label == "Model").set_value("Other (type a name)").run()
    next(t for t in at.text_input if t.label == "Model name").set_value("gemini-9-test").run()
    next(t for t in at.text_input if t.label == "Question").set_value("And volatility?")
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    assert seen[-1] == ("gemini-9-test", secret)
    next(b for b in at.button if b.label == "Forget my key").click()
    at.run()
    assert at.session_state["ask_key_gemini"] == ""
    assert next(t for t in at.text_input if "API key" in t.label).value == ""


def test_live_tab_simulated_prices_and_ask_keeps_answers(monkeypatch):
    """Offline, the Live tab shows clearly labelled simulated prices, and an answer
    stays on the page although today's numbers keep moving."""
    from tests.assistant_fakes import FakeClient, reply
    from views import ask_tab
    monkeypatch.setattr(ask_tab, "_client", lambda model=None: FakeClient(lambda s, u: reply("No numbers here.")))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-key-for-test")
    at = st_testing.AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Simulated prices, not real" in m.value for m in at.markdown)
    assert any(m.label.startswith("Your portfolio,") for m in at.metric)
    next(t for t in at.text_input if t.label == "Question").set_value("How did today go?")
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    at.run()
    assert any("No numbers here." in m.value for m in at.markdown)


def test_public_live_tab_needs_the_visitors_own_key(monkeypatch):
    """On a public site the owner's Yahoo feed is never used, and nothing connects without a key."""
    from types import SimpleNamespace

    import pandas as pd

    from views import live_tab
    monkeypatch.setenv("RISKKIT_PUBLIC", "1")
    monkeypatch.setattr(live_tab, "_yahoo", lambda *a: pytest.fail("owner's feed used on a public site"))
    monkeypatch.setattr(live_tab.st, "session_state", {})
    ctx = SimpleNamespace(used="live", tickers=["AAPL"], weights=pd.Series({"AAPL": 1.0}), portfolio_value=1000.0)
    assert live_tab.feed_for(ctx)[0] is None and live_tab.today_facts(ctx) == []
