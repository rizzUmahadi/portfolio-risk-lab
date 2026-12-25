"""Step 1: the fact sheet. Every ID unique, every value equal to the
risk_metrics() output, missing values never become facts."""
import math

import pytest

pytest.importorskip("fastapi")
from api import engine  # noqa: E402
from api.schemas import RiskIn  # noqa: E402
from riskkit.assistant.facts import Fact, build_facts, by_key, fact_sheet, fmt  # noqa: E402


@pytest.fixture(scope="module")
def risk(request):
    mp = pytest.MonkeyPatch()
    mp.setenv("RISKKIT_MODE", "demo")
    mp.setenv("RISKKIT_OFFLINE", "1")
    request.addfinalizer(mp.undo)
    return engine.risk_metrics(RiskIn(holdings={"SPY": 60, "TLT": 40}, source="sample"))


@pytest.fixture(scope="module")
def facts(risk):
    return build_facts(risk, 100_000, "SPY")


def test_ids_are_unique_and_sequential(facts):
    ids = [f.id for f in facts]
    assert len(ids) == len(set(ids))
    assert ids == [f"F{i}" for i in range(1, len(ids) + 1)]
    assert len({f.key for f in facts}) == len(facts)


def test_values_equal_risk_metrics_output(risk, facts):
    k = by_key(facts)
    assert k["annual_volatility"].value == risk["annual_volatility"]
    assert k["annual_return"].value == risk["annual_return"]
    assert k["sharpe_rf0"].value == risk["sharpe_rf0"]
    assert k["beta"].value == risk["beta"]
    assert k["max_drawdown"].value == risk["max_drawdown"]
    assert k["diversification_ratio"].value == risk["diversification_ratio"]
    assert k["average_correlation"].value == risk["average_correlation"]
    for m in ("historical", "parametric", "monte_carlo"):
        assert k[f"var.{m}"].value == risk["var"][m]
        assert k[f"es.{m}"].value == risk["expected_shortfall"][m]
        assert k[f"var.{m}.usd"].value == pytest.approx(risk["var"][m] * 100_000)
    assert k["var.monte_carlo.ci_low"].value == risk["var"]["monte_carlo_ci95"][0]
    for t in ("SPY", "TLT"):
        rc = risk["risk_contributions"][t]
        assert k[f"holding.{t}.weight"].value == rc["weight"]
        assert k[f"holding.{t}.share_of_risk"].value == rc["share_of_risk"]
        assert k[f"holding.{t}.risk_to_weight"].value == pytest.approx(rc["share_of_risk"] / rc["weight"])
    assert k["days"].value == risk["meta"]["days"]


def test_labels_carry_confidence_horizon_and_method(facts):
    k = by_key(facts)
    assert k["var.historical"].label.startswith("1-day 95% historical VaR")
    assert "Monte Carlo (t)" in k["es.monte_carlo"].label
    assert k["beta"].label == "Beta versus SPY"


def test_shown_text_is_what_claude_sees(facts):
    k = by_key(facts)
    assert k["annual_volatility"].shown.endswith("%")
    assert k["var.historical.usd"].shown.startswith("$")
    sheet = fact_sheet(facts)
    assert sheet.splitlines()[0].startswith("F1: ")
    assert all(f"{f.id}: {f.label} = {f.shown}" in sheet for f in facts)


def test_missing_values_never_become_facts(risk):
    broken = {**risk, "beta": None, "sharpe_rf0": float("nan"),
              "var": {**risk["var"], "parametric": None},
              "risk_contributions": {"SPY": {"weight": 0.6, "share_of_risk": None}}}
    facts = build_facts(broken)
    keys = {f.key for f in facts}
    assert "beta" not in keys and "sharpe_rf0" not in keys and "var.parametric" not in keys
    assert "holding.SPY.share_of_risk" not in keys and "holding.SPY.risk_to_weight" not in keys
    assert "holding.SPY.weight" in keys
    assert all(math.isfinite(f.value) for f in facts)
    # IDs stay dense after skipping
    assert [f.id for f in facts] == [f"F{i}" for i in range(1, len(facts) + 1)]


def test_no_dollar_facts_without_a_portfolio_value(risk):
    assert not any(f.unit == "usd" for f in build_facts(risk))


def test_formatting():
    assert fmt(0.14234, "pct", 1) == "14.2%"
    assert fmt(-0.2011, "pct", 1) == "-20.1%"
    assert fmt(1302.4, "usd", 0) == "$1,302"
    assert fmt(1.2763, "ratio", 2) == "1.28"
    assert Fact("F1", "x", 1.0, "1.00").unit == "ratio"


def test_fact_sheet_is_deterministic(risk):
    assert fact_sheet(build_facts(risk, 100_000)) == fact_sheet(build_facts(risk, 100_000))
