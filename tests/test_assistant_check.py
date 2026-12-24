"""Step 3: the number checker. Rounding, percent versus decimal, negatives,
dollars, context numbers, invented numbers and invalid citations."""
import pytest

from riskkit.assistant.check import check, numbers_in
from riskkit.assistant.facts import Fact

FACTS = [
    Fact("F1", "Annualised volatility", 0.14234, "14.2%", "pct", "annual_volatility"),
    Fact("F2", "Maximum drawdown", -0.23612, "-23.6%", "pct", "max_drawdown"),
    Fact("F3", "1-day 95% historical VaR (Value at Risk), share of portfolio value", 0.013054, "1.31%", "pct", "var"),
    Fact("F4", "1-day 95% historical VaR in dollars", 1305.4, "$1,305", "usd", "var.usd"),
    Fact("F5", "Beta versus SPY", 0.6434, "0.64", "ratio", "beta"),
    Fact("F6", "Trading days in the sample", 1305, "1,305", "count", "days"),
    Fact("F7", "SPY share of risk divided by its weight", 1.2668, "1.27", "ratio", "rtw"),
    Fact("F8", "Portfolio value", 100_000, "$100,000", "usd", "portfolio_value"),
]


def ok(answer, cited, q=""):
    return check(answer, cited, FACTS, q)


@pytest.mark.parametrize("text", ["14.2% [F1]", "14% [F1]", "14.23% [F1]", "0.142 [F1]", "0.14 [F1]",
                                  "14.2 percent [F1]", "14.2 [F1]"])
def test_roundings_and_scales_of_a_percent_fact_are_supported(text):
    r = ok(f"Volatility is {text}.", ["F1"])
    assert r["ok"] and r["supported"] == [{"text": r["supported"][0]["text"], "fact": "F1"}]


@pytest.mark.parametrize("text", ["14.5% [F1]", "15% [F1]", "1.42% [F1]", "0.15 [F1]", "14.3% [F1]"])
def test_wrong_values_or_scales_are_caught(text):
    r = ok(f"Volatility is {text}.", ["F1"])
    assert not r["ok"] and len(r["unsupported"]) == 1


def test_negative_numbers_and_unicode_minus():
    assert ok("The worst fall was -23.6% [F2].", ["F2"])["ok"]
    assert ok("The worst fall was −23.6% [F2].", ["F2"])["ok"]
    assert ok("The portfolio fell 23.6% [F2] from its peak.", ["F2"])["ok"]   # sign ignored
    assert not ok("The worst fall was -32.6% [F2].", ["F2"])["ok"]


def test_dollars_with_commas_and_k():
    assert ok("You could lose about $1,305 [F4] on a bad day.", ["F4"])["ok"]
    assert ok("You could lose about $1.3k [F4].", ["F4"])["ok"]
    assert ok("On $100,000 [F8] of capital.", ["F8"])["ok"]
    assert not ok("You could lose about $1,350 [F4].", ["F4"])["ok"]


def test_dollar_number_does_not_match_a_percent_fact():
    assert not ok("VaR is $1.31 [F3].", ["F3"])["ok"]


def test_made_up_number_without_citation_is_caught():
    r = ok("Volatility is 14.2% [F1]. Expected return is about 7.5% a year.", ["F1"])
    assert not r["ok"]
    assert r["unsupported"] == [{"text": "7.5%", "reason": "no citation and matches no cited fact"}]


def test_number_matching_a_different_fact_than_cited_is_caught():
    r = ok("The VaR is 14.2% [F3].", ["F3"])
    assert not r["ok"]
    assert "does not match its citation" in r["unsupported"][0]["reason"]
    assert {"id": "F3", "reason": "cited next to a number it does not match"} in r["bad_citations"]


def test_invalid_fact_id_is_caught():
    r = ok("Volatility is 14.2% [F1] and beta 0.64 [F99].", ["F1", "F99"])
    assert not r["ok"]
    assert {"id": "F99", "reason": "unknown fact ID"} in r["bad_citations"]


def test_listed_but_unused_citation_is_reported_but_not_blocking():
    r = ok("Volatility is 14.2% [F1].", ["F1", "F5"])
    assert r["ok"]
    assert r["bad_citations"] == [{"id": "F5", "reason": "listed but never cited in the answer"}]


def test_inline_citations_count_even_if_not_listed():
    r = ok("Beta is 0.64 [F5].", [])
    assert r["ok"] and r["cited"] == ["F5"]


def test_uncited_number_matching_a_cited_fact_is_supported_but_noted():
    r = ok("Beta is 0.64, see [F5].", ["F5"])
    assert r["ok"] and r["missing_citations"] == ["0.64"]


def test_uncited_number_matching_an_uncited_fact_is_unsupported_in_cited_scope():
    r = ok("Beta is 0.64 [F5] and volatility is 14.2%.", ["F5"])
    assert not r["ok"]
    assert "F1 is not cited" in r["unsupported"][0]["reason"]


def test_scope_all_accepts_any_fact_without_citations():
    r = check("Volatility is 14.2% and the worst drop was 23.6%.", [], FACTS, scope="all")
    assert r["ok"] and [s["fact"] for s in r["supported"]] == ["F1", "F2"]
    r = check("Volatility is 18%.", [], FACTS, scope="all")
    assert not r["ok"]


def test_context_numbers_from_question_and_labels_are_ignored():
    r = ok("At 95% confidence over 1 day, the historical VaR is 1.31% [F3].", ["F3"],
           q="What is the 1-day 95% historical VaR?")
    assert r["ok"] and len(r["supported"]) == 1
    r = ok("Over a 10-day horizon it would differ.", [], q="What is the 10-day VaR?")
    assert r["ok"] and r["supported"] == [] and r["unsupported"] == []


def test_context_patterns_dates_years_sp500_and_list_numbers():
    text = ("1. Compared with the S&P 500, beta is 0.64 [F5].\n2. Data from 2021-12-17 to 2026-12-17, "
            "like the 2008 crisis.")
    r = ok(text, ["F5"])
    assert r["ok"] and len(r["supported"]) == 1


def test_fact_ids_are_not_read_as_numbers():
    assert [n.text for n in numbers_in("see [F12] and F3")] == []


def test_multiple_citations_after_one_number():
    assert ok("Beta is 0.64 [F5, F7].", ["F5", "F7"])["ok"]
    r = ok("It is 1.27x [F7] its weight.", ["F7"])
    assert r["ok"]


def test_extra_invented_precision_is_caught():
    # 1.3054% rounds to 1.31%, but 1.3100% claims precision the fact doesn't have and is wrong
    assert not ok("VaR is 1.3100% [F3].", ["F3"])["ok"]


def test_double_rounding_of_the_shown_value_is_accepted():
    # shown 1.31% (raw 1.3054%): "1.3%" is a rounding of both
    assert ok("VaR is 1.3% [F3].", ["F3"])["ok"]


def test_integer_count_fact():
    assert ok("The sample has 1,305 [F6] trading days.", ["F6"])["ok"]


def test_empty_answer():
    r = ok("", [])
    assert r["ok"] and r["supported"] == []
