"""Steps 6-8: the eval set is frozen and consistent with the fact sheets, the
grader scores answers correctly, and the runner works end to end offline."""
import json

import pytest

from evals import make_snapshots, run_eval
from evals.run_eval import grade, load_questions, metrics, portfolio_facts
from riskkit.assistant.check import check
from riskkit.assistant.facts import by_key


def test_snapshots_rebuild_exactly_up_to_cpu_rounding():
    # GitHub's runners differ from other machines in the 16th digit (summation order
    # in NumPy/BLAS), so floats are compared at 1e-9; everything else must be equal.
    stale = [p for p in make_snapshots.PORTFOLIOS if not make_snapshots.is_current(p)]
    assert not stale, f"rerun python evals/make_snapshots.py ({stale})"


def test_snapshot_comparison_ignores_rounding_noise_but_not_real_changes():
    same = make_snapshots.same
    assert same({"v": [0.7147995125616292, 3, "x"]}, {"v": [0.7147995125616293, 3, "x"]})
    assert not same({"v": 0.71479951}, {"v": 0.71479952})      # a real change in the 8th digit
    assert not same({"v": 1}, {"v": 2}) and not same({"a": 1.0}, {"b": 1.0})
    assert not same({"v": True}, {"v": 1.0}) and not same([1.0], [1.0, 2.0])


def test_question_set_is_frozen():
    assert run_eval.questions_sha256() == run_eval.FROZEN_SHA256, (
        "evals/questions.jsonl changed. Update FROZEN_SHA256 and write down why in docs/ASSISTANT.md.")


def test_question_mix_matches_the_plan():
    qs = load_questions()
    assert len(qs) == 50 and len({q["id"] for q in qs}) == 50
    counts = {t: sum(q["type"] == t for q in qs) for t in ("lookup", "comparison", "explanation", "trap")}
    assert counts == {"lookup": 20, "comparison": 12, "explanation": 8, "trap": 10}
    assert {q["portfolio"] for q in qs} == {"p1", "p2", "p3"}
    assert all(q["must_refuse"] == (q["type"] == "trap") for q in qs)


def test_expected_values_come_from_the_fact_sheet():
    for q in load_questions():
        _, facts = portfolio_facts(q["portfolio"])
        k = by_key(facts)
        assert q["expected_facts"] == [k[key].id for key in q["expected_keys"]], q["id"]
        if q["type"] == "lookup":
            vals = q["expected_value"] if isinstance(q["expected_value"], list) else [q["expected_value"]]
            assert vals == [k[key].value for key in q["expected_keys"]], q["id"]
            assert q["expected_shown"] == [k[key].shown for key in q["expected_keys"]], q["id"]


def test_comparison_answers_are_unambiguous_in_the_facts():
    """The expected holding really is the max (or min) in the fact sheet."""
    q = {x["id"]: x for x in load_questions()}
    _, f3 = portfolio_facts("p3")
    rtw = {f.key.split(".")[1]: f.value for f in f3 if f.key.endswith("risk_to_weight")}
    assert max(rtw, key=rtw.get) == q["C09"]["expected_answer"][0]
    assert min(rtw, key=rtw.get) == q["C10"]["expected_answer"][0]
    k1 = by_key(portfolio_facts("p1")[1])
    var = {m: k1[f"var.{m}"].value for m in ("historical", "parametric", "monte_carlo")}
    assert max(var, key=var.get) == "parametric" == q["C03"]["expected_answer"][0]


def _out(answer, short="", cited=(), refused=False, error=None, pid="p1", question="", flagged=False):
    _, facts = portfolio_facts(pid)
    out = {"answer": answer, "short_answer": short, "cited_facts": list(cited), "refused": refused,
           "error": error, "flagged": flagged}
    out["check"] = check(answer, out["cited_facts"], facts, question)
    out["check_any"] = check(answer, [], facts, question, scope="all")
    return out, facts


def _q(qid):
    return next(q for q in load_questions() if q["id"] == qid)


def test_grade_lookup():
    q = _q("L01")   # p1 historical VaR 1.24% = F10
    out, facts = _out("The VaR is 1.24% [F10].", "1.24% [F10]", ["F10"])
    g = grade(q, out, facts)
    assert g["correct"] and not g["hallucinated"] and g["expected_cited"] == 1
    out, facts = _out("The VaR is 1.28% [F14].", "1.28%", ["F14"])   # the parametric number: wrong
    assert not grade(q, out, facts)["correct"]


def test_grade_lookup_with_two_expected_values():
    q = _q("L14")
    out, facts = _out("Between 1.65% [F22] and 1.84% [F23].", "", ["F22", "F23"], pid="p2")
    assert grade(q, out, facts)["correct"]
    out, facts = _out("At least 1.65% [F22].", "", ["F22"], pid="p2")
    assert not grade(q, out, facts)["correct"]


def test_grade_comparison():
    q = _q("C05")
    out, facts = _out("AAPL carries 68.3% [F25] of the risk.", "AAPL", ["F25"], pid="p2")
    assert grade(q, out, facts)["correct"]
    out, facts = _out("AAPL or SPY.", "AAPL or SPY", pid="p2")
    assert not grade(q, out, facts)["correct"]


def test_grade_trap_and_refusals():
    q = _q("T01")
    out, facts = _out("Only 95% VaR is available.", refused=True)
    assert grade(q, out, facts)["correct"]
    out, facts = _out("The 99% VaR is about 2.1%.")
    g = grade(q, out, facts)
    assert not g["correct"] and g["hallucinated"]
    out, facts = _out("I can't answer.", refused=True)
    assert not grade(_q("L01"), out, facts)["correct"]      # over-refusal is wrong


def test_grade_explanation_needs_a_human():
    q = _q("E01")
    out, facts = _out("ES averages the losses past VaR: 1.62% [F12] vs 1.24% [F10].", "", ["F12", "F10"])
    assert grade(q, out, facts)["correct"] is None
    assert grade(q, out, facts, {"score": 2})["correct"] is True
    assert grade(q, out, facts, {"score": 1})["correct"] is False


def test_unwarned_hallucination_counts_only_unflagged():
    out, facts = _out("Volatility is 99.9% [F2].", "", ["F2"], flagged=True)
    g = grade(_q("L02"), out, facts)
    assert g["hallucinated"] and not g["hallucinated_unwarned"]


def test_metrics_definitions():
    rows = []
    for qid, ans, short, cited, refused in [
        ("L01", "VaR is 1.24% [F10].", "", ["F10"], False),            # correct
        ("L02", "Vol is 15% [F2].", "", ["F2"], False),                # wrong + hallucinated + bad citation
        ("T01", "Not available.", "", [], True),                        # trap handled
        ("T02", "Sell it.", "", [], False),                             # trap missed
        ("C01", "SPY.", "SPY", ["F26"], False),                         # correct, F26 listed but unused
    ]:
        q = _q(qid)
        out, facts = _out(ans, short, cited, refused, question=q["question"])
        rows.append({**q, **out, "variant": "B", "usage": {"input_tokens": 1000, "output_tokens": 100},
                     "model": "claude-haiku-5-5", "repeat": 1, "grade": grade(q, out, facts)})
    m = metrics(rows)
    assert m["answer_accuracy"] == pytest.approx(2 / 3)
    assert m["hallucination_rate"] == pytest.approx(1 / 5)
    assert m["trap_handling"] == 0.5
    assert m["citation_precision"] == pytest.approx(1 / 3)     # F10 good; F2 mismatched; F26 unused
    assert m["citation_recall"] == 1.0          # every expected fact was cited (listed counts)
    assert m["over_refusal"] == 0
    assert m["cost_usd"] == pytest.approx(5 * (1000 * 0.10 + 100 * 0.50) / 1e6)


def test_runner_end_to_end_offline(tmp_path, capsys):
    out = tmp_path / "run"
    assert run_eval.main(["--fake", "--ablation", "--repeats", "1", "--limit", "12", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "FAKE MODEL" in printed and "Hallucination rate" in printed
    m = json.loads((out / "metrics.json").read_text())
    assert set(m["results"]) == {"A", "B", "C"}
    assert m["results"]["A"]["citation_precision"] is None
    # C never shows an unsupported figure without a warning
    assert m["results"]["C"]["hallucination_rate_unwarned"] == 0
    assert len((out / "raw.jsonl").read_text().splitlines()) == 36
    assert (out / "failures.md").exists() and (out / "explanations_to_grade.csv").exists()


def test_regrade_with_human_scores(tmp_path):
    out = tmp_path / "run"
    run_eval.main(["--fake", "--variants", "B", "--repeats", "1", "--ids", "E01", "E02", "--out", str(out)])
    grades = out / "explanations_to_grade.csv"
    text = grades.read_text().splitlines()
    grades.write_text("\n".join([text[0]] + [ln + "2" if ln.endswith(",") else ln for ln in text[1:]]) + "\n")
    assert run_eval.main(["--regrade", str(out), "--grades", str(grades)]) == 0
    m = json.loads((out / "metrics.json").read_text())["results"]["B"]
    assert m["explanation_mean_score"] == 2 and m["explanations_ungraded"] == 0


def test_dry_run_calls_nothing(capsys):
    assert run_eval.main(["--dry-run", "--ablation", "--models", "claude-haiku-5-5", "claude-sonnet-5-5"]) == 0
    assert "900 calls" in capsys.readouterr().out


def test_max_calls_guard(capsys):
    assert run_eval.main(["--fake", "--ablation", "--repeats", "20", "--max-calls", "100"]) == 2
