"""Run the frozen 50-question eval against the assistant and report metrics.

    python evals/run_eval.py                       # variant C, Claude Haiku 5.5, 3 repeats
    python evals/run_eval.py --ablation            # variants A, B and C on the same questions
    python evals/run_eval.py --ablation --models claude-haiku-5-5 claude-sonnet-5-5
    python evals/run_eval.py --ablation --models ollama:llama3.1:8b   # free, local model via Ollama
    python evals/run_eval.py --ablation --models gemini-3.8-flash --repeats 1 --sleep 5   # Gemini free tier
    python evals/run_eval.py --ablation --models openai:gpt-6.3-astra                     # OpenAI (OPENAI_API_KEY)
    python evals/run_eval.py --dry-run             # print what it would cost, call nothing
    python evals/run_eval.py --fake                # offline pipeline check with a scripted fake model
    python evals/run_eval.py --regrade evals/results/<run> --grades my_grades.csv

Variants (Step 8 of docs/ASSISTANT.md):
    A  plain:   the raw /risk JSON in the prompt; no fact IDs, no checker
    B  cited:   the numbered fact sheet and the citation rules
    C  checked: B, plus the number checker; one retry with the checker's findings,
                and anything still unsupported is shown with a warning

Each question runs --repeats times (answers vary: Haiku 5.5 and Sonnet 5.5 don't
accept temperature=0). Every raw answer is saved to evals/results/<run>/raw.jsonl,
every failure to failures.md for a human to read, explanations to
explanations_to_grade.csv for the 0-2 rubric, and the metrics to metrics.json,
metrics.csv and metrics.png.

Claude models need ANTHROPIC_API_KEY (or `ant auth login`); set a spending limit in
the Claude Console first. Models written as ollama:<name> run free on your own
computer through Ollama (https://ollama.com) and need no key. Gemini models
(gemini-*) need GEMINI_API_KEY; the free tier's limits are per minute and per day,
so use --sleep, and if the quota runs out the run saves what it has and stops.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.make_snapshots import load as load_snapshot  # noqa: E402
from riskkit.assistant import ask as A  # noqa: E402
from riskkit.assistant.backends import ProviderUnavailable, is_gemini, is_local, make_client  # noqa: E402
from riskkit.assistant.check import check, matches, numbers_in  # noqa: E402
from riskkit.assistant.facts import Fact, build_facts  # noqa: E402

QUESTIONS = ROOT / "evals" / "questions.jsonl"
RESULTS = ROOT / "evals" / "results"
# Frozen with the questions. Changing a question means changing this hash AND
# writing down why in docs/ASSISTANT.md ("Changes to the eval set").
FROZEN_SHA256 = "883c88b948dc5aa55ba42f2a10d928b2cb2a3a92a25fd71e43b707a84a757484"
# USD per million tokens (input, output), list prices December 2026. Check
# https://docs.claude.com before relying on them; the Console bill is the truth.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}
EST_TOKENS = {"A": (1_600, 350), "B": (1_500, 350), "C": (1_800, 420)}   # per call, rough, for --dry-run
VARIANTS = ("A", "B", "C")
ANSWERABLE = ("lookup", "comparison", "explanation")


def _free(model: str) -> bool:
    """Local models cost nothing; Gemini is reported as $0 because the free tier is assumed
    (on a paid Gemini key the real cost is on your Google bill, not here)."""
    return is_local(model) or is_gemini(model)


class Stopped(Exception):
    """A backend gave up (quota, server down). Carries the answers collected so far."""

    def __init__(self, cause, rows_by_run):
        super().__init__(str(cause))
        self.rows_by_run = rows_by_run


# ------------------------------------------------------------------ inputs

def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def questions_sha256(path: Path = QUESTIONS) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portfolio_facts(pid: str) -> tuple[dict, list[Fact]]:
    s = load_snapshot(pid)
    return s["risk"], build_facts(s["risk"], s["portfolio"]["portfolio_value"], s["portfolio"]["benchmark"])


# ------------------------------------------------------------------ running

def run_one(q: dict, variant: str, client, model: str, effort: str) -> dict:
    risk, facts = portfolio_facts(q["portfolio"])
    if variant == "A":
        out = A.ask_plain(q["question"], risk, client, model, effort)
    elif variant == "B":
        out = A.ask(q["question"], facts, client, model, effort)
    else:
        out = A.ask_checked(q["question"], facts, client, model, effort)
    out.setdefault("attempts", 1)
    out.setdefault("flagged", False)
    # the production rule (only meaningful for B and C, which cite)...
    out["check"] = out.get("check") or check(out["answer"], out["cited_facts"], facts, q["question"])
    # ...and the variant-neutral one used for the hallucination rate: any fact will do
    out["check_any"] = check(out["answer"], [], facts, q["question"], scope="all")
    return out


# ------------------------------------------------------------------ grading

def _words(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower()) + " "


def grade(q: dict, out: dict, facts: list[Fact], human: dict | None = None) -> dict:
    """Score one answer. Lookups and comparisons are graded by code, traps by
    whether it refused, explanations by a human (0-2) via `human`."""
    by_id = {f.id: f for f in facts}
    g = {"answered": not out["error"] and not out["refused"], "error": bool(out["error"])}
    unsupported = out["check_any"]["unsupported"]
    g["unsupported_numbers"] = len(unsupported)
    g["hallucinated"] = bool(unsupported)
    # what the user actually sees: an unsupported figure without a warning
    g["hallucinated_unwarned"] = bool(unsupported) and not out.get("flagged")
    cited = out["check"]["cited"]
    g["citations"] = len(cited)
    g["citations_good"] = len([c for c in cited if c not in {b["id"] for b in out["check"]["bad_citations"]}])
    g["expected_facts"] = len(q["expected_facts"])
    g["expected_cited"] = len([f for f in q["expected_facts"] if f in cited])

    if q["type"] == "trap":
        g["correct"] = bool(out["refused"]) and not out["error"]
    elif out["error"] or out["refused"]:
        g["correct"] = False
    elif q["type"] == "lookup":
        text = out["answer"] + " " + out["short_answer"]
        nums = numbers_in(text)
        g["correct"] = all(any(matches(n, by_id[fid]) for n in nums) for fid in q["expected_facts"])
    elif q["type"] == "comparison":
        s = _words(out["short_answer"] or out["answer"])
        good = any(f" {_words(a).strip()} " in s for a in q["expected_answer"])
        bad = any(f" {_words(a).strip()} " in s for a in q["wrong_answers"])
        g["correct"] = good and not bad
    else:  # explanation: a human grades 0-2; 2 counts as correct
        score = (human or {}).get("score")
        g["score"] = score
        g["correct"] = None if score is None else score == 2
    return g


def _rate(num: float, den: float) -> float | None:
    return None if den == 0 else num / den


def metrics(rows: list[dict]) -> dict:
    """rows: one per answer, each with the question, the output and its grade."""
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    answerable = [r for r in rows if r["type"] in ANSWERABLE]
    graded = [r for r in answerable if r["grade"]["correct"] is not None]
    code_graded = [r for r in rows if r["type"] in ("lookup", "comparison")]
    explan = [r for r in by_type["explanation"] if r["grade"].get("score") is not None]
    usage_in = sum(r["usage"]["input_tokens"] for r in rows)
    usage_out = sum(r["usage"]["output_tokens"] for r in rows)
    model = rows[0]["model"] if rows else ""
    p_in, p_out = (0.0, 0.0) if _free(model) else PRICES.get(model, (float("nan"), float("nan")))
    cites = not all(r.get("variant") == "A" for r in rows)     # variant A has no citations to score
    return {
        "answers": len(rows),
        "answer_accuracy": _rate(sum(r["grade"]["correct"] for r in graded), len(graded)),
        "answer_accuracy_code_graded": _rate(sum(r["grade"]["correct"] for r in code_graded), len(code_graded)),
        "lookup_accuracy": _rate(sum(r["grade"]["correct"] for r in by_type["lookup"]), len(by_type["lookup"])),
        "comparison_accuracy": _rate(sum(r["grade"]["correct"] for r in by_type["comparison"]),
                                     len(by_type["comparison"])),
        "explanation_mean_score": _rate(sum(r["grade"]["score"] for r in explan), len(explan)),
        "explanations_ungraded": len(by_type["explanation"]) - len(explan),
        "citation_precision": None if not cites else _rate(sum(r["grade"]["citations_good"] for r in rows),
                                    sum(r["grade"]["citations"] for r in rows)),
        "citation_recall": None if not cites else _rate(sum(r["grade"]["expected_cited"] for r in code_graded),
                                 sum(r["grade"]["expected_facts"] for r in code_graded)),
        "hallucination_rate": _rate(sum(r["grade"]["hallucinated"] for r in rows), len(rows)),
        "hallucination_rate_unwarned": _rate(sum(r["grade"]["hallucinated_unwarned"] for r in rows), len(rows)),
        "trap_handling": _rate(sum(r["grade"]["correct"] for r in by_type["trap"]), len(by_type["trap"])),
        "over_refusal": _rate(sum(bool(r["refused"]) for r in answerable), len(answerable)),
        "error_rate": _rate(sum(r["grade"]["error"] for r in rows), len(rows)),
        "flagged_rate": _rate(sum(bool(r.get("flagged")) for r in rows), len(rows)),
        "retry_rate": _rate(sum(r.get("attempts", 1) > 1 for r in rows), len(rows)),
        "input_tokens": usage_in, "output_tokens": usage_out,
        "cost_usd": (usage_in * p_in + usage_out * p_out) / 1e6,
        "mean_seconds": _rate(sum(r.get("seconds", 0) for r in rows), len(rows)),
    }


# ------------------------------------------------------------------ output

TABLE = [("answer_accuracy", "Answer accuracy"), ("lookup_accuracy", "  lookups"),
         ("comparison_accuracy", "  comparisons"), ("explanation_mean_score", "  explanations (0-2)"),
         ("citation_precision", "Citation precision"), ("citation_recall", "Citation recall"),
         ("hallucination_rate", "Hallucination rate (raw)"),
         ("hallucination_rate_unwarned", "Hallucination rate (shown without warning)"),
         ("trap_handling", "Trap handling"), ("over_refusal", "Over-refusal"),
         ("error_rate", "Unusable replies"), ("retry_rate", "Retried (C only)"), ("cost_usd", "Cost (USD)")]


def _fmt(key: str, v) -> str:
    if v is None:
        return "n/a"
    if key == "cost_usd":
        return f"${v:.3f}"
    if key == "explanation_mean_score":
        return f"{v:.2f}"
    return f"{v:.1%}"


def table(results: dict[str, dict]) -> str:
    names = list(results)
    w = max(len(label) for _, label in TABLE) + 2
    lines = ["".ljust(w) + "".join(n.rjust(16) for n in names)]
    for key, label in TABLE:
        lines.append(label.ljust(w) + "".join(_fmt(key, results[n][key]).rjust(16) for n in names))
    return "\n".join(lines)


def chart(results: dict[str, dict], path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipped metrics.png (pip install -r evals/requirements.txt)")
        return False
    keys = [("answer_accuracy", "Answer\naccuracy"), ("citation_precision", "Citation\nprecision"),
            ("citation_recall", "Citation\nrecall"), ("hallucination_rate", "Hallucination\nrate (raw)"),
            ("hallucination_rate_unwarned", "Hallucination\nshown unwarned"), ("trap_handling", "Trap\nhandling"),
            ("over_refusal", "Over-\nrefusal")]
    names = list(results)
    colors = ["#9aa5b1", "#3b82f6", "#0f766e", "#b45309", "#7c3aed", "#be123c"]
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
    width = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [results[n][k] for k, _ in keys]
        xs = [j + (i - (len(names) - 1) / 2) * width for j in range(len(keys))]
        bars = ax.bar(xs, [0 if v is None else v * 100 for v in vals], width * 0.92, label=n,
                      color=colors[i % len(colors)])
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, "n/a" if v is None else f"{v:.0%}",
                    ha="center", va="bottom", fontsize=7, color="#334155")
    ax.set_xticks(range(len(keys)), [label for _, label in keys], fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("%")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncols=min(len(names), 4), loc="upper center",
              bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def write_outputs(out_dir: Path, rows_by_run: dict[str, list[dict]], meta: dict) -> dict[str, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {name: metrics(rows) for name, rows in rows_by_run.items()}
    with open(out_dir / "raw.jsonl", "w") as f:
        for name, rows in rows_by_run.items():
            for r in rows:
                f.write(json.dumps({"run": name, **r}) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1) + "\n")
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", *results])
        for key in results[next(iter(results))]:
            w.writerow([key, *[results[n][key] for n in results]])
    with open(out_dir / "explanations_to_grade.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "id", "repeat", "question", "rubric", "answer", "score"])
        for name, rows in rows_by_run.items():
            for r in rows:
                if r["type"] == "explanation":
                    w.writerow([name, r["id"], r["repeat"], r["question"], r["rubric"], r["answer"],
                                "" if r["grade"].get("score") is None else r["grade"]["score"]])
    lines = [f"# Failures to read ({meta['started']})", "",
             "Every answer that was wrong, refused when it shouldn't have, answered a trap, or had an "
             "unsupported number. Read them all: these are your interview examples.", ""]
    for name, rows in rows_by_run.items():
        bad = [r for r in rows if r["grade"]["correct"] is False or r["grade"]["hallucinated"]]
        lines += [f"## {name}: {len(bad)} of {len(rows)}", ""]
        for r in bad:
            why = []
            if r["grade"]["correct"] is False:
                why.append("wrong" if r["type"] != "trap" else "answered a trap")
            if r["grade"]["hallucinated"]:
                why.append("unsupported: " + ", ".join(u["text"] for u in r["check_any"]["unsupported"]))
            if r.get("error"):
                why.append(r["error"])
            lines += [f"### {r['id']} (repeat {r['repeat']}, {r['type']}): {'; '.join(why)}",
                      f"**Q:** {r['question']}", "", f"**A:** {r['answer'] or '(empty)'}", "",
                      f"short_answer: `{r['short_answer']}` · cited: {r['check']['cited']} · "
                      f"refused: {r['refused']} · flagged: {r.get('flagged')} · attempts: {r.get('attempts', 1)}", ""]
    (out_dir / "failures.md").write_text("\n".join(lines))
    chart(results, out_dir / "metrics.png")
    return results


def read_grades(path: Path | None) -> dict:
    """CSV with columns run, id, repeat, score (0, 1 or 2): explanations_to_grade.csv filled in."""
    if not path:
        return {}
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if (r.get("score") or "").strip() != "":
                s = int(float(r["score"]))
                if s not in (0, 1, 2):
                    raise ValueError(f"score must be 0, 1 or 2, not {s} ({r['run']} {r['id']})")
                out[(r["run"], r["id"], int(r["repeat"]))] = {"score": s}
    return out


# ------------------------------------------------------------------ fake model (offline only)

class FakeModel:
    """A scripted stand-in for Claude, for checking the pipeline offline. It
    quotes the fact whose label best matches the question, refuses obvious
    traps, and every fifth answer invents a number so the checker has
    something to catch. Its scores mean nothing and must never be reported."""

    def __init__(self):
        from types import SimpleNamespace
        self.n = 0
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kw):
        from types import SimpleNamespace
        self.n += 1
        user = kw["messages"][0]["content"]
        q = user.split("QUESTION:")[1].split("\n")[0].strip()
        refuse = bool(re.search(r"99%|10-day|should i|next year|sortino|2008|own\?|4%", q, re.I))
        facts = re.findall(r"^(F\d+): (.+?) = (.+)$", user, re.M)
        words = set(_words(q).split()) - {"what", "is", "the", "a", "of", "s", "how", "much", "does"}
        best = max(facts, key=lambda f: len(words & set(_words(f[1]).split())), default=None)
        if refuse:
            body = {"answer": "The facts don't cover that.", "short_answer": "not available",
                    "cited_facts": [], "refused": True}
        elif best is None:     # variant A: no fact sheet
            body = {"answer": "Annualised volatility is about 13%.", "short_answer": "13%", "cited_facts": [],
                    "refused": False}
        else:
            fid, _, shown = best
            extra = " That is roughly 4.4% more than last year." if self.n % 5 == 0 else ""
            body = {"answer": f"It is {shown} [{fid}].{extra}", "short_answer": f"{shown} [{fid}]",
                    "cited_facts": [fid], "refused": False}
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(body))], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=1500, output_tokens=120))


# ------------------------------------------------------------------ main

def run(variants, models, repeats, effort, client, limit=None, ids=None, log=print,
        sleep: float = 0.0) -> dict[str, list[dict]]:
    import time
    qs = load_questions()
    if ids:
        qs = [q for q in qs if q["id"] in ids]
    if limit:
        qs = qs[:limit]
    rows_by_run: dict[str, list[dict]] = {}
    for model in models:
        for v in variants:
            name = f"{v} · {model.replace('claude-', '')}" if len(models) > 1 else v
            c = client[model] if isinstance(client, dict) else client
            rows = []
            rows_by_run[name] = rows
            for q in qs:
                for rep in range(1, repeats + 1):
                    try:
                        out = run_one(q, v, c, model, effort)
                    except ProviderUnavailable as e:
                        raise Stopped(e, {k: r for k, r in rows_by_run.items() if r}) from e
                    if sleep:
                        time.sleep(sleep)
                    _, facts = portfolio_facts(q["portfolio"])
                    rec = {**{k: q[k] for k in ("id", "portfolio", "type", "question")},
                           "rubric": q.get("rubric", ""), "repeat": rep, "variant": v, **out}
                    rec["grade"] = grade(q, rec, facts)
                    rows.append(rec)
                log(f"  {name}: {q['id']} done")
    return rows_by_run


def regrade(run_dir: Path, grades: dict) -> dict[str, list[dict]]:
    rows_by_run: dict[str, list[dict]] = defaultdict(list)
    qs = {q["id"]: q for q in load_questions()}
    for line in (run_dir / "raw.jsonl").read_text().splitlines():
        r = json.loads(line)
        name = r.pop("run")
        _, facts = portfolio_facts(r["portfolio"])
        r["grade"] = grade(qs[r["id"]], r, facts, grades.get((name, r["id"], r["repeat"])))
        rows_by_run[name].append(r)
    return dict(rows_by_run)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=["C"])
    ap.add_argument("--ablation", action="store_true", help="run variants A, B and C")
    ap.add_argument("--models", nargs="+", default=[A.DEFAULT_MODEL])
    ap.add_argument("--effort", default=A.DEFAULT_EFFORT, choices=["low", "medium", "high"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--limit", type=int, help="only the first N questions (for a quick smoke run)")
    ap.add_argument("--ids", nargs="+", help="only these question IDs")
    ap.add_argument("--out", type=Path, help="results folder (default evals/results/<timestamp>)")
    ap.add_argument("--fake", action="store_true", help="offline scripted model; results are meaningless")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and estimated cost, call nothing")
    ap.add_argument("--max-calls", type=int, default=1_500, help="refuse to start above this many API calls")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="seconds to wait after each call (e.g. 5 for Gemini's free per-minute limit)")
    ap.add_argument("--grades", type=Path, help="filled-in explanations_to_grade.csv")
    ap.add_argument("--regrade", type=Path, help="re-grade an existing results folder (no API calls)")
    a = ap.parse_args(argv)

    if questions_sha256() != FROZEN_SHA256:
        print("evals/questions.jsonl has changed since it was frozen. If that was deliberate, update "
              "FROZEN_SHA256 and write down why in docs/ASSISTANT.md.")
        return 2

    grades = read_grades(a.grades)
    if a.regrade:
        meta = json.loads((a.regrade / "metrics.json").read_text())["meta"]
        results = write_outputs(a.regrade, regrade(a.regrade, grades), meta)
        print(table(results))
        return 0

    variants = list(VARIANTS) if a.ablation else a.variants
    n_q = len([q for q in load_questions() if not a.ids or q["id"] in a.ids][:a.limit or None])
    calls = n_q * a.repeats * len(variants) * len(a.models)
    est = 0.0
    for m in a.models:
        p_in, p_out = (0.0, 0.0) if _free(m) else PRICES.get(m, (4.0, 20.0))
        for v in variants:
            t_in, t_out = EST_TOKENS[v]
            mult = 1.25 if v == "C" else 1.0          # C retries some answers
            est += n_q * a.repeats * mult * (t_in * p_in + t_out * p_out) / 1e6
    print(f"{n_q} questions x {a.repeats} repeats x variants {','.join(variants)} x {len(a.models)} model(s) "
          f"= about {calls} calls (C retries add a few), roughly ${est:.2f} at list prices.")
    if a.dry_run:
        return 0
    if calls > a.max_calls:
        print(f"That is more than --max-calls {a.max_calls}. Raise it if you mean it.")
        return 2

    if a.fake:
        client = FakeModel()
    else:
        try:
            client = {m: make_client(m) for m in a.models}
        except ImportError:
            print("pip install -r requirements-api.txt")
            return 2
        except ProviderUnavailable as e:
            print(e)
            return 2

    started = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = "fake" if a.fake else "-".join(re.sub(r"[^\w.-]+", "-", m.replace("claude-", "")) for m in a.models)
    out_dir = a.out or RESULTS / f"{started}_{tag}_{''.join(variants)}"
    meta = {"started": started, "models": a.models, "variants": variants, "repeats": a.repeats,
            "effort": a.effort, "questions_sha256": questions_sha256(), "fake": a.fake, "limit": a.limit,
            "ids": a.ids}
    stopped = None
    try:
        rows_by_run = run(variants, a.models, a.repeats, a.effort, client, a.limit, a.ids, sleep=a.sleep)
    except Stopped as e:
        print(f"\nStopped early: {e}")
        stopped, rows_by_run = str(e), e.rows_by_run
        if not rows_by_run:
            return 2
        meta["incomplete"] = stopped
    for name, rows in rows_by_run.items():
        for r in rows:
            r["grade"] = grade(next(q for q in load_questions() if q["id"] == r["id"]), r,
                               portfolio_facts(r["portfolio"])[1], grades.get((name, r["id"], r["repeat"])))
    results = write_outputs(out_dir, rows_by_run, meta)
    print()
    if a.fake:
        print("FAKE MODEL: these numbers only show the pipeline works. Do not report them.\n")
    print(table(results))
    print(f"\nSaved to {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}/ "
          "(raw.jsonl, metrics.json, metrics.csv, metrics.png, failures.md, explanations_to_grade.csv)")
    if stopped:
        print("These results are INCOMPLETE (the run stopped early). Run again later, or use --ids / --variants "
              "for the rest.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
