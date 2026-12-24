"""The number checker: code, not AI, decides whether a number is supported.

Every number in the answer is pulled out, converted to one scale, and matched
to a fact. A number is supported when it is a correct rounding of a fact's
value at the precision the answer wrote it with (so "14%" and "14.2%" both
match a volatility of 0.1423, but "14.5%" does not).

Rules, in order:
1. Citations like [F3] are removed before numbers are read, and remembered:
   a number directly followed by [F3] must match F3 itself.
2. Context numbers are ignored: anything that also appears in the question or
   in a fact label ("95%", "1-day"), "S&P 500", ISO dates and years.
3. A number with no citation is supported if it matches a cited fact (and is
   listed under missing_citations), unsupported otherwise.
4. With scope="all" (used by the eval to compare variants that don't cite),
   a number is supported if it matches any fact at all.

Signs are ignored when matching, so "a 20.1% fall" matches a drawdown of
-0.201. Numbers written as words ("twice", "half") are not read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .facts import Fact

CITE = re.compile(r"\[\s*(F\d+(?:\s*[,;]\s*F\d+)*)\s*\]")
NUMBER = re.compile(
    r"(?<![\w.])"                       # not inside a word or another number
    r"(?P<sign>[-−–+])?\s?"
    r"(?P<usd>\$)?\s?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<suffix>\s?%|\s?percent\b|\s?[kKmM]\b|x\b|×)?"
)
# Strip these before reading numbers: they contain digits but are not claims.
CONTEXT_PATTERNS = [
    re.compile(r"\bS&P\s?500\b", re.I),
    re.compile(r"\b(19|20)\d{2}-\d{2}-\d{2}\b"),          # ISO dates
    re.compile(r"\b(?:19|20)\d{2}\b(?![.,]?\d|\s?%)"),     # years
    re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.I),          # ordinals
    re.compile(r"\bF\d+\b"),                              # stray fact IDs
    re.compile(r"\b\d+/\d+\b"),                           # 60/40
    re.compile(r"^\s*\d+[.)]\s", re.M),                   # list numbering
]


@dataclass(frozen=True)
class Number:
    text: str            # as written, e.g. "-14.2%"
    value: float         # on the fact scale: 14.2% -> 0.142, $1.3k -> 1300
    decimals: int        # precision as written, on the same scale (14.2% -> 3)
    kind: str            # pct | usd | plain
    cites: tuple[str, ...]   # fact IDs right after it


def _parse(m: re.Match, cites: tuple[str, ...]) -> Number:
    raw = m.group("num").replace(",", "")
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    v = float(raw)
    suffix = (m.group("suffix") or "").strip().lower()
    kind = "usd" if m.group("usd") else "plain"
    if suffix in ("%", "percent"):
        kind, v, decimals = "pct", v / 100, decimals + 2     # stored as a fraction
    elif suffix in ("k", "m"):
        mult = 1_000 if suffix == "k" else 1_000_000
        v *= mult
        decimals -= 3 if suffix == "k" else 6       # "$1.3k" is precise to $100
    if m.group("sign") in ("-", "−", "–"):
        v = -v
    return Number(m.group(0).strip(), v, decimals, kind, cites)


def _clean(text: str) -> str:
    """Remove citations and context patterns, keeping positions of the rest."""
    text = CITE.sub(lambda m: "[" + "#" * (len(m.group(0)) - 2) + "]", text)
    for p in CONTEXT_PATTERNS:
        text = p.sub(lambda m: " " * len(m.group(0)), text)
    return text


def numbers_in(text: str) -> list[Number]:
    """Numbers that are claims: citations and context patterns removed, but the
    citation after each number still recorded."""
    cleaned = _clean(text)
    # read citations from the original text at the same positions
    out = []
    for m in NUMBER.finditer(cleaned):
        after = text[m.end():m.end() + 40]
        c = re.match(r"\s*\)?\s*" + CITE.pattern, after)
        cites = tuple(i.strip() for i in re.split(r"[,;]", c.group(1))) if c else ()
        out.append(_parse(m, cites))
    return out


def _close(written: float, decimals: int, target: float) -> bool:
    """Is `written` a correct rounding of `target` at `decimals` places?"""
    return abs(abs(written) - abs(target)) <= 0.5 * 10 ** (-decimals) + 1e-9


def _shown(f: Fact) -> tuple[float, int] | None:
    """The number as displayed and its precision, on the fact scale."""
    s = f.shown.replace("$", "").replace(",", "").replace("%", "").strip()
    try:
        v = float(s)
    except ValueError:
        return None
    d = len(s.split(".")[1]) if "." in s else 0
    return (v / 100, d + 2) if f.unit == "pct" else (v, d)


def matches(n: Number, f: Fact) -> bool:
    """Is n a correct rounding of the fact's raw value, or of its displayed
    value at no more precision than the display has?"""
    if n.kind == "pct" and f.unit != "pct" or n.kind == "usd" and f.unit != "usd":
        return False
    readings = [(n.value, n.decimals)]
    if n.kind == "plain" and f.unit == "pct":
        readings.append((n.value / 100, n.decimals + 2))     # "14.2" written without the % sign
    sh = _shown(f)
    for v, d in readings:
        if _close(v, d, f.value):
            return True
        if sh is not None and d <= sh[1] and _close(v, d, sh[0]):
            return True
    return False


def context_numbers(question: str, facts: list[Fact]) -> list[Number]:
    """Numbers in the question and in fact labels: allowed without a fact."""
    out = numbers_in(question or "")
    for f in facts:
        out += numbers_in(f.label)
    return out


def _is_context(n: Number, ctx: list[Number]) -> bool:
    for c in ctx:
        if c.kind == n.kind and abs(abs(c.value) - abs(n.value)) < 1e-12:
            return True
        # "95%" in a label and "0.95" in the answer, or "1-day" and "1 day"
        if {c.kind, n.kind} == {"pct", "plain"}:
            pc, pn = (c, n) if c.kind == "pct" else (n, c)
            if abs(abs(pc.value) - abs(pn.value)) < 1e-12:
                return True
    return False


def check(answer: str, cited: list[str] | None, facts: list[Fact], question: str = "",
          scope: str = "cited") -> dict:
    """Check every number in `answer`.

    scope="cited" (the production rule): a number must match the fact cited
    right after it, or, without an inline citation, one of the cited facts.
    scope="all": a number is supported if it matches any fact (for answers
    that don't cite at all, like ablation variant A).

    Returns supported, unsupported, bad_citations, missing_citations and ok.
    ok is False when any number is unsupported or a citation is unknown or
    points at the wrong number; an unused citation is reported but not
    blocking."""
    by_id = {f.id: f for f in facts}
    listed = [c.strip() for c in (cited or []) if isinstance(c, str)]
    inline = [m.replace(" ", "") for g in CITE.findall(answer or "") for m in re.split(r"[,;]", g)]
    cited_ids = list(dict.fromkeys(listed + inline))
    ctx = context_numbers(question, facts)

    supported, unsupported, missing = [], [], []
    mismatched: set[str] = set()
    for n in numbers_in(answer or ""):
        if _is_context(n, ctx):
            continue
        if scope == "all":
            hit = next((f for f in facts if matches(n, f)), None)
            if hit:
                supported.append({"text": n.text, "fact": hit.id})
            else:
                unsupported.append({"text": n.text, "reason": "matches no fact"})
            continue
        if n.cites:
            hit = next((by_id[c] for c in n.cites if c in by_id and matches(n, by_id[c])), None)
            if hit:
                supported.append({"text": n.text, "fact": hit.id})
            else:
                known = [c for c in n.cites if c in by_id]
                mismatched.update(known)
                shown = ", ".join(f"{c} = {by_id[c].shown}" for c in known) or "unknown ID"
                unsupported.append({"text": n.text, "reason": f"does not match its citation ({shown})"})
            continue
        hit = next((by_id[c] for c in cited_ids if c in by_id and matches(n, by_id[c])), None)
        if hit:
            supported.append({"text": n.text, "fact": hit.id})
            missing.append(n.text)
        else:
            other = next((f for f in facts if matches(n, f)), None)
            reason = (f"no citation; matches {other.id} but {other.id} is not cited" if other
                      else "no citation and matches no cited fact")
            unsupported.append({"text": n.text, "reason": reason})

    bad = []
    for c in cited_ids:
        if c not in by_id:
            bad.append({"id": c, "reason": "unknown fact ID"})
        elif c in mismatched:
            bad.append({"id": c, "reason": "cited next to a number it does not match"})
        elif scope == "cited" and c not in inline:
            bad.append({"id": c, "reason": "listed but never cited in the answer"})
    blocking = [b for b in bad if b["reason"] != "listed but never cited in the answer"]
    return {"supported": supported, "unsupported": unsupported, "bad_citations": bad,
            "missing_citations": missing, "cited": cited_ids,
            "ok": not unsupported and not blocking}
