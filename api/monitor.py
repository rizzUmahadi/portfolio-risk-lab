"""Check every saved portfolio's limits. Meant for cron or a scheduler:

    python -m api.monitor            # exit code 1 if any limit is breached

Prints one line per portfolio and records each result in the database.
"""

from __future__ import annotations

import sys

from . import engine, store
from .schemas import Limits, PortfolioIn


def run(path: str | None = None, out=sys.stdout) -> int:
    total = 0
    for p in store.list_all(path):
        try:
            res = engine.check_limits(PortfolioIn(**p["portfolio"]), Limits(**p["limits"]))
        except (engine.InputError, RuntimeError) as e:
            print(f"[error ] {p['name']}: {e}", file=out)
            total += 1
            continue
        store.record_check(p["id"], res, path)
        total += res["breaches"]
        flag = "BREACH" if res["breaches"] else "ok"
        detail = "; ".join(f"{c['check']} {c['value']:.4g} > {c['limit']:.4g}"
                           for c in res["checks"] if c["status"] == "breach")
        print(f"[{flag:6}] {p['name']} ({res['as_of']}){': ' + detail if detail else ''}", file=out)
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(run())
