"""Check every saved portfolio's limits. Meant for cron or a scheduler:

    python -m api.monitor

Exit codes: 0 all ok; 1 at least one limit breached; 2 at least one check
could not be completed (error, stale data or an unmeasurable metric) and
nothing was breached. Every attempt is recorded, including failures, and a
heartbeat file is written so a container health check can tell the job is alive.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from . import engine, store
from .schemas import Limits, PortfolioIn


def heartbeat_path() -> Path:
    return Path(os.environ.get("RISKKIT_HEARTBEAT", "monitor.heartbeat"))


def run(path: str | None = None, out=sys.stdout) -> int:
    breached = incomplete = False
    for p in store.list_all(None, path):
        try:
            res = engine.check_limits(PortfolioIn(**p["portfolio"]), Limits(**p["limits"]))
        except Exception as e:      # data outage, bad ticker, bug: record it, keep going
            res = engine.failed_check(e)
            store.record_check(p["id"], res, path)
            store.audit("monitor.check", "error", p["owner"], str(p["id"]), res["error"], path)
            print(f"[ERROR      ] {p['owner']}/{p['name']}: {res['error']}", file=out)
            incomplete = True
            continue
        store.record_check(p["id"], res, path)
        store.audit("monitor.check", res["status"], p["owner"], str(p["id"]), path=path)
        status = res["status"]
        breached |= status == "breach"
        incomplete |= status == "unavailable"
        detail = "; ".join(
            f"{c['check']} {c['value']:.4g} > {c['limit']:.4g}" if c["status"] == "breach"
            else f"{c['check']} unavailable ({c.get('reason', 'no value')})"
            for c in res["checks"] if c["status"] != "ok")
        demo = " [DEMO DATA]" if res.get("demo") else ""
        print(f"[{status.upper():11}] {p['owner']}/{p['name']} ({res['as_of']}){demo}"
              f"{': ' + detail if detail else ''}", file=out)
    try:
        heartbeat_path().write_text(str(time.time()))
    except OSError:
        pass
    return 1 if breached else (2 if incomplete else 0)


if __name__ == "__main__":
    sys.exit(run())
