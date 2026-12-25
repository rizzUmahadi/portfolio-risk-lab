"""Operating mode and limits, read from the environment at call time (so tests
and deployments can change them without code changes).

RISKKIT_MODE
  production (default)  real market data only. A data failure is an error,
                        never a silent switch to synthetic prices.
  demo                  synthetic sample data is allowed and every result is
                        labelled as a demo. For offline showcases only.
RISKKIT_AUTH            "on" (default) or "off". Off is for local development:
                        every request acts as the owner "local".
RISKKIT_MAX_DATA_AGE_DAYS   business days before live data counts as stale (default 4)
RISKKIT_RATE_PER_MINUTE     cost units per API key per minute (default 60)
RISKKIT_ASK_MODEL           model for POST /ask (default claude-haiku-5-5; also gemini-3.8-flash or ollama:llama3.1:8b)
RISKKIT_ASK_EFFORT          effort for POST /ask: low (default), medium, high
ANTHROPIC_API_KEY / GEMINI_API_KEY   read by the model SDKs for POST /ask; never stored by this app
"""

from __future__ import annotations

import os


def mode() -> str:
    m = os.environ.get("RISKKIT_MODE", "production").strip().lower()
    if m not in ("production", "demo"):
        raise RuntimeError(f"RISKKIT_MODE must be 'production' or 'demo', not {m!r}")
    return m


def is_demo() -> bool:
    return mode() == "demo"


def auth_enabled() -> bool:
    return os.environ.get("RISKKIT_AUTH", "on").strip().lower() != "off"


def max_data_age_days() -> int:
    return int(os.environ.get("RISKKIT_MAX_DATA_AGE_DAYS", "4"))


def rate_per_minute() -> float:
    return float(os.environ.get("RISKKIT_RATE_PER_MINUTE", "60"))


def ask_model() -> str:
    return os.environ.get("RISKKIT_ASK_MODEL", "claude-haiku-5-5").strip()


def ask_effort() -> str:
    e = os.environ.get("RISKKIT_ASK_EFFORT", "low").strip().lower()
    if e not in ("low", "medium", "high", "xhigh", "max"):
        raise RuntimeError(f"RISKKIT_ASK_EFFORT must be low, medium, high, xhigh or max, not {e!r}")
    return e
