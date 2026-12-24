"""HTTP API: auth and ownership, validation, demo vs production data rules,
numbers identical to the library, monitoring with failure recording."""
import io
import json
import math
import sqlite3

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from api import admin, engine, monitor, store  # noqa: E402
from api.main import app  # noqa: E402
from api.schemas import Limits, PortfolioIn, RiskIn  # noqa: E402
from api.security import limiter  # noqa: E402
from riskkit import risk  # noqa: E402

BASE = {"holdings": {"SPY": 60, "TLT": 40}, "source": "sample", "portfolio_value": 100_000}


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("RISKKIT_DB", str(tmp_path / "test.db"))
    monkeypatch.setenv("RISKKIT_MODE", "demo")
    monkeypatch.setenv("RISKKIT_AUTH", "on")
    monkeypatch.setenv("RISKKIT_RATE_PER_MINUTE", "100000")
    monkeypatch.setenv("RISKKIT_HEARTBEAT", str(tmp_path / "hb"))
    limiter.reset()


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def alice():
    return {"X-API-Key": store.create_api_key("alice")}


@pytest.fixture
def bob():
    return {"X-API-Key": store.create_api_key("bob")}


# ------------------------------------------------------------------ auth

def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["mode"] == "demo"


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "rk_wrong"}])
def test_endpoints_need_a_valid_key(client, headers):
    assert client.post("/risk", json=BASE, headers=headers).status_code == 401
    assert client.get("/portfolios", headers=headers).status_code == 401
    log = store.audit_log()
    assert log[0]["action"] == "auth" and log[0]["outcome"] == "denied"


def test_keys_are_hashed_and_revocable(client, alice):
    key = alice["X-API-Key"]
    with sqlite3.connect(store.os.environ["RISKKIT_DB"]) as con:
        stored = [r[0] for r in con.execute("SELECT key_hash FROM api_keys")]
    assert key not in stored and len(stored[0]) == 64
    assert client.get("/portfolios", headers=alice).status_code == 200
    store.revoke_api_keys("alice")
    assert client.get("/portfolios", headers=alice).status_code == 401


def test_users_cannot_see_or_delete_each_others_portfolios(client, alice, bob):
    pid = client.post("/portfolios", json={"name": "mine", "portfolio": BASE}, headers=alice).json()["id"]
    assert client.get(f"/portfolios/{pid}", headers=bob).status_code == 404
    assert client.delete(f"/portfolios/{pid}", headers=bob).status_code == 404
    assert client.post(f"/portfolios/{pid}/check", headers=bob).status_code == 404
    assert client.get(f"/portfolios/{pid}/history", headers=bob).status_code == 404
    assert client.get("/portfolios", headers=bob).json() == []
    assert client.get(f"/portfolios/{pid}", headers=alice).status_code == 200
    # same name is fine for a different owner
    assert client.post("/portfolios", json={"name": "mine", "portfolio": BASE}, headers=bob).status_code == 201
    assert any(e["action"] == "portfolio.delete" and e["outcome"] == "not_found"
               for e in store.audit_log("bob"))


def test_auth_off_for_local_development(client, monkeypatch):
    monkeypatch.setenv("RISKKIT_AUTH", "off")
    assert client.get("/portfolios").status_code == 200


def test_admin_cli(capsys):
    assert admin.main(["create-key", "carol"]) == 0
    key = capsys.readouterr().out.strip()
    assert store.owner_for_key(key) == "carol"
    assert admin.main(["revoke", "carol"]) == 0
    assert store.owner_for_key(key) is None
    assert admin.main([]) == 2


# ------------------------------------------------------------ rate limit

def test_rate_limit_returns_429_with_retry_after(client, alice, monkeypatch):
    monkeypatch.setenv("RISKKIT_RATE_PER_MINUTE", "5")
    limiter.reset()
    codes = [client.post("/risk", json=BASE, headers=alice).status_code for _ in range(4)]
    assert codes[:2] == [200, 200] and codes[-1] == 429
    r = client.post("/risk", json=BASE, headers=alice)
    assert int(r.headers["Retry-After"]) >= 1


# ------------------------------------------------------------ validation

@pytest.mark.parametrize("bad, msg", [
    ({"holdings": {"SPY": -10}}, "Negative"),
    ({"holdings": {"SPY": 0}}, "positive"),
    ({"confidence": 1.5}, "confidence"),
    ({"mc_dist": "cauchy"}, "mc_dist"),
    ({"source": "auto"}, "source"),
])
def test_validation_errors(client, alice, bad, msg):
    r = client.post("/risk", json={**BASE, **bad}, headers=alice)
    assert r.status_code == 422
    assert msg.lower() in r.text.lower()


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_non_finite_weights_rejected(value):
    with pytest.raises(ValueError, match="finite"):
        PortfolioIn(holdings={"SPY": value, "TLT": 1}, source="sample")


def test_infinity_in_json_body_is_rejected(client, alice):
    body = json.dumps({**BASE, "holdings": {"SPY": float("inf")}})    # Python writes Infinity
    r = client.post("/risk", content=body, headers={**alice, "content-type": "application/json"})
    assert r.status_code == 422


def test_overflowing_weights_rejected():
    with pytest.raises(ValueError, match="too large"):
        PortfolioIn(holdings={"SPY": 1e308, "TLT": 1e308}, source="sample")


# ---------------------------------------------------- demo vs production data

def test_production_mode_refuses_synthetic_data(client, alice, monkeypatch):
    monkeypatch.setenv("RISKKIT_MODE", "production")
    r = client.post("/risk", json=BASE, headers=alice)
    assert r.status_code == 422 and "demo mode" in r.text
    r = client.post("/portfolios", json={"name": "x", "portfolio": BASE}, headers=alice)
    assert r.status_code == 422


def test_live_data_failure_is_an_error_not_a_fallback(client, alice, monkeypatch):
    monkeypatch.setenv("RISKKIT_MODE", "production")
    engine._load.cache_clear()

    def boom(*a, **k):
        raise ConnectionError("provider down")
    monkeypatch.setattr("riskkit.data.download_prices", boom)
    r = client.post("/risk", json={**BASE, "source": "live"}, headers=alice)
    assert r.status_code == 503 and "provider down" in r.text
    engine._load.cache_clear()


def test_stale_live_data_is_flagged(monkeypatch):
    engine._load.cache_clear()
    from riskkit.data import sample_prices

    def old(tickers, start, end=None):
        return sample_prices(tickers, start, "2026-01-02")
    monkeypatch.setattr("riskkit.data.download_prices", old)
    res = engine.check_limits(PortfolioIn(**{**BASE, "source": "live"}), Limits(max_volatility=5))
    age = next(c for c in res["checks"] if c["check"] == "data_age_business_days")
    assert age["status"] == "breach" and res["status"] == "breach"
    engine._load.cache_clear()


def test_results_are_labelled_demo(client, alice):
    meta = client.post("/risk", json=BASE, headers=alice).json()["meta"]
    assert meta["demo"] is True and meta["mode"] == "demo" and meta["source"] == "sample"


# ------------------------------------------------------------ analytics

def test_risk_matches_library(client, alice):
    r = client.post("/risk", json={**BASE, "mc_dist": "normal", "n_sims": 5000}, headers=alice)
    assert r.status_code == 200, r.text
    body = r.json()
    pf = engine.load_portfolio(RiskIn(**BASE))
    port = pf.asset_prices.pct_change().dropna() @ pf.weights
    assert body["annual_volatility"] == pytest.approx(float(port.std() * np.sqrt(252)), rel=1e-9)
    assert body["var"]["historical"] == pytest.approx(risk.historical_var(port, 0.05), rel=1e-9)
    shares = pd.Series({k: v["share_of_risk"] for k, v in body["risk_contributions"].items()})
    assert shares.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["max_sharpe", "min_variance", "risk_parity", "hrp", "min_cvar"])
def test_optimize_methods_respect_caps(client, alice, method):
    req = {**BASE, "holdings": {"SPY": 40, "TLT": 30, "GLD": 30}, "method": method, "max_weight": 0.5}
    r = client.post("/optimize", json=req, headers=alice)
    assert r.status_code == 200, r.text
    w = r.json()["weights"]
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-5)
    assert max(w.values()) <= 0.5 + 1e-5


def test_optimize_black_litterman_and_infeasible(client, alice):
    req = {**BASE, "method": "black_litterman", "views": [{"asset": "SPY", "value": 0.12, "confidence": 0.9}]}
    assert client.post("/optimize", json=req, headers=alice).status_code == 200
    r = client.post("/optimize", json={**BASE, "max_weight": 0.3}, headers=alice)
    assert r.status_code == 422 and "Infeasible" in r.text
    assert client.post("/optimize", json={**BASE, "method": "target_vol"}, headers=alice).status_code == 422
    bad_view = {**BASE, "method": "black_litterman", "views": [{"asset": "XYZ", "value": 0.1}]}
    assert client.post("/optimize", json=bad_view, headers=alice).status_code == 422


def test_stress(client, alice):
    r = client.post("/stress", json={**BASE, "equity_shock": -0.2, "rate_shock_pp": 1.0}, headers=alice)
    assert r.status_code == 200, r.text
    c = r.json()["custom"]
    assert c["pnl"] == pytest.approx(c["portfolio_return"] * 100_000)


def test_forecast_reports_and_honours_its_history_window(client, alice):
    full = client.post("/forecast/volatility", json=BASE, headers=alice).json()
    short = client.post("/forecast/volatility", json={**BASE, "history_years": 4}, headers=alice).json()
    assert full["meta"]["model_history"]["days"] > short["meta"]["model_history"]["days"]
    assert 1000 < short["meta"]["model_history"]["days"] < 1100
    assert full["next_day_vol_annualised"]["GARCH(1,1)"] != short["next_day_vol_annualised"]["GARCH(1,1)"]
    r = client.post("/regimes", json={**BASE, "n_states": 2}, headers=alice)
    assert sum(r.json()["current_probabilities"].values()) == pytest.approx(1.0)
    assert client.post("/forecast/volatility", json={**BASE, "history_years": 1},
                       headers=alice).status_code == 422


def test_background_jobs(client, alice, bob):
    r = client.post("/jobs", json={"kind": "risk", "request": BASE}, headers=alice)
    assert r.status_code == 202
    jid = r.json()["id"]
    for _ in range(200):
        j = client.get(f"/jobs/{jid}", headers=alice).json()
        if j["status"] in ("done", "failed"):
            break
    assert j["status"] == "done" and j["result"]["annual_volatility"] > 0
    assert client.get(f"/jobs/{jid}", headers=bob).status_code == 404
    bad = client.post("/jobs", json={"kind": "optimize", "request": {**BASE, "max_weight": 0.3}}, headers=alice)
    jid = bad.json()["id"]
    for _ in range(200):
        j = client.get(f"/jobs/{jid}", headers=alice).json()
        if j["status"] in ("done", "failed"):
            break
    assert j["status"] == "failed" and j["http_status"] == 422
    assert client.post("/jobs", json={"kind": "risk", "request": {"holdings": {}}},
                       headers=alice).status_code == 422


# ------------------------------------------------------------ monitoring

def test_status_logic_never_calls_missing_values_ok():
    assert engine._status(None, 1) == "unavailable"
    assert engine._status(float("nan"), 1) == "unavailable"
    assert engine._status(float("inf"), 1) == "unavailable"
    assert engine._status(2.0, 1) == "breach" and engine._status(0.5, 1) == "ok"
    assert engine.overall_status([]) == "unavailable"
    ok, un, br = ({"status": s} for s in ("ok", "unavailable", "breach"))
    assert engine.overall_status([ok, un]) == "unavailable"
    assert engine.overall_status([ok, un, br]) == "breach"


def test_nan_metric_is_unavailable_not_ok(monkeypatch):
    real = risk.risk_report

    def nan_vol(*a, **k):
        out = real(*a, **k)
        out["ann_vol"] = float("nan")
        return out
    monkeypatch.setattr(risk, "risk_report", nan_vol)
    res = engine.check_limits(PortfolioIn(**BASE), Limits(max_volatility=0.5, max_beta=5))
    st = {c["check"]: c for c in res["checks"]}
    assert st["volatility"]["status"] == "unavailable" and st["volatility"]["value"] is None
    assert st["beta"]["status"] == "ok"
    assert res["status"] == "unavailable" and res["unavailable"] == 1


def test_metric_that_raises_is_unavailable_and_others_still_run(monkeypatch):
    def broken(*a, **k):
        raise np.linalg.LinAlgError("singular")
    monkeypatch.setattr("riskkit.regimes.fit_hmm", broken)
    res = engine.check_limits(PortfolioIn(**BASE), Limits(max_volatility=5, alert_on_stressed_regime=True))
    st = {c["check"]: c for c in res["checks"]}
    assert st["p_stressed_regime"]["status"] == "unavailable"
    assert "singular" in st["p_stressed_regime"]["reason"]
    assert st["volatility"]["status"] == "ok"


def test_no_limits_configured_is_unavailable():
    res = engine.check_limits(PortfolioIn(**BASE), Limits())
    assert res["status"] == "unavailable"


def test_monitoring_flow(client, alice):
    saved = {"name": "60/40", "portfolio": BASE,
             "limits": {"max_volatility": 0.01, "max_drawdown": 0.99, "max_single_risk_share": 1.0}}
    r = client.post("/portfolios", json=saved, headers=alice)
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    assert client.post("/portfolios", json=saved, headers=alice).status_code == 409
    res = client.post(f"/portfolios/{pid}/check", headers=alice).json()
    status = {c["check"]: c["status"] for c in res["checks"]}
    assert status == {"volatility": "breach", "max_drawdown": "ok", "largest_risk_share": "ok"}
    assert res["status"] == "breach" and res["breaches"] == 1
    hist = client.get(f"/portfolios/{pid}/history", headers=alice).json()
    assert len(hist) == 1 and hist[0]["status"] == "breach"
    assert client.delete(f"/portfolios/{pid}", headers=alice).status_code == 204
    assert client.get(f"/portfolios/{pid}", headers=alice).status_code == 404
    actions = [e["action"] for e in client.get("/audit", headers=alice).json()]
    assert {"portfolio.create", "portfolio.check", "portfolio.delete"} <= set(actions)


def test_failed_api_check_is_recorded(client, alice, monkeypatch):
    pid = client.post("/portfolios", json={"name": "p", "portfolio": BASE,
                                           "limits": {"max_volatility": 1}}, headers=alice).json()["id"]

    def down(*a, **k):
        raise engine.DataUnavailable("provider down")
    monkeypatch.setattr(engine, "load_portfolio", down)
    assert client.post(f"/portfolios/{pid}/check", headers=alice).status_code == 503
    hist = client.get(f"/portfolios/{pid}/history", headers=alice).json()
    assert hist[0]["status"] == "error" and "provider down" in hist[0]["error"]


def test_monitor_cli_records_everything_and_sets_exit_codes(alice, monkeypatch, tmp_path):
    calm = store.create("alice", "calm", BASE, Limits(max_volatility=5).model_dump())
    out = io.StringIO()
    assert monitor.run(out=out) == 0
    assert (tmp_path / "hb").exists()
    store.create("alice", "tight", BASE, Limits(max_volatility=0.001).model_dump())
    out = io.StringIO()
    assert monitor.run(out=out) == 1
    assert "[BREACH     ] alice/tight" in out.getvalue()

    # a data outage: every portfolio gets an "error" record, exit code 2 if nothing breached
    def down(*a, **k):
        raise engine.DataUnavailable("provider down")
    monkeypatch.setattr(engine, "load_portfolio", down)
    store.delete(2, "alice")
    out = io.StringIO()
    assert monitor.run(out=out) == 2
    assert "[ERROR      ] alice/calm" in out.getvalue()
    assert store.history(calm["id"])[0]["status"] == "error"
    assert len(store.history(calm["id"])) == 3


def test_v14_database_is_migrated(tmp_path, monkeypatch):
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as con:
        con.executescript("""
            CREATE TABLE portfolios (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE,
                portfolio TEXT NOT NULL, limits TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE checks (id INTEGER PRIMARY KEY AUTOINCREMENT, portfolio_id INTEGER NOT NULL,
                checked_at TEXT NOT NULL, breaches INTEGER NOT NULL, result TEXT NOT NULL);
            INSERT INTO portfolios (name, portfolio, limits, created_at) VALUES ('old', '{}', '{}', 'x');
        """)
    monkeypatch.setenv("RISKKIT_DB", str(db))
    rows = store.list_all("local")
    assert [r["name"] for r in rows] == ["old"]
    store.record_check(rows[0]["id"], {"status": "ok", "breaches": 0})
    assert store.history(rows[0]["id"])[0]["status"] == "ok"


# ------------------------------------------------------------------ POST /ask (fake Claude client)

ASK = {**BASE, "question": "What is the 1-day 95% historical VaR?"}


@pytest.fixture
def fake_claude(monkeypatch):
    from tests.assistant_fakes import FakeClient, reply

    def answer(system, user):
        # quote the VaR fact exactly as the fact sheet shows it
        line = next(ln for ln in user.splitlines() if "historical VaR (Value at Risk)" in ln)
        fid, shown = line.split(":")[0], line.split(" = ")[1]
        return reply(f"The 1-day 95% historical VaR is {shown} [{fid}].", [fid])

    client = FakeClient(answer)
    monkeypatch.setattr(engine, "claude_client", lambda: client)
    return client


def test_ask_needs_a_key(client, fake_claude):
    assert client.post("/ask", json=ASK).status_code == 401
    assert fake_claude.calls == []


def test_ask_answers_with_cited_facts_and_check(client, alice, fake_claude):
    r = client.post("/ask", json=ASK, headers=alice)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["check"]["ok"] and not body["flagged"] and body["warning"] is None
    [fact] = body["cited_facts"]
    risk_body = client.post("/risk", json=BASE, headers=alice).json()
    assert fact["value"] == risk_body["var"]["historical"]
    assert body["model"] == "claude-haiku-5-5" and body["attempts"] == 1
    assert body["meta"]["demo"] is True


def test_ask_flags_an_unsupported_number(client, alice, monkeypatch):
    from tests.assistant_fakes import FakeClient, reply
    monkeypatch.setattr(engine, "claude_client",
                        lambda: FakeClient([reply("The VaR is 4.44% [F10].", ["F10"])]))
    body = client.post("/ask", json=ASK, headers=alice).json()
    assert body["flagged"] and body["attempts"] == 2
    assert "4.44%" in body["warning"] and body["check"]["unsupported"]


def test_ask_costs_more_than_forecast():
    from api.security import COSTS
    assert COSTS["ask"] == 8 > COSTS["forecast"]


def test_ask_is_rate_limited(client, alice, fake_claude, monkeypatch):
    monkeypatch.setenv("RISKKIT_RATE_PER_MINUTE", "10")
    limiter.reset()
    assert client.post("/ask", json=ASK, headers=alice).status_code == 200
    assert client.post("/ask", json=ASK, headers=alice).status_code == 429


def test_ask_validates_the_question(client, alice, fake_claude):
    assert client.post("/ask", json={**BASE, "question": " "}, headers=alice).status_code == 422
    assert client.post("/ask", json={**BASE, "question": "x" * 501}, headers=alice).status_code == 422
    assert client.post("/ask", json=BASE, headers=alice).status_code == 422


def test_ask_reports_claude_outage_as_503(client, alice, monkeypatch):
    def down():
        raise engine.AssistantUnavailable("no key")
    monkeypatch.setattr(engine, "claude_client", down)
    r = client.post("/ask", json=ASK, headers=alice)
    assert r.status_code == 503 and "no key" in r.json()["detail"]


def test_ask_runs_as_a_background_job(client, alice, fake_claude):
    import time
    jid = client.post("/jobs", json={"kind": "ask", "request": ASK}, headers=alice).json()["id"]
    for _ in range(100):
        j = client.get(f"/jobs/{jid}", headers=alice).json()
        if j["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert j["status"] == "done" and j["result"]["check"]["ok"]
