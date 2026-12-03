"""HTTP API: validation, numbers identical to the library, monitoring flow."""
import io

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from api import engine, monitor  # noqa: E402
from api.main import app  # noqa: E402
from riskkit import risk  # noqa: E402

BASE = {"holdings": {"SPY": 60, "TLT": 40}, "source": "sample", "portfolio_value": 100_000}


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("RISKKIT_DB", str(tmp_path / "test.db"))


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_risk_matches_library(client):
    r = client.post("/risk", json={**BASE, "mc_dist": "normal", "n_sims": 5000})
    assert r.status_code == 200, r.text
    body = r.json()
    pf = engine.load_portfolio(engine.RiskIn(**BASE))
    port = pf.asset_prices.pct_change().dropna() @ pf.weights
    assert body["annual_volatility"] == pytest.approx(float(port.std() * np.sqrt(252)), rel=1e-9)
    assert body["var"]["historical"] == pytest.approx(risk.historical_var(port, 0.05), rel=1e-9)
    shares = pd.Series({k: v["share_of_risk"] for k, v in body["risk_contributions"].items()})
    assert shares.sum() == pytest.approx(1.0)
    assert body["meta"]["source"] == "sample"


@pytest.mark.parametrize("bad, msg", [
    ({"holdings": {"SPY": -10}}, "Negative"),
    ({"holdings": {"SPY": 0}}, "positive"),
    ({"confidence": 1.5}, "confidence"),
    ({"mc_dist": "cauchy"}, "mc_dist"),
])
def test_validation_errors(client, bad, msg):
    r = client.post("/risk", json={**BASE, **bad})
    assert r.status_code == 422
    assert msg.lower() in r.text.lower()


@pytest.mark.parametrize("method", ["max_sharpe", "min_variance", "risk_parity", "hrp", "min_cvar"])
def test_optimize_methods_respect_caps(client, method):
    req = {**BASE, "holdings": {"SPY": 40, "TLT": 30, "GLD": 30}, "method": method, "max_weight": 0.5}
    r = client.post("/optimize", json=req)
    assert r.status_code == 200, r.text
    w = r.json()["weights"]
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-5)
    assert max(w.values()) <= 0.5 + 1e-5


def test_optimize_black_litterman_and_infeasible(client):
    req = {**BASE, "method": "black_litterman", "views": [{"asset": "SPY", "value": 0.12, "confidence": 0.9}]}
    r = client.post("/optimize", json=req)
    assert r.status_code == 200, r.text
    assert r.json()["expected_returns_used"]["SPY"] > 0
    r = client.post("/optimize", json={**BASE, "max_weight": 0.3})     # 2 assets x 30% < 100%
    assert r.status_code == 422 and "Infeasible" in r.text
    r = client.post("/optimize", json={**BASE, "method": "target_vol"})
    assert r.status_code == 422


def test_unknown_view_asset_is_422(client):
    req = {**BASE, "method": "black_litterman", "views": [{"asset": "XYZ", "value": 0.1}]}
    assert client.post("/optimize", json=req).status_code == 422


def test_stress(client):
    r = client.post("/stress", json={**BASE, "equity_shock": -0.2, "rate_shock_pp": 1.0})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "Covid crash" in " ".join(body["historical"].keys())
    c = body["custom"]
    assert c["pnl"] == pytest.approx(c["portfolio_return"] * 100_000)


def test_forecast_and_regimes(client):
    r = client.post("/forecast/volatility", json=BASE)
    assert r.status_code == 200, r.text
    v = r.json()["next_day_vol_annualised"]
    assert set(v) >= {"EWMA (0.94)", "GARCH(1,1)"} and all(0 < x < 2 for x in v.values())
    r = client.post("/regimes", json={**BASE, "n_states": 2})
    assert r.status_code == 200, r.text
    p = r.json()["current_probabilities"]
    assert sum(p.values()) == pytest.approx(1.0)


def test_monitoring_flow(client):
    saved = {"name": "60/40", "portfolio": BASE,
             "limits": {"max_volatility": 0.01, "max_drawdown": 0.99, "max_single_risk_share": 1.0}}
    r = client.post("/portfolios", json=saved)
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    assert client.post("/portfolios", json=saved).status_code == 409
    r = client.post(f"/portfolios/{pid}/check")
    assert r.status_code == 200, r.text
    res = r.json()
    status = {c["check"]: c["status"] for c in res["checks"]}
    assert status == {"volatility": "breach", "max_drawdown": "ok", "largest_risk_share": "ok"}
    assert res["breaches"] == 1
    hist = client.get(f"/portfolios/{pid}/history").json()
    assert len(hist) == 1 and hist[0]["breaches"] == 1
    assert client.delete(f"/portfolios/{pid}").status_code == 204
    assert client.get(f"/portfolios/{pid}").status_code == 404


def test_monitor_cli_exit_code(client):
    client.post("/portfolios", json={"name": "calm", "portfolio": BASE, "limits": {"max_volatility": 5}})
    out = io.StringIO()
    assert monitor.run(out=out) == 0
    client.post("/portfolios", json={"name": "tight", "portfolio": BASE,
                                     "limits": {"max_volatility": 0.001, "alert_on_stressed_regime": True,
                                                "max_forecast_vol": 5}})
    out = io.StringIO()
    assert monitor.run(out=out) == 1
    text = out.getvalue()
    assert "[ok    ] calm" in text and "[BREACH] tight" in text
