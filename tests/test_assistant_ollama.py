"""The free local-model option: an Ollama stand-in server on localhost, so the
adapter is tested over real HTTP without Ollama installed."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from riskkit.assistant import ask as A
from riskkit.assistant.backends import OllamaClient, OllamaUnavailable, is_local, make_client
from riskkit.assistant.facts import Fact

FACTS = [Fact("F1", "Annualised volatility", 0.14234, "14.2%", "pct", "annual_volatility")]


@pytest.fixture
def ollama():
    """A fake Ollama /api/chat. `state["reply"]` is the message content to return."""
    state = {"requests": [], "reply": json.dumps({"answer": "Volatility is 14.2% [F1].", "short_answer": "14.2%",
                                                    "cited_facts": ["F1"], "refused": False}),
             "done_reason": "stop", "status": 200}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            state["requests"].append((self.path, body))
            if state["status"] != 200:
                self.send_response(state["status"])
                self.end_headers()
                self.wfile.write(b'{"error": "model not found"}')
                return
            out = {"message": {"role": "assistant", "content": state["reply"]}, "done_reason": state["done_reason"],
                   "prompt_eval_count": 812, "eval_count": 41}
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state["host"] = f"http://127.0.0.1:{srv.server_address[1]}"
    yield state
    srv.shutdown()


def test_model_names():
    assert is_local("ollama:llama3.1:8b") and not is_local("claude-haiku-5-5")
    assert isinstance(make_client("ollama:llama3.1:8b"), OllamaClient)


def test_request_and_reply_through_ask_checked(ollama):
    client = OllamaClient(host=ollama["host"])
    out = A.ask_checked("How volatile?", FACTS, client, model="ollama:llama3.1:8b")
    path, body = ollama["requests"][0]
    assert path == "/api/chat" and body["model"] == "llama3.1:8b" and body["stream"] is False
    assert body["messages"][0] == {"role": "system", "content": A.SYSTEM}
    assert "F1: Annualised volatility = 14.2%" in body["messages"][1]["content"]
    assert body["format"] == A.SCHEMA and body["options"]["temperature"] == 0
    assert out["check"]["ok"] and not out["flagged"] and out["usage"] == {"input_tokens": 812, "output_tokens": 41}


def test_truncated_reply_is_a_failed_answer(ollama):
    ollama["done_reason"], ollama["reply"] = "length", '{"answer": "Vol'
    out = A.ask("q?", FACTS, OllamaClient(host=ollama["host"]), model="ollama:llama3.1:8b")
    assert out["error"] == "stop_reason=max_tokens"


def test_missing_model_says_how_to_pull_it(ollama):
    ollama["status"] = 404
    with pytest.raises(OllamaUnavailable, match="ollama pull llama3.1:8b"):
        A.ask("q?", FACTS, OllamaClient(host=ollama["host"]), model="ollama:llama3.1:8b")


def test_ollama_not_running():
    with pytest.raises(OllamaUnavailable, match="Is the Ollama app running"):
        A.ask("q?", FACTS, OllamaClient(host="http://127.0.0.1:9", timeout=2), model="ollama:x")


def test_eval_runner_with_local_model(ollama, tmp_path, monkeypatch, capsys):
    from evals import run_eval
    monkeypatch.setenv("OLLAMA_HOST", ollama["host"])
    out = tmp_path / "run"
    assert run_eval.main(["--models", "ollama:llama3.1:8b", "--ids", "L02", "--repeats", "1",
                          "--out", str(out)]) == 0
    m = json.loads((out / "metrics.json").read_text())["results"]["C"]
    assert m["cost_usd"] == 0 and m["answers"] == 1


def test_eval_runner_reports_ollama_down(monkeypatch, capsys):
    from evals import run_eval
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    assert run_eval.main(["--models", "ollama:llama3.1:8b", "--ids", "L01", "--repeats", "1",
                          "--out", "/tmp/never"]) == 2
    assert "Is the Ollama app running" in capsys.readouterr().out


def test_api_ask_with_local_model(ollama, monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from api import engine, store
    from api.main import app
    from api.security import limiter
    monkeypatch.setenv("RISKKIT_DB", str(tmp_path / "t.db"))
    monkeypatch.setenv("RISKKIT_MODE", "demo")
    monkeypatch.setenv("RISKKIT_OFFLINE", "1")
    monkeypatch.setenv("RISKKIT_ASK_MODEL", "ollama:llama3.1:8b")
    monkeypatch.setenv("OLLAMA_HOST", ollama["host"])
    monkeypatch.setattr(engine, "_client", None)
    limiter.reset()
    key = store.create_api_key("local-test")
    ollama["reply"] = json.dumps({"answer": "No 99% VaR in the facts.", "short_answer": "n/a",
                                  "cited_facts": [], "refused": True})
    r = TestClient(app).post("/ask", json={"holdings": {"SPY": 60, "TLT": 40}, "source": "sample",
                                           "question": "What's the 99% VaR?"}, headers={"X-API-Key": key})
    assert r.status_code == 200, r.text
    assert r.json()["refused"] and r.json()["model"] == "ollama:llama3.1:8b"
    monkeypatch.setattr(engine, "_client", None)
