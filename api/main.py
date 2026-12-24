"""FastAPI service exposing the riskkit analytics.

    python -m api.admin create-key alice      # prints an API key once
    uvicorn api.main:app                      # docs at http://localhost:8000/docs

Every endpoint except /health needs the header X-API-Key. Saved portfolios
belong to the key's owner; other owners get 404, as if they didn't exist.
"""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from riskkit import __version__

from . import engine, settings, store
from .schemas import AskIn, Limits, OptimizeIn, PortfolioIn, RegimesIn, RiskIn, SavedPortfolioIn, StressIn
from .security import COSTS, current_owner, jobs, limiter

app = FastAPI(
    title="Portfolio Risk Lab API",
    version=__version__,
    description="Risk, optimization, stress tests, volatility forecasts, regimes and limit monitoring. "
                "Authenticate with the X-API-Key header. Formulas are documented in docs/METHOD.md.",
)

@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    """FastAPI's default 422 echoes the offending input back. If that input is
    Infinity or NaN the echo itself can't be encoded as JSON and the server
    answers 500, so report location and message only."""
    errors = [{"loc": list(e.get("loc", ())), "msg": str(e.get("msg", "")), "type": e.get("type")}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


TASKS = {
    "risk": (engine.risk_metrics, RiskIn),
    "optimize": (engine.optimize, OptimizeIn),
    "stress": (engine.stress_test, StressIn),
    "forecast": (engine.vol_forecast, PortfolioIn),
    "regimes": (engine.regimes, RegimesIn),
    "ask": (engine.ask, AskIn),
}


def _http_error(e: Exception) -> HTTPException:
    if isinstance(e, engine.InputError):
        return HTTPException(status_code=422, detail=str(e))
    if isinstance(e, (engine.DataUnavailable, engine.AssistantUnavailable)):
        return HTTPException(status_code=503, detail=str(e))
    if isinstance(e, ValueError):        # infeasible constraints and similar
        return HTTPException(status_code=422, detail=str(e))
    return HTTPException(status_code=500, detail="Internal error.")


async def _run(owner: str, kind: str, req):
    """Rate-limit, then run on the shared bounded worker pool."""
    limiter.take(owner, COSTS[kind])
    job = jobs.submit(owner, kind, TASKS[kind][0], req)
    try:
        return await asyncio.wrap_future(job.future)
    except Exception as e:
        raise _http_error(e) from e


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok", "version": __version__, "mode": settings.mode()}


@app.post("/risk", tags=["analytics"], summary="Volatility, beta, drawdown, VaR and ES, risk contributions")
async def risk_endpoint(req: RiskIn, owner: str = Depends(current_owner)):
    return await _run(owner, "risk", req)


@app.post("/optimize", tags=["analytics"], summary="Optimal weights under constraints")
async def optimize_endpoint(req: OptimizeIn, owner: str = Depends(current_owner)):
    return await _run(owner, "optimize", req)


@app.post("/stress", tags=["analytics"], summary="Historical crisis replay and custom factor shocks")
async def stress_endpoint(req: StressIn, owner: str = Depends(current_owner)):
    return await _run(owner, "stress", req)


@app.post("/forecast/volatility", tags=["analytics"], summary="Next-day volatility from six models")
async def forecast_endpoint(req: PortfolioIn, owner: str = Depends(current_owner)):
    return await _run(owner, "forecast", req)


@app.post("/regimes", tags=["analytics"], summary="Hidden Markov model market regimes")
async def regimes_endpoint(req: RegimesIn, owner: str = Depends(current_owner)):
    return await _run(owner, "regimes", req)


@app.post("/ask", tags=["assistant"],
          summary="Ask the Lab: a question about the portfolio's risk, answered only from computed numbers")
async def ask_endpoint(req: AskIn, owner: str = Depends(current_owner)):
    """Runs the same calculation as POST /risk, turns it into numbered facts,
    asks Claude to answer citing a fact for every number, then checks each
    number with code. If a figure can't be verified the answer comes back with
    flagged=true and a warning. Needs ANTHROPIC_API_KEY on the server."""
    return await _run(owner, "ask", req)


# ---------------------------------------------------------------- background jobs

class JobIn(BaseModel):
    kind: Literal["risk", "optimize", "stress", "forecast", "regimes", "ask"]
    request: dict


@app.post("/jobs", tags=["jobs"], status_code=202,
          summary="Run any analytics call in the background; poll /jobs/{id} for the result")
def submit_job(body: JobIn, owner: str = Depends(current_owner)):
    fn, model = TASKS[body.kind]
    try:
        req = model(**body.request)
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    limiter.take(owner, COSTS[body.kind])
    job = jobs.submit(owner, body.kind, fn, req)
    return {"id": job.id, "kind": job.kind, "status": "queued"}


@app.get("/jobs/{job_id}", tags=["jobs"])
def get_job(job_id: str, owner: str = Depends(current_owner)):
    job = jobs.get(job_id, owner)
    if job is None:
        raise HTTPException(status_code=404, detail="No such job (results are kept for one hour).")
    out = {"id": job.id, "kind": job.kind}
    if not job.future.done():
        return {**out, "status": "running" if job.future.running() else "queued"}
    err = job.future.exception()
    if err is not None:
        http = _http_error(err)
        return {**out, "status": "failed", "error": http.detail, "http_status": http.status_code}
    return {**out, "status": "done", "result": job.future.result()}


# ---------------------------------------------------------------- monitoring

@app.post("/portfolios", tags=["monitoring"], status_code=201)
def create_portfolio(req: SavedPortfolioIn, owner: str = Depends(current_owner)):
    limiter.take(owner, COSTS["crud"])
    if req.portfolio.source == "sample" and not settings.is_demo():
        raise HTTPException(status_code=422, detail="Monitored portfolios must use live market data.")
    try:
        p = store.create(owner, req.name, req.portfolio.model_dump(), req.limits.model_dump())
    except ValueError as e:
        store.audit("portfolio.create", "conflict", owner, req.name)
        raise HTTPException(status_code=409, detail=str(e)) from e
    store.audit("portfolio.create", "ok", owner, str(p["id"]))
    return p


@app.get("/portfolios", tags=["monitoring"])
def list_portfolios(owner: str = Depends(current_owner)):
    return store.list_all(owner)


def _get(pid: int, owner: str) -> dict:
    p = store.get(pid, owner)
    if p is None:
        raise HTTPException(status_code=404, detail=f"No portfolio with id {pid}.")
    return p


@app.get("/portfolios/{pid}", tags=["monitoring"])
def get_portfolio(pid: int, owner: str = Depends(current_owner)):
    return _get(pid, owner)


@app.delete("/portfolios/{pid}", tags=["monitoring"], status_code=204)
def delete_portfolio(pid: int, owner: str = Depends(current_owner)):
    limiter.take(owner, COSTS["crud"])
    if not store.delete(pid, owner):
        store.audit("portfolio.delete", "not_found", owner, str(pid))
        raise HTTPException(status_code=404, detail=f"No portfolio with id {pid}.")
    store.audit("portfolio.delete", "ok", owner, str(pid))


@app.post("/portfolios/{pid}/check", tags=["monitoring"],
          summary="Check limits now and record the result, including failed attempts")
async def check_portfolio(pid: int, owner: str = Depends(current_owner)):
    p = _get(pid, owner)
    limiter.take(owner, COSTS["check"])
    job = jobs.submit(owner, "check", engine.check_limits, PortfolioIn(**p["portfolio"]),
                      Limits(**p["limits"]))
    try:
        result = await asyncio.wrap_future(job.future)
    except Exception as e:
        store.record_check(pid, engine.failed_check(e))
        store.audit("portfolio.check", "error", owner, str(pid), str(e))
        raise _http_error(e) from e
    store.record_check(pid, result)
    store.audit("portfolio.check", result["status"], owner, str(pid))
    return result


@app.get("/portfolios/{pid}/history", tags=["monitoring"])
def check_history(pid: int, limit: int = 50, owner: str = Depends(current_owner)):
    _get(pid, owner)
    return store.history(pid, min(max(limit, 1), 500))


@app.get("/audit", tags=["monitoring"], summary="Your own audit trail")
def audit_trail(limit: int = 100, owner: str = Depends(current_owner)):
    return store.audit_log(owner, min(max(limit, 1), 1000))
