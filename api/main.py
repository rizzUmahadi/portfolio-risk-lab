"""FastAPI service exposing the riskkit analytics.

    uvicorn api.main:app --reload        then open http://localhost:8000/docs
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool

from riskkit import __version__

from . import engine, store
from .schemas import OptimizeIn, PortfolioIn, RegimesIn, RiskIn, SavedPortfolioIn, StressIn

app = FastAPI(
    title="Portfolio Risk Lab API",
    version=__version__,
    description="Risk, optimization, stress tests, volatility forecasts, regimes and limit monitoring. "
                "Formulas are documented in docs/METHOD.md.",
)


async def _run(fn, req):
    """Run CPU-bound maths off the event loop; map bad inputs to HTTP 422."""
    try:
        return await run_in_threadpool(fn, req)
    except engine.InputError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except RuntimeError as e:          # data provider failures
        raise HTTPException(status_code=502, detail=str(e)) from e


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/risk", tags=["analytics"], summary="Volatility, beta, drawdown, VaR and ES, risk contributions")
async def risk_endpoint(req: RiskIn):
    return await _run(engine.risk_metrics, req)


@app.post("/optimize", tags=["analytics"], summary="Optimal weights under constraints")
async def optimize_endpoint(req: OptimizeIn):
    try:
        return await _run(engine.optimize, req)
    except ValueError as e:            # infeasible constraints
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.post("/stress", tags=["analytics"], summary="Historical crisis replay and custom factor shocks")
async def stress_endpoint(req: StressIn):
    return await _run(engine.stress_test, req)


@app.post("/forecast/volatility", tags=["analytics"], summary="Next-day volatility from six models")
async def forecast_endpoint(req: PortfolioIn):
    return await _run(engine.vol_forecast, req)


@app.post("/regimes", tags=["analytics"], summary="Hidden Markov model market regimes")
async def regimes_endpoint(req: RegimesIn):
    return await _run(engine.regimes, req)


# ---------------------------------------------------------------- monitoring

@app.post("/portfolios", tags=["monitoring"], status_code=201)
def create_portfolio(req: SavedPortfolioIn):
    try:
        return store.create(req.name, req.portfolio.model_dump(), req.limits.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e


@app.get("/portfolios", tags=["monitoring"])
def list_portfolios():
    return store.list_all()


def _get(pid: int) -> dict:
    p = store.get(pid)
    if p is None:
        raise HTTPException(status_code=404, detail=f"No portfolio with id {pid}.")
    return p


@app.get("/portfolios/{pid}", tags=["monitoring"])
def get_portfolio(pid: int):
    return _get(pid)


@app.delete("/portfolios/{pid}", tags=["monitoring"], status_code=204)
def delete_portfolio(pid: int):
    if not store.delete(pid):
        raise HTTPException(status_code=404, detail=f"No portfolio with id {pid}.")


@app.post("/portfolios/{pid}/check", tags=["monitoring"], summary="Check limits now and record the result")
async def check_portfolio(pid: int):
    from .schemas import Limits
    p = _get(pid)
    try:
        result = await run_in_threadpool(engine.check_limits, PortfolioIn(**p["portfolio"]),
                                         Limits(**p["limits"]))
    except engine.InputError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    store.record_check(pid, result)
    return result


@app.get("/portfolios/{pid}/history", tags=["monitoring"])
def check_history(pid: int, limit: int = 50):
    _get(pid)
    return store.history(pid, limit)
