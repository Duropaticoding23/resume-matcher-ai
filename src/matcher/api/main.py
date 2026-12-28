"""FastAPI app.  Run:  PYTHONPATH=src uvicorn matcher.api.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import secrets
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from matcher.api.schemas import HealthResponse, MatchRequest, MatchResponse
from matcher.api.service import MatchService


def _request_id() -> str:
    return "req_" + secrets.token_hex(3)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = MatchService.load()   # load + fit once at startup
    yield
    app.state.service = None


def create_app() -> FastAPI:
    app = FastAPI(
        title="Resume-to-Job Matching API",
        version="1.0.0",
        description="Explainable hybrid matcher: mandatory/preferred skill coverage, TF-IDF similarity, "
                    "experience alignment, and a 55-point cap when mandatory coverage is below 50%.",
        lifespan=lifespan,
    )

    @app.get("/healthz", response_model=HealthResponse, tags=["ops"])
    def healthz(request: Request) -> HealthResponse:
        return HealthResponse(status="ok", model_version=request.app.state.service.model_version)

    @app.post("/api/v1/match", response_model=MatchResponse, tags=["match"])
    def match(body: MatchRequest, request: Request, response: Response) -> MatchResponse:
        t0 = time.perf_counter()
        request_id = _request_id()
        out = request.app.state.service.match(
            resume=body.candidate_resume, years=body.candidate_years_exp, job_title=body.job_title,
            required=body.required_skills, preferred=body.preferred_skills,
            min_years=body.job_min_years, max_years=body.job_max_years)
        response.headers["X-Request-ID"] = request_id
        return MatchResponse(
            score=out["score"], matched_required=out["matched_required"],
            missing_required=out["missing_required"], model_version=out["model_version"],
            latency_ms=round((time.perf_counter() - t0) * 1000, 1), request_id=request_id,
            related_required=out["related_required"], matched_preferred=out["matched_preferred"],
            missing_preferred=out["missing_preferred"], score_breakdown=out["score_breakdown"],
            capped=out["capped"])

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "internal server error",
                                                      "request_id": _request_id()})

    return app


app = create_app()
