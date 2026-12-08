"""Expose the investment workflow through the AgentCore Runtime HTTP contract."""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict

from agentops_lab.analysis import build_request, load_analysis
from agentops_lab.models.workflow import (
    InvestmentReport,
    ReportMetadata,
    ShortText,
    WorkflowLimits,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    _, graph = load_analysis(WorkflowLimits())
    app.state.graph = graph
    app.state.active_invocations = 0
    commit_sha = os.environ.get("AGENTOPS_COMMIT_SHA")
    app.state.metadata = ReportMetadata(commit_sha=commit_sha) if commit_sha else None
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class Invocation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: ShortText
    question: ShortText | None = None


@app.get("/ping")
async def ping(request: Request) -> dict[str, str]:
    return {"status": "HealthyBusy" if request.app.state.active_invocations else "Healthy"}


@app.post("/invocations")
async def invoke(payload: Invocation, request: Request) -> InvestmentReport:
    runtime = request.app.state
    try:
        analysis_request = build_request(payload.ticker.upper(), payload.question)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    runtime.active_invocations += 1
    try:
        # Bedrock and S3 calls are synchronous. Keep the event loop free for health checks.
        result = await run_in_threadpool(runtime.graph.invoke, {"request": analysis_request})
        return result["final_report"].model_copy(update={"metadata": runtime.metadata})
    except Exception as error:
        logger.error("Investment analysis failed (%s).", type(error).__name__)
        raise HTTPException(status_code=500, detail="Investment analysis failed.") from error
    finally:
        runtime.active_invocations -= 1
