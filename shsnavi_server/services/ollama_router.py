from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from .ollama_llm import validate_model_reference
from .ollama_pull import OllamaPullJobNotFoundError

router = APIRouter(prefix="/api/ollama", tags=["ollama"])


class OllamaPullRequest(BaseModel):
    model: str = Field(min_length=1, max_length=200)

    @field_validator("model")
    @classmethod
    def valid_model_reference(cls, value: str) -> str:
        return validate_model_reference(value)


async def _status(request: Request) -> dict[str, Any]:
    configured_model = request.app.state.settings.llm.model
    status = await run_in_threadpool(
        request.app.state.ollama_llm.status,
        configured_model=configured_model,
    )
    status["pull_job"] = await request.app.state.ollama_pull_manager.latest_job()
    return status


@router.get("/status")
async def api_ollama_status(request: Request) -> dict[str, Any]:
    return await _status(request)


@router.get("/models")
async def api_ollama_models(request: Request) -> dict[str, Any]:
    status = await _status(request)
    return {
        **status,
        "count": len(status["models"]),
    }


@router.post("/models/pull", status_code=202)
async def api_ollama_model_pull(
    request: Request, payload: OllamaPullRequest
) -> dict[str, Any]:
    try:
        return await request.app.state.ollama_pull_manager.start_pull(payload.model)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "OLLAMA_PULL_UNAVAILABLE", "message": str(exc)},
        ) from exc


@router.get("/pulls/{job_id}")
async def api_ollama_pull_job(request: Request, job_id: str) -> dict[str, Any]:
    try:
        return await request.app.state.ollama_pull_manager.get_job(job_id)
    except OllamaPullJobNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "OLLAMA_PULL_NOT_FOUND", "message": str(exc)},
        ) from exc
