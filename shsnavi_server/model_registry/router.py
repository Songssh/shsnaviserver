from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from .errors import ModelNotFoundError
from .downloader import (
    ModelAlreadyAvailableError,
    ModelDownloadError,
    ModelDownloadJobNotFoundError,
    ModelNotDownloadableError,
)


router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("")
async def api_models(
    request: Request,
    model_type: str | None = Query(default=None, alias="type", min_length=1),
) -> dict[str, Any]:
    models = await run_in_threadpool(
        request.app.state.model_registry.list_models,
        model_type=model_type,
    )
    jobs = await request.app.state.model_download_manager.latest_jobs()
    payloads = []
    for model in models:
        payload = model.model_dump(mode="json")
        payload["download_job"] = jobs.get(model.id)
        payloads.append(payload)
    return {
        "count": len(models),
        "type": model_type,
        "models": payloads,
    }


@router.post("/{model_id}/download", status_code=202)
async def api_model_download(request: Request, model_id: str) -> dict[str, Any]:
    try:
        return await request.app.state.model_download_manager.start_download(model_id)
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "MODEL_NOT_FOUND", "message": str(exc)},
        ) from exc
    except ModelAlreadyAvailableError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "MODEL_ALREADY_AVAILABLE", "message": str(exc)},
        ) from exc
    except ModelNotDownloadableError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "MODEL_NOT_DOWNLOADABLE", "message": str(exc)},
        ) from exc
    except ModelDownloadError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "MODEL_DOWNLOAD_UNAVAILABLE", "message": str(exc)},
        ) from exc


@router.get("/downloads/{job_id}")
async def api_model_download_job(request: Request, job_id: str) -> dict[str, Any]:
    try:
        return await request.app.state.model_download_manager.get_job(job_id)
    except ModelDownloadJobNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "MODEL_DOWNLOAD_NOT_FOUND", "message": str(exc)},
        ) from exc


@router.get("/{model_id}")
async def api_model(request: Request, model_id: str) -> dict[str, Any]:
    try:
        model = await run_in_threadpool(
            request.app.state.model_registry.get_model,
            model_id,
        )
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "MODEL_NOT_FOUND", "message": str(exc)},
        ) from exc
    payload = model.model_dump(mode="json")
    jobs = await request.app.state.model_download_manager.latest_jobs()
    payload["download_job"] = jobs.get(model.id)
    return payload
