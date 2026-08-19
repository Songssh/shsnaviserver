from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

from .runtime_settings import (
    TtsRuntimeNotConfigurableError,
    TtsRuntimeSettings,
    TtsSettingsModelUnavailableError,
    TtsSettingsPersistenceError,
    VoiceCloneMode,
)
from .test_service import TtsTestBusyError, TtsTestVoiceUnavailableError


router = APIRouter(prefix="/api/tts", tags=["tts"])
logger = logging.getLogger(__name__)


class TtsSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1, max_length=100)
    voice_clone_mode: VoiceCloneMode


class TtsTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voice_profile_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
    )
    text: str = Field(min_length=1, max_length=1000)

    @field_validator("text")
    @classmethod
    def strip_test_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Test TTS text must not be blank")
        return stripped


async def _settings_payload(request: Request) -> dict[str, Any]:
    snapshot, voices = await asyncio.gather(
        run_in_threadpool(request.app.state.tts_runtime_settings.snapshot),
        run_in_threadpool(request.app.state.voice_registry.list_voices),
    )
    snapshot["voice_profiles"] = [
        {
            **voice.model_dump(mode="json"),
            "usable_audio_only": bool(
                voice.available and voice.status == "available"
            ),
            "usable_audio_text": bool(
                voice.available
                and voice.status == "available"
                and voice.reference_text
            ),
        }
        for voice in voices
    ]
    snapshot["test_running"] = request.app.state.tts_test_service.running
    return snapshot


@router.get("/status")
async def api_tts_status(request: Request) -> dict[str, Any]:
    return await request.app.state.tts_coordinator.status()


@router.get("/settings")
async def api_tts_settings(request: Request) -> dict[str, Any]:
    return await _settings_payload(request)


@router.put("/settings")
async def api_tts_settings_update(
    request: Request,
    update: TtsSettingsUpdate,
) -> dict[str, Any]:
    settings = TtsRuntimeSettings(
        model_id=update.model_id,
        voice_clone_mode=update.voice_clone_mode,
    )
    try:
        await run_in_threadpool(
            request.app.state.tts_runtime_settings.apply,
            settings,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "INVALID_TTS_SETTINGS", "message": str(exc)},
        ) from exc
    except TtsSettingsModelUnavailableError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "TTS_MODEL_UNAVAILABLE", "message": str(exc)},
        ) from exc
    except TtsSettingsPersistenceError as exc:
        logger.exception("TTS settings persistence failed")
        raise HTTPException(
            status_code=500,
            detail={"code": "TTS_SETTINGS_SAVE_FAILED", "message": str(exc)},
        ) from exc
    except TtsRuntimeNotConfigurableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "TTS_RUNTIME_NOT_CONFIGURABLE", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.exception("TTS runtime settings apply failed")
        raise HTTPException(
            status_code=503,
            detail={"code": "TTS_SETTINGS_APPLY_FAILED", "message": str(exc)},
        ) from exc
    return await _settings_payload(request)


@router.post("/test")
async def api_tts_test(
    request: Request,
    test: TtsTestRequest,
) -> dict[str, Any]:
    try:
        return await request.app.state.tts_test_service.generate(
            text=test.text,
            voice_profile_id=test.voice_profile_id,
        )
    except TtsTestBusyError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "TTS_TEST_BUSY", "message": str(exc)},
        ) from exc
    except TtsTestVoiceUnavailableError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "TTS_TEST_VOICE_UNAVAILABLE", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.exception("Test TTS generation failed")
        raise HTTPException(
            status_code=503,
            detail={"code": "TTS_TEST_FAILED", "message": str(exc)},
        ) from exc


@router.get("/jobs")
async def api_tts_jobs(
    request: Request,
    limit: int = Query(default=50, ge=1),
) -> dict[str, Any]:
    try:
        coordinator = request.app.state.tts_coordinator
        jobs = await coordinator.recent(limit=min(limit, coordinator.history_limit))
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "INVALID_TTS_JOB_LIMIT", "message": str(exc)},
        ) from exc
    return {"count": len(jobs), "jobs": jobs}


@router.get("/audio/{audio_id}")
async def api_tts_audio(request: Request, audio_id: str) -> FileResponse:
    artifact = await run_in_threadpool(
        request.app.state.tts_coordinator.audio_store.get,
        audio_id,
    )
    if artifact is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "TTS_AUDIO_NOT_FOUND",
                "message": f"Temporary audio '{audio_id}' was not found or has expired",
            },
        )
    return FileResponse(
        artifact.path,
        media_type=artifact.media_type,
        headers={"Cache-Control": "no-store"},
    )
