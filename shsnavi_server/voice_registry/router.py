from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from .errors import VoiceProfileNotFoundError


router = APIRouter(prefix="/api/voices", tags=["voices"])


@router.get("")
async def api_voices(request: Request) -> dict[str, Any]:
    voices = await run_in_threadpool(request.app.state.voice_registry.list_voices)
    return {
        "count": len(voices),
        "voices": [voice.model_dump(mode="json") for voice in voices],
    }


@router.get("/{voice_id}")
async def api_voice(request: Request, voice_id: str) -> dict[str, Any]:
    try:
        voice = await run_in_threadpool(
            request.app.state.voice_registry.get_voice,
            voice_id,
        )
    except VoiceProfileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "VOICE_PROFILE_NOT_FOUND", "message": str(exc)},
        ) from exc
    return voice.model_dump(mode="json")
