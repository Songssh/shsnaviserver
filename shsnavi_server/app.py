from __future__ import annotations

import logging
from typing import Any, Callable, Literal
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from shsnavi_server.android.websocket import (
    AndroidSessionManager,
    AndroidNotConnected,
    AndroidSendError,
    AndroidConnectionChanged,
    AndroidSession,
    DebugWebSocketHub,
    record_and_broadcast,
    server_envelope,
    router as websocket_router,
)
from shsnavi_server.config import APP_NAME, SERVER_VERSION, Settings, load_settings
from shsnavi_server.command.errors import CommandError
from shsnavi_server.command.manager import CommandManager
from shsnavi_server.core.capture import (
    CaptureAlreadyActive,
    CaptureError,
    CaptureManager,
    CaptureNotActive,
)
from shsnavi_server.core.connection_state import ConnectionState, utc_timestamp
from shsnavi_server.core.message_store import MessageStore
from shsnavi_server.logging_setup import configure_logging, shutdown_logging
from shsnavi_server.model_registry import ModelDownloadManager, ModelRegistry
from shsnavi_server.model_registry.router import router as model_registry_router
from shsnavi_server.perception import (
    LaneCorrectionConfig,
    LaneDetector,
    LaneOverlayRenderer,
    PolynomialLaneCorrector,
)
from shsnavi_server.voice_registry import VoiceProfileRegistry
from shsnavi_server.voice_registry.router import router as voice_registry_router
from shsnavi_server.voice import (
    PhraseGenerator,
    OllamaPhraseGenerator,
    TemporaryAudioStore,
    TtsCoordinator,
    TtsRuntimeSettingsManager,
    TtsRuntimeSettingsStore,
    TtsTestService,
    VoiceProfileResolver,
    VoiceSituationResolver,
)
from shsnavi_server.voice.router import router as tts_router
from shsnavi_server.services import (
    CameraDeviceNotFound,
    CameraManager,
    CameraNotOpen,
    CameraOpenError,
    CameraReconfigureError,
    LaneDetectionService,
    MAX_CAMERA_FPS,
    MAX_CAMERA_HEIGHT,
    MAX_CAMERA_WIDTH,
    NavigationService,
    NavigationVoiceService,
    PlacesService,
    Qwen3TTSService,
    OllamaLlmService,
    OllamaPullManager,
    RecordingAlreadyActive,
    RecordingCameraUnavailable,
    RecordingEncoderError,
    RecordingNotActive,
    RecordingSettingsLocked,
    VideoRecordingError,
    VideoRecordingService,
    VideoRecordingSettings,
)
from shsnavi_server.services.ollama_router import router as ollama_router
from shsnavi_server.state import NavigationStateStore

logger = logging.getLogger(__name__)
WEB_DIRECTORY = Path(__file__).resolve().parent / "web"


class CommandRequest(BaseModel):
    action: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)


class DebugCommandRequest(BaseModel):
    payload: dict[str, Any]


class PlacesSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1)
    present_ui: bool = False


class PlanRouteRequest(BaseModel):
    destination: dict[str, Any]
    strategy: str = Field(default="recommended", min_length=1)
    present_ui: bool = False


class StartGuidanceRequest(BaseModel):
    route_session_id: str | None = None
    route_id: str | None = None


class CameraSelectRequest(BaseModel):
    device_id: str = Field(min_length=1)


class CameraSettingsRequest(BaseModel):
    width: int = Field(ge=1, le=MAX_CAMERA_WIDTH)
    height: int = Field(ge=1, le=MAX_CAMERA_HEIGHT)
    fps: float = Field(gt=0, le=MAX_CAMERA_FPS)


class LaneDetectionSettingsRequest(BaseModel):
    enabled: bool | None = None
    correction_enabled: bool | None = None


class VideoRecordingSettingsRequest(BaseModel):
    width: int = Field(ge=2, le=MAX_CAMERA_WIDTH, multiple_of=2)
    height: int = Field(ge=2, le=MAX_CAMERA_HEIGHT, multiple_of=2)
    fps: float = Field(gt=0, le=MAX_CAMERA_FPS)
    codec: Literal["mp4v"] = "mp4v"
    container: Literal["mp4"] = "mp4"
    segment_seconds: float = Field(default=300.0, gt=0)
    queue_size: int = Field(default=4, ge=1, le=64)


def create_app(
    settings: Settings | None = None,
    *,
    camera_manager: CameraManager | None = None,
    lane_detection_service: LaneDetectionService | None = None,
    video_recording_service: VideoRecordingService | None = None,
    tts_synthesizer: Any | None = None,
    phrase_generator: PhraseGenerator | OllamaPhraseGenerator | None = None,
    tts_audio_store: TemporaryAudioStore | None = None,
    tts_settings_store: TtsRuntimeSettingsStore | None = None,
    ollama_service: OllamaLlmService | None = None,
    model_snapshot_downloader: Callable[..., str | Path] | None = None,
) -> FastAPI:
    active_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        log_path = configure_logging(active_settings.logging)
        logger.info(
            "Server started: version=%s protocol=%d log=%s",
            SERVER_VERSION,
            active_settings.protocol.version,
            log_path,
        )
        await application.state.model_download_manager.start()
        await application.state.ollama_pull_manager.start()
        await application.state.tts_coordinator.start()
        application.state.lane_detection.start()
        try:
            yield
        finally:
            await run_in_threadpool(application.state.video_recording.close)
            application.state.lane_detection.close()
            await application.state.tts_coordinator.close()
            await application.state.ollama_pull_manager.close()
            await application.state.model_download_manager.close()
            application.state.camera_manager.close()
            await application.state.capture_manager.close()
            shutdown_logging()

    application = FastAPI(
        title=APP_NAME,
        version=SERVER_VERSION,
        description="Local vehicle Android communication and debug backend",
        lifespan=lifespan,
    )
    application.state.settings = active_settings
    application.state.connection_state = ConnectionState(
        server_version=SERVER_VERSION,
        protocol_version=active_settings.protocol.version,
        heartbeat_healthy_seconds=(
            active_settings.android.heartbeat_healthy_seconds
        ),
        heartbeat_stale_seconds=active_settings.android.heartbeat_stale_seconds,
    )
    application.state.message_store = MessageStore(
        max_items=active_settings.debug.memory_event_limit
    )
    application.state.capture_manager = CaptureManager(
        directory=active_settings.capture.directory,
        project_root=active_settings.project_root,
        server_version=SERVER_VERSION,
        protocol_version=active_settings.protocol.version,
    )
    application.state.camera_manager = camera_manager or CameraManager()
    recording_config = active_settings.recording
    application.state.video_recording = (
        video_recording_service
        or VideoRecordingService(
            camera=application.state.camera_manager,
            output_directory=(
                recording_config.output_directory
                if recording_config is not None
                else (active_settings.project_root / "recordings").resolve()
            ),
            project_root=active_settings.project_root,
            settings=VideoRecordingSettings(
                width=recording_config.width if recording_config is not None else 1920,
                height=(
                    recording_config.height if recording_config is not None else 1080
                ),
                fps=recording_config.fps if recording_config is not None else 30.0,
                codec=(
                    recording_config.codec if recording_config is not None else "mp4v"
                ),
                container=(
                    recording_config.container if recording_config is not None else "mp4"
                ),
                segment_seconds=(
                    recording_config.segment_seconds
                    if recording_config is not None
                    else 300.0
                ),
                queue_size=(
                    recording_config.queue_size if recording_config is not None else 4
                ),
            ),
        )
    )
    model_directory = (
        active_settings.models.directory
        if active_settings.models is not None
        else (active_settings.project_root / "model_data").resolve()
    )
    application.state.model_registry = ModelRegistry(root_directory=model_directory)
    lane_settings = active_settings.lane_detection
    application.state.lane_detection = lane_detection_service or LaneDetectionService(
        camera=application.state.camera_manager,
        detector=LaneDetector(
            model_registry=application.state.model_registry,
            model_id=(
                lane_settings.model_id
                if lane_settings is not None
                else "shslane_tiny_v0"
            ),
            device=lane_settings.device if lane_settings is not None else "cpu",
        ),
        renderer=LaneOverlayRenderer(
            opacity=(lane_settings.overlay_opacity if lane_settings is not None else 0.45)
        ),
        corrector=PolynomialLaneCorrector(LaneCorrectionConfig()),
        enabled=lane_settings.enabled if lane_settings is not None else False,
        correction_enabled=(
            lane_settings.correction_enabled if lane_settings is not None else False
        ),
    )
    application.state.model_download_manager = ModelDownloadManager(
        registry=application.state.model_registry,
        staging_directory=(
            active_settings.project_root / "runtime" / "model_downloads"
        ).resolve(),
        snapshot_downloader=model_snapshot_downloader,
    )
    application.state.ollama_llm = ollama_service or OllamaLlmService(
        base_url=active_settings.ollama.base_url,
        request_timeout_s=active_settings.ollama.request_timeout_s,
        keep_alive=active_settings.ollama.keep_alive,
    )
    application.state.ollama_pull_manager = OllamaPullManager(
        service=application.state.ollama_llm
    )
    voice_directory = (
        active_settings.voices.directory
        if active_settings.voices is not None
        else (active_settings.project_root / "voice_data").resolve()
    )
    application.state.voice_registry = VoiceProfileRegistry(
        root_directory=voice_directory
    )
    application.state.android_sessions = AndroidSessionManager()
    application.state.debug_hub = DebugWebSocketHub()
    application.state.navigation_state = NavigationStateStore()
    voice_history_limit = min(500, active_settings.debug.memory_event_limit)
    application.state.navigation_voice = NavigationVoiceService(
        history_limit=voice_history_limit
    )
    tts_settings = active_settings.tts
    tts_temporary_directory = (
        tts_settings.temporary_directory
        if tts_settings is not None
        else (active_settings.project_root / "runtime" / "tts").resolve()
    )
    active_tts_settings_store = tts_settings_store or TtsRuntimeSettingsStore(
        path=(active_settings.project_root / "runtime" / "tts_settings.json"),
        default_model_id=(
            tts_settings.model_id if tts_settings is not None else "qwen3_tts_1_7b"
        ),
    )
    selected_tts_settings = active_tts_settings_store.load()
    active_tts_synthesizer = tts_synthesizer or Qwen3TTSService(
        model_registry=application.state.model_registry,
        model_id=selected_tts_settings.model_id,
        voice_clone_mode=selected_tts_settings.voice_clone_mode,
        device=(tts_settings.device if tts_settings is not None else "auto"),
    )
    active_audio_store = tts_audio_store or TemporaryAudioStore(
        directory=tts_temporary_directory,
        ttl_seconds=(tts_settings.audio_ttl_seconds if tts_settings is not None else 300.0),
        max_files=(tts_settings.max_audio_files if tts_settings is not None else 50),
    )
    application.state.tts_runtime_settings_store = active_tts_settings_store
    application.state.tts_runtime_settings = TtsRuntimeSettingsManager(
        store=active_tts_settings_store,
        model_registry=application.state.model_registry,
        synthesizer=active_tts_synthesizer,
        initial_settings=selected_tts_settings,
    )
    application.state.tts_test_service = TtsTestService(
        synthesizer=active_tts_synthesizer,
        voice_registry=application.state.voice_registry,
        audio_store=active_audio_store,
    )

    async def publish_tts_job(job: dict[str, Any]) -> None:
        await application.state.debug_hub.broadcast(
            {"event": "tts_job", "data": job}
        )

    active_phrase_generator = phrase_generator or OllamaPhraseGenerator(
        ollama=application.state.ollama_llm,
        fallback=PhraseGenerator(),
        provider=active_settings.llm.provider,
        model=active_settings.llm.model,
    )
    application.state.tts_coordinator = TtsCoordinator(
        situation_resolver=VoiceSituationResolver(),
        phrase_generator=active_phrase_generator,
        profile_resolver=VoiceProfileResolver(
            registry=application.state.voice_registry
        ),
        synthesizer=active_tts_synthesizer,
        audio_store=active_audio_store,
        android_sessions=application.state.android_sessions,
        protocol_version=active_settings.protocol.version,
        queue_size=(tts_settings.queue_size if tts_settings is not None else 4),
        history_limit=(tts_settings.history_limit if tts_settings is not None else 100),
        notifier=publish_tts_job,
    )
    application.state.command_manager = CommandManager(
        android_sessions=application.state.android_sessions,
        connection_state=application.state.connection_state,
        protocol_version=active_settings.protocol.version,
        ack_timeout_seconds=active_settings.commands.ack_timeout_seconds,
        result_timeout_seconds=active_settings.commands.result_timeout_seconds,
        history_limit=active_settings.commands.history_limit,
    )
    application.state.places_service = PlacesService(
        command_manager=application.state.command_manager
    )
    application.state.navigation_service = NavigationService(
        command_manager=application.state.command_manager,
        android_sessions=application.state.android_sessions,
        state_store=application.state.navigation_state,
    )

    async def on_android_message_sent(
        session: AndroidSession, message: dict[str, Any]
    ) -> None:
        await record_and_broadcast(
            application,
            kind="message",
            session_id=session.session_id,
            remote_ip=session.remote_ip,
            message=message,
            direction="server_to_android",
        )

    async def on_android_connection_lost(
        session: AndroidSession, reason: str
    ) -> None:
        await application.state.command_manager.handle_disconnect(
            session_id=session.session_id
        )
        if await application.state.connection_state.disconnect(
            session_id=session.session_id
        ):
            await application.state.navigation_state.clear_session(
                session_id=session.session_id
            )
            await record_and_broadcast(
                application,
                kind="disconnection",
                session_id=session.session_id,
                remote_ip=session.remote_ip,
                message=server_envelope(
                    "server.android_disconnected",
                    {"reason": reason},
                    protocol_version=active_settings.protocol.version,
                ),
                direction="server_internal",
            )
            await application.state.debug_hub.broadcast(
                {
                    "event": "status",
                    "data": await application.state.connection_state.snapshot(),
                }
            )
            await application.state.debug_hub.broadcast(
                {
                    "event": "navigation_snapshot",
                    "data": await application.state.navigation_state.snapshot(),
                }
            )

    application.state.android_sessions.set_handlers(
        on_sent=on_android_message_sent,
        on_connection_lost=on_android_connection_lost,
    )

    async def publish_command_lifecycle(command: dict[str, Any] | None) -> None:
        if not isinstance(command, dict):
            return
        timing = command.get("timing") if isinstance(command.get("timing"), dict) else {}
        await record_and_broadcast(
            application,
            kind="lifecycle",
            session_id=command.get("session_id"),
            remote_ip=None,
            message=server_envelope(
                "debug.command_lifecycle",
                {
                    "command_id": command.get("command_id"),
                    "action": command.get("action"),
                    "status": str(command.get("state") or "unknown").lower(),
                    "latency_ms": timing.get("total_ms"),
                },
                protocol_version=active_settings.protocol.version,
            ),
            direction="server_internal",
        )

    application.include_router(websocket_router)
    application.include_router(model_registry_router)
    application.include_router(voice_registry_router)
    application.include_router(tts_router)
    application.include_router(ollama_router)
    application.mount(
        "/static",
        StaticFiles(directory=WEB_DIRECTORY),
        name="static",
    )

    @application.get("/", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(WEB_DIRECTORY / "index.html")

    @application.get("/models", include_in_schema=False)
    async def models_page() -> FileResponse:
        return FileResponse(
            WEB_DIRECTORY / "models.html",
            headers={"Cache-Control": "no-store"},
        )

    @application.get("/voices", include_in_schema=False)
    async def voices_page() -> FileResponse:
        return FileResponse(
            WEB_DIRECTORY / "voices.html",
            headers={"Cache-Control": "no-store"},
        )

    @application.get("/tts/settings", include_in_schema=False)
    async def tts_settings_page() -> FileResponse:
        return FileResponse(
            WEB_DIRECTORY / "tts-settings.html",
            headers={"Cache-Control": "no-store"},
        )

    @application.get("/camera/view", include_in_schema=False)
    async def camera_view() -> FileResponse:
        return FileResponse(
            WEB_DIRECTORY / "camera-view.html",
            headers={"Cache-Control": "no-store"},
        )

    @application.get("/debug", include_in_schema=False)
    async def debug_console() -> FileResponse:
        return FileResponse(WEB_DIRECTORY / "debug.html")

    @application.get("/control", include_in_schema=False)
    async def control_console() -> FileResponse:
        # Keep the historical URL working while the former control/debug pages
        # share one Protocol v1 Debug Console.
        return FileResponse(WEB_DIRECTORY / "debug.html")

    @application.get("/api/status")
    async def api_status(request: Request) -> dict:
        return await request.app.state.connection_state.snapshot()

    @application.get("/api/camera/devices")
    async def api_camera_devices(
        request: Request,
        refresh: bool = Query(default=False),
    ) -> dict[str, Any]:
        devices = await run_in_threadpool(
            request.app.state.camera_manager.devices,
            refresh=refresh,
        )
        status = request.app.state.camera_manager.status()
        return {
            "count": len(devices),
            "devices": devices,
            "last_error": status["last_error"],
        }

    @application.get("/api/camera/status")
    async def api_camera_status(request: Request) -> dict[str, Any]:
        return request.app.state.camera_manager.status()

    @application.get("/api/camera/settings")
    async def api_camera_settings(request: Request) -> dict[str, Any]:
        return request.app.state.camera_manager.get_settings()

    @application.put("/api/camera/settings")
    async def api_camera_settings_update(
        request: Request,
        settings: CameraSettingsRequest,
    ) -> dict[str, Any]:
        try:
            return await run_in_threadpool(
                request.app.state.camera_manager.update_settings,
                width=settings.width,
                height=settings.height,
                fps=settings.fps,
            )
        except CameraNotOpen as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "camera_not_open", "message": str(exc)},
            ) from exc
        except CameraReconfigureError as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "camera_settings_update_failed",
                    "message": str(exc),
                    "settings": request.app.state.camera_manager.get_settings(),
                },
            ) from exc

    @application.post("/api/camera/select")
    async def api_camera_select(
        request: Request,
        selection: CameraSelectRequest,
    ) -> dict[str, Any]:
        try:
            return await run_in_threadpool(
                request.app.state.camera_manager.select,
                selection.device_id,
            )
        except CameraDeviceNotFound as exc:
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "camera_device_not_found",
                    "message": str(exc),
                },
            ) from exc
        except CameraOpenError as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "camera_open_failed",
                    "message": str(exc),
                },
            ) from exc

    @application.get("/api/camera/recording/status")
    async def api_camera_recording_status(request: Request) -> dict[str, Any]:
        return await run_in_threadpool(request.app.state.video_recording.status)

    @application.get("/api/camera/recording/settings")
    async def api_camera_recording_settings(request: Request) -> dict[str, Any]:
        return await run_in_threadpool(request.app.state.video_recording.get_settings)

    @application.put("/api/camera/recording/settings")
    async def api_camera_recording_settings_update(
        request: Request,
        settings: VideoRecordingSettingsRequest,
    ) -> dict[str, Any]:
        try:
            return await run_in_threadpool(
                request.app.state.video_recording.update_settings,
                **settings.model_dump(),
            )
        except RecordingSettingsLocked as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "recording_settings_locked", "message": str(exc)},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_recording_settings", "message": str(exc)},
            ) from exc
        except VideoRecordingError as exc:
            logger.exception("Recording settings update failed")
            raise HTTPException(
                status_code=500,
                detail={
                    "code": "recording_settings_update_failed",
                    "message": str(exc),
                },
            ) from exc

    @application.post("/api/camera/recording/start")
    async def api_camera_recording_start(request: Request) -> dict[str, Any]:
        try:
            return await run_in_threadpool(request.app.state.video_recording.start)
        except RecordingAlreadyActive as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "recording_already_active", "message": str(exc)},
            ) from exc
        except RecordingCameraUnavailable as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "recording_camera_unavailable", "message": str(exc)},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_recording_resolution", "message": str(exc)},
            ) from exc
        except RecordingEncoderError as exc:
            logger.exception("Recording encoder start failed")
            raise HTTPException(
                status_code=503,
                detail={"code": "recording_encoder_unavailable", "message": str(exc)},
            ) from exc
        except VideoRecordingError as exc:
            logger.exception("Recording start failed")
            raise HTTPException(
                status_code=500,
                detail={"code": "recording_start_failed", "message": str(exc)},
            ) from exc

    @application.post("/api/camera/recording/stop")
    async def api_camera_recording_stop(request: Request) -> dict[str, Any]:
        try:
            return await run_in_threadpool(request.app.state.video_recording.stop)
        except RecordingNotActive as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "recording_not_active", "message": str(exc)},
            ) from exc
        except VideoRecordingError as exc:
            logger.exception("Recording stop failed")
            raise HTTPException(
                status_code=500,
                detail={"code": "recording_stop_failed", "message": str(exc)},
            ) from exc

    @application.post("/api/camera/stop")
    async def api_camera_stop(request: Request) -> dict[str, Any]:
        return await run_in_threadpool(request.app.state.camera_manager.stop)

    @application.get("/api/camera/stream")
    async def api_camera_stream(request: Request) -> StreamingResponse:
        return StreamingResponse(
            request.app.state.camera_manager.iter_mjpeg(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/api/perception/lane/status")
    async def api_lane_detection_status(request: Request) -> dict[str, Any]:
        return await run_in_threadpool(request.app.state.lane_detection.status)

    @application.put("/api/perception/lane/settings")
    async def api_lane_detection_settings(
        request: Request,
        settings: LaneDetectionSettingsRequest,
    ) -> dict[str, Any]:
        if settings.enabled is None and settings.correction_enabled is None:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "lane_settings_empty",
                    "message": "At least one lane setting must be provided",
                },
            )
        try:
            return await run_in_threadpool(
                request.app.state.lane_detection.update_settings,
                enabled=settings.enabled,
                correction_enabled=settings.correction_enabled,
            )
        except RuntimeError as exc:
            raise HTTPException(
                status_code=503,
                detail={"code": "lane_service_unavailable", "message": str(exc)},
            ) from exc

    @application.get("/api/perception/lane/stream")
    async def api_lane_detection_stream(request: Request) -> StreamingResponse:
        status = await run_in_threadpool(request.app.state.lane_detection.status)
        if not status.get("enabled"):
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "lane_detection_disabled",
                    "message": "Lane detection is disabled",
                },
            )
        if status.get("state") in {"model_missing", "error"}:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "lane_overlay_unavailable",
                    "message": status.get("error") or "Lane overlay is unavailable",
                },
            )
        if status.get("state") == "no_camera":
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "lane_camera_unavailable",
                    "message": "No camera frame is available for lane detection",
                },
            )
        return StreamingResponse(
            request.app.state.lane_detection.iter_mjpeg(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/api/messages")
    async def api_messages(
        request: Request,
        limit: int = Query(
            default=100,
            ge=1,
            le=active_settings.debug.memory_event_limit,
        ),
    ) -> dict:
        messages = await request.app.state.message_store.recent(limit=limit)
        return {"count": len(messages), "messages": messages}

    @application.get("/api/debug/logs")
    async def api_debug_logs(
        request: Request,
        page: int = Query(default=1, ge=1),
        limit: int = Query(
            default=min(50, active_settings.debug.memory_event_limit),
            ge=1,
            le=active_settings.debug.memory_event_limit,
        ),
        level: Literal["info", "warning", "error"] | None = None,
        direction: Literal[
            "android_to_server", "server_to_android", "server_internal"
        ]
        | None = None,
        message_type: str | None = Query(default=None, alias="type", min_length=1),
        action: str | None = Query(default=None, min_length=1),
        command_id: str | None = Query(default=None, min_length=1),
        session_id: str | None = Query(default=None, min_length=1),
        search: str | None = Query(default=None, max_length=500),
    ) -> dict[str, Any]:
        return await request.app.state.message_store.query(
            page=page,
            limit=limit,
            level=level,
            direction=direction,
            message_type=message_type,
            action=action,
            command_id=command_id,
            session_id=session_id,
            search=search,
        )

    @application.post("/api/commands")
    async def api_command_execute(
        request: Request, command: CommandRequest
    ) -> dict[str, Any]:
        try:
            lifecycle = await request.app.state.command_manager.execute(
                action=command.action.strip(), params=command.params
            )
        except CommandError as exc:
            await publish_command_lifecycle(exc.command)
            raise HTTPException(
                status_code=exc.status_code, detail=exc.detail()
            ) from exc
        await publish_command_lifecycle(lifecycle)
        return lifecycle

    @application.post("/api/debug/commands")
    async def api_debug_command_execute(
        request: Request, command: DebugCommandRequest
    ) -> dict[str, Any]:
        """Execute the exact Workbench preview through existing typed services."""

        payload = command.payload
        data = payload.get("data") if isinstance(payload, dict) else None
        action = data.get("action") if isinstance(data, dict) else None
        params = data.get("params") if isinstance(data, dict) else None
        if not isinstance(action, str) or not action.strip() or not isinstance(params, dict):
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "INVALID_COMMAND_ENVELOPE",
                    "message": "payload.data must contain a non-empty action and params object",
                },
            )

        try:
            if action == "places.search":
                typed = PlacesSearchRequest.model_validate(params)
                lifecycle, _ = (
                    await request.app.state.places_service.execute_search_places(
                        typed.query.strip(),
                        limit=typed.limit,
                        present_ui=typed.present_ui,
                        prepared_message=payload,
                    )
                )
            elif action == "navigation.plan_route":
                typed = PlanRouteRequest.model_validate(params)
                lifecycle, _ = (
                    await request.app.state.navigation_service.execute_plan_route(
                        destination=typed.destination,
                        strategy=typed.strategy.strip(),
                        present_ui=typed.present_ui,
                        prepared_message=payload,
                    )
                )
            elif action == "navigation.start_guidance":
                typed = StartGuidanceRequest.model_validate(params)
                lifecycle, _ = (
                    await request.app.state.navigation_service.execute_start_guidance(
                        route_session_id=typed.route_session_id,
                        route_id=typed.route_id,
                        prepared_message=payload,
                    )
                )
            elif action == "navigation.stop_guidance":
                lifecycle, _ = (
                    await request.app.state.navigation_service.execute_stop_guidance(
                        prepared_message=payload
                    )
                )
            elif action == "navigation.clear_route":
                lifecycle, _ = (
                    await request.app.state.navigation_service.execute_clear_route(
                        prepared_message=payload
                    )
                )
            elif action == "navigation.get_state":
                lifecycle, _ = (
                    await request.app.state.navigation_service.execute_get_state(
                        prepared_message=payload
                    )
                )
            else:
                lifecycle = await request.app.state.command_manager.execute(
                    action=action,
                    params=params,
                    prepared_message=payload,
                )
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "INVALID_COMMAND_PARAMS",
                    "message": "Command parameters do not match the server contract",
                    "errors": exc.errors(include_context=False),
                },
            ) from exc
        except CommandError as exc:
            await publish_command_lifecycle(exc.command)
            raise HTTPException(
                status_code=exc.status_code, detail=exc.detail()
            ) from exc

        await publish_command_lifecycle(lifecycle)
        snapshot = await request.app.state.navigation_state.snapshot()
        await request.app.state.debug_hub.broadcast(
            {"event": "navigation_snapshot", "data": snapshot}
        )
        return lifecycle

    @application.post("/api/places/search")
    async def api_places_search(
        request: Request, search: PlacesSearchRequest
    ) -> dict[str, Any]:
        try:
            places = await request.app.state.places_service.search_places(
                search.query.strip(),
                limit=search.limit,
                present_ui=search.present_ui,
            )
        except CommandError as exc:
            raise HTTPException(
                status_code=exc.status_code, detail=exc.detail()
            ) from exc
        return {"count": len(places), "places": places}

    @application.post("/api/navigation/plan-route")
    async def api_navigation_plan_route(
        request: Request, plan: PlanRouteRequest
    ) -> dict[str, Any]:
        try:
            result = await request.app.state.navigation_service.plan_route(
                destination=plan.destination,
                strategy=plan.strategy.strip(),
                present_ui=plan.present_ui,
            )
        except CommandError as exc:
            raise HTTPException(
                status_code=exc.status_code, detail=exc.detail()
            ) from exc
        snapshot = await request.app.state.navigation_state.snapshot()
        await request.app.state.debug_hub.broadcast(
            {"event": "navigation_snapshot", "data": snapshot}
        )
        return {"result": result, "current_route": snapshot["current_route"]}

    @application.post("/api/navigation/start-guidance")
    async def api_navigation_start_guidance(
        request: Request, start: StartGuidanceRequest | None = None
    ) -> dict[str, Any]:
        payload = start or StartGuidanceRequest()
        try:
            result = await request.app.state.navigation_service.start_guidance(
                route_session_id=payload.route_session_id,
                route_id=payload.route_id,
            )
        except CommandError as exc:
            raise HTTPException(
                status_code=exc.status_code, detail=exc.detail()
            ) from exc
        return {"result": result}

    @application.post("/api/navigation/stop-guidance")
    async def api_navigation_stop_guidance(request: Request) -> dict[str, Any]:
        try:
            result = await request.app.state.navigation_service.stop_guidance()
        except CommandError as exc:
            raise HTTPException(
                status_code=exc.status_code, detail=exc.detail()
            ) from exc
        return {"result": result}

    @application.post("/api/navigation/clear-route")
    async def api_navigation_clear_route(request: Request) -> dict[str, Any]:
        try:
            result = await request.app.state.navigation_service.clear_route()
        except CommandError as exc:
            raise HTTPException(
                status_code=exc.status_code, detail=exc.detail()
            ) from exc
        snapshot = await request.app.state.navigation_state.snapshot()
        await request.app.state.debug_hub.broadcast(
            {"event": "navigation_snapshot", "data": snapshot}
        )
        return {"result": result, "current_route": None}

    @application.post("/api/navigation/state/refresh")
    async def api_navigation_refresh_state(request: Request) -> dict[str, Any]:
        try:
            navigation_state = await request.app.state.navigation_service.get_state(
                refresh=True
            )
        except CommandError as exc:
            raise HTTPException(
                status_code=exc.status_code, detail=exc.detail()
            ) from exc
        snapshot = await request.app.state.navigation_state.snapshot()
        await request.app.state.debug_hub.broadcast(
            {"event": "navigation_snapshot", "data": snapshot}
        )
        return {"navigation_state": navigation_state}

    @application.get("/api/navigation/snapshot")
    async def api_navigation_snapshot(request: Request) -> dict[str, Any]:
        return await request.app.state.navigation_state.snapshot()

    @application.get("/api/navigation/voice-events")
    async def api_navigation_voice_events(
        request: Request,
        limit: int = Query(
            default=min(100, voice_history_limit),
            ge=1,
            le=voice_history_limit,
        ),
    ) -> dict[str, Any]:
        events = await request.app.state.navigation_voice.recent(limit=limit)
        return {"count": len(events), "limit": limit, "events": events}

    @application.get("/api/commands")
    async def api_command_history(
        request: Request,
        limit: int = Query(
            default=min(50, active_settings.commands.history_limit),
            ge=1,
            le=active_settings.commands.history_limit,
        ),
    ) -> dict[str, Any]:
        commands = await request.app.state.command_manager.recent(limit=limit)
        return {"count": len(commands), "commands": commands}

    @application.get("/api/commands/{command_id}")
    async def api_command_get(request: Request, command_id: str) -> dict[str, Any]:
        command = await request.app.state.command_manager.get(command_id)
        if command is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "COMMAND_NOT_FOUND",
                    "message": f"Command '{command_id}' was not found",
                },
            )
        return command

    @application.post("/api/android/send")
    async def api_android_send(
        request: Request, payload: Any = Body(...)
    ) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "INVALID_JSON_OBJECT",
                    "message": "Raw message body must be a JSON object",
                },
            )
        try:
            session = await request.app.state.android_sessions.send_message(payload)
        except AndroidNotConnected as exc:
            raise HTTPException(
                status_code=503,
                detail={"code": "CLIENT_NOT_CONNECTED", "message": str(exc)},
            ) from exc
        except AndroidConnectionChanged as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "CLIENT_SESSION_CHANGED", "message": str(exc)},
            ) from exc
        except AndroidSendError as exc:
            raise HTTPException(
                status_code=503,
                detail={"code": "ANDROID_SEND_FAILED", "message": str(exc)},
            ) from exc
        sent_at = utc_timestamp()
        logger.info(
            "Raw message sent: session=%s type=%s",
            session.session_id,
            payload.get("type") if isinstance(payload.get("type"), str) else "unknown",
        )
        return {"sent": True, "session_id": session.session_id, "sent_at": sent_at}

    @application.get("/api/capture/status")
    async def api_capture_status(request: Request) -> dict:
        return await request.app.state.capture_manager.status()

    @application.post("/api/capture/start")
    async def api_capture_start(request: Request) -> dict:
        status = await request.app.state.connection_state.snapshot()
        android = status["android"]
        try:
            result = await request.app.state.capture_manager.start(
                android_session_id=android["session_id"],
                android_device=android["device"],
            )
        except CaptureAlreadyActive as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "capture_already_active", "message": str(exc)},
            ) from exc
        except CaptureError as exc:
            logger.exception("Capture start failed")
            raise HTTPException(
                status_code=500,
                detail={"code": "capture_start_failed", "message": str(exc)},
            ) from exc
        await request.app.state.debug_hub.broadcast(
            {"event": "capture_status", "data": result}
        )
        return result

    @application.post("/api/capture/stop")
    async def api_capture_stop(request: Request) -> dict:
        try:
            result = await request.app.state.capture_manager.stop()
        except CaptureNotActive as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "capture_not_active", "message": str(exc)},
            ) from exc
        except CaptureError as exc:
            logger.exception("Capture stop failed")
            raise HTTPException(
                status_code=500,
                detail={"code": "capture_stop_failed", "message": str(exc)},
            ) from exc
        await request.app.state.debug_hub.broadcast(
            {"event": "capture_status", "data": result}
        )
        return result

    return application


app = create_app()
