"""Typed service layer shared by REST, development UI, and future tools."""

from .camera import (
    ActiveCameraSettings,
    CameraBackend,
    CameraDevice,
    CameraDeviceNotFound,
    CameraFrame,
    CameraManager,
    CameraNotOpen,
    CameraOpenError,
    CameraReconfigureError,
    CameraSettings,
    MAX_CAMERA_FPS,
    MAX_CAMERA_HEIGHT,
    MAX_CAMERA_WIDTH,
)
from .navigation import NavigationService
from .lane_detection import LaneDetectionResult, LaneDetectionService
from .navigation_voice import (
    NavigationVoiceEvent,
    NavigationVoiceService,
    NavigationVoiceValidationError,
)
from .qwen3_tts import (
    Qwen3TTSService,
    QwenTtsError,
    QwenTtsUnavailableError,
    TtsSynthesisResult,
)
from .ollama_llm import (
    OllamaApiError,
    OllamaError,
    OllamaLlmService,
    OllamaUnavailableError,
    validate_model_reference,
)
from .ollama_pull import OllamaPullJob, OllamaPullManager
from .places import PlacesService
from .video_recording import (
    OpenCVVideoEncoder,
    RecordingAlreadyActive,
    RecordingCameraUnavailable,
    RecordingEncoderError,
    RecordingNotActive,
    RecordingSettingsLocked,
    TimestampFrameSelector,
    VideoRecordingError,
    VideoRecordingService,
    VideoRecordingSettings,
    prepare_recording_frame,
    validate_recording_resolution,
)

__all__ = [
    "ActiveCameraSettings",
    "CameraBackend",
    "CameraDevice",
    "CameraDeviceNotFound",
    "CameraFrame",
    "CameraManager",
    "CameraNotOpen",
    "CameraOpenError",
    "CameraReconfigureError",
    "CameraSettings",
    "MAX_CAMERA_FPS",
    "MAX_CAMERA_HEIGHT",
    "MAX_CAMERA_WIDTH",
    "LaneDetectionResult",
    "LaneDetectionService",
    "NavigationService",
    "NavigationVoiceEvent",
    "NavigationVoiceService",
    "NavigationVoiceValidationError",
    "OllamaApiError",
    "OllamaError",
    "OllamaLlmService",
    "OllamaPullJob",
    "OllamaPullManager",
    "OllamaUnavailableError",
    "Qwen3TTSService",
    "QwenTtsError",
    "QwenTtsUnavailableError",
    "TtsSynthesisResult",
    "PlacesService",
    "OpenCVVideoEncoder",
    "RecordingAlreadyActive",
    "RecordingCameraUnavailable",
    "RecordingEncoderError",
    "RecordingNotActive",
    "RecordingSettingsLocked",
    "TimestampFrameSelector",
    "VideoRecordingError",
    "VideoRecordingService",
    "VideoRecordingSettings",
    "prepare_recording_frame",
    "validate_recording_resolution",
    "validate_model_reference",
]
