from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

APP_NAME = "SHSNavi Vehicle Server"
SERVER_VERSION = "0.4.0"
DEFAULT_PROTOCOL_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class ConfigurationError(ValueError):
    """Raised when config.yaml cannot be loaded safely."""


@dataclass(frozen=True, slots=True)
class ServerSettings:
    host: str = "0.0.0.0"
    port: int = 8765


@dataclass(frozen=True, slots=True)
class ProtocolSettings:
    version: int = DEFAULT_PROTOCOL_VERSION


@dataclass(frozen=True, slots=True)
class AndroidSettings:
    heartbeat_healthy_seconds: float = 10.0
    heartbeat_stale_seconds: float = 30.0


@dataclass(frozen=True, slots=True)
class DebugSettings:
    memory_event_limit: int = 1000


@dataclass(frozen=True, slots=True)
class LoggingSettings:
    directory: Path
    max_file_mb: int = 10
    backup_count: int = 5


@dataclass(frozen=True, slots=True)
class CaptureSettings:
    directory: Path


@dataclass(frozen=True, slots=True)
class CommandSettings:
    ack_timeout_seconds: float = 3.0
    result_timeout_seconds: float = 20.0
    history_limit: int = 200


@dataclass(frozen=True, slots=True)
class ModelRegistrySettings:
    directory: Path


@dataclass(frozen=True, slots=True)
class VoiceRegistrySettings:
    directory: Path


@dataclass(frozen=True, slots=True)
class TtsSettings:
    temporary_directory: Path
    model_id: str = "qwen3_tts_1_7b"
    device: str = "auto"
    queue_size: int = 4
    history_limit: int = 100
    audio_ttl_seconds: float = 300.0
    max_audio_files: int = 50


@dataclass(frozen=True, slots=True)
class LaneDetectionSettings:
    enabled: bool = False
    correction_enabled: bool = False
    model_id: str = "shslane_tiny_v0"
    device: str = "cpu"
    overlay_opacity: float = 0.45


@dataclass(frozen=True, slots=True)
class OllamaSettings:
    base_url: str = "http://127.0.0.1:11434"
    request_timeout_s: float = 60.0
    keep_alive: str | int | None = None


@dataclass(frozen=True, slots=True)
class LlmSettings:
    provider: str = "ollama"
    model: str = ""


@dataclass(frozen=True, slots=True)
class Settings:
    project_root: Path
    server: ServerSettings
    protocol: ProtocolSettings
    android: AndroidSettings
    debug: DebugSettings
    logging: LoggingSettings
    capture: CaptureSettings
    commands: CommandSettings = field(default_factory=CommandSettings)
    models: ModelRegistrySettings | None = None
    voices: VoiceRegistrySettings | None = None
    tts: TtsSettings | None = None
    lane_detection: LaneDetectionSettings | None = None
    ollama: OllamaSettings = field(default_factory=OllamaSettings)
    llm: LlmSettings = field(default_factory=LlmSettings)


def _mapping(value: Any, *, section: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigurationError(f"Configuration section '{section}' must be a mapping")
    return value


def _string(value: Any, *, key: str, default: str) -> str:
    if value is None:
        return default
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"Configuration value '{key}' must be a non-empty string")
    return value.strip()


def _optional_string(value: Any, *, key: str, default: str = "") -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise ConfigurationError(f"Configuration value '{key}' must be a string")
    return value.strip()


def _http_base_url(value: Any, *, key: str, default: str) -> str:
    base_url = _string(value, key=key, default=default).rstrip("/")
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(
            f"Configuration value '{key}' must be an http(s) base URL"
        )
    if parsed.query or parsed.fragment:
        raise ConfigurationError(
            f"Configuration value '{key}' must not contain a query or fragment"
        )
    return base_url


def _keep_alive(value: Any, *, key: str) -> str | int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ConfigurationError(
            f"Configuration value '{key}' must be a duration string or integer"
        )
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise ConfigurationError(
                f"Configuration value '{key}' must not be blank"
            )
    return value


def _integer(value: Any, *, key: str, default: int, minimum: int = 1) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigurationError(
            f"Configuration value '{key}' must be an integer >= {minimum}"
        )
    return value


def _number(value: Any, *, key: str, default: float, minimum: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"Configuration value '{key}' must be a number")
    result = float(value)
    if result < minimum:
        raise ConfigurationError(
            f"Configuration value '{key}' must be >= {minimum}"
        )
    return result


def _boolean(value: Any, *, key: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ConfigurationError(f"Configuration value '{key}' must be a boolean")
    return value


def _resolve_directory(value: str, *, project_root: Path) -> Path:
    directory = Path(value).expanduser()
    if not directory.is_absolute():
        directory = project_root / directory
    return directory.resolve()


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load config.yaml, using safe defaults when it is absent or fields are omitted."""

    selected_path = Path(
        config_path or os.getenv("SHSNAVI_CONFIG", DEFAULT_CONFIG_PATH)
    ).resolve()
    project_root = selected_path.parent

    if selected_path.exists():
        try:
            raw = yaml.safe_load(selected_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ConfigurationError(
                f"Unable to read configuration '{selected_path}': {exc}"
            ) from exc
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ConfigurationError(
                f"Configuration root in '{selected_path}' must be a mapping"
            )
    else:
        raw = {}

    server = _mapping(raw.get("server"), section="server")
    protocol = _mapping(raw.get("protocol"), section="protocol")
    android = _mapping(raw.get("android"), section="android")
    debug = _mapping(raw.get("debug"), section="debug")
    logging_config = _mapping(raw.get("logging"), section="logging")
    capture = _mapping(raw.get("capture"), section="capture")
    commands = _mapping(raw.get("commands"), section="commands")
    models = _mapping(raw.get("models"), section="models")
    voices = _mapping(raw.get("voices"), section="voices")
    tts = _mapping(raw.get("tts"), section="tts")
    lane_detection = _mapping(
        raw.get("lane_detection"), section="lane_detection"
    )
    ollama = _mapping(raw.get("ollama"), section="ollama")
    llm = _mapping(raw.get("llm"), section="llm")

    healthy_seconds = _number(
        android.get("heartbeat_healthy_seconds"),
        key="android.heartbeat_healthy_seconds",
        default=10.0,
    )
    stale_seconds = _number(
        android.get("heartbeat_stale_seconds"),
        key="android.heartbeat_stale_seconds",
        default=30.0,
    )
    if stale_seconds <= healthy_seconds:
        raise ConfigurationError(
            "Configuration value 'android.heartbeat_stale_seconds' must be greater "
            "than 'android.heartbeat_healthy_seconds'"
        )

    logging_directory = _string(
        logging_config.get("directory"),
        key="logging.directory",
        default="logs",
    )
    capture_directory = _string(
        capture.get("directory"),
        key="capture.directory",
        default="captures",
    )
    model_directory = _string(
        models.get("directory"),
        key="models.directory",
        default="model_data",
    )
    voice_directory = _string(
        voices.get("directory"),
        key="voices.directory",
        default="voice_data",
    )
    tts_temporary_directory = _string(
        tts.get("temporary_directory"),
        key="tts.temporary_directory",
        default="runtime/tts",
    )
    lane_device = _string(
        lane_detection.get("device"),
        key="lane_detection.device",
        default="cpu",
    ).casefold()
    if lane_device != "cpu":
        raise ConfigurationError(
            "Configuration value 'lane_detection.device' currently supports only 'cpu'"
        )
    lane_overlay_opacity = _number(
        lane_detection.get("overlay_opacity"),
        key="lane_detection.overlay_opacity",
        default=0.45,
        minimum=0.0,
    )
    if lane_overlay_opacity > 1.0:
        raise ConfigurationError(
            "Configuration value 'lane_detection.overlay_opacity' must be <= 1"
        )

    return Settings(
        project_root=project_root,
        server=ServerSettings(
            host=_string(server.get("host"), key="server.host", default="0.0.0.0"),
            port=_integer(server.get("port"), key="server.port", default=8765),
        ),
        protocol=ProtocolSettings(
            version=_integer(
                protocol.get("version"), key="protocol.version", default=1
            )
        ),
        android=AndroidSettings(
            heartbeat_healthy_seconds=healthy_seconds,
            heartbeat_stale_seconds=stale_seconds,
        ),
        debug=DebugSettings(
            memory_event_limit=_integer(
                debug.get("memory_event_limit"),
                key="debug.memory_event_limit",
                default=1000,
            )
        ),
        logging=LoggingSettings(
            directory=_resolve_directory(logging_directory, project_root=project_root),
            max_file_mb=_integer(
                logging_config.get("max_file_mb"),
                key="logging.max_file_mb",
                default=10,
            ),
            backup_count=_integer(
                logging_config.get("backup_count"),
                key="logging.backup_count",
                default=5,
                minimum=0,
            ),
        ),
        capture=CaptureSettings(
            directory=_resolve_directory(capture_directory, project_root=project_root)
        ),
        commands=CommandSettings(
            ack_timeout_seconds=_number(
                commands.get("ack_timeout_seconds"),
                key="commands.ack_timeout_seconds",
                default=3.0,
                minimum=0.001,
            ),
            result_timeout_seconds=_number(
                commands.get("result_timeout_seconds"),
                key="commands.result_timeout_seconds",
                default=20.0,
                minimum=0.001,
            ),
            history_limit=_integer(
                commands.get("history_limit"),
                key="commands.history_limit",
                default=200,
            ),
        ),
        models=ModelRegistrySettings(
            directory=_resolve_directory(model_directory, project_root=project_root)
        ),
        voices=VoiceRegistrySettings(
            directory=_resolve_directory(voice_directory, project_root=project_root)
        ),
        tts=TtsSettings(
            temporary_directory=_resolve_directory(
                tts_temporary_directory, project_root=project_root
            ),
            model_id=_string(
                tts.get("model_id"),
                key="tts.model_id",
                default="qwen3_tts_1_7b",
            ),
            device=_string(tts.get("device"), key="tts.device", default="auto"),
            queue_size=_integer(
                tts.get("queue_size"), key="tts.queue_size", default=4
            ),
            history_limit=_integer(
                tts.get("history_limit"), key="tts.history_limit", default=100
            ),
            audio_ttl_seconds=_number(
                tts.get("audio_ttl_seconds"),
                key="tts.audio_ttl_seconds",
                default=300.0,
                minimum=0.001,
            ),
            max_audio_files=_integer(
                tts.get("max_audio_files"),
                key="tts.max_audio_files",
                default=50,
            ),
        ),
        lane_detection=LaneDetectionSettings(
            enabled=_boolean(
                lane_detection.get("enabled"),
                key="lane_detection.enabled",
                default=False,
            ),
            correction_enabled=_boolean(
                lane_detection.get("correction_enabled"),
                key="lane_detection.correction_enabled",
                default=False,
            ),
            model_id=_string(
                lane_detection.get("model_id"),
                key="lane_detection.model_id",
                default="shslane_tiny_v0",
            ),
            device=lane_device,
            overlay_opacity=lane_overlay_opacity,
        ),
        ollama=OllamaSettings(
            base_url=_http_base_url(
                ollama.get("base_url"),
                key="ollama.base_url",
                default="http://127.0.0.1:11434",
            ),
            request_timeout_s=_number(
                ollama.get("request_timeout_s"),
                key="ollama.request_timeout_s",
                default=60.0,
                minimum=0.001,
            ),
            keep_alive=_keep_alive(
                ollama.get("keep_alive"), key="ollama.keep_alive"
            ),
        ),
        llm=LlmSettings(
            provider=_string(
                llm.get("provider"), key="llm.provider", default="ollama"
            ).casefold(),
            model=_optional_string(llm.get("model"), key="llm.model"),
        ),
    )
