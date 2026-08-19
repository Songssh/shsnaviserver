from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from shsnavi_server.app import create_app
from shsnavi_server.config import (
    AndroidSettings,
    CaptureSettings,
    DebugSettings,
    LoggingSettings,
    ModelRegistrySettings,
    ProtocolSettings,
    ServerSettings,
    Settings,
    TtsSettings,
    VoiceRegistrySettings,
)
from shsnavi_server.model_registry import ModelRegistry
from shsnavi_server.services import Qwen3TTSService, QwenTtsError, TtsSynthesisResult
from shsnavi_server.services.navigation_voice import NavigationVoiceEvent
from shsnavi_server.voice import (
    PhraseGenerator,
    TemporaryAudioStore,
    TtsCoordinator,
    TtsRuntimeSettings,
    TtsRuntimeSettingsManager,
    TtsRuntimeSettingsStore,
    TtsSettingsModelUnavailableError,
    TtsTestBusyError,
    TtsTestService,
    VoiceCloneMode,
    VoiceProfileResolver,
    VoiceSituationResolver,
)
from shsnavi_server.voice_registry import VoiceProfileRegistry


MODEL_IDS = ("qwen3_tts_0_6b", "qwen3_tts_1_7b")


def add_model(root: Path, model_id: str, *, available: bool = True) -> Path:
    directory = root / "tts" / model_id
    directory.mkdir(parents=True)
    version = "0.6B" if model_id.endswith("0_6b") else "1.7B"
    (directory / "model.json").write_text(
        json.dumps(
            {
                "id": model_id,
                "name": f"Qwen3-TTS {version} Base",
                "type": "tts",
                "version": version,
                "runtime": "transformers",
                "entrypoint": "model.safetensors",
                "description": "Test selectable Qwen model",
                "download": {
                    "provider": "huggingface",
                    "repo_id": f"Qwen/Qwen3-TTS-12Hz-{version}-Base",
                },
            }
        ),
        encoding="utf-8",
    )
    if available:
        (directory / "model.safetensors").write_bytes(b"test model")
    return directory


def add_voice(root: Path, *, reference_text: str | None = "참조 문장입니다.") -> Path:
    directory = root / "default"
    directory.mkdir(parents=True)
    manifest: dict[str, Any] = {
        "id": "default",
        "name": "Default",
        "reference_audio": "reference.wav",
        "language": "Korean",
        "description": "Test voice",
    }
    if reference_text is not None:
        manifest["reference_text"] = reference_text
    (directory / "voice.json").write_text(
        json.dumps(manifest, ensure_ascii=False),
        encoding="utf-8",
    )
    (directory / "reference.wav").write_bytes(b"RIFF test reference")
    return directory


def app_settings(tmp_path: Path, model_root: Path, voice_root: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        server=ServerSettings(host="127.0.0.1", port=8765),
        protocol=ProtocolSettings(version=1),
        android=AndroidSettings(),
        debug=DebugSettings(memory_event_limit=100),
        logging=LoggingSettings(directory=tmp_path / "logs"),
        capture=CaptureSettings(directory=tmp_path / "captures"),
        models=ModelRegistrySettings(directory=model_root),
        voices=VoiceRegistrySettings(directory=voice_root),
        tts=TtsSettings(
            temporary_directory=tmp_path / "runtime" / "tts",
            model_id="qwen3_tts_1_7b",
            queue_size=2,
            history_limit=20,
            audio_ttl_seconds=60,
            max_audio_files=5,
        ),
    )


class RecordingQwenModel:
    def __init__(self, model_id: str, calls: list[dict[str, Any]]) -> None:
        self.model_id = model_id
        self.calls = calls

    def generate_voice_clone(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
        self.calls.append({"model_id": self.model_id, **kwargs})
        return [np.zeros(240, dtype=np.float32)], 24000


def test_runtime_settings_default_persistence_restart_and_corrupt_fallback(
    tmp_path: Path,
) -> None:
    path = tmp_path / "runtime" / "tts_settings.json"
    store = TtsRuntimeSettingsStore(path=path)
    assert store.load() == TtsRuntimeSettings(
        model_id="qwen3_tts_1_7b",
        voice_clone_mode=VoiceCloneMode.AUDIO_TEXT,
    )

    selected = TtsRuntimeSettings(
        model_id="qwen3_tts_0_6b",
        voice_clone_mode=VoiceCloneMode.AUDIO_ONLY,
    )
    store.save(selected)
    assert TtsRuntimeSettingsStore(path=path).load() == selected

    path.write_text("{broken json", encoding="utf-8")
    assert TtsRuntimeSettingsStore(path=path).load().model_id == "qwen3_tts_1_7b"


def test_settings_manager_rejects_invalid_or_missing_and_skips_same_setting_reload(
    tmp_path: Path,
) -> None:
    model_root = tmp_path / "models"
    add_model(model_root, "qwen3_tts_1_7b")
    add_model(model_root, "qwen3_tts_0_6b", available=False)

    class ConfigurableSynth:
        def __init__(self) -> None:
            self.configure_calls: list[dict[str, Any]] = []

        def configure(self, **kwargs: Any) -> None:
            self.configure_calls.append(kwargs)

        def status(self) -> dict[str, Any]:
            return {"state": "not_loaded"}

    synth = ConfigurableSynth()
    store = TtsRuntimeSettingsStore(path=tmp_path / "settings.json")
    manager = TtsRuntimeSettingsManager(
        store=store,
        model_registry=ModelRegistry(root_directory=model_root),
        synthesizer=synth,
    )
    current = manager.settings
    manager.apply(current)
    assert synth.configure_calls == []

    with pytest.raises(ValueError, match="Unsupported"):
        manager.apply(TtsRuntimeSettings(model_id="not_qwen", voice_clone_mode="audio_text"))
    with pytest.raises(TtsSettingsModelUnavailableError, match="missing"):
        manager.apply(
            TtsRuntimeSettings(
                model_id="qwen3_tts_0_6b",
                voice_clone_mode="audio_only",
            )
        )


def test_qwen_clone_modes_share_loaded_weights_and_validate_reference_text(
    tmp_path: Path,
) -> None:
    model_root = tmp_path / "models"
    add_model(model_root, "qwen3_tts_1_7b")
    loads: list[str] = []
    calls: list[dict[str, Any]] = []

    def loader(path: Path, _device: str) -> RecordingQwenModel:
        loads.append(path.name)
        return RecordingQwenModel(path.name, calls)

    service = Qwen3TTSService(
        model_registry=ModelRegistry(root_directory=model_root),
        runtime_loader=loader,
    )
    first = service.synthesize(
        text="첫 문장",
        reference_audio=tmp_path / "reference.wav",
        reference_text="참조 문장",
        language="Korean",
    )
    assert calls[-1]["ref_text"] == "참조 문장"
    assert calls[-1]["x_vector_only_mode"] is False
    assert first.runtime is not None
    assert first.runtime["voice_clone_mode"] == "audio_text"

    service.configure(model_id="qwen3_tts_1_7b", voice_clone_mode="audio_only")
    second = service.synthesize(
        text="둘째 문장",
        reference_audio=tmp_path / "reference.wav",
        reference_text="무시할 문장",
        language="Korean",
    )
    assert calls[-1]["ref_text"] is None
    assert calls[-1]["x_vector_only_mode"] is True
    assert second.runtime is not None
    assert second.runtime["voice_clone_mode"] == "audio_only"
    assert loads == ["qwen3_tts_1_7b"]

    service.configure(model_id="qwen3_tts_1_7b", voice_clone_mode="audio_text")
    with pytest.raises(QwenTtsError, match="Reference text is required"):
        service.synthesize(
            text="실패",
            reference_audio=tmp_path / "reference.wav",
            reference_text="",
            language="Korean",
        )


def test_qwen_model_switch_is_lazy_and_same_model_does_not_reload(tmp_path: Path) -> None:
    model_root = tmp_path / "models"
    for model_id in MODEL_IDS:
        add_model(model_root, model_id)
    loads: list[str] = []
    calls: list[dict[str, Any]] = []

    def loader(path: Path, _device: str) -> RecordingQwenModel:
        loads.append(path.name)
        return RecordingQwenModel(path.name, calls)

    service = Qwen3TTSService(
        model_registry=ModelRegistry(root_directory=model_root),
        runtime_loader=loader,
    )
    kwargs = {
        "text": "테스트",
        "reference_audio": tmp_path / "reference.wav",
        "reference_text": "참조",
        "language": "Korean",
    }
    service.synthesize(**kwargs)
    assert service.status()["loaded_model_id"] == "qwen3_tts_1_7b"

    service.configure(model_id="qwen3_tts_0_6b", voice_clone_mode="audio_text")
    switched = service.status()
    assert switched["selected_model_id"] == "qwen3_tts_0_6b"
    assert switched["loaded_model_id"] is None
    assert switched["state"] == "not_loaded"
    service.synthesize(**kwargs)
    assert loads == ["qwen3_tts_1_7b", "qwen3_tts_0_6b"]

    service.configure(model_id="qwen3_tts_0_6b", voice_clone_mode="audio_text")
    service.synthesize(**kwargs)
    assert loads == ["qwen3_tts_1_7b", "qwen3_tts_0_6b"]

    service.configure(model_id="qwen3_tts_1_7b", voice_clone_mode="audio_text")
    assert service.status()["loaded_model_id"] is None
    service.synthesize(**kwargs)
    assert loads == [
        "qwen3_tts_1_7b",
        "qwen3_tts_0_6b",
        "qwen3_tts_1_7b",
    ]


def test_inflight_inference_keeps_snapshot_and_next_job_uses_new_model(
    tmp_path: Path,
) -> None:
    model_root = tmp_path / "models"
    for model_id in MODEL_IDS:
        add_model(model_root, model_id)
    entered = threading.Event()
    release = threading.Event()
    calls: list[dict[str, Any]] = []

    class BlockingModel(RecordingQwenModel):
        def generate_voice_clone(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
            entered.set()
            assert release.wait(timeout=2)
            return super().generate_voice_clone(**kwargs)

    def loader(path: Path, _device: str) -> RecordingQwenModel:
        if path.name == "qwen3_tts_1_7b":
            return BlockingModel(path.name, calls)
        return RecordingQwenModel(path.name, calls)

    service = Qwen3TTSService(
        model_registry=ModelRegistry(root_directory=model_root),
        runtime_loader=loader,
    )
    result: list[TtsSynthesisResult] = []
    thread = threading.Thread(
        target=lambda: result.append(
            service.synthesize(
                text="진행 중",
                reference_audio=tmp_path / "reference.wav",
                reference_text="참조",
                language="Korean",
            )
        )
    )
    thread.start()
    assert entered.wait(timeout=2)
    service.configure(model_id="qwen3_tts_0_6b", voice_clone_mode="audio_only")
    during = service.status()
    assert during["selected_model_id"] == "qwen3_tts_0_6b"
    assert during["loaded_model_id"] == "qwen3_tts_1_7b"
    assert during["switch_pending"] is True
    release.set()
    thread.join(timeout=2)

    assert result[0].runtime is not None
    assert result[0].runtime["model_id"] == "qwen3_tts_1_7b"
    assert result[0].runtime["voice_clone_mode"] == "audio_text"
    assert service.status()["state"] == "not_loaded"
    service.synthesize(
        text="다음 작업",
        reference_audio=tmp_path / "reference.wav",
        reference_text="",
        language="Korean",
    )
    assert calls[-1]["model_id"] == "qwen3_tts_0_6b"
    assert calls[-1]["x_vector_only_mode"] is True


def test_missing_reference_text_profile_is_available_for_audio_only(tmp_path: Path) -> None:
    voice_root = tmp_path / "voices"
    add_voice(voice_root, reference_text=None)
    voice = VoiceProfileRegistry(root_directory=voice_root).get_voice("default")
    assert voice.available is True
    assert voice.reference_text == ""


def test_navigation_job_snapshots_model_mode_and_missing_text_failure(
    tmp_path: Path,
) -> None:
    model_root = tmp_path / "models"
    voice_root = tmp_path / "voices"
    add_model(model_root, "qwen3_tts_0_6b")
    add_voice(voice_root, reference_text=None)
    calls: list[dict[str, Any]] = []
    synthesizer = Qwen3TTSService(
        model_registry=ModelRegistry(root_directory=model_root),
        model_id="qwen3_tts_0_6b",
        voice_clone_mode="audio_only",
        runtime_loader=lambda path, _device: RecordingQwenModel(path.name, calls),
    )

    class Sessions:
        def __init__(self) -> None:
            self.messages: list[dict[str, Any]] = []

        async def send_message(
            self,
            message: dict[str, Any],
            *,
            expected_session_id: str | None = None,
        ) -> object:
            assert expected_session_id == "session-a"
            self.messages.append(message)
            return object()

    sessions = Sessions()
    coordinator = TtsCoordinator(
        situation_resolver=VoiceSituationResolver(),
        phrase_generator=PhraseGenerator(chooser=lambda variants: variants[0]),
        profile_resolver=VoiceProfileResolver(
            registry=VoiceProfileRegistry(root_directory=voice_root)
        ),
        synthesizer=synthesizer,
        audio_store=TemporaryAudioStore(directory=tmp_path / "audio"),
        android_sessions=sessions,  # type: ignore[arg-type]
        protocol_version=1,
    )

    def event(source_id: str) -> NavigationVoiceEvent:
        data = {
            "voice_profile_id": "default",
            "category": "turn",
            "voice_code": "right",
            "voice_distance": "near",
            "turn": {"type": "right", "remaining_distance_m": 50},
        }
        return NavigationVoiceEvent(
            id=source_id,
            event_at="2026-08-19T10:00:00.000Z",
            received_at="2026-08-19T10:00:00.010Z",
            latency_ms=10.0,
            android_session_id="session-a",
            data=data,
            raw_event={"id": source_id, "data": data},
        )

    async def scenario() -> None:
        await coordinator.start()
        await coordinator.submit(event("audio-only-job"))
        for _ in range(100):
            jobs = await coordinator.recent(limit=10)
            by_source = {job["source_event_id"]: job for job in jobs}
            if by_source.get("audio-only-job", {}).get("status") == "completed":
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("audio-only navigation job did not complete")
        completed = by_source["audio-only-job"]
        assert completed["tts_model_id"] == "qwen3_tts_0_6b"
        assert completed["voice_clone_mode"] == "audio_only"
        assert calls[-1]["ref_text"] is None

        synthesizer.configure(
            model_id="qwen3_tts_0_6b",
            voice_clone_mode="audio_text",
        )
        await coordinator.submit(event("audio-text-job"))
        for _ in range(100):
            jobs = await coordinator.recent(limit=10)
            by_source = {job["source_event_id"]: job for job in jobs}
            if by_source.get("audio-text-job", {}).get("status") == "failed":
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("missing-reference-text job did not fail")
        assert "Reference text is required" in by_source["audio-text-job"]["error"]
        await coordinator.close()

    asyncio.run(scenario())


def test_tts_settings_api_ui_test_audio_and_restart_persistence(tmp_path: Path) -> None:
    model_root = tmp_path / "models"
    voice_root = tmp_path / "voices"
    for model_id in MODEL_IDS:
        add_model(model_root, model_id)
    add_voice(voice_root, reference_text=None)
    calls: list[dict[str, Any]] = []

    def make_service() -> Qwen3TTSService:
        return Qwen3TTSService(
            model_registry=ModelRegistry(root_directory=model_root),
            runtime_loader=lambda path, _device: RecordingQwenModel(path.name, calls),
        )

    settings = app_settings(tmp_path, model_root, voice_root)
    with TestClient(create_app(settings, tts_synthesizer=make_service())) as client:
        initial = client.get("/api/tts/settings")
        assert initial.status_code == 200
        assert initial.json()["model_id"] == "qwen3_tts_1_7b"
        assert initial.json()["runtime"]["state"] == "not_loaded"

        invalid_model = client.put(
            "/api/tts/settings",
            json={"model_id": "not_qwen", "voice_clone_mode": "audio_text"},
        )
        assert invalid_model.status_code == 422
        invalid_mode = client.put(
            "/api/tts/settings",
            json={"model_id": "qwen3_tts_0_6b", "voice_clone_mode": "bad"},
        )
        assert invalid_mode.status_code == 422

        applied = client.put(
            "/api/tts/settings",
            json={
                "model_id": "qwen3_tts_0_6b",
                "voice_clone_mode": "audio_only",
            },
        )
        assert applied.status_code == 200
        assert applied.json()["runtime"]["state"] == "not_loaded"

        generated = client.post(
            "/api/tts/test",
            json={"voice_profile_id": "default", "text": "안전 운전하세요."},
        )
        assert generated.status_code == 200
        result = generated.json()
        assert result["model_id"] == "qwen3_tts_0_6b"
        assert result["voice_clone_mode"] == "audio_only"
        assert result["generation_ms"] >= 0
        assert result["audio_duration_seconds"] == 0.01
        assert result["audio_id"].startswith("audio-")
        assert calls[-1]["ref_text"] is None
        assert calls[-1]["x_vector_only_mode"] is True
        audio = client.get(f"/api/tts/audio/{result['audio_id']}")
        assert audio.status_code == 200
        assert audio.content.startswith(b"RIFF")

        page = client.get("/tts/settings")
        script = client.get("/static/tts-settings.js")
        assert page.status_code == 200
        assert "QWEN3-TTS SETTINGS" in page.text
        assert "Reference Audio Only" in page.text
        assert "Generate Test" in page.text
        assert 'preload="none"' in page.text
        assert "/api/tts/test" in script.text
        assert "/api/tts/audio/${encodeURIComponent(result.audio_id)}" in script.text

    with TestClient(create_app(settings, tts_synthesizer=make_service())) as restarted:
        restored = restarted.get("/api/tts/settings").json()
        assert restored["model_id"] == "qwen3_tts_0_6b"
        assert restored["voice_clone_mode"] == "audio_only"


def test_missing_model_api_rejected_and_test_failure_does_not_stop_server(
    tmp_path: Path,
) -> None:
    model_root = tmp_path / "models"
    voice_root = tmp_path / "voices"
    add_model(model_root, "qwen3_tts_1_7b")
    add_model(model_root, "qwen3_tts_0_6b", available=False)
    add_voice(voice_root)

    class FailingSynth:
        def configure(self, **_kwargs: Any) -> None:
            pass

        def status(self) -> dict[str, Any]:
            return {
                "state": "error",
                "selected_model_id": "qwen3_tts_1_7b",
                "loaded_model_id": None,
                "voice_clone_mode": "audio_text",
            }

        def synthesize(self, **_kwargs: Any) -> TtsSynthesisResult:
            raise RuntimeError("synthetic CUDA failure")

        def close(self) -> None:
            pass

    with TestClient(
        create_app(app_settings(tmp_path, model_root, voice_root), tts_synthesizer=FailingSynth())
    ) as client:
        missing = client.put(
            "/api/tts/settings",
            json={"model_id": "qwen3_tts_0_6b", "voice_clone_mode": "audio_only"},
        )
        assert missing.status_code == 409
        assert missing.json()["detail"]["code"] == "TTS_MODEL_UNAVAILABLE"
        failed = client.post(
            "/api/tts/test",
            json={"voice_profile_id": "default", "text": "테스트"},
        )
        assert failed.status_code == 503
        assert "synthetic CUDA failure" in failed.json()["detail"]["message"]
        assert client.get("/api/status").status_code == 200


def test_test_service_rejects_concurrent_request(tmp_path: Path) -> None:
    voice_root = tmp_path / "voices"
    add_voice(voice_root)
    entered = threading.Event()
    release = threading.Event()

    class BlockingSynth:
        def synthesize(self, **_kwargs: Any) -> TtsSynthesisResult:
            entered.set()
            assert release.wait(timeout=2)
            return TtsSynthesisResult(np.zeros(100, dtype=np.float32), 1000)

        def status(self) -> dict[str, Any]:
            return {"state": "ready"}

    store = TemporaryAudioStore(directory=tmp_path / "audio")
    store.prepare()
    service = TtsTestService(
        synthesizer=BlockingSynth(),
        voice_registry=VoiceProfileRegistry(root_directory=voice_root),
        audio_store=store,
    )

    async def scenario() -> None:
        first = asyncio.create_task(
            service.generate(text="첫 요청", voice_profile_id="default")
        )
        assert await asyncio.to_thread(entered.wait, 2)
        with pytest.raises(TtsTestBusyError):
            await service.generate(text="둘째 요청", voice_profile_id="default")
        release.set()
        assert (await first)["audio_id"].startswith("audio-")

    asyncio.run(scenario())


def test_repository_registers_official_qwen_0_6b_manifest() -> None:
    manifest = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "model_data"
            / "tts"
            / "qwen3_tts_0_6b"
            / "model.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["id"] == "qwen3_tts_0_6b"
    assert manifest["entrypoint"] == "model.safetensors"
    assert manifest["download"]["repo_id"] == "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
