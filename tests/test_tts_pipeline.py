from __future__ import annotations

import asyncio
import json
import random
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from shsnavi_server.android.websocket import (
    AndroidConnectionChanged,
    AndroidNotConnected,
)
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
    load_settings,
)
from shsnavi_server.model_registry import ModelRegistry
from shsnavi_server.services import (
    NavigationVoiceEvent,
    Qwen3TTSService,
    QwenTtsUnavailableError,
    TtsSynthesisResult,
)
from shsnavi_server.voice import (
    OllamaPhraseGenerator,
    PhraseGenerator,
    TemporaryAudioStore,
    TtsCoordinator,
    VoiceProfileResolutionError,
    VoiceProfileResolver,
    VoiceSituationResolver,
)
from shsnavi_server.voice_registry import VoiceProfileRegistry


def add_voice(
    root: Path,
    voice_id: str,
    *,
    available: bool = True,
) -> Path:
    directory = root / voice_id
    directory.mkdir(parents=True)
    (directory / "voice.json").write_text(
        json.dumps(
            {
                "id": voice_id,
                "name": voice_id.replace("_", " ").title(),
                "reference_audio": "reference.wav",
                "reference_text": "안녕하세요. 안전하게 안내하겠습니다.",
                "language": "Korean",
                "description": "Test navigation voice",
                "metadata": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if available:
        (directory / "reference.wav").write_bytes(b"RIFF test reference")
    return directory


def add_qwen_model(root: Path) -> Path:
    directory = root / "tts" / "qwen3_tts_1_7b"
    directory.mkdir(parents=True)
    (directory / "model.json").write_text(
        json.dumps(
            {
                "id": "qwen3_tts_1_7b",
                "name": "Qwen3-TTS 1.7B",
                "type": "tts",
                "version": "1.7B",
                "runtime": "transformers",
                "entrypoint": "model.safetensors",
                "description": "Test Qwen model",
                "metadata": {},
            }
        ),
        encoding="utf-8",
    )
    (directory / "model.safetensors").write_bytes(b"test-only model marker")
    return directory


def voice_data(
    *,
    profile_id: str = "female_01",
    category: str = "turn",
    action: str = "right",
    timing: str = "near",
) -> dict[str, Any]:
    subtype: dict[str, Any] = {
        "type": action,
        "remaining_distance_m": 83,
        "node_name": "테스트 교차로",
        "direction_names": ["오른쪽"],
    }
    return {
        "voice_profile_id": profile_id,
        "category": category,
        "guidance_mode": "guidance",
        "voice_code": action,
        "voice_distance": timing,
        category: subtype,
    }


def voice_event(
    source_event_id: str,
    *,
    session_id: str = "session-a",
    profile_id: str = "female_01",
) -> NavigationVoiceEvent:
    data = voice_data(profile_id=profile_id)
    return NavigationVoiceEvent(
        id=source_event_id,
        event_at="2026-08-19T10:00:00.000Z",
        received_at="2026-08-19T10:00:00.010Z",
        latency_ms=10.0,
        android_session_id=session_id,
        data=data,
        raw_event={"id": source_event_id, "data": data},
    )


class FakeSynthesizer:
    def __init__(self, *, failures: int = 0) -> None:
        self.failures = failures
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def synthesize(self, **kwargs: Any) -> TtsSynthesisResult:
        self.calls.append(kwargs)
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("synthetic backend failure")
        return TtsSynthesisResult(
            waveform=np.zeros(240, dtype=np.float32),
            sample_rate=24000,
        )

    def status(self) -> dict[str, Any]:
        return {"state": "ready", "error": None}

    def close(self) -> None:
        self.closed = True


class RecordingAndroidSessions:
    def __init__(self, *, active_session_id: str | None = "session-a") -> None:
        self.active_session_id = active_session_id
        self.messages: list[dict[str, Any]] = []

    async def send_message(
        self,
        message: dict[str, Any],
        *,
        expected_session_id: str | None = None,
    ) -> object:
        if self.active_session_id is None:
            raise AndroidNotConnected("No active Android connection")
        if expected_session_id != self.active_session_id:
            raise AndroidConnectionChanged("Android session changed")
        self.messages.append(message)
        return object()


def build_coordinator(
    tmp_path: Path,
    *,
    synthesizer: FakeSynthesizer | None = None,
    sessions: RecordingAndroidSessions | None = None,
    queue_size: int = 4,
    phrase_generator: Any | None = None,
) -> tuple[TtsCoordinator, FakeSynthesizer, RecordingAndroidSessions]:
    voice_root = tmp_path / "voice_data"
    add_voice(voice_root, "default")
    add_voice(voice_root, "female_01")
    active_synthesizer = synthesizer or FakeSynthesizer()
    active_sessions = sessions or RecordingAndroidSessions()
    coordinator = TtsCoordinator(
        situation_resolver=VoiceSituationResolver(),
        phrase_generator=phrase_generator or PhraseGenerator(rng=random.Random(7)),
        profile_resolver=VoiceProfileResolver(
            registry=VoiceProfileRegistry(root_directory=voice_root)
        ),
        synthesizer=active_synthesizer,
        audio_store=TemporaryAudioStore(
            directory=tmp_path / "runtime" / "tts",
            ttl_seconds=60,
            max_files=5,
        ),
        android_sessions=active_sessions,  # type: ignore[arg-type]
        protocol_version=1,
        queue_size=queue_size,
        history_limit=20,
    )
    return coordinator, active_synthesizer, active_sessions


def test_voice_situation_resolution_is_deterministic_and_has_fallback() -> None:
    resolver = VoiceSituationResolver()

    resolved = resolver.resolve(voice_data())
    unknown = resolver.resolve(
        {
            "category": "future_category",
            "voice_code": "Future Action",
            "voice_distance": "none",
        }
    )

    assert resolved.situation_key == "maneuver.right.near"
    assert resolved.remaining_distance_m == 83
    assert resolved.node_name == "테스트 교차로"
    assert unknown.situation_key == "future_category.future_action.none"


def test_phrase_generator_supports_multiple_seedable_variants() -> None:
    situation = VoiceSituationResolver().resolve(voice_data())
    first = PhraseGenerator(rng=random.Random(1))
    second = PhraseGenerator(rng=random.Random(1))

    first_results = [first.generate(situation).text for _ in range(12)]
    second_results = [second.generate(situation).text for _ in range(12)]

    assert first_results == second_results
    assert len(set(first_results)) > 1
    assert all(first.generate(situation).situation_key == "maneuver.right.near" for _ in range(2))


def test_voice_profile_resolution_and_default_fallback(tmp_path: Path) -> None:
    voice_root = tmp_path / "voice_data"
    add_voice(voice_root, "default")
    add_voice(voice_root, "female_01")
    resolver = VoiceProfileResolver(
        registry=VoiceProfileRegistry(root_directory=voice_root)
    )

    selected = resolver.resolve("female_01")
    fallback = resolver.resolve("missing_profile")

    assert selected.resolved_id == "female_01"
    assert selected.fallback_used is False
    assert fallback.requested_id == "missing_profile"
    assert fallback.resolved_id == "default"
    assert fallback.fallback_used is True


def test_profile_resolution_fails_when_default_is_missing(tmp_path: Path) -> None:
    voice_root = tmp_path / "voice_data"
    add_voice(voice_root, "default", available=False)
    resolver = VoiceProfileResolver(
        registry=VoiceProfileRegistry(root_directory=voice_root)
    )

    with pytest.raises(VoiceProfileResolutionError) as error:
        resolver.resolve("missing_profile")

    assert "requested=missing_profile:not_found" in str(error.value)
    assert "default=default:missing" in str(error.value)


def test_qwen_service_lazy_success_uses_registry_model_path(tmp_path: Path) -> None:
    model_root = tmp_path / "model_data"
    model_directory = add_qwen_model(model_root)
    loaded: list[tuple[Path, str]] = []

    class FakeQwenModel:
        def generate_voice_clone(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
            assert kwargs["language"] == "Korean"
            assert kwargs["ref_text"].startswith("안녕하세요")
            return [np.zeros(120, dtype=np.float32)], 24000

    def loader(path: Path, device: str) -> FakeQwenModel:
        loaded.append((path, device))
        return FakeQwenModel()

    service = Qwen3TTSService(
        model_registry=ModelRegistry(root_directory=model_root),
        runtime_loader=loader,
    )
    assert service.status()["state"] == "not_loaded"

    result = service.synthesize(
        text="잠시 후 우회전하세요.",
        reference_audio=tmp_path / "reference.wav",
        reference_text="안녕하세요. 안전하게 안내하겠습니다.",
        language="Korean",
    )

    assert loaded == [(model_directory.resolve(), "auto")]
    assert result.sample_rate == 24000
    assert service.status()["state"] == "ready"


def test_qwen_load_failure_is_reported_without_constructor_side_effect(
    tmp_path: Path,
) -> None:
    model_root = tmp_path / "model_data"
    add_qwen_model(model_root)
    load_calls = 0

    def failing_loader(path: Path, device: str) -> object:
        nonlocal load_calls
        load_calls += 1
        raise ImportError("qwen_tts is unavailable")

    service = Qwen3TTSService(
        model_registry=ModelRegistry(root_directory=model_root),
        runtime_loader=failing_loader,
    )
    assert load_calls == 0

    with pytest.raises(QwenTtsUnavailableError):
        service.synthesize(
            text="테스트",
            reference_audio=tmp_path / "reference.wav",
            reference_text="테스트",
            language="Korean",
        )

    assert load_calls == 1
    assert service.status()["state"] == "error"
    assert "qwen_tts is unavailable" in (service.status()["error"] or "")


def test_temporary_audio_store_writes_wav_and_expires(tmp_path: Path) -> None:
    now = [1000.0]
    store = TemporaryAudioStore(
        directory=tmp_path / "runtime" / "tts",
        ttl_seconds=5,
        max_files=2,
        clock=lambda: now[0],
    )
    store.prepare()

    artifact = store.save_wav(np.zeros(100, dtype=np.float32), 16000)

    assert store.get(artifact.audio_id) == artifact
    with wave.open(str(artifact.path), "rb") as audio:
        assert audio.getframerate() == 16000
        assert audio.getnchannels() == 1
    now[0] += 6
    assert store.get(artifact.audio_id) is None
    assert not artifact.path.exists()


def test_bounded_queue_drops_oldest_and_rejects_duplicate(tmp_path: Path) -> None:
    async def scenario() -> None:
        coordinator, _, _ = build_coordinator(tmp_path, queue_size=1)
        first = voice_event("voice-1")
        assert await coordinator.submit(first) is True
        assert await coordinator.submit(first) is False
        assert await coordinator.submit(voice_event("voice-2")) is True

        jobs = await coordinator.recent(limit=10)
        by_source = {job["source_event_id"]: job for job in jobs}
        assert by_source["voice-1"]["status"] == "dropped"
        assert by_source["voice-2"]["status"] == "queued"
        await coordinator.close()

    asyncio.run(scenario())


def test_worker_survives_backend_failure_and_sends_next_result(tmp_path: Path) -> None:
    async def scenario() -> None:
        synth = FakeSynthesizer(failures=1)
        coordinator, _, sessions = build_coordinator(tmp_path, synthesizer=synth)
        await coordinator.start()
        await coordinator.submit(voice_event("voice-fails"))
        await coordinator.submit(voice_event("voice-succeeds"))

        for _ in range(100):
            jobs = await coordinator.recent(limit=10)
            if any(job["source_event_id"] == "voice-succeeds" and job["status"] == "completed" for job in jobs):
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("second TTS job did not complete")

        by_source = {job["source_event_id"]: job for job in jobs}
        assert by_source["voice-fails"]["status"] == "failed"
        assert by_source["voice-fails"]["audio_id"] is None
        assert by_source["voice-fails"]["audio_status"] is None
        assert by_source["voice-succeeds"]["status"] == "completed"
        assert len(sessions.messages) == 1
        await coordinator.close()

    asyncio.run(scenario())


def test_coordinator_records_ollama_phrase_observability(tmp_path: Path) -> None:
    class FakeOllama:
        def is_model_installed(self, model: str) -> bool:
            return True

        def generate(self, *, model: str, system: str, prompt: str) -> str:
            assert "remaining_distance_m: 83" in prompt
            return "곧 오른쪽으로 진행하세요."

    async def scenario() -> None:
        phrases = OllamaPhraseGenerator(
            ollama=FakeOllama(),
            fallback=PhraseGenerator(chooser=lambda variants: variants[0]),
            provider="ollama",
            model="qwen-local",
        )
        coordinator, _, sessions = build_coordinator(
            tmp_path, phrase_generator=phrases
        )
        await coordinator.start()
        await coordinator.submit(voice_event("voice-ollama"))
        for _ in range(100):
            if sessions.messages:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("Ollama phrase TTS result was not delivered")

        payload = sessions.messages[0]["data"]
        assert payload["phrase_source"] == "ollama"
        assert payload["llm_model"] == "qwen-local"
        assert payload["llm_generation_ms"] is not None
        assert payload["llm_error"] is None
        jobs = await coordinator.recent(limit=1)
        assert jobs[0]["phrase_source"] == "ollama"
        assert jobs[0]["text"] == "곧 오른쪽으로 진행하세요."
        await coordinator.close()

    asyncio.run(scenario())


def test_worker_lifecycle_starts_and_closes_cleanly(tmp_path: Path) -> None:
    async def scenario() -> None:
        coordinator, synth, _ = build_coordinator(tmp_path)
        assert (await coordinator.status())["worker_running"] is False
        await coordinator.start()
        assert (await coordinator.status())["worker_running"] is True
        await coordinator.close()
        assert (await coordinator.status())["worker_running"] is False
        assert synth.closed is True

    asyncio.run(scenario())


def test_coordinator_reports_default_profile_fallback_in_payload(tmp_path: Path) -> None:
    async def scenario() -> None:
        coordinator, _, sessions = build_coordinator(tmp_path)
        await coordinator.start()
        await coordinator.submit(
            voice_event("voice-fallback", profile_id="missing_profile")
        )
        for _ in range(100):
            if sessions.messages:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("fallback TTS result was not delivered")

        payload = sessions.messages[0]["data"]
        assert payload["requested_voice_profile_id"] == "missing_profile"
        assert payload["resolved_voice_profile_id"] == "default"
        assert payload["fallback_used"] is True
        await coordinator.close()

    asyncio.run(scenario())


def test_android_disconnect_marks_delivery_failed_without_replay(tmp_path: Path) -> None:
    async def scenario() -> None:
        sessions = RecordingAndroidSessions(active_session_id=None)
        coordinator, _, _ = build_coordinator(tmp_path, sessions=sessions)
        await coordinator.start()
        await coordinator.submit(voice_event("voice-disconnected"))

        for _ in range(100):
            jobs = await coordinator.recent(limit=10)
            if jobs and jobs[0]["status"] == "delivery_failed":
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("delivery failure was not recorded")

        sessions.active_session_id = "new-session"
        await asyncio.sleep(0.02)
        assert sessions.messages == []
        assert jobs[0]["audio_id"] is None
        await coordinator.close()

    asyncio.run(scenario())


def app_settings(tmp_path: Path, voice_root: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        server=ServerSettings(host="127.0.0.1", port=8765),
        protocol=ProtocolSettings(version=1),
        android=AndroidSettings(),
        debug=DebugSettings(memory_event_limit=100),
        logging=LoggingSettings(directory=tmp_path / "logs"),
        capture=CaptureSettings(directory=tmp_path / "captures"),
        models=ModelRegistrySettings(directory=tmp_path / "model_data"),
        voices=VoiceRegistrySettings(directory=voice_root),
        tts=TtsSettings(
            temporary_directory=tmp_path / "runtime" / "tts",
            queue_size=2,
            history_limit=20,
            audio_ttl_seconds=60,
            max_audio_files=5,
        ),
    )


def test_tts_configuration_resolves_relative_temporary_directory(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "server.yaml"
    config_path.write_text(
        "tts:\n"
        "  temporary_directory: artifacts/tts\n"
        "  queue_size: 3\n"
        "  audio_ttl_seconds: 45\n",
        encoding="utf-8",
    )

    settings = load_settings(config_path)

    assert settings.tts is not None
    assert settings.tts.temporary_directory == (tmp_path / "artifacts" / "tts").resolve()
    assert settings.tts.queue_size == 3
    assert settings.tts.audio_ttl_seconds == 45.0


def protocol_voice_event(source_event_id: str) -> dict[str, Any]:
    return {
        "version": 1,
        "id": source_event_id,
        "type": "navigation.voice_guide",
        "timestamp": "2026-08-19T10:00:00.000Z",
        "source": "android",
        "data": voice_data(),
    }


def test_websocket_voice_accept_generates_audio_ready_and_http_wav(
    tmp_path: Path,
) -> None:
    voice_root = tmp_path / "voice_data"
    add_voice(voice_root, "default")
    add_voice(voice_root, "female_01")
    synth = FakeSynthesizer()

    with TestClient(
        create_app(app_settings(tmp_path, voice_root), tts_synthesizer=synth)
    ) as client:
        with client.websocket_connect("/ws/android") as android:
            hello = android.receive_json()
            assert hello["type"] == "server.hello"
            android.send_json(protocol_voice_event("voice-correlation-1"))
            ready = android.receive_json()

            assert ready["type"] == "tts.audio_ready"
            assert ready["data"]["source_event_id"] == "voice-correlation-1"
            assert ready["data"]["situation_key"] == "maneuver.right.near"
            assert ready["data"]["voice_profile_id"] == "female_01"
            assert ready["data"]["format"] == "wav"
            assert ready["data"]["audio_id"].startswith("audio-")

            audio = client.get(f"/api/tts/audio/{ready['data']['audio_id']}")
            assert audio.status_code == 200
            assert audio.headers["content-type"].startswith("audio/wav")
            assert audio.content.startswith(b"RIFF")

        jobs = client.get("/api/tts/jobs").json()["jobs"]
        assert jobs[0]["source_event_id"] == "voice-correlation-1"
        assert jobs[0]["status"] == "completed"
        assert jobs[0]["audio_id"] == ready["data"]["audio_id"]
        assert jobs[0]["audio_status"] == "available"
        assert jobs[0]["tts_runtime"]["state"] == "ready"

        missing = client.get("/api/tts/audio/not-here")
        assert missing.status_code == 404
        assert missing.json()["detail"]["code"] == "TTS_AUDIO_NOT_FOUND"


def test_completed_job_reports_expired_temporary_audio_without_regeneration(
    tmp_path: Path,
) -> None:
    voice_root = tmp_path / "voice_data"
    add_voice(voice_root, "default")
    add_voice(voice_root, "female_01")
    now = [1000.0]
    audio_store = TemporaryAudioStore(
        directory=tmp_path / "runtime" / "tts-expiring",
        ttl_seconds=5,
        max_files=5,
        clock=lambda: now[0],
    )

    with TestClient(
        create_app(
            app_settings(tmp_path, voice_root),
            tts_synthesizer=FakeSynthesizer(),
            tts_audio_store=audio_store,
        )
    ) as client:
        with client.websocket_connect("/ws/android") as android:
            android.receive_json()
            android.send_json(protocol_voice_event("voice-expiring-audio"))
            ready = android.receive_json()

        audio_id = ready["data"]["audio_id"]
        assert client.get("/api/tts/jobs").json()["jobs"][0]["audio_status"] == "available"
        now[0] += 6
        expired_job = client.get("/api/tts/jobs").json()["jobs"][0]
        assert expired_job["status"] == "completed"
        assert expired_job["audio_id"] == audio_id
        assert expired_job["audio_status"] == "expired"
        expired = client.get(f"/api/tts/audio/{audio_id}")
        assert expired.status_code == 404
        assert expired.json()["detail"]["code"] == "TTS_AUDIO_NOT_FOUND"


def test_debug_console_exposes_tts_observability(tmp_path: Path) -> None:
    voice_root = tmp_path / "voice_data"
    add_voice(voice_root, "default")
    with TestClient(
        create_app(
            app_settings(tmp_path, voice_root),
            tts_synthesizer=FakeSynthesizer(),
        )
    ) as client:
        page = client.get("/debug")
        script = client.get("/static/debug.js")

    assert "TTS PIPELINE" in page.text
    assert "/api/tts/jobs" in script.text
    assert 'packet.event === "tts_job"' in script.text
    assert "job.phrase_source" in script.text
    assert "job.llm_generation_ms" in script.text
    assert 'job.status === "completed" && job.audio_id' in script.text
    assert 'document.createElement("audio")' in script.text
    assert 'audio.preload = "none"' in script.text
    assert 'open.textContent = "Open WAV"' in script.text
    assert 'download.textContent = "Download"' in script.text
    assert "/api/tts/audio/${encodeURIComponent(job.audio_id)}" in script.text
    assert "card.dataset.signature" in script.text
