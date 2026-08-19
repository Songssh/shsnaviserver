from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from shsnavi_server.app import create_app
from shsnavi_server.config import (
    AndroidSettings,
    CaptureSettings,
    DebugSettings,
    LlmSettings,
    LoggingSettings,
    OllamaSettings,
    ProtocolSettings,
    ServerSettings,
    Settings,
    load_settings,
)
from shsnavi_server.services import (
    OllamaLlmService,
    OllamaPullManager,
    validate_model_reference,
)
from shsnavi_server.voice import OllamaPhraseGenerator, PhraseGenerator, VoiceSituation


def test_ollama_tags_status_and_non_streaming_generation() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen-local:latest",
                            "model": "qwen-local:latest",
                            "size": 123,
                            "details": {
                                "parameter_size": "7B",
                                "quantization_level": "Q4_K_M",
                            },
                        }
                    ]
                },
            )
        if request.url.path == "/api/generate":
            payload = json.loads(request.content)
            assert payload["model"] == "qwen-local"
            assert payload["stream"] is False
            assert payload["options"]["temperature"] > 0
            assert "keep_alive" not in payload
            return httpx.Response(200, json={"response": "곧 오른쪽으로 진행하세요."})
        raise AssertionError(request.url.path)

    service = OllamaLlmService(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    )

    status = service.status(configured_model="qwen-local")
    assert status["online"] is True
    assert status["configured_model_status"] == "installed"
    assert status["models"][0]["details"]["parameter_size"] == "7B"
    assert service.is_model_installed("qwen-local") is True
    assert service.generate(model="qwen-local", system="system", prompt="prompt").startswith("곧")
    assert any(request.url.path == "/api/generate" for request in requests)


def test_ollama_offline_is_a_degraded_status() -> None:
    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    service = OllamaLlmService(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(offline),
    )

    status = service.status(configured_model="qwen-local")

    assert status["status"] == "unavailable"
    assert status["online"] is False
    assert status["models"] == []
    assert "connection refused" in status["error"]


def test_ollama_pull_parses_real_progress_only_when_totals_exist() -> None:
    updates: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/pull"
        assert json.loads(request.content) == {"model": "qwen-local:7b", "stream": True}
        return httpx.Response(
            200,
            content=(
                b'{"status":"pulling manifest"}\n'
                b'{"status":"downloading","completed":50,"total":100}\n'
                b'{"status":"verifying"}\n'
                b'{"status":"success"}\n'
            ),
            headers={"Content-Type": "application/x-ndjson"},
        )

    service = OllamaLlmService(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    )
    service.pull(model="qwen-local:7b", on_progress=updates.append)

    assert [update["status"] for update in updates] == [
        "pulling manifest",
        "downloading",
        "verifying",
        "success",
    ]


def test_pull_manager_reports_progress_and_isolates_failure() -> None:
    class FakePullService:
        def __init__(self) -> None:
            self.calls = 0

        def pull(self, *, model: str, on_progress: Any) -> None:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("daemon stopped")
            on_progress({"status": "downloading", "completed": 75, "total": 100})
            on_progress({"status": "success"})

    async def wait(manager: OllamaPullManager, job_id: str) -> dict[str, Any]:
        for _ in range(100):
            job = await manager.get_job(job_id)
            if job["status"] in {"completed", "failed"}:
                return job
            await asyncio.sleep(0.005)
        raise AssertionError("pull did not finish")

    async def scenario() -> None:
        manager = OllamaPullManager(service=FakePullService())  # type: ignore[arg-type]
        await manager.start()
        first = await manager.start_pull("qwen-local")
        assert (await wait(manager, first["job_id"]))["status"] == "failed"
        second = await manager.start_pull("qwen-local")
        completed = await wait(manager, second["job_id"])
        assert completed["status"] == "completed"
        assert completed["progress"] == 75.0
        assert completed["completed"] == 75
        assert completed["total"] == 100
        await manager.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "reference",
    ["", "https://example.com/model", "../model", "model name", "model;whoami", "C:\\model"],
)
def test_invalid_ollama_model_references_are_rejected(reference: str) -> None:
    with pytest.raises(ValueError):
        validate_model_reference(reference)


class FakePhraseOllama:
    def __init__(self, responses: list[str], *, installed: bool = True, error: Exception | None = None) -> None:
        self.responses = list(responses)
        self.installed = installed
        self.error = error
        self.prompts: list[str] = []

    def is_model_installed(self, model: str) -> bool:
        if self.error is not None:
            raise self.error
        return self.installed

    def generate(self, *, model: str, system: str, prompt: str) -> str:
        if self.error is not None:
            raise self.error
        self.prompts.append(prompt)
        return self.responses.pop(0)


def situation() -> VoiceSituation:
    return VoiceSituation(
        domain="maneuver",
        action="right",
        timing="near",
        situation_key="maneuver.right.near",
        remaining_distance_m=83,
        node_name="테스트 교차로",
        direction_names=("오른쪽",),
    )


def phrase_generator(ollama: FakePhraseOllama, *, model: str = "qwen-local") -> OllamaPhraseGenerator:
    return OllamaPhraseGenerator(
        ollama=ollama,
        fallback=PhraseGenerator(chooser=lambda variants: variants[0]),
        provider="ollama",
        model=model,
    )


def test_ollama_phrase_success_preserves_context_and_allows_variation() -> None:
    ollama = FakePhraseOllama(
        ["곧 오른쪽으로 진행하세요.", "앞에서 우회전하시면 됩니다."]
    )
    generator = phrase_generator(ollama)

    first = generator.generate(situation())
    second = generator.generate(situation())

    assert first.phrase_source == "ollama"
    assert second.phrase_source == "ollama"
    assert first.text != second.text
    assert first.llm_model == "qwen-local"
    assert first.llm_generation_ms is not None
    assert "remaining_distance_m: 83" in ollama.prompts[0]
    assert "node_name: 테스트 교차로" in ollama.prompts[0]


@pytest.mark.parametrize(
    ("ollama", "expected_error"),
    [
        (FakePhraseOllama([], installed=False), "not installed"),
        (FakePhraseOllama([], error=TimeoutError("timed out")), "timed out"),
        (FakePhraseOllama([""]), "output is empty"),
        (FakePhraseOllama(["물론입니다!\n추천 문장: 곧 우회전하세요."]), "exactly one line"),
        (FakePhraseOllama(["곧 왼쪽으로 진행하세요."]), "changed or omitted"),
        (FakePhraseOllama(["100미터 앞에서 우회전하세요."]), "changed the remaining distance"),
    ],
)
def test_invalid_or_failed_llm_generation_uses_template_fallback(
    ollama: FakePhraseOllama, expected_error: str
) -> None:
    result = phrase_generator(ollama).generate(situation())

    assert result.phrase_source == "template_fallback"
    assert result.text == "잠시 후 우회전하세요."
    assert expected_error in (result.llm_error or "")


def test_empty_llm_configuration_uses_templates_without_contacting_ollama() -> None:
    ollama = FakePhraseOllama([], error=AssertionError("must not be called"))
    result = phrase_generator(ollama, model="").generate(situation())
    assert result.phrase_source == "template"
    assert result.llm_model is None
    assert result.llm_error is None


def app_settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        server=ServerSettings(host="127.0.0.1", port=8765),
        protocol=ProtocolSettings(version=1),
        android=AndroidSettings(),
        debug=DebugSettings(memory_event_limit=100),
        logging=LoggingSettings(directory=tmp_path / "logs"),
        capture=CaptureSettings(directory=tmp_path / "captures"),
        ollama=OllamaSettings(base_url="http://127.0.0.1:11434"),
        llm=LlmSettings(provider="ollama", model="qwen-local"),
    )


def test_ollama_api_online_pull_and_offline_server_isolation(tmp_path: Path) -> None:
    def online(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen-local:latest"}]})
        if request.url.path == "/api/pull":
            return httpx.Response(
                200,
                content=b'{"status":"success"}\n',
                headers={"Content-Type": "application/x-ndjson"},
            )
        raise AssertionError(request.url.path)

    service = OllamaLlmService(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(online),
    )
    with TestClient(create_app(app_settings(tmp_path), ollama_service=service)) as client:
        status = client.get("/api/ollama/status")
        assert status.status_code == 200
        assert status.json()["configured_model_status"] == "installed"
        assert client.get("/api/ollama/models").json()["count"] == 1

        invalid = client.post(
            "/api/ollama/models/pull", json={"model": "https://bad.example/model"}
        )
        assert invalid.status_code == 422
        queued = client.post("/api/ollama/models/pull", json={"model": "qwen-next"})
        assert queued.status_code == 202
        job_id = queued.json()["job_id"]
        for _ in range(100):
            job = client.get(f"/api/ollama/pulls/{job_id}").json()
            if job["status"] == "completed":
                break
            time.sleep(0.005)
        else:
            raise AssertionError("Ollama API pull did not complete")

    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    unavailable = OllamaLlmService(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(offline),
    )
    with TestClient(create_app(app_settings(tmp_path / "offline"), ollama_service=unavailable)) as client:
        assert client.get("/api/status").status_code == 200
        degraded = client.get("/api/ollama/status")
        assert degraded.status_code == 200
        assert degraded.json()["status"] == "unavailable"


def test_ollama_and_llm_configuration_defaults_and_explicit_values(tmp_path: Path) -> None:
    defaults = load_settings(tmp_path / "missing.yaml")
    assert defaults.ollama.base_url == "http://127.0.0.1:11434"
    assert defaults.llm.model == ""

    config = tmp_path / "server.yaml"
    config.write_text(
        "ollama:\n"
        "  base_url: http://localhost:11434/\n"
        "  request_timeout_s: 12\n"
        "  keep_alive: 30s\n"
        "llm:\n"
        "  provider: ollama\n"
        "  model: qwen-local:7b\n",
        encoding="utf-8",
    )
    loaded = load_settings(config)
    assert loaded.ollama.base_url == "http://localhost:11434"
    assert loaded.ollama.request_timeout_s == 12.0
    assert loaded.ollama.keep_alive == "30s"
    assert loaded.llm.model == "qwen-local:7b"
