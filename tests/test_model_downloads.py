from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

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
    VoiceRegistrySettings,
)
from shsnavi_server.model_registry import (
    ModelDownloadManager,
    ModelNotDownloadableError,
    ModelRegistry,
)


def add_manifest(root: Path, model_id: str, *, downloadable: bool = True) -> Path:
    directory = root / "tts" / model_id
    directory.mkdir(parents=True)
    manifest = {
        "id": model_id,
        "name": "Download Test",
        "type": "tts",
        "version": "1.0",
        "runtime": "transformers",
        "entrypoint": "model.safetensors",
        "description": "Download fixture",
        "metadata": {"kept": True},
    }
    if downloadable:
        manifest["download"] = {
            "provider": "huggingface",
            "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        }
    (directory / "model.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


async def wait_for_job(manager: ModelDownloadManager, job_id: str) -> dict:
    for _ in range(200):
        job = await manager.get_job(job_id)
        if job["status"] in {"completed", "failed"}:
            return job
        await asyncio.sleep(0.005)
    raise AssertionError("model download did not finish")


def test_manifest_download_metadata_is_parsed_without_changing_discovery(
    tmp_path: Path,
) -> None:
    root = tmp_path / "model_data"
    add_manifest(root, "downloadable")

    model = ModelRegistry(root_directory=root).get_model("downloadable")

    assert model.status == "missing"
    assert model.download is not None
    assert model.download.provider == "huggingface"
    assert model.download.repo_id == "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def test_staged_download_failure_stays_missing_and_retry_installs_snapshot(
    tmp_path: Path,
) -> None:
    root = tmp_path / "model_data"
    target = add_manifest(root, "downloadable")
    manifest_before = (target / "model.json").read_bytes()
    attempts = 0

    def fake_snapshot_download(**kwargs: object) -> str:
        nonlocal attempts
        attempts += 1
        local_dir = Path(str(kwargs["local_dir"]))
        local_dir.mkdir(parents=True)
        (local_dir / "config.json").write_text("{}", encoding="utf-8")
        if attempts > 1:
            (local_dir / "model.safetensors").write_bytes(b"fake model")
        return str(local_dir)

    async def scenario() -> None:
        registry = ModelRegistry(root_directory=root)
        manager = ModelDownloadManager(
            registry=registry,
            staging_directory=tmp_path / "runtime" / "model_downloads",
            snapshot_downloader=fake_snapshot_download,
        )
        await manager.start()
        first = await manager.start_download("downloadable")
        failed = await wait_for_job(manager, first["job_id"])
        assert failed["status"] == "failed"
        assert failed["progress"] is None
        assert "missing required entrypoint" in failed["error"]
        assert registry.get_model("downloadable").status == "missing"
        assert (target / "model.json").read_bytes() == manifest_before
        assert not (target / "config.json").exists()

        retry = await manager.start_download("downloadable")
        completed = await wait_for_job(manager, retry["job_id"])
        assert completed["status"] == "completed"
        assert registry.get_model("downloadable").available is True
        assert (target / "config.json").is_file()
        assert (target / "model.json").read_bytes() == manifest_before
        await manager.close()

    asyncio.run(scenario())


def test_non_downloadable_manifest_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "model_data"
    add_manifest(root, "local_only", downloadable=False)

    async def scenario() -> None:
        manager = ModelDownloadManager(
            registry=ModelRegistry(root_directory=root),
            staging_directory=tmp_path / "staging",
        )
        await manager.start()
        with pytest.raises(ModelNotDownloadableError):
            await manager.start_download("local_only")
        await manager.close()

    asyncio.run(scenario())


def settings(tmp_path: Path, model_root: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        server=ServerSettings(host="127.0.0.1", port=8765),
        protocol=ProtocolSettings(version=1),
        android=AndroidSettings(),
        debug=DebugSettings(memory_event_limit=100),
        logging=LoggingSettings(directory=tmp_path / "logs"),
        capture=CaptureSettings(directory=tmp_path / "captures"),
        models=ModelRegistrySettings(directory=model_root),
        voices=VoiceRegistrySettings(directory=tmp_path / "voices"),
    )


def test_download_api_and_models_ui_expose_background_lifecycle(tmp_path: Path) -> None:
    root = tmp_path / "model_data"
    add_manifest(root, "downloadable")
    add_manifest(root, "local_only", downloadable=False)

    def fake_snapshot_download(**kwargs: object) -> str:
        local_dir = Path(str(kwargs["local_dir"]))
        local_dir.mkdir(parents=True)
        (local_dir / "model.safetensors").write_bytes(b"fake")
        return str(local_dir)

    with TestClient(
        create_app(
            settings(tmp_path, root),
            model_snapshot_downloader=fake_snapshot_download,
        )
    ) as client:
        models = client.get("/api/models").json()["models"]
        by_id = {model["id"]: model for model in models}
        assert by_id["downloadable"]["download"]["provider"] == "huggingface"
        assert by_id["local_only"]["download"] is None

        response = client.post("/api/models/downloadable/download")
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        for _ in range(200):
            job = client.get(f"/api/models/downloads/{job_id}").json()
            if job["status"] == "completed":
                break
            time.sleep(0.005)
        else:
            raise AssertionError("API download did not complete")
        assert client.get("/api/models/downloadable").json()["available"] is True

        refused = client.post("/api/models/local_only/download")
        assert refused.status_code == 409
        assert refused.json()["detail"]["code"] == "MODEL_NOT_DOWNLOADABLE"

        page = client.get("/models").text
        script = client.get("/static/models.js").text
        assert "LLM / OLLAMA" in page
        assert "Pull Model" in page
        assert "Download Model" in script
        assert "/api/models/${encodeURIComponent(modelId)}/download" in script
