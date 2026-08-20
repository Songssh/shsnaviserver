from __future__ import annotations

import json
from collections.abc import Iterator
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
    load_settings,
)
from shsnavi_server.model_registry import ModelNotFoundError, ModelRegistry


def add_manifest(
    root: Path,
    *,
    model_type: str,
    model_id: str,
    entrypoint: str = "model.pt",
    create_entrypoint: bool = True,
    overrides: dict | None = None,
) -> Path:
    model_directory = root / model_type / model_id
    model_directory.mkdir(parents=True)
    manifest = {
        "id": model_id,
        "name": model_id.replace("_", " ").title(),
        "type": model_type,
        "version": "0.1.0",
        "runtime": "torchscript" if model_type == "lane" else "transformers",
        "entrypoint": entrypoint,
        "description": f"Test {model_type} model",
        "metadata": {"test": True},
    }
    if overrides:
        manifest.update(overrides)
    (model_directory / "model.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    if create_entrypoint and entrypoint != ".":
        entrypoint_path = model_directory / entrypoint
        entrypoint_path.parent.mkdir(parents=True, exist_ok=True)
        entrypoint_path.write_bytes(b"test fixture, not a real model")
    return model_directory


def registry_settings(project_root: Path, model_root: Path) -> Settings:
    return Settings(
        project_root=project_root,
        server=ServerSettings(host="127.0.0.1", port=8765),
        protocol=ProtocolSettings(version=1),
        android=AndroidSettings(),
        debug=DebugSettings(memory_event_limit=100),
        logging=LoggingSettings(
            directory=project_root / "logs", max_file_mb=1, backup_count=1
        ),
        capture=CaptureSettings(directory=project_root / "captures"),
        models=ModelRegistrySettings(directory=model_root),
        voices=VoiceRegistrySettings(directory=project_root / "voice_data"),
    )


def test_normal_manifest_discovery_preserves_common_metadata(tmp_path: Path) -> None:
    model_root = tmp_path / "model_data"
    model_directory = add_manifest(
        model_root,
        model_type="lane",
        model_id="shslane_tiny_v0",
        overrides={
            "name": "SHSLane Tiny v0",
            "metadata": {
                "input_width": 512,
                "input_height": 288,
                "threshold": 0.45,
            },
        },
    )

    model = ModelRegistry(root_directory=model_root).get_model("shslane_tiny_v0")

    assert model.status == "available"
    assert model.available is True
    assert model.path == str(model_directory.resolve())
    assert model.entrypoint == "model.pt"
    assert model.metadata == {
        "input_width": 512,
        "input_height": 288,
        "threshold": 0.45,
    }


def test_multiple_types_are_discovered_and_filterable(tmp_path: Path) -> None:
    model_root = tmp_path / "model_data"
    add_manifest(model_root, model_type="lane", model_id="lane_a")
    add_manifest(
        model_root,
        model_type="tts",
        model_id="qwen3_tts",
        entrypoint="config.json",
    )
    registry = ModelRegistry(root_directory=model_root)

    assert [(model.type, model.id) for model in registry.list_models()] == [
        ("lane", "lane_a"),
        ("tts", "qwen3_tts"),
    ]
    assert [model.id for model in registry.list_models(model_type="TTS")] == [
        "qwen3_tts"
    ]


def test_broken_manifests_do_not_hide_valid_models(tmp_path: Path) -> None:
    model_root = tmp_path / "model_data"
    add_manifest(model_root, model_type="lane", model_id="valid_lane")

    invalid_json = model_root / "tts" / "broken_json"
    invalid_json.mkdir(parents=True)
    (invalid_json / "model.json").write_text("{not-json", encoding="utf-8")

    missing_field = model_root / "tts" / "missing_runtime"
    missing_field.mkdir(parents=True)
    (missing_field / "model.json").write_text(
        json.dumps(
            {
                "id": "missing_runtime",
                "name": "Missing Runtime",
                "type": "tts",
                "version": "unknown",
                "entrypoint": ".",
                "description": "Manifest intentionally missing runtime",
            }
        ),
        encoding="utf-8",
    )

    records = ModelRegistry(root_directory=model_root).list_models()
    by_id = {record.id: record for record in records}

    assert by_id["valid_lane"].status == "available"
    assert by_id["broken_json"].status == "invalid"
    assert "Invalid JSON" in (by_id["broken_json"].error or "")
    assert by_id["missing_runtime"].status == "invalid"
    assert "runtime" in (by_id["missing_runtime"].error or "")
    assert len(records) == 3


def test_missing_entrypoint_is_reported_without_loading_it(tmp_path: Path) -> None:
    model_root = tmp_path / "model_data"
    add_manifest(
        model_root,
        model_type="lane",
        model_id="missing_weights",
        entrypoint="missing.pt",
        create_entrypoint=False,
    )

    model = ModelRegistry(root_directory=model_root).get_model("missing_weights")

    assert model.status == "missing"
    assert model.available is False
    assert model.error == "Entrypoint file does not exist: missing.pt"


def test_model_entrypoint_cannot_be_the_model_directory(tmp_path: Path) -> None:
    model_root = tmp_path / "model_data"
    add_manifest(
        model_root,
        model_type="tts",
        model_id="directory_entrypoint",
        entrypoint=".",
        create_entrypoint=False,
    )

    model = ModelRegistry(root_directory=model_root).get_model("directory_entrypoint")

    assert model.status == "invalid"
    assert model.available is False
    assert "representative model artifact file" in (model.error or "")


def test_unknown_model_raises_registry_error(tmp_path: Path) -> None:
    registry = ModelRegistry(root_directory=tmp_path / "not-created")

    assert registry.list_models() == []
    with pytest.raises(ModelNotFoundError):
        registry.get_model("unknown")


def test_model_directory_configuration_is_resolved_from_config(tmp_path: Path) -> None:
    config_path = tmp_path / "server.yaml"
    config_path.write_text(
        "models:\n  directory: assets/models\n", encoding="utf-8"
    )

    settings = load_settings(config_path)

    assert settings.models is not None
    assert settings.models.directory == (tmp_path / "assets" / "models").resolve()


@pytest.fixture
def model_client(tmp_path: Path) -> Iterator[TestClient]:
    model_root = tmp_path / "model_data"
    add_manifest(model_root, model_type="lane", model_id="lane_api")
    add_manifest(
        model_root,
        model_type="tts",
        model_id="tts_missing",
        entrypoint="weights",
        create_entrypoint=False,
    )
    with TestClient(create_app(registry_settings(tmp_path, model_root))) as client:
        yield client


def test_model_api_lists_filters_and_returns_individual_models(
    model_client: TestClient,
) -> None:
    response = model_client.get("/api/models")
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert {model["status"] for model in payload["models"]} == {
        "available",
        "missing",
    }

    filtered = model_client.get("/api/models?type=lane")
    assert filtered.status_code == 200
    assert [model["id"] for model in filtered.json()["models"]] == ["lane_api"]

    selected = model_client.get("/api/models/lane_api")
    assert selected.status_code == 200
    assert selected.json()["id"] == "lane_api"
    assert selected.json()["available"] is True


def test_model_api_returns_404_and_models_page_is_static(
    model_client: TestClient,
) -> None:
    missing = model_client.get("/api/models/not-here")
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "MODEL_NOT_FOUND"

    page = model_client.get("/models")
    script = model_client.get("/static/models.js")
    stylesheet = model_client.get("/static/models.css")
    assert page.status_code == 200
    assert script.status_code == 200
    assert stylesheet.status_code == 200
    assert "MODEL REGISTRY" in page.text
    assert "/api/models" in script.text
    assert "/api/perception/lane/status" in script.text
    assert "FILES AVAILABLE" in script.text
    assert "Files ready" in page.text
    assert all(
        action not in page.text
        for action in ["Download", "Upload", "Delete", "Activate", "Unload"]
    )
