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
from shsnavi_server.voice_registry import (
    VoiceProfileNotFoundError,
    VoiceProfileRegistry,
)


def add_voice_manifest(
    root: Path,
    *,
    voice_id: str,
    directory_name: str | None = None,
    reference_audio: str = "reference.wav",
    create_reference: bool = True,
    overrides: dict | None = None,
) -> Path:
    profile_directory = root / (directory_name or voice_id)
    profile_directory.mkdir(parents=True)
    manifest = {
        "id": voice_id,
        "name": voice_id.replace("_", " ").title(),
        "reference_audio": reference_audio,
        "reference_text": "안녕하세요. 안전하게 안내하겠습니다.",
        "language": "Korean",
        "description": "SHSNavi navigation voice",
        "metadata": {"test": True},
    }
    if overrides:
        manifest.update(overrides)
    (profile_directory / "voice.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    if create_reference and reference_audio != ".":
        reference_path = profile_directory / reference_audio
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        reference_path.write_bytes(b"RIFF test-only reference fixture")
    return profile_directory


def registry_settings(
    project_root: Path,
    voice_root: Path,
    model_root: Path | None = None,
) -> Settings:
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
        models=ModelRegistrySettings(
            directory=model_root or project_root / "model_data"
        ),
        voices=VoiceRegistrySettings(directory=voice_root),
    )


def test_normal_voice_profile_discovery_preserves_metadata(tmp_path: Path) -> None:
    voice_root = tmp_path / "voice_data"
    profile_directory = add_voice_manifest(
        voice_root,
        voice_id="female_01",
        overrides={
            "name": "Female 01",
            "metadata": {"language": "ko", "sample_rate": 24000},
        },
    )

    voice = VoiceProfileRegistry(root_directory=voice_root).get_voice("female_01")

    assert voice.status == "available"
    assert voice.available is True
    assert voice.path == str(profile_directory.resolve())
    assert voice.reference_audio == "reference.wav"
    assert voice.reference_text == "안녕하세요. 안전하게 안내하겠습니다."
    assert voice.language == "Korean"
    assert voice.metadata == {"language": "ko", "sample_rate": 24000}


def test_multiple_voice_profiles_are_discovered(tmp_path: Path) -> None:
    voice_root = tmp_path / "voice_data"
    for voice_id in ("default", "female_01", "male_01"):
        add_voice_manifest(voice_root, voice_id=voice_id)

    voices = VoiceProfileRegistry(root_directory=voice_root).list_voices()

    assert {voice.id for voice in voices} == {"default", "female_01", "male_01"}
    assert all(voice.status == "available" for voice in voices)


def test_invalid_profiles_do_not_hide_a_valid_profile(tmp_path: Path) -> None:
    voice_root = tmp_path / "voice_data"
    add_voice_manifest(voice_root, voice_id="valid_voice")

    invalid_json = voice_root / "broken_json"
    invalid_json.mkdir(parents=True)
    (invalid_json / "voice.json").write_text("{not-json", encoding="utf-8")

    missing_field = voice_root / "missing_audio_field"
    missing_field.mkdir(parents=True)
    (missing_field / "voice.json").write_text(
        json.dumps(
            {
                "id": "missing_audio_field",
                "name": "Missing Audio Field",
                "description": "Manifest intentionally missing reference_audio",
            }
        ),
        encoding="utf-8",
    )

    records = VoiceProfileRegistry(root_directory=voice_root).list_voices()
    by_id = {record.id: record for record in records}

    assert by_id["valid_voice"].status == "available"
    assert by_id["broken_json"].status == "invalid"
    assert "Invalid JSON" in (by_id["broken_json"].error or "")
    assert by_id["missing_audio_field"].status == "invalid"
    assert "reference_audio" in (by_id["missing_audio_field"].error or "")
    assert len(records) == 3


def test_missing_reference_audio_is_reported(tmp_path: Path) -> None:
    voice_root = tmp_path / "voice_data"
    add_voice_manifest(
        voice_root,
        voice_id="missing_reference",
        create_reference=False,
    )

    voice = VoiceProfileRegistry(root_directory=voice_root).get_voice(
        "missing_reference"
    )

    assert voice.status == "missing"
    assert voice.available is False
    assert voice.error == "Reference audio file does not exist: reference.wav"


def test_reference_audio_cannot_escape_profile_directory(tmp_path: Path) -> None:
    voice_root = tmp_path / "voice_data"
    add_voice_manifest(
        voice_root,
        voice_id="outside_reference",
        reference_audio="../shared.wav",
        create_reference=False,
    )

    voice = VoiceProfileRegistry(root_directory=voice_root).get_voice(
        "outside_reference"
    )

    assert voice.status == "invalid"
    assert "inside the voice profile directory" in (voice.error or "")


def test_duplicate_voice_ids_mark_every_duplicate_invalid(tmp_path: Path) -> None:
    voice_root = tmp_path / "voice_data"
    add_voice_manifest(
        voice_root,
        voice_id="duplicate",
        directory_name="first",
    )
    add_voice_manifest(
        voice_root,
        voice_id="duplicate",
        directory_name="second",
    )

    voices = VoiceProfileRegistry(root_directory=voice_root).list_voices()

    assert len(voices) == 2
    assert all(voice.status == "invalid" for voice in voices)
    assert all("Duplicate voice profile id" in (voice.error or "") for voice in voices)


def test_missing_voice_directory_is_an_empty_registry(tmp_path: Path) -> None:
    registry = VoiceProfileRegistry(root_directory=tmp_path / "not-created")

    assert registry.list_voices() == []
    with pytest.raises(VoiceProfileNotFoundError):
        registry.get_voice("unknown")


def test_voice_directory_configuration_is_resolved_from_config(tmp_path: Path) -> None:
    config_path = tmp_path / "server.yaml"
    config_path.write_text(
        "voices:\n  directory: assets/voices\n", encoding="utf-8"
    )

    settings = load_settings(config_path)

    assert settings.voices is not None
    assert settings.voices.directory == (tmp_path / "assets" / "voices").resolve()


@pytest.fixture
def voice_client(tmp_path: Path) -> Iterator[TestClient]:
    voice_root = tmp_path / "voice_data"
    add_voice_manifest(voice_root, voice_id="default")
    add_voice_manifest(
        voice_root,
        voice_id="missing_voice",
        create_reference=False,
    )
    with TestClient(create_app(registry_settings(tmp_path, voice_root))) as client:
        yield client


def test_voice_api_lists_and_returns_individual_profiles(
    voice_client: TestClient,
) -> None:
    response = voice_client.get("/api/voices")
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert {voice["status"] for voice in payload["voices"]} == {
        "available",
        "missing",
    }

    selected = voice_client.get("/api/voices/default")
    assert selected.status_code == 200
    assert selected.json()["id"] == "default"
    assert selected.json()["available"] is True


def test_voice_api_returns_404_and_voices_page_is_read_only(
    voice_client: TestClient,
) -> None:
    missing = voice_client.get("/api/voices/not-here")
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "VOICE_PROFILE_NOT_FOUND"

    page = voice_client.get("/voices")
    script = voice_client.get("/static/voices.js")
    assert page.status_code == 200
    assert script.status_code == 200
    assert "VOICE PROFILE REGISTRY" in page.text
    assert "/api/voices" in script.text
    assert all(
        action not in page.text
        for action in ["Upload", "Delete", "Activate", "Play audio"]
    )


def test_server_starts_when_configured_voice_directory_is_missing(
    tmp_path: Path,
) -> None:
    settings = registry_settings(tmp_path, tmp_path / "missing_voice_data")

    with TestClient(create_app(settings)) as client:
        response = client.get("/api/voices")

    assert response.status_code == 200
    assert response.json() == {"count": 0, "voices": []}
