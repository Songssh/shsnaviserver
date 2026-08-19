from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import httpx

_MODEL_REFERENCE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)*"
    r"(?::[A-Za-z0-9][A-Za-z0-9._-]*)?$"
)


class OllamaError(RuntimeError):
    """Base error for the local Ollama HTTP integration."""


class OllamaUnavailableError(OllamaError):
    """The configured Ollama daemon cannot be reached."""


class OllamaApiError(OllamaError):
    """Ollama returned an invalid or unsuccessful API response."""


def validate_model_reference(value: str) -> str:
    """Accept Ollama names/tags only, never URLs, paths, or shell input."""

    if not isinstance(value, str):
        raise ValueError("Ollama model reference must be a string")
    model = value.strip()
    if not model or len(model) > 200 or not _MODEL_REFERENCE.fullmatch(model):
        raise ValueError("Invalid Ollama model reference")
    if any(part in {".", ".."} for part in model.split(":", 1)[0].split("/")):
        raise ValueError("Invalid Ollama model reference")
    return model


def _canonical_model_name(value: str) -> str:
    normalized = value.strip().casefold()
    final_segment = normalized.rsplit("/", 1)[-1]
    return normalized if ":" in final_segment else f"{normalized}:latest"


class OllamaLlmService:
    """Small synchronous client for the local Ollama HTTP API."""

    def __init__(
        self,
        *,
        base_url: str,
        request_timeout_s: float = 60.0,
        keep_alive: str | int | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._request_timeout_s = request_timeout_s
        self._keep_alive = keep_alive
        self._transport = transport

    @property
    def base_url(self) -> str:
        return self._base_url

    def list_models(self) -> list[dict[str, Any]]:
        payload = self._request_json("GET", "/api/tags")
        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            raise OllamaApiError("Ollama /api/tags response has no model list")
        models: list[dict[str, Any]] = []
        for item in raw_models:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("model")
            if not isinstance(name, str) or not name.strip():
                continue
            models.append(
                {
                    "name": name.strip(),
                    "model": (
                        item.get("model").strip()
                        if isinstance(item.get("model"), str)
                        else name.strip()
                    ),
                    "modified_at": item.get("modified_at"),
                    "size": item.get("size"),
                    "digest": item.get("digest"),
                    "details": (
                        dict(item["details"])
                        if isinstance(item.get("details"), dict)
                        else {}
                    ),
                }
            )
        return models

    def is_model_installed(self, model: str) -> bool:
        requested = _canonical_model_name(validate_model_reference(model))
        return any(
            _canonical_model_name(str(item.get("name") or item.get("model") or ""))
            == requested
            for item in self.list_models()
        )

    def status(self, *, configured_model: str = "") -> dict[str, Any]:
        selected = configured_model.strip()
        try:
            models = self.list_models()
        except OllamaError as exc:
            return {
                "status": "unavailable",
                "online": False,
                "base_url": self._base_url,
                "configured_model": selected or None,
                "configured_model_status": (
                    "unavailable" if selected else "not_configured"
                ),
                "configured_model_installed": False,
                "models": [],
                "error": str(exc),
            }

        installed_names = {
            _canonical_model_name(str(item.get("name") or item.get("model") or ""))
            for item in models
        }
        installed = bool(selected) and _canonical_model_name(selected) in installed_names
        return {
            "status": "online",
            "online": True,
            "base_url": self._base_url,
            "configured_model": selected or None,
            "configured_model_status": (
                "installed" if installed else "missing" if selected else "not_configured"
            ),
            "configured_model_installed": installed,
            "models": models,
            "error": None,
        }

    def generate(self, *, model: str, system: str, prompt: str) -> str:
        selected = validate_model_reference(model)
        request: dict[str, Any] = {
            "model": selected,
            "system": system,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.85,
                "top_p": 0.9,
                "num_predict": 64,
            },
        }
        if self._keep_alive is not None:
            request["keep_alive"] = self._keep_alive
        payload = self._request_json("POST", "/api/generate", json=request)
        response = payload.get("response")
        if not isinstance(response, str):
            raise OllamaApiError("Ollama generation response has no text")
        return response

    def pull(
        self,
        *,
        model: str,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        selected = validate_model_reference(model)
        try:
            with self._client() as client:
                with client.stream(
                    "POST",
                    "/api/pull",
                    json={"model": selected, "stream": True},
                ) as response:
                    self._raise_for_status(response)
                    saw_response = False
                    for line in response.iter_lines():
                        if not line.strip():
                            continue
                        saw_response = True
                        try:
                            update = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise OllamaApiError(
                                "Ollama pull returned invalid streaming JSON"
                            ) from exc
                        if not isinstance(update, dict):
                            raise OllamaApiError(
                                "Ollama pull returned an invalid progress update"
                            )
                        if isinstance(update.get("error"), str):
                            raise OllamaApiError(update["error"])
                        if on_progress is not None:
                            on_progress(update)
                    if not saw_response:
                        raise OllamaApiError("Ollama pull returned no progress response")
        except httpx.RequestError as exc:
            raise OllamaUnavailableError(f"Ollama is not reachable: {exc}") from exc

    def _client(self) -> httpx.Client:
        timeout = httpx.Timeout(
            self._request_timeout_s,
            connect=min(3.0, self._request_timeout_s),
        )
        return httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
            transport=self._transport,
            headers={"Accept": "application/json"},
        )

    def _request_json(
        self, method: str, path: str, *, json: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            with self._client() as client:
                response = client.request(method, path, json=json)
                self._raise_for_status(response)
        except httpx.RequestError as exc:
            raise OllamaUnavailableError(f"Ollama is not reachable: {exc}") from exc
        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaApiError("Ollama returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise OllamaApiError("Ollama returned an invalid JSON response")
        if isinstance(payload.get("error"), str):
            raise OllamaApiError(payload["error"])
        return payload

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        if response.is_success:
            return
        message = f"Ollama HTTP {response.status_code}"
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("error"), str):
            message = payload["error"]
        raise OllamaApiError(message)
