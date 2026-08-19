from __future__ import annotations

import random
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from .situation import VoiceSituation


@dataclass(frozen=True, slots=True)
class PhraseResult:
    text: str
    situation_key: str
    phrase_source: str = "template"
    llm_model: str | None = None
    llm_generation_ms: float | None = None
    llm_error: str | None = None


_VARIANTS: dict[str, tuple[str, ...]] = {
    "maneuver.right.near": (
        "잠시 후 우회전하세요.",
        "곧 오른쪽으로 진행하세요.",
        "앞에서 우회전하시면 됩니다.",
    ),
    "maneuver.right.at_pos": (
        "지금 우회전하세요.",
        "여기에서 오른쪽으로 진행하세요.",
    ),
    "maneuver.right.far": (
        "잠시 뒤 우회전할 예정입니다.",
        "앞쪽에서 오른쪽으로 진행합니다.",
    ),
    "maneuver.left.near": (
        "잠시 후 좌회전하세요.",
        "곧 왼쪽으로 진행하세요.",
        "앞에서 좌회전하시면 됩니다.",
    ),
    "maneuver.left.at_pos": (
        "지금 좌회전하세요.",
        "여기에서 왼쪽으로 진행하세요.",
    ),
    "maneuver.left.far": (
        "잠시 뒤 좌회전할 예정입니다.",
        "앞쪽에서 왼쪽으로 진행합니다.",
    ),
    "maneuver.straight.near": (
        "잠시 후 직진하세요.",
        "계속 앞으로 진행하세요.",
    ),
    "maneuver.uturn.near": (
        "잠시 후 유턴하세요.",
        "앞에서 유턴하시면 됩니다.",
    ),
    "safety.hump.near": (
        "앞에 과속 방지턱이 있습니다.",
        "과속 방지턱에 주의하세요.",
    ),
    "safety.camera.far": (
        "전방에 단속 카메라가 있습니다.",
        "앞쪽 단속 구간에 주의하세요.",
    ),
}

_ACTION_FALLBACKS: dict[tuple[str, str], tuple[str, ...]] = {
    ("maneuver", "right"): ("오른쪽으로 진행하세요.", "우회전하세요."),
    ("maneuver", "left"): ("왼쪽으로 진행하세요.", "좌회전하세요."),
    ("maneuver", "straight"): ("계속 직진하세요.", "앞으로 진행하세요."),
    ("safety", "camera"): ("전방 단속 구간에 주의하세요.",),
    ("safety", "hump"): ("과속 방지턱에 주의하세요.",),
}


class PhraseGenerator:
    """Small replaceable template generator; it has no TTS/runtime dependency."""

    def __init__(
        self,
        *,
        rng: random.Random | None = None,
        chooser: Callable[[Sequence[str]], str] | None = None,
    ) -> None:
        self._rng = rng or random.Random()
        self._chooser = chooser or self._rng.choice

    def generate(self, situation: VoiceSituation) -> PhraseResult:
        variants = _VARIANTS.get(situation.situation_key)
        if variants is None:
            variants = _ACTION_FALLBACKS.get((situation.domain, situation.action))
        if variants is None:
            variants = ("안전 운전에 주의해 주세요.",)
        return PhraseResult(
            text=self._chooser(variants),
            situation_key=situation.situation_key,
        )


class OllamaPhraseService(Protocol):
    def is_model_installed(self, model: str) -> bool: ...

    def generate(self, *, model: str, system: str, prompt: str) -> str: ...


_SYSTEM_PROMPT = """당신은 차량 내비게이션 안내 문장 생성기입니다.
주어진 상황의 의미를 절대 바꾸지 말고 짧고 자연스러운 한국어 한 문장만 출력하세요.
설명, 인사, 따옴표, 마크다운을 출력하지 마세요.
입력에 없는 도로명, 장소, 거리, 목적지, 방향, 위험 정보를 만들지 마세요.
표현은 자연스럽게 바꿀 수 있지만 운전자가 해야 할 행동과 시점은 그대로 유지하세요."""

_EXPECTED_ACTION_TERMS: dict[str, tuple[str, ...]] = {
    "right": ("오른쪽", "우회전", "우측"),
    "left": ("왼쪽", "좌회전", "좌측"),
    "straight": ("직진", "앞으로"),
    "uturn": ("유턴",),
    "camera": ("카메라", "단속"),
    "speed_camera": ("카메라", "단속"),
    "hump": ("방지턱",),
}
_FORBIDDEN_ACTION_TERMS: dict[str, tuple[str, ...]] = {
    "right": ("왼쪽", "좌회전", "좌측", "유턴", "직진"),
    "left": ("오른쪽", "우회전", "우측", "유턴", "직진"),
    "straight": ("오른쪽", "우회전", "왼쪽", "좌회전", "유턴"),
    "uturn": ("오른쪽", "우회전", "왼쪽", "좌회전", "직진"),
    "camera": ("방지턱",),
    "speed_camera": ("방지턱",),
    "hump": ("카메라", "단속"),
}
_KOREAN = re.compile(r"[가-힣]")
_NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?")
_PREAMBLES = ("물론", "추천 문장", "안내 문장", "답변", "다음과 같습니다")


class InvalidGeneratedPhrase(ValueError):
    """The LLM output is not a safe, single navigation sentence."""


class OllamaPhraseGenerator:
    """Ollama-first phrase generation with the existing templates as fallback."""

    def __init__(
        self,
        *,
        ollama: OllamaPhraseService,
        fallback: PhraseGenerator,
        provider: str,
        model: str,
    ) -> None:
        self._ollama = ollama
        self._fallback = fallback
        self._provider = provider.strip().casefold()
        self._model = model.strip()

    def generate(self, situation: VoiceSituation) -> PhraseResult:
        if not self._model:
            return self._template_result(situation, source="template")

        started = time.perf_counter()
        try:
            if self._provider != "ollama":
                raise RuntimeError(f"Unsupported LLM provider: {self._provider}")
            if not self._ollama.is_model_installed(self._model):
                raise RuntimeError(
                    f"Configured Ollama model is not installed: {self._model}"
                )
            raw = self._ollama.generate(
                model=self._model,
                system=_SYSTEM_PROMPT,
                prompt=self._prompt(situation),
            )
            text = self._validate_output(raw, situation)
        except Exception as exc:
            elapsed = round((time.perf_counter() - started) * 1000, 3)
            return self._template_result(
                situation,
                source="template_fallback",
                llm_generation_ms=elapsed,
                llm_error=str(exc) or exc.__class__.__name__,
            )

        return PhraseResult(
            text=text,
            situation_key=situation.situation_key,
            phrase_source="ollama",
            llm_model=self._model,
            llm_generation_ms=round((time.perf_counter() - started) * 1000, 3),
            llm_error=None,
        )

    def _template_result(
        self,
        situation: VoiceSituation,
        *,
        source: str,
        llm_generation_ms: float | None = None,
        llm_error: str | None = None,
    ) -> PhraseResult:
        fallback = self._fallback.generate(situation)
        return PhraseResult(
            text=fallback.text,
            situation_key=fallback.situation_key,
            phrase_source=source,
            llm_model=self._model or None,
            llm_generation_ms=llm_generation_ms,
            llm_error=llm_error,
        )

    @staticmethod
    def _prompt(situation: VoiceSituation) -> str:
        lines = [
            "Situation:",
            f"- domain: {situation.domain}",
            f"- action: {situation.action}",
            f"- timing: {situation.timing}",
        ]
        if situation.remaining_distance_m is not None:
            lines.append(
                f"- remaining_distance_m: {situation.remaining_distance_m}"
            )
        if situation.node_name:
            lines.append(f"- node_name: {situation.node_name}")
        if situation.direction_names:
            lines.append(
                f"- direction_names: {', '.join(situation.direction_names)}"
            )
        for key, value in situation.context:
            lines.append(f"- {key}: {value}")
        lines.extend(
            [
                "",
                "Generate exactly one short, natural Korean navigation guidance sentence.",
                "Use only facts explicitly listed above and preserve action and timing.",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _validate_output(raw: str, situation: VoiceSituation) -> str:
        if not isinstance(raw, str):
            raise InvalidGeneratedPhrase("LLM output is not text")
        if not raw.strip():
            raise InvalidGeneratedPhrase("LLM output is empty")
        lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
        if len(lines) != 1:
            raise InvalidGeneratedPhrase("LLM output must contain exactly one line")
        text = lines[0]
        if len(text) >= 2 and text[0] in {'"', "'", "“", "‘"} and text[-1] in {
            '"',
            "'",
            "”",
            "’",
        }:
            text = text[1:-1].strip()
        if (
            len(text) > 100
            or not _KOREAN.search(text)
            or any(marker in text for marker in ("```", "**", "##"))
            or any(text.startswith(prefix) for prefix in _PREAMBLES)
            or ":" in text
        ):
            raise InvalidGeneratedPhrase("LLM output is not a short navigation sentence")

        punctuation = [index for index, char in enumerate(text) if char in ".!?。！？"]
        if len(punctuation) > 1 or (punctuation and punctuation[0] != len(text) - 1):
            raise InvalidGeneratedPhrase("LLM output must contain exactly one sentence")
        if not punctuation:
            text = f"{text}."

        action = situation.action.casefold()
        expected = _EXPECTED_ACTION_TERMS.get(action)
        if expected and not any(term in text for term in expected):
            raise InvalidGeneratedPhrase("LLM output changed or omitted the navigation action")
        if any(term in text for term in _FORBIDDEN_ACTION_TERMS.get(action, ())):
            raise InvalidGeneratedPhrase("LLM output contradicts the navigation action")

        if situation.timing in {"near", "far"} and "지금" in text:
            raise InvalidGeneratedPhrase("LLM output changed the navigation timing")
        if situation.timing == "at_pos" and any(
            term in text for term in ("잠시 후", "잠시 뒤", "곧")
        ):
            raise InvalidGeneratedPhrase("LLM output changed the navigation timing")

        numbers = _NUMBER.findall(text)
        if numbers:
            if situation.remaining_distance_m is None:
                raise InvalidGeneratedPhrase("LLM output invented a distance or number")
            if any(float(value) != float(situation.remaining_distance_m) for value in numbers):
                raise InvalidGeneratedPhrase("LLM output changed the remaining distance")
        return text
