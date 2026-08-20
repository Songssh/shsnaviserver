from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from shsnavi_server.model_registry import ModelNotFoundError, ModelRegistry


class LaneDetectorError(RuntimeError):
    """Base error for the independently recoverable lane runtime."""


class LaneModelMissingError(LaneDetectorError):
    """The configured registry entry or one of its required files is unavailable."""


class LaneContractError(LaneDetectorError):
    """deployment.json requests an unsupported or inconsistent contract."""


class LaneRuntimeError(LaneDetectorError):
    """TorchScript loading or inference failed."""


class LaneNormalizationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["none", "mean_std"]
    mean: tuple[float, float, float] | None = None
    std: tuple[float, float, float] | None = None

    @model_validator(mode="after")
    def validate_parameters(self) -> "LaneNormalizationConfig":
        if self.type == "none":
            if self.mean is not None or self.std is not None:
                raise ValueError("normalization mean/std must be omitted for type 'none'")
            return self
        if self.mean is None or self.std is None:
            raise ValueError("normalization mean and std are required for 'mean_std'")
        values = (*self.mean, *self.std)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("normalization values must be finite")
        if any(value == 0 for value in self.std):
            raise ValueError("normalization std values must be non-zero")
        return self


class LaneDeploymentConfig(BaseModel):
    """Strict, artifact-owned contract for one supported binary segmentation model."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    runtime: Literal["torchscript"]
    input_width: int = Field(gt=0)
    input_height: int = Field(gt=0)
    input_channels: Literal[3]
    input_color: Literal["BGR", "RGB"]
    input_dtype: Literal["float32"]
    input_layout: Literal["NCHW"]
    input_range: tuple[float, float]
    normalization: LaneNormalizationConfig
    resize_mode: Literal["resize", "letterbox"]
    letterbox_color: tuple[int, int, int] | None = None
    output_type: Literal["logits", "probability"]
    activation: Literal["none", "sigmoid"]
    output_path: list[str | int]
    output_layout: Literal["NCHW", "NHWC", "NHW", "HW"]
    output_channel: int | None = Field(default=None, ge=0)
    output_width: int = Field(gt=0)
    output_height: int = Field(gt=0)
    threshold: float

    @model_validator(mode="after")
    def validate_contract(self) -> "LaneDeploymentConfig":
        low, high = self.input_range
        if not math.isfinite(low) or not math.isfinite(high) or high <= low:
            raise ValueError("input_range must contain two finite ascending values")
        if not math.isfinite(self.threshold):
            raise ValueError("threshold must be finite")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if self.output_type == "logits" and self.activation != "sigmoid":
            raise ValueError("logit output requires sigmoid activation")
        if self.output_type == "probability" and self.activation != "none":
            raise ValueError("probability output must not apply another activation")
        if self.resize_mode == "letterbox":
            if self.letterbox_color is None:
                raise ValueError("letterbox_color is required for resize_mode 'letterbox'")
            if any(value < 0 or value > 255 for value in self.letterbox_color):
                raise ValueError("letterbox_color values must be between 0 and 255")
        elif self.letterbox_color is not None:
            raise ValueError("letterbox_color must be omitted for resize_mode 'resize'")
        has_channels = self.output_layout in {"NCHW", "NHWC"}
        if has_channels and self.output_channel is None:
            raise ValueError("output_channel is required for channel-bearing output layouts")
        if not has_channels and self.output_channel is not None:
            raise ValueError("output_channel must be omitted for output_layout NHW or HW")
        return self


@dataclass(frozen=True, slots=True)
class LanePrediction:
    mask: np.ndarray
    inference_ms: float
    preprocessing_ms: float = 0.0
    postprocessing_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class _ResizeGeometry:
    original_width: int
    original_height: int
    input_width: int
    input_height: int
    content_left: int
    content_top: int
    content_width: int
    content_height: int


RuntimeLoader = Callable[[Path, str], Any]
RuntimeRunner = Callable[[Any, np.ndarray], Any]


class LaneDetector:
    """Lazy TorchScript adapter driven only by the model's deployment.json."""

    DEPLOYMENT_FILENAME = "deployment.json"

    def __init__(
        self,
        *,
        model_registry: ModelRegistry,
        model_id: str,
        device: str = "cpu",
        runtime_loader: RuntimeLoader | None = None,
        runtime_runner: RuntimeRunner | None = None,
    ) -> None:
        if device.casefold() != "cpu":
            raise ValueError("LaneDetector currently supports only the CPU device")
        self._model_registry = model_registry
        self._model_id = model_id
        self._device = "cpu"
        self._runtime_loader = runtime_loader or self._load_torchscript
        self._runtime_runner = runtime_runner or self._run_torchscript
        self._lock = threading.RLock()
        self._model: Any = None
        self._config: LaneDeploymentConfig | None = None
        self._model_name = model_id
        self._load_error: str | None = None
        self._model_load_ms: float | None = None
        self._warmup_ms: float | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def device(self) -> str:
        return self._device

    def describe(self) -> dict[str, Any]:
        """Inspect registry/config availability without importing or loading torch."""

        with self._lock:
            if self._config is not None:
                return self._description(
                    available=True,
                    config=self._config,
                    error=self._load_error,
                )
        try:
            _, config, name = self._resolve_contract()
        except LaneDetectorError as exc:
            return self._description(available=False, config=None, error=str(exc))
        with self._lock:
            self._model_name = name
        return self._description(available=True, config=config, error=self._load_error)

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            try:
                model_path, config, name = self._resolve_contract()
                load_started = time.perf_counter()
                model = self._runtime_loader(model_path, self._device)
                evaluator = getattr(model, "eval", None)
                if callable(evaluator):
                    evaluator()
                model_load_ms = (time.perf_counter() - load_started) * 1000.0

                # One contract-sized warm-up validates the declared output before the
                # camera worker starts and keeps first-use JIT setup out of FPS metrics.
                warmup_frame = np.zeros(
                    (config.input_height, config.input_width, config.input_channels),
                    dtype=np.uint8,
                )
                warmup_input, _ = self._prepare_input(warmup_frame, config)
                warmup_started = time.perf_counter()
                try:
                    warmup_output = self._runtime_runner(model, warmup_input)
                except Exception as exc:
                    raise LaneRuntimeError(f"TorchScript warm-up failed: {exc}") from exc
                selected = self._extract_output(warmup_output, config.output_path)
                self._score_map(selected, config)
                warmup_ms = (time.perf_counter() - warmup_started) * 1000.0
            except LaneModelMissingError:
                raise
            except LaneContractError:
                raise
            except LaneRuntimeError as exc:
                self._load_error = str(exc)
                raise
            except Exception as exc:
                self._load_error = f"TorchScript model load failed: {exc}"
                raise LaneRuntimeError(self._load_error) from exc
            self._model = model
            self._config = config
            self._model_name = name
            self._load_error = None
            self._model_load_ms = model_load_ms
            self._warmup_ms = warmup_ms

    def detect(self, frame_bgr: np.ndarray) -> LanePrediction:
        self.ensure_loaded()
        with self._lock:
            model = self._model
            config = self._config
        if model is None or config is None:  # pragma: no cover - defensive invariant
            raise LaneRuntimeError("Lane model is not loaded")

        preprocessing_started = time.perf_counter()
        input_array, geometry = self._prepare_input(frame_bgr, config)
        preprocessing_ms = (time.perf_counter() - preprocessing_started) * 1000.0
        started = time.perf_counter()
        try:
            raw_output = self._runtime_runner(model, input_array)
        except Exception as exc:
            raise LaneRuntimeError(f"Lane inference failed: {exc}") from exc
        inference_ms = (time.perf_counter() - started) * 1000.0
        postprocessing_started = time.perf_counter()
        try:
            output = self._extract_output(raw_output, config.output_path)
            score_map = self._score_map(output, config)
            mask = self._restore_mask(score_map, geometry, config)
        except LaneContractError:
            raise
        except Exception as exc:
            raise LaneContractError(f"Lane output postprocessing failed: {exc}") from exc
        postprocessing_ms = (time.perf_counter() - postprocessing_started) * 1000.0
        return LanePrediction(
            mask=mask,
            inference_ms=inference_ms,
            preprocessing_ms=preprocessing_ms,
            postprocessing_ms=postprocessing_ms,
        )

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._config = None

    def close(self) -> None:
        self.unload()

    def _resolve_contract(self) -> tuple[Path, LaneDeploymentConfig, str]:
        try:
            record = self._model_registry.get_model(self._model_id)
        except ModelNotFoundError as exc:
            raise LaneModelMissingError(str(exc)) from exc
        self._model_name = record.name
        if record.type.casefold() != "lane":
            raise LaneContractError(
                f"Model '{self._model_id}' has type '{record.type}', expected 'lane'"
            )
        if record.runtime.casefold() != "torchscript":
            raise LaneContractError(
                f"Model '{self._model_id}' runtime is '{record.runtime}', expected 'torchscript'"
            )
        if not record.available:
            raise LaneModelMissingError(record.error or f"Model '{self._model_id}' is unavailable")

        model_directory = Path(record.path).resolve()
        model_path = (model_directory / record.entrypoint).resolve()
        deployment_path = model_directory / self.DEPLOYMENT_FILENAME
        if not deployment_path.is_file():
            raise LaneModelMissingError(
                f"Deployment contract does not exist: {self.DEPLOYMENT_FILENAME}"
            )
        try:
            raw = json.loads(deployment_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise LaneContractError(
                f"Invalid deployment.json at line {exc.lineno}, column {exc.colno}: {exc.msg}"
            ) from exc
        except (OSError, UnicodeError) as exc:
            raise LaneContractError(f"Unable to read deployment.json: {exc}") from exc
        try:
            config = LaneDeploymentConfig.model_validate(raw)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
                for item in exc.errors(include_context=False, include_url=False)
            )
            raise LaneContractError(f"Deployment contract validation failed: {details}") from exc
        if config.model != record.name:
            raise LaneContractError(
                f"deployment.json model '{config.model}' does not match manifest name '{record.name}'"
            )
        return model_path, config, record.name

    def _description(
        self,
        *,
        available: bool,
        config: LaneDeploymentConfig | None,
        error: str | None,
    ) -> dict[str, Any]:
        return {
            "id": self._model_id,
            "model": self._model_name,
            "device": self._device,
            "available": available,
            "loaded": self._model is not None,
            "input_size": (
                [config.input_width, config.input_height] if config is not None else None
            ),
            "threshold": config.threshold if config is not None else None,
            "model_load_ms": self._model_load_ms,
            "warmup_ms": self._warmup_ms,
            "error": error,
        }

    @staticmethod
    def _prepare_input(
        frame_bgr: np.ndarray,
        config: LaneDeploymentConfig,
    ) -> tuple[np.ndarray, _ResizeGeometry]:
        if not isinstance(frame_bgr, np.ndarray):
            raise LaneContractError("Camera frame must be a numpy ndarray")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise LaneContractError("Camera frame must have HxWx3 BGR shape")
        if frame_bgr.shape[0] < 1 or frame_bgr.shape[1] < 1:
            raise LaneContractError("Camera frame dimensions must be positive")
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LaneRuntimeError("OpenCV is required for lane preprocessing") from exc

        original_height, original_width = frame_bgr.shape[:2]
        color_frame = frame_bgr
        if config.input_color == "RGB":
            color_frame = frame_bgr[:, :, ::-1]

        if config.resize_mode == "resize":
            resized = cv2.resize(
                color_frame,
                (config.input_width, config.input_height),
                interpolation=cv2.INTER_LINEAR,
            )
            geometry = _ResizeGeometry(
                original_width=original_width,
                original_height=original_height,
                input_width=config.input_width,
                input_height=config.input_height,
                content_left=0,
                content_top=0,
                content_width=config.input_width,
                content_height=config.input_height,
            )
        else:
            scale = min(
                config.input_width / original_width,
                config.input_height / original_height,
            )
            content_width = max(1, min(config.input_width, round(original_width * scale)))
            content_height = max(1, min(config.input_height, round(original_height * scale)))
            content_left = (config.input_width - content_width) // 2
            content_top = (config.input_height - content_height) // 2
            resized_content = cv2.resize(
                color_frame,
                (content_width, content_height),
                interpolation=cv2.INTER_LINEAR,
            )
            assert config.letterbox_color is not None
            resized = np.empty(
                (config.input_height, config.input_width, 3),
                dtype=resized_content.dtype,
            )
            resized[:, :] = config.letterbox_color
            resized[
                content_top : content_top + content_height,
                content_left : content_left + content_width,
            ] = resized_content
            geometry = _ResizeGeometry(
                original_width=original_width,
                original_height=original_height,
                input_width=config.input_width,
                input_height=config.input_height,
                content_left=content_left,
                content_top=content_top,
                content_width=content_width,
                content_height=content_height,
            )

        low, high = config.input_range
        prepared = resized.astype(np.float32, copy=False)
        prepared = prepared * np.float32((high - low) / 255.0) + np.float32(low)
        if config.normalization.type == "mean_std":
            assert config.normalization.mean is not None
            assert config.normalization.std is not None
            mean = np.asarray(config.normalization.mean, dtype=np.float32)
            std = np.asarray(config.normalization.std, dtype=np.float32)
            prepared = (prepared - mean) / std
        prepared = np.ascontiguousarray(prepared.transpose(2, 0, 1)[None, ...])
        return prepared, geometry

    @classmethod
    def _score_map(cls, output: Any, config: LaneDeploymentConfig) -> np.ndarray:
        array = cls._as_numpy(output)
        expected_spatial = (config.output_height, config.output_width)
        if config.output_layout == "NCHW":
            if array.ndim != 4 or array.shape[0] != 1:
                raise LaneContractError("NCHW output must have shape [1, C, H, W]")
            assert config.output_channel is not None
            if config.output_channel >= array.shape[1]:
                raise LaneContractError("output_channel is outside the model output")
            score_map = array[0, config.output_channel]
        elif config.output_layout == "NHWC":
            if array.ndim != 4 or array.shape[0] != 1:
                raise LaneContractError("NHWC output must have shape [1, H, W, C]")
            assert config.output_channel is not None
            if config.output_channel >= array.shape[3]:
                raise LaneContractError("output_channel is outside the model output")
            score_map = array[0, :, :, config.output_channel]
        elif config.output_layout == "NHW":
            if array.ndim != 3 or array.shape[0] != 1:
                raise LaneContractError("NHW output must have shape [1, H, W]")
            score_map = array[0]
        else:
            if array.ndim != 2:
                raise LaneContractError("HW output must have shape [H, W]")
            score_map = array

        if score_map.shape != expected_spatial:
            raise LaneContractError(
                f"Output spatial shape {score_map.shape} does not match configured {expected_spatial}"
            )
        score_map = score_map.astype(np.float32, copy=False)
        if not np.isfinite(score_map).all():
            raise LaneContractError("Model output contains non-finite values")
        if config.activation == "sigmoid":
            score_map = 1.0 / (1.0 + np.exp(-np.clip(score_map, -80.0, 80.0)))
        elif config.output_type == "probability" and (
            np.any(score_map < 0.0) or np.any(score_map > 1.0)
        ):
            raise LaneContractError("Probability output must stay within [0, 1]")
        return score_map

    @staticmethod
    def _restore_mask(
        score_map: np.ndarray,
        geometry: _ResizeGeometry,
        config: LaneDeploymentConfig,
    ) -> np.ndarray:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LaneRuntimeError("OpenCV is required for lane postprocessing") from exc

        if config.resize_mode == "letterbox":
            scale_x = config.output_width / geometry.input_width
            scale_y = config.output_height / geometry.input_height
            left = max(0, min(config.output_width - 1, round(geometry.content_left * scale_x)))
            top = max(0, min(config.output_height - 1, round(geometry.content_top * scale_y)))
            right = max(
                left + 1,
                min(
                    config.output_width,
                    round((geometry.content_left + geometry.content_width) * scale_x),
                ),
            )
            bottom = max(
                top + 1,
                min(
                    config.output_height,
                    round((geometry.content_top + geometry.content_height) * scale_y),
                ),
            )
            score_map = score_map[top:bottom, left:right]
        restored = cv2.resize(
            score_map,
            (geometry.original_width, geometry.original_height),
            interpolation=cv2.INTER_LINEAR,
        )
        return np.asarray(restored >= config.threshold, dtype=np.bool_)

    @staticmethod
    def _extract_output(output: Any, path: list[str | int]) -> Any:
        selected = output
        for part in path:
            if isinstance(part, str):
                if not isinstance(selected, Mapping) or part not in selected:
                    raise LaneContractError(f"output_path key '{part}' was not found")
                selected = selected[part]
            else:
                if (
                    isinstance(selected, (str, bytes))
                    or not isinstance(selected, Sequence)
                    or part < 0
                    or part >= len(selected)
                ):
                    raise LaneContractError(f"output_path index {part} was not found")
                selected = selected[part]
        return selected

    @staticmethod
    def _as_numpy(output: Any) -> np.ndarray:
        if isinstance(output, np.ndarray):
            return output
        value = output
        detach = getattr(value, "detach", None)
        if callable(detach):
            value = detach()
        cpu = getattr(value, "cpu", None)
        if callable(cpu):
            value = cpu()
        numpy_method = getattr(value, "numpy", None)
        if callable(numpy_method):
            value = numpy_method()
        try:
            return np.asarray(value)
        except Exception as exc:
            raise LaneContractError("Selected model output cannot be converted to numpy") from exc

    @staticmethod
    def _load_torchscript(model_path: Path, device: str) -> Any:
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LaneRuntimeError(
                "Optional PyTorch lane runtime is not installed; install requirements-lane.txt"
            ) from exc
        return torch.jit.load(str(model_path), map_location=device)

    @staticmethod
    def _run_torchscript(model: Any, input_array: np.ndarray) -> Any:
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - loader normally catches this
            raise LaneRuntimeError("Optional PyTorch lane runtime is not installed") from exc
        tensor = torch.from_numpy(input_array)
        with torch.inference_mode():
            return model(tensor)
