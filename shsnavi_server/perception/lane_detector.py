from __future__ import annotations

import json
import math
import re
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


class LaneAttributeOutputConfig(BaseModel):
    """Canonical contract for one optional pixel-classification output head."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    channels: int = Field(gt=0, le=255)
    activation: Literal["none", "softmax"]
    output_type: Literal["logits", "probability"]
    output_path: list[str | int]
    output_layout: Literal["NCHW", "NHWC"]
    output_width: int = Field(gt=0)
    output_height: int = Field(gt=0)
    classes: tuple[str, ...]
    valid_where: str | None = None

    @model_validator(mode="after")
    def validate_contract(self) -> "LaneAttributeOutputConfig":
        if len(self.classes) != self.channels:
            raise ValueError("classes length must match channels")
        normalized = [label.strip().casefold() for label in self.classes]
        if any(not label for label in normalized):
            raise ValueError("class labels must not be blank")
        if len(set(normalized)) != len(normalized):
            raise ValueError("class labels must be unique")
        if self.output_type == "logits" and self.activation != "softmax":
            raise ValueError("classification logits require softmax activation")
        if self.output_type == "probability" and self.activation != "none":
            raise ValueError("classification probabilities must not apply another activation")
        return self


class LaneDeploymentConfig(BaseModel):
    """Artifact-owned single- or multi-task lane inference contract.

    The canonical fields retain the original flat SHSLane-Tiny schema. A before
    validator converts the nested SHSLane-Multi format into the same runtime shape,
    allowing the inference path to remain model-agnostic.
    """

    model_config = ConfigDict(extra="forbid")

    format_version: int | None = Field(default=None, ge=1)
    stage: str | None = None
    threshold_calibrated: bool | None = None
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
    outputs_order: tuple[str, ...] = ()
    lane_output_name: str | None = None
    lane_output_channels: int | None = Field(default=None, gt=0)
    color_output: LaneAttributeOutputConfig | None = None
    type_output: LaneAttributeOutputConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_nested_contract(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or "input" not in value or "outputs" not in value:
            return value

        raw = dict(value)
        input_config = raw.get("input")
        outputs_config = raw.get("outputs")
        if not isinstance(input_config, Mapping):
            raise ValueError("input must be an object")
        if not isinstance(outputs_config, Mapping):
            raise ValueError("outputs must be an object")

        order_value = outputs_config.get("order")
        if (
            isinstance(order_value, (str, bytes))
            or not isinstance(order_value, Sequence)
            or not order_value
            or not all(isinstance(name, str) and name.strip() for name in order_value)
        ):
            raise ValueError("outputs.order must be a non-empty list of output names")
        order = tuple(name.strip() for name in order_value)
        if len(set(order)) != len(order):
            raise ValueError("outputs.order names must be unique")
        if "lane_logits" not in order:
            raise ValueError("outputs.order must contain lane_logits")

        width = input_config.get("width")
        height = input_config.get("height")
        channels = input_config.get("channels")
        input_range = cls._nested_input_range(input_config.get("range"))
        normalization = input_config.get("normalization", "none")
        if isinstance(normalization, str):
            normalization = {"type": normalization.strip().casefold()}

        lane_raw = outputs_config.get("lane_logits")
        if not isinstance(lane_raw, Mapping):
            raise ValueError("outputs.lane_logits must be an object")
        lane_activation = str(lane_raw.get("activation", "")).strip().casefold()
        lane_width = lane_raw.get("width", outputs_config.get("width", width))
        lane_height = lane_raw.get("height", outputs_config.get("height", height))
        lane_layout = str(
            lane_raw.get("layout", outputs_config.get("layout", "NCHW"))
        ).upper()
        lane_channels = lane_raw.get("channels")
        lane_threshold = lane_raw.get("threshold")

        canonical: dict[str, Any] = {
            "format_version": raw.get("format_version"),
            "stage": raw.get("stage"),
            "threshold_calibrated": raw.get("threshold_calibrated"),
            "model": raw.get("model"),
            "runtime": str(raw.get("runtime", "torchscript")).casefold(),
            "input_width": width,
            "input_height": height,
            "input_channels": channels,
            "input_color": input_config.get("format"),
            "input_dtype": str(input_config.get("dtype", "float32")).casefold(),
            "input_layout": str(input_config.get("layout", "NCHW")).upper(),
            "input_range": input_range,
            "normalization": normalization,
            "resize_mode": str(input_config.get("resize_mode", "resize")).casefold(),
            "letterbox_color": input_config.get("letterbox_color"),
            "output_type": "logits" if lane_activation == "sigmoid" else "probability",
            "activation": lane_activation,
            "output_path": list(lane_raw.get("path", [order.index("lane_logits")])),
            "output_layout": lane_layout,
            "output_channel": lane_raw.get("channel", 0),
            "output_width": lane_width,
            "output_height": lane_height,
            "threshold": lane_threshold,
            "outputs_order": order,
            "lane_output_name": "lane_logits",
            "lane_output_channels": lane_channels,
        }
        if canonical["resize_mode"] == "resize":
            canonical["letterbox_color"] = None

        for output_name, field_name in (
            ("lane_color_logits", "color_output"),
            ("lane_type_logits", "type_output"),
        ):
            output_raw = outputs_config.get(output_name)
            if output_raw is None:
                continue
            if output_name not in order:
                raise ValueError(f"outputs.order must contain {output_name}")
            if not isinstance(output_raw, Mapping):
                raise ValueError(f"outputs.{output_name} must be an object")
            activation = str(output_raw.get("activation", "")).strip().casefold()
            canonical[field_name] = {
                "name": output_name,
                "channels": output_raw.get("channels"),
                "activation": activation,
                "output_type": "logits" if activation == "softmax" else "probability",
                "output_path": list(output_raw.get("path", [order.index(output_name)])),
                "output_layout": str(
                    output_raw.get("layout", outputs_config.get("layout", "NCHW"))
                ).upper(),
                "output_width": output_raw.get(
                    "width", outputs_config.get("width", width)
                ),
                "output_height": output_raw.get(
                    "height", outputs_config.get("height", height)
                ),
                "classes": output_raw.get("classes"),
                "valid_where": output_raw.get("valid_where"),
            }

        known_outputs = {
            "order",
            "width",
            "height",
            "layout",
            "lane_logits",
            "lane_color_logits",
            "lane_type_logits",
        }
        unknown_ordered = [name for name in order if name not in known_outputs]
        if unknown_ordered:
            raise ValueError(
                "Unsupported outputs in outputs.order: " + ", ".join(unknown_ordered)
            )
        return canonical

    @staticmethod
    def _nested_input_range(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        match = re.fullmatch(
            r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*-\s*"
            r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*",
            value,
        )
        if match is None:
            raise ValueError("input.range must be a numeric 'low-high' string or pair")
        return [float(match.group(1)), float(match.group(2))]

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
        if self.outputs_order:
            if self.lane_output_name not in self.outputs_order:
                raise ValueError("lane_output_name must be present in outputs_order")
            if self.lane_output_channels != 1:
                raise ValueError("lane_logits must declare exactly one channel")
            expected_names = {self.lane_output_name}
            for attribute in (self.color_output, self.type_output):
                if attribute is not None:
                    expected_names.add(attribute.name)
            if expected_names != set(self.outputs_order):
                raise ValueError("outputs.order must match the declared lane output heads")
        return self


@dataclass(frozen=True, slots=True)
class LanePrediction:
    mask: np.ndarray
    inference_ms: float
    preprocessing_ms: float = 0.0
    postprocessing_ms: float = 0.0
    lane_probability: np.ndarray | None = None
    color_map: np.ndarray | None = None
    color_confidence: np.ndarray | None = None
    color_classes: tuple[str, ...] = ()
    type_map: np.ndarray | None = None
    type_confidence: np.ndarray | None = None
    type_classes: tuple[str, ...] = ()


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


@dataclass(frozen=True, slots=True)
class _DecodedLaneOutputs:
    lane_probability: np.ndarray
    color_map: np.ndarray | None = None
    color_confidence: np.ndarray | None = None
    type_map: np.ndarray | None = None
    type_confidence: np.ndarray | None = None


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
                self._decode_outputs(warmup_output, geometry=None, config=config)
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
            decoded = self._decode_outputs(raw_output, geometry=geometry, config=config)
            mask = self._restore_mask(decoded.lane_probability, geometry, config)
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
            lane_probability=decoded.lane_probability,
            color_map=decoded.color_map,
            color_confidence=decoded.color_confidence,
            color_classes=(
                config.color_output.classes if config.color_output is not None else ()
            ),
            type_map=decoded.type_map,
            type_confidence=decoded.type_confidence,
            type_classes=(
                config.type_output.classes if config.type_output is not None else ()
            ),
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
            "outputs": (
                {
                    "order": list(config.outputs_order or ("lane",)),
                    "color_classes": (
                        list(config.color_output.classes)
                        if config.color_output is not None
                        else []
                    ),
                    "type_classes": (
                        list(config.type_output.classes)
                        if config.type_output is not None
                        else []
                    ),
                }
                if config is not None
                else None
            ),
            "stage": config.stage if config is not None else None,
            "threshold_calibrated": (
                config.threshold_calibrated if config is not None else None
            ),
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
            if (
                config.lane_output_channels is not None
                and array.shape[1] != config.lane_output_channels
            ):
                raise LaneContractError(
                    "lane_logits channel count does not match deployment contract"
                )
            assert config.output_channel is not None
            if config.output_channel >= array.shape[1]:
                raise LaneContractError("output_channel is outside the model output")
            score_map = array[0, config.output_channel]
        elif config.output_layout == "NHWC":
            if array.ndim != 4 or array.shape[0] != 1:
                raise LaneContractError("NHWC output must have shape [1, H, W, C]")
            if (
                config.lane_output_channels is not None
                and array.shape[3] != config.lane_output_channels
            ):
                raise LaneContractError(
                    "lane_logits channel count does not match deployment contract"
                )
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

    @classmethod
    def _decode_outputs(
        cls,
        output: Any,
        *,
        geometry: _ResizeGeometry | None,
        config: LaneDeploymentConfig,
    ) -> _DecodedLaneOutputs:
        lane_output = cls._extract_task_output(
            output,
            name=config.lane_output_name,
            order=config.outputs_order,
            fallback_path=config.output_path,
        )
        lane_probability = cls._score_map(lane_output, config)
        if geometry is not None:
            lane_probability = cls._crop_content_map(
                lane_probability,
                geometry=geometry,
                input_width=config.input_width,
                input_height=config.input_height,
                output_width=config.output_width,
                output_height=config.output_height,
                resize_mode=config.resize_mode,
            )
        lane_probability = np.ascontiguousarray(lane_probability, dtype=np.float32)

        attribute_values: dict[str, np.ndarray | None] = {
            "color_map": None,
            "color_confidence": None,
            "type_map": None,
            "type_confidence": None,
        }
        for prefix, attribute_config in (
            ("color", config.color_output),
            ("type", config.type_output),
        ):
            if attribute_config is None:
                continue
            selected = cls._extract_task_output(
                output,
                name=attribute_config.name,
                order=config.outputs_order,
                fallback_path=attribute_config.output_path,
            )
            class_map, confidence = cls._class_prediction(selected, attribute_config)
            if geometry is not None:
                class_map = cls._crop_content_map(
                    class_map,
                    geometry=geometry,
                    input_width=config.input_width,
                    input_height=config.input_height,
                    output_width=attribute_config.output_width,
                    output_height=attribute_config.output_height,
                    resize_mode=config.resize_mode,
                )
                confidence = cls._crop_content_map(
                    confidence,
                    geometry=geometry,
                    input_width=config.input_width,
                    input_height=config.input_height,
                    output_width=attribute_config.output_width,
                    output_height=attribute_config.output_height,
                    resize_mode=config.resize_mode,
                )
            valid_probability = lane_probability
            if valid_probability.shape != class_map.shape:
                valid_probability = cls._resize_probability(
                    valid_probability,
                    width=class_map.shape[1],
                    height=class_map.shape[0],
                )
            valid = valid_probability >= config.threshold
            class_map = np.ascontiguousarray(class_map, dtype=np.uint8)
            confidence = np.ascontiguousarray(confidence, dtype=np.float32)
            class_map[~valid] = np.uint8(255)
            confidence[~valid] = np.float32(0.0)
            attribute_values[f"{prefix}_map"] = class_map
            attribute_values[f"{prefix}_confidence"] = confidence

        return _DecodedLaneOutputs(
            lane_probability=lane_probability,
            color_map=attribute_values["color_map"],
            color_confidence=attribute_values["color_confidence"],
            type_map=attribute_values["type_map"],
            type_confidence=attribute_values["type_confidence"],
        )

    @classmethod
    def _class_prediction(
        cls,
        output: Any,
        config: LaneAttributeOutputConfig,
    ) -> tuple[np.ndarray, np.ndarray]:
        array = cls._as_numpy(output)
        if config.output_layout == "NCHW":
            if array.ndim != 4 or array.shape[0] != 1:
                raise LaneContractError(
                    f"{config.name} NCHW output must have shape [1, C, H, W]"
                )
            channel_maps = array[0]
        else:
            if array.ndim != 4 or array.shape[0] != 1:
                raise LaneContractError(
                    f"{config.name} NHWC output must have shape [1, H, W, C]"
                )
            channel_maps = array[0].transpose(2, 0, 1)
        if channel_maps.shape != (
            config.channels,
            config.output_height,
            config.output_width,
        ):
            raise LaneContractError(
                f"{config.name} shape {array.shape} does not match configured "
                f"channels/spatial size ({config.channels}, {config.output_height}, "
                f"{config.output_width})"
            )
        channel_maps = channel_maps.astype(np.float32, copy=False)
        if not np.isfinite(channel_maps).all():
            raise LaneContractError(f"{config.name} contains non-finite values")
        if config.activation == "softmax":
            shifted = channel_maps - np.max(channel_maps, axis=0, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= np.sum(probabilities, axis=0, keepdims=True)
        else:
            if np.any(channel_maps < 0.0) or np.any(channel_maps > 1.0):
                raise LaneContractError(
                    f"{config.name} probability output must stay within [0, 1]"
                )
            probabilities = channel_maps
        class_map = np.argmax(probabilities, axis=0).astype(np.uint8, copy=False)
        confidence = np.take_along_axis(
            probabilities,
            class_map[np.newaxis, ...],
            axis=0,
        )[0].astype(np.float32, copy=False)
        return class_map, confidence

    @staticmethod
    def _crop_content_map(
        value_map: np.ndarray,
        *,
        geometry: _ResizeGeometry,
        input_width: int,
        input_height: int,
        output_width: int,
        output_height: int,
        resize_mode: str,
    ) -> np.ndarray:
        if resize_mode != "letterbox":
            return value_map
        scale_x = output_width / input_width
        scale_y = output_height / input_height
        left = max(0, min(output_width - 1, round(geometry.content_left * scale_x)))
        top = max(0, min(output_height - 1, round(geometry.content_top * scale_y)))
        right = max(
            left + 1,
            min(output_width, round((geometry.content_left + geometry.content_width) * scale_x)),
        )
        bottom = max(
            top + 1,
            min(output_height, round((geometry.content_top + geometry.content_height) * scale_y)),
        )
        return value_map[top:bottom, left:right]

    @staticmethod
    def _resize_probability(
        probability: np.ndarray,
        *,
        width: int,
        height: int,
    ) -> np.ndarray:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LaneRuntimeError("OpenCV is required for lane postprocessing") from exc
        return cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)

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

        restored = cv2.resize(
            score_map,
            (geometry.original_width, geometry.original_height),
            interpolation=cv2.INTER_LINEAR,
        )
        return np.asarray(restored >= config.threshold, dtype=np.bool_)

    @classmethod
    def _extract_task_output(
        cls,
        output: Any,
        *,
        name: str | None,
        order: tuple[str, ...],
        fallback_path: list[str | int],
    ) -> Any:
        if not order or name is None:
            return cls._extract_output(output, fallback_path)
        if isinstance(output, Mapping):
            if name not in output:
                raise LaneContractError(f"Model output key '{name}' was not found")
            return output[name]
        if not isinstance(output, (str, bytes)) and isinstance(output, Sequence):
            index = order.index(name)
            if index >= len(output):
                raise LaneContractError(
                    f"Model returned {len(output)} outputs, expected {len(order)}"
                )
            return output[index]
        if len(order) == 1 and order[0] == name:
            return output
        raise LaneContractError(
            "Multi-task model output must be a tuple/list ordered by outputs.order "
            "or a dict keyed by output name"
        )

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
