from __future__ import annotations

import math
import threading
import warnings
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class LaneCorrectionError(RuntimeError):
    """A lane observation cannot be converted into stable geometry."""


@dataclass(frozen=True, slots=True)
class LaneCorrectionConfig:
    """CPU-oriented parameters for spatial fitting and short temporal tracking."""

    processing_max_width: int = 960
    minimum_component_area: int = 16
    morphology_open_kernel: int = 3
    morphology_close_kernel: int = 5
    sample_step_y_ratio: float = 0.018
    maximum_sample_gap: int = 4
    run_merge_gap_ratio: float = 0.006
    candidate_link_distance_ratio: float = 0.045
    minimum_curve_points: int = 5
    minimum_vertical_span_ratio: float = 0.08
    polynomial_degree: int = 2
    outlier_threshold_ratio: float = 0.012
    geometry_sample_count: int = 64
    history_size: int = 8
    history_seconds: float = 0.35
    temporal_decay: float = 0.72
    association_distance_ratio: float = 0.055
    max_missed_frames: int = 3
    confidence_decay: float = 0.72
    new_track_confidence: float = 0.55
    matched_confidence_gain: float = 0.16
    minimum_track_confidence: float = 0.20
    attribute_band_width_ratio: float = 0.014
    minimum_attribute_pixels: int = 3
    attribute_temporal_decay: float = 0.80

    def __post_init__(self) -> None:
        positive_integers = {
            "processing_max_width": self.processing_max_width,
            "minimum_component_area": self.minimum_component_area,
            "morphology_open_kernel": self.morphology_open_kernel,
            "morphology_close_kernel": self.morphology_close_kernel,
            "maximum_sample_gap": self.maximum_sample_gap,
            "minimum_curve_points": self.minimum_curve_points,
            "geometry_sample_count": self.geometry_sample_count,
            "history_size": self.history_size,
            "minimum_attribute_pixels": self.minimum_attribute_pixels,
        }
        for name, value in positive_integers.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in (
            ("morphology_open_kernel", self.morphology_open_kernel),
            ("morphology_close_kernel", self.morphology_close_kernel),
        ):
            if value % 2 == 0:
                raise ValueError(f"{name} must be odd")
        if self.polynomial_degree not in {1, 2}:
            raise ValueError("polynomial_degree must be 1 or 2")
        if self.minimum_curve_points <= self.polynomial_degree:
            raise ValueError("minimum_curve_points must exceed polynomial_degree")
        if self.geometry_sample_count <= self.polynomial_degree:
            raise ValueError("geometry_sample_count must exceed polynomial_degree")
        if (
            isinstance(self.max_missed_frames, bool)
            or not isinstance(self.max_missed_frames, int)
            or self.max_missed_frames < 0
        ):
            raise ValueError("max_missed_frames must be a non-negative integer")
        positive_floats = {
            "sample_step_y_ratio": self.sample_step_y_ratio,
            "run_merge_gap_ratio": self.run_merge_gap_ratio,
            "candidate_link_distance_ratio": self.candidate_link_distance_ratio,
            "minimum_vertical_span_ratio": self.minimum_vertical_span_ratio,
            "outlier_threshold_ratio": self.outlier_threshold_ratio,
            "history_seconds": self.history_seconds,
            "association_distance_ratio": self.association_distance_ratio,
            "attribute_band_width_ratio": self.attribute_band_width_ratio,
        }
        for name, value in positive_floats.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")
        unit_values = {
            "temporal_decay": self.temporal_decay,
            "confidence_decay": self.confidence_decay,
            "new_track_confidence": self.new_track_confidence,
            "matched_confidence_gain": self.matched_confidence_gain,
            "minimum_track_confidence": self.minimum_track_confidence,
            "attribute_temporal_decay": self.attribute_temporal_decay,
        }
        for name, value in unit_values.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class LaneObservation:
    """Raw model observation retained independently from corrected geometry."""

    mask: np.ndarray
    lane_probability: np.ndarray | None = None
    color_map: np.ndarray | None = None
    color_confidence: np.ndarray | None = None
    color_classes: tuple[str, ...] = ()
    type_map: np.ndarray | None = None
    type_confidence: np.ndarray | None = None
    type_classes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LaneFrameMetadata:
    source_sequence: int
    camera_generation: int
    captured_monotonic: float
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class LaneCurve:
    track_id: int
    points: np.ndarray
    coefficients: tuple[float, ...]
    confidence: float
    age: int
    matched_frames: int
    missed_frames: int
    color: str | None = None
    color_confidence: float | None = None
    lane_type: str | None = None
    type_confidence: float | None = None


@dataclass(frozen=True, slots=True)
class LaneCorrectionResult:
    source_sequence: int
    camera_generation: int
    captured_monotonic: float
    curves: tuple[LaneCurve, ...]
    candidate_count: int
    processing_width: int
    processing_height: int

    @property
    def track_count(self) -> int:
        return len(self.curves)


class LaneCorrectionProcessor(Protocol):
    """Replaceable correction contract consumed by lane orchestration."""

    def reset(self) -> None: ...

    def process(
        self,
        observation: LaneObservation,
        frame_metadata: LaneFrameMetadata,
    ) -> LaneCorrectionResult: ...


@dataclass(slots=True)
class _PointChain:
    points: list[tuple[float, float]]
    last_band: int


@dataclass(frozen=True, slots=True)
class _CandidateGeometry:
    x_samples: np.ndarray
    confidence: float
    color_scores: np.ndarray | None = None
    color_classes: tuple[str, ...] = ()
    type_scores: np.ndarray | None = None
    type_classes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _GeometryObservation:
    x_samples: np.ndarray
    confidence: float
    captured_monotonic: float


@dataclass(slots=True)
class _LaneTrack:
    track_id: int
    history: deque[_GeometryObservation]
    x_samples: np.ndarray
    confidence: float
    color_scores: np.ndarray | None = None
    color_classes: tuple[str, ...] = ()
    type_scores: np.ndarray | None = None
    type_classes: tuple[str, ...] = ()
    age: int = 1
    matched_frames: int = 1
    missed_frames: int = 0


class PolynomialLaneCorrector:
    """Spatial polynomial fitting plus geometry-space temporal lane tracking."""

    def __init__(self, config: LaneCorrectionConfig | None = None) -> None:
        self._config = config or LaneCorrectionConfig()
        self._sample_y = np.linspace(
            0.0,
            1.0,
            self._config.geometry_sample_count,
            dtype=np.float64,
        )
        self._lock = threading.RLock()
        self._tracks: dict[int, _LaneTrack] = {}
        self._next_track_id = 1
        self._camera_generation: int | None = None

    @property
    def config(self) -> LaneCorrectionConfig:
        return self._config

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def process(
        self,
        observation: LaneObservation,
        frame_metadata: LaneFrameMetadata,
    ) -> LaneCorrectionResult:
        mask = self._validate_observation(observation, frame_metadata)
        with self._lock:
            if self._camera_generation != frame_metadata.camera_generation:
                self._reset_locked()
                self._camera_generation = frame_metadata.camera_generation

            cleaned = self._spatial_cleanup(mask)
            chains = self._extract_point_chains(cleaned)
            fitted_candidates = tuple(
                candidate
                for chain in chains
                if (candidate := self._fit_candidate(chain)) is not None
            )
            candidates = tuple(
                self._attach_attributes(candidate, observation)
                for candidate in fitted_candidates
            )
            self._update_tracks(candidates, frame_metadata.captured_monotonic)
            curves = self._render_curves(frame_metadata)
            height, width = cleaned.shape
            return LaneCorrectionResult(
                source_sequence=frame_metadata.source_sequence,
                camera_generation=frame_metadata.camera_generation,
                captured_monotonic=frame_metadata.captured_monotonic,
                curves=curves,
                candidate_count=len(candidates),
                processing_width=width,
                processing_height=height,
            )

    def _reset_locked(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1
        self._camera_generation = None

    @staticmethod
    def _opencv() -> object:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LaneCorrectionError("OpenCV is required for lane correction") from exc
        return cv2

    def _validate_observation(
        self,
        observation: LaneObservation,
        metadata: LaneFrameMetadata,
    ) -> np.ndarray:
        mask = np.asarray(observation.mask, dtype=np.bool_)
        if mask.ndim != 2:
            raise LaneCorrectionError("Lane correction mask must have HW shape")
        if metadata.width < 1 or metadata.height < 1:
            raise LaneCorrectionError("Lane frame dimensions must be positive")
        if mask.shape != (metadata.height, metadata.width):
            raise LaneCorrectionError(
                "Lane correction mask dimensions must match frame metadata"
            )
        if not math.isfinite(metadata.captured_monotonic):
            raise LaneCorrectionError("Lane frame timestamp must be finite")
        self._validate_attribute_maps(observation)

        if metadata.width <= self._config.processing_max_width:
            return mask
        cv2 = self._opencv()
        scale = self._config.processing_max_width / metadata.width
        processing_height = max(1, round(metadata.height * scale))
        resized = cv2.resize(
            mask.astype(np.uint8),
            (self._config.processing_max_width, processing_height),
            interpolation=cv2.INTER_NEAREST,
        )
        return np.asarray(resized > 0, dtype=np.bool_)

    @staticmethod
    def _validate_attribute_maps(observation: LaneObservation) -> None:
        for name, class_map, confidence, classes in (
            (
                "color",
                observation.color_map,
                observation.color_confidence,
                observation.color_classes,
            ),
            (
                "type",
                observation.type_map,
                observation.type_confidence,
                observation.type_classes,
            ),
        ):
            values = (class_map, confidence)
            if all(value is None for value in values):
                if classes:
                    raise LaneCorrectionError(
                        f"Lane {name} classes require matching map and confidence"
                    )
                continue
            if any(value is None for value in values) or not classes:
                raise LaneCorrectionError(
                    f"Lane {name} map, confidence, and classes must be provided together"
                )
            class_array = np.asarray(class_map)
            confidence_array = np.asarray(confidence)
            if class_array.ndim != 2 or confidence_array.shape != class_array.shape:
                raise LaneCorrectionError(
                    f"Lane {name} map and confidence must have matching HW shape"
                )
            if not np.isfinite(confidence_array).all() or np.any(confidence_array < 0.0) or np.any(
                confidence_array > 1.0
            ):
                raise LaneCorrectionError(
                    f"Lane {name} confidence must contain finite values in [0, 1]"
                )
            valid = class_array != 255
            if valid.any() and (
                np.any(class_array[valid] < 0)
                or np.any(class_array[valid] >= len(classes))
            ):
                raise LaneCorrectionError(
                    f"Lane {name} map contains an out-of-range class index"
                )

    def _spatial_cleanup(self, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask.copy()
        cv2 = self._opencv()
        cleaned = mask.astype(np.uint8)
        if self._config.morphology_open_kernel > 1:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (
                    self._config.morphology_open_kernel,
                    self._config.morphology_open_kernel,
                ),
            )
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        if self._config.morphology_close_kernel > 1:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (
                    self._config.morphology_close_kernel,
                    self._config.morphology_close_kernel,
                ),
            )
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, 8)
        if count <= 1:
            return np.zeros_like(mask, dtype=np.bool_)
        keep = np.flatnonzero(
            stats[:, cv2.CC_STAT_AREA] >= self._config.minimum_component_area
        )
        keep = keep[keep != 0]
        if keep.size == 0:
            return np.zeros_like(mask, dtype=np.bool_)
        return np.isin(labels, keep)

    def _extract_point_chains(self, mask: np.ndarray) -> tuple[_PointChain, ...]:
        height, width = mask.shape
        step = max(2, round(height * self._config.sample_step_y_ratio))
        merge_gap = max(1, round(width * self._config.run_merge_gap_ratio))
        chains: list[_PointChain] = []

        band_index = 0
        bottom = height
        while bottom > 0:
            top = max(0, bottom - step)
            band = mask[top:bottom]
            observations = self._band_centers(
                band,
                top=top,
                width=width,
                height=height,
                merge_gap=merge_gap,
            )
            eligible = [
                index
                for index, chain in enumerate(chains)
                if band_index - chain.last_band <= self._config.maximum_sample_gap
            ]
            pairs: list[tuple[float, int, int]] = []
            for chain_index in eligible:
                for observation_index, (x_value, y_value) in enumerate(observations):
                    predicted = self._predict_chain_x(
                        chains[chain_index],
                        target_y=y_value,
                    )
                    distance = abs(x_value - predicted)
                    if distance <= self._config.candidate_link_distance_ratio:
                        pairs.append((distance, chain_index, observation_index))

            matched_chains: set[int] = set()
            matched_observations: set[int] = set()
            for _distance, chain_index, observation_index in sorted(pairs):
                if (
                    chain_index in matched_chains
                    or observation_index in matched_observations
                ):
                    continue
                chains[chain_index].points.append(observations[observation_index])
                chains[chain_index].last_band = band_index
                matched_chains.add(chain_index)
                matched_observations.add(observation_index)

            for observation_index, point in enumerate(observations):
                if observation_index not in matched_observations:
                    chains.append(_PointChain(points=[point], last_band=band_index))

            band_index += 1
            bottom = top
        return tuple(chains)

    @staticmethod
    def _predict_chain_x(
        chain: _PointChain,
        *,
        target_y: float,
    ) -> float:
        last_x, last_y = chain.points[-1]
        if len(chain.points) < 2:
            return last_x
        previous_x, previous_y = chain.points[-2]
        delta_y = last_y - previous_y
        if abs(delta_y) < 1e-9:
            return last_x
        return last_x + ((last_x - previous_x) / delta_y) * (target_y - last_y)

    @staticmethod
    def _band_centers(
        band: np.ndarray,
        *,
        top: int,
        width: int,
        height: int,
        merge_gap: int,
    ) -> list[tuple[float, float]]:
        active = np.flatnonzero(np.any(band, axis=0))
        if active.size == 0:
            return []
        split_points = np.flatnonzero(np.diff(active) > merge_gap) + 1
        runs = np.split(active, split_points)
        centers: list[tuple[float, float]] = []
        for run in runs:
            left = int(run[0])
            right = int(run[-1]) + 1
            rows, columns = np.nonzero(band[:, left:right])
            if rows.size == 0:
                continue
            x_value = (left + float(columns.mean())) / max(1, width - 1)
            y_value = (top + float(rows.mean())) / max(1, height - 1)
            centers.append((x_value, y_value))
        return centers

    def _fit_candidate(self, chain: _PointChain) -> _CandidateGeometry | None:
        if len(chain.points) < self._config.minimum_curve_points:
            return None
        points = np.asarray(chain.points, dtype=np.float64)
        x_values = points[:, 0]
        y_values = points[:, 1]
        if float(np.ptp(y_values)) < self._config.minimum_vertical_span_ratio:
            return None

        inliers = np.ones(len(points), dtype=np.bool_)
        coefficients: np.ndarray | None = None
        for _ in range(3):
            if int(inliers.sum()) < self._config.minimum_curve_points:
                return None
            coefficients = self._polyfit(y_values[inliers], x_values[inliers])
            residuals = np.abs(x_values - np.polyval(coefficients, y_values))
            median = float(np.median(residuals[inliers]))
            mad = float(np.median(np.abs(residuals[inliers] - median)))
            robust_threshold = max(
                self._config.outlier_threshold_ratio,
                median + 2.5 * 1.4826 * mad,
            )
            updated = residuals <= robust_threshold
            if np.array_equal(updated, inliers):
                break
            inliers = updated
        if coefficients is None or int(inliers.sum()) < self._config.minimum_curve_points:
            return None
        coefficients = self._polyfit(y_values[inliers], x_values[inliers])
        y_min = float(y_values[inliers].min())
        y_max = float(y_values[inliers].max())
        valid_samples = (self._sample_y >= y_min) & (self._sample_y <= y_max)
        x_samples = np.full(self._sample_y.shape, np.nan, dtype=np.float64)
        x_samples[valid_samples] = np.polyval(
            coefficients,
            self._sample_y[valid_samples],
        )
        in_bounds = np.isfinite(x_samples) & (x_samples >= -0.1) & (x_samples <= 1.1)
        x_samples[~in_bounds] = np.nan
        if int(np.isfinite(x_samples).sum()) < self._config.minimum_curve_points:
            return None

        inlier_ratio = float(inliers.mean())
        vertical_score = min(1.0, (y_max - y_min) / 0.45)
        confidence = min(1.0, max(0.05, 0.55 * inlier_ratio + 0.45 * vertical_score))
        return _CandidateGeometry(x_samples=x_samples, confidence=confidence)

    def _attach_attributes(
        self,
        candidate: _CandidateGeometry,
        observation: LaneObservation,
    ) -> _CandidateGeometry:
        return _CandidateGeometry(
            x_samples=candidate.x_samples,
            confidence=candidate.confidence,
            color_scores=self._aggregate_attribute(
                candidate,
                class_map=observation.color_map,
                confidence=observation.color_confidence,
                class_count=len(observation.color_classes),
            ),
            color_classes=observation.color_classes,
            type_scores=self._aggregate_attribute(
                candidate,
                class_map=observation.type_map,
                confidence=observation.type_confidence,
                class_count=len(observation.type_classes),
            ),
            type_classes=observation.type_classes,
        )

    def _aggregate_attribute(
        self,
        candidate: _CandidateGeometry,
        *,
        class_map: np.ndarray | None,
        confidence: np.ndarray | None,
        class_count: int,
    ) -> np.ndarray | None:
        if class_map is None or confidence is None or class_count < 1:
            return None
        class_array = np.asarray(class_map)
        confidence_array = np.asarray(confidence, dtype=np.float32)
        height, width = class_array.shape
        valid_geometry = np.isfinite(candidate.x_samples)
        if int(valid_geometry.sum()) < 2:
            return None
        points = np.column_stack(
            (
                np.rint(
                    np.clip(candidate.x_samples[valid_geometry], 0.0, 1.0)
                    * max(1, width - 1)
                ),
                np.rint(self._sample_y[valid_geometry] * max(1, height - 1)),
            )
        ).astype(np.int32)
        support_band = np.zeros((height, width), dtype=np.uint8)
        thickness = max(1, round(width * self._config.attribute_band_width_ratio))
        cv2 = self._opencv()
        cv2.polylines(
            support_band,
            [points.reshape((-1, 1, 2))],
            isClosed=False,
            color=1,
            thickness=thickness,
            lineType=cv2.LINE_8,
        )
        support = (support_band > 0) & (class_array != 255)
        support_count = int(support.sum())
        if support_count < self._config.minimum_attribute_pixels:
            return None
        indexes = class_array[support].astype(np.int64, copy=False)
        weights = confidence_array[support].astype(np.float64, copy=False)
        totals = np.bincount(indexes, weights=weights, minlength=class_count)
        return np.asarray(totals[:class_count] / support_count, dtype=np.float32)

    def _polyfit(self, y_values: np.ndarray, x_values: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.polyfit(y_values, x_values, self._config.polynomial_degree)

    def _update_tracks(
        self,
        candidates: tuple[_CandidateGeometry, ...],
        captured_monotonic: float,
    ) -> None:
        pairs: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            for candidate_index, candidate in enumerate(candidates):
                distance = self._geometry_distance(track.x_samples, candidate.x_samples)
                if distance is not None and distance <= self._config.association_distance_ratio:
                    pairs.append((distance, track_id, candidate_index))

        matches: list[tuple[int, int]] = []
        matched_tracks: set[int] = set()
        matched_candidates: set[int] = set()
        for _distance, track_id, candidate_index in sorted(pairs):
            if track_id in matched_tracks or candidate_index in matched_candidates:
                continue
            matches.append((track_id, candidate_index))
            matched_tracks.add(track_id)
            matched_candidates.add(candidate_index)

        # A fully disjoint observation set normally indicates a scene/camera jump.
        if self._tracks and candidates and not matches:
            self._tracks.clear()
            self._next_track_id = 1
            matched_tracks.clear()
            matched_candidates.clear()

        for track_id, candidate_index in matches:
            track = self._tracks.get(track_id)
            if track is None:
                continue
            candidate = candidates[candidate_index]
            track.history.append(
                _GeometryObservation(
                    x_samples=candidate.x_samples.copy(),
                    confidence=candidate.confidence,
                    captured_monotonic=captured_monotonic,
                )
            )
            track.x_samples = self._smooth_history(track.history, captured_monotonic)
            track.confidence = min(
                1.0,
                max(track.confidence, candidate.confidence)
                + self._config.matched_confidence_gain,
            )
            track.color_scores, track.color_classes = self._update_attribute_scores(
                track.color_scores,
                track.color_classes,
                candidate.color_scores,
                candidate.color_classes,
            )
            track.type_scores, track.type_classes = self._update_attribute_scores(
                track.type_scores,
                track.type_classes,
                candidate.type_scores,
                candidate.type_classes,
            )
            track.age += 1
            track.matched_frames += 1
            track.missed_frames = 0

        for track_id in tuple(self._tracks):
            if track_id in matched_tracks:
                continue
            track = self._tracks[track_id]
            track.age += 1
            track.missed_frames += 1
            track.confidence *= self._config.confidence_decay
            if (
                track.missed_frames > self._config.max_missed_frames
                or track.confidence < self._config.minimum_track_confidence
            ):
                del self._tracks[track_id]

        for candidate_index, candidate in enumerate(candidates):
            if candidate_index in matched_candidates:
                continue
            confidence = min(candidate.confidence, self._config.new_track_confidence)
            observation = _GeometryObservation(
                x_samples=candidate.x_samples.copy(),
                confidence=candidate.confidence,
                captured_monotonic=captured_monotonic,
            )
            history: deque[_GeometryObservation] = deque(
                [observation],
                maxlen=self._config.history_size,
            )
            track = _LaneTrack(
                track_id=self._next_track_id,
                history=history,
                x_samples=candidate.x_samples.copy(),
                confidence=confidence,
                color_scores=(
                    candidate.color_scores.copy()
                    if candidate.color_scores is not None
                    else None
                ),
                color_classes=candidate.color_classes,
                type_scores=(
                    candidate.type_scores.copy()
                    if candidate.type_scores is not None
                    else None
                ),
                type_classes=candidate.type_classes,
            )
            self._tracks[track.track_id] = track
            self._next_track_id += 1

    def _update_attribute_scores(
        self,
        existing_scores: np.ndarray | None,
        existing_classes: tuple[str, ...],
        observed_scores: np.ndarray | None,
        observed_classes: tuple[str, ...],
    ) -> tuple[np.ndarray | None, tuple[str, ...]]:
        if observed_scores is None:
            return existing_scores, existing_classes
        if existing_scores is None or existing_classes != observed_classes:
            return observed_scores.copy(), observed_classes
        decay = self._config.attribute_temporal_decay
        updated = existing_scores * decay + observed_scores * (1.0 - decay)
        return np.asarray(updated, dtype=np.float32), existing_classes

    @staticmethod
    def _resolved_attribute(
        scores: np.ndarray | None,
        classes: tuple[str, ...],
    ) -> tuple[str | None, float | None]:
        if scores is None or not classes or len(scores) != len(classes):
            return None, None
        index = int(np.argmax(scores))
        return classes[index], float(np.clip(scores[index], 0.0, 1.0))

    @staticmethod
    def _geometry_distance(
        existing: np.ndarray,
        candidate: np.ndarray,
    ) -> float | None:
        valid = np.isfinite(existing) & np.isfinite(candidate)
        if int(valid.sum()) < 3:
            return None
        differences = np.abs(existing[valid] - candidate[valid])
        return float(0.7 * differences.mean() + 0.3 * differences[-1])

    def _smooth_history(
        self,
        history: deque[_GeometryObservation],
        captured_monotonic: float,
    ) -> np.ndarray:
        numerator = np.zeros(self._sample_y.shape, dtype=np.float64)
        denominator = np.zeros(self._sample_y.shape, dtype=np.float64)
        for history_index, observation in enumerate(reversed(history)):
            age_seconds = max(0.0, captured_monotonic - observation.captured_monotonic)
            frame_weight = self._config.temporal_decay**history_index
            time_weight = math.exp(-age_seconds / self._config.history_seconds)
            weight = max(1e-6, observation.confidence * frame_weight * time_weight)
            valid = np.isfinite(observation.x_samples)
            numerator[valid] += observation.x_samples[valid] * weight
            denominator[valid] += weight
        smoothed = np.full(self._sample_y.shape, np.nan, dtype=np.float64)
        valid = denominator > 0
        smoothed[valid] = numerator[valid] / denominator[valid]
        return smoothed

    def _render_curves(
        self,
        metadata: LaneFrameMetadata,
    ) -> tuple[LaneCurve, ...]:
        curves: list[LaneCurve] = []
        for track in self._tracks.values():
            valid = np.isfinite(track.x_samples)
            if int(valid.sum()) <= self._config.polynomial_degree:
                continue
            y_values = self._sample_y[valid]
            x_values = np.clip(track.x_samples[valid], 0.0, 1.0)
            coefficients = self._polyfit(y_values, x_values)
            points = np.column_stack(
                (
                    np.rint(x_values * max(1, metadata.width - 1)),
                    np.rint(y_values * max(1, metadata.height - 1)),
                )
            ).astype(np.int32)
            if len(points) > 1:
                keep = np.concatenate(
                    ([True], np.any(np.diff(points, axis=0) != 0, axis=1))
                )
                points = points[keep]
            if len(points) < 2:
                continue
            color, color_confidence = self._resolved_attribute(
                track.color_scores,
                track.color_classes,
            )
            lane_type, type_confidence = self._resolved_attribute(
                track.type_scores,
                track.type_classes,
            )
            curves.append(
                LaneCurve(
                    track_id=track.track_id,
                    points=points,
                    coefficients=tuple(float(value) for value in coefficients),
                    confidence=float(track.confidence),
                    age=track.age,
                    matched_frames=track.matched_frames,
                    missed_frames=track.missed_frames,
                    color=color,
                    color_confidence=color_confidence,
                    lane_type=lane_type,
                    type_confidence=type_confidence,
                )
            )
        return tuple(
            sorted(
                curves,
                key=lambda curve: float(curve.points[-1, 0]),
            )
        )
