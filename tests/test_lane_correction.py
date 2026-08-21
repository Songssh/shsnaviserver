from __future__ import annotations

import numpy as np
import pytest

from shsnavi_server.perception import (
    LaneCorrectionConfig,
    LaneCorrectionError,
    LaneFrameMetadata,
    LaneObservation,
    LaneOverlayRenderer,
    PolynomialLaneCorrector,
)


def correction_config(**overrides: object) -> LaneCorrectionConfig:
    values: dict[str, object] = {
        "minimum_component_area": 4,
        "morphology_open_kernel": 1,
        "morphology_close_kernel": 3,
        "minimum_curve_points": 4,
        "geometry_sample_count": 48,
    }
    values.update(overrides)
    return LaneCorrectionConfig(**values)  # type: ignore[arg-type]


def lane_mask(
    *,
    height: int = 360,
    width: int = 640,
    jitter: int = 0,
    bases: tuple[int, ...] = (205, 435),
    include_noise: bool = False,
) -> np.ndarray:
    cv2 = pytest.importorskip("cv2")
    mask = np.zeros((height, width), dtype=np.uint8)
    y_values = np.arange(80, height)
    for index, base in enumerate(bases):
        direction = 1 if index % 2 == 0 else -1
        x_values = (
            base + jitter + direction * 0.00065 * (y_values - 300) ** 2
        ).astype(np.int32)
        points = np.column_stack((x_values, y_values)).reshape((-1, 1, 2))
        cv2.polylines(mask, [points], False, 1, 5)
    if include_noise:
        mask[20:22, 30:32] = 1
        mask[140, 520] = 1
    return mask.astype(np.bool_)


def metadata(
    sequence: int,
    *,
    generation: int = 1,
    height: int = 360,
    width: int = 640,
) -> LaneFrameMetadata:
    return LaneFrameMetadata(
        source_sequence=sequence,
        camera_generation=generation,
        captured_monotonic=sequence / 30.0,
        width=width,
        height=height,
    )


def attributed_observation(
    mask: np.ndarray,
    *,
    color_index: int,
    color_confidence: float,
    type_index: int,
    type_confidence: float,
) -> LaneObservation:
    cv2 = pytest.importorskip("cv2")
    attribute_width = mask.shape[1] // 2
    attribute_height = mask.shape[0] // 2
    valid = cv2.resize(
        mask.astype(np.uint8),
        (attribute_width, attribute_height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(np.bool_)
    color_map = np.full(valid.shape, 255, dtype=np.uint8)
    color_map[valid] = color_index
    color_scores = np.zeros(valid.shape, dtype=np.float32)
    color_scores[valid] = color_confidence
    type_map = np.full(valid.shape, 255, dtype=np.uint8)
    type_map[valid] = type_index
    type_scores = np.zeros(valid.shape, dtype=np.float32)
    type_scores[valid] = type_confidence
    return LaneObservation(
        mask=mask,
        color_map=color_map,
        color_confidence=color_scores,
        color_classes=("blue", "white", "yellow"),
        type_map=type_map,
        type_confidence=type_scores,
        type_classes=("dotted", "solid"),
    )


def test_spatial_fit_removes_fragments_without_mutating_raw_mask() -> None:
    corrector = PolynomialLaneCorrector(correction_config())
    raw_mask = lane_mask(include_noise=True)
    original = raw_mask.copy()

    result = corrector.process(LaneObservation(raw_mask), metadata(1))

    assert np.array_equal(raw_mask, original)
    assert result.candidate_count == 2
    assert result.track_count == 2
    assert [curve.track_id for curve in result.curves] == [1, 2]
    assert all(curve.points.shape[1] == 2 for curve in result.curves)
    assert all(curve.confidence > 0 for curve in result.curves)


def test_known_curve_with_short_gap_is_fitted_within_tolerance() -> None:
    cv2 = pytest.importorskip("cv2")
    height, width = 360, 640
    y_values = np.arange(60, height)
    expected_x = 180 + 0.0008 * (y_values - 260) ** 2
    mask = np.zeros((height, width), dtype=np.uint8)
    points = np.column_stack((expected_x.astype(np.int32), y_values)).reshape(
        (-1, 1, 2)
    )
    cv2.polylines(mask, [points], False, 1, 5)
    mask[170:184] = 0
    mask[20:22, 30:32] = 1

    result = PolynomialLaneCorrector(correction_config()).process(
        LaneObservation(mask.astype(np.bool_)),
        metadata(1),
    )

    assert result.candidate_count == 1
    assert result.track_count == 1
    curve = result.curves[0]
    expected_at_samples = 180 + 0.0008 * (curve.points[:, 1] - 260) ** 2
    assert float(np.max(np.abs(curve.points[:, 0] - expected_at_samples))) < 2.0
    assert np.any(curve.points[:, 1] < 170)
    assert np.any(curve.points[:, 1] > 184)


def test_geometry_history_reduces_jitter_and_keeps_track_ids_stable() -> None:
    corrector = PolynomialLaneCorrector(correction_config())
    jitters = [0, 10, -9, 8, -7, 6, -5, 4, -3, 2]
    raw_bottom_x: list[float] = []
    corrected_bottom_x: list[float] = []
    track_ids: list[int] = []

    for sequence, jitter in enumerate(jitters, start=1):
        raw_bottom_x.append(205.0 + jitter)
        result = corrector.process(
            LaneObservation(lane_mask(jitter=jitter)),
            metadata(sequence),
        )
        left = result.curves[0]
        corrected_bottom_x.append(float(left.points[-1, 0]))
        track_ids.append(left.track_id)

    assert len(set(track_ids)) == 1
    assert np.std(corrected_bottom_x[2:]) < np.std(raw_bottom_x[2:])
    assert result.curves[0].age == len(jitters)
    assert result.curves[0].matched_frames == len(jitters)


def test_short_loss_is_held_then_track_expires() -> None:
    corrector = PolynomialLaneCorrector(correction_config(max_missed_frames=2))
    initial = corrector.process(LaneObservation(lane_mask()), metadata(1))
    blank = np.zeros((360, 640), dtype=np.bool_)

    first_miss = corrector.process(LaneObservation(blank), metadata(2))
    second_miss = corrector.process(LaneObservation(blank), metadata(3))
    expired = corrector.process(LaneObservation(blank), metadata(4))

    assert initial.track_count == 2
    assert first_miss.track_count == 2
    assert all(curve.missed_frames == 1 for curve in first_miss.curves)
    assert all(
        missed.confidence < observed.confidence
        for missed, observed in zip(first_miss.curves, initial.curves)
    )
    assert second_miss.track_count == 2
    assert expired.track_count == 0


def test_generation_and_abrupt_scene_change_reset_track_history() -> None:
    corrector = PolynomialLaneCorrector(correction_config())
    first = corrector.process(LaneObservation(lane_mask()), metadata(1))
    second = corrector.process(LaneObservation(lane_mask(jitter=2)), metadata(2))
    new_generation = corrector.process(
        LaneObservation(lane_mask()),
        metadata(3, generation=2),
    )
    abrupt = corrector.process(
        LaneObservation(lane_mask(bases=(530,))),
        metadata(4, generation=2),
    )

    assert first.curves[0].age == 1
    assert second.curves[0].age == 2
    assert all(curve.age == 1 for curve in new_generation.curves)
    assert abrupt.track_count == 1
    assert abrupt.curves[0].age == 1
    assert abrupt.curves[0].missed_frames == 0


def test_geometry_aggregates_attributes_and_smooths_one_frame_misclassification() -> None:
    corrector = PolynomialLaneCorrector(correction_config())
    mask = lane_mask(bases=(205,))

    for sequence in range(1, 4):
        stable = corrector.process(
            attributed_observation(
                mask,
                color_index=1,
                color_confidence=0.94,
                type_index=1,
                type_confidence=0.91,
            ),
            metadata(sequence),
        )

    noisy = corrector.process(
        attributed_observation(
            mask,
            color_index=2,
            color_confidence=0.55,
            type_index=0,
            type_confidence=0.54,
        ),
        metadata(4),
    )

    assert stable.track_count == 1
    assert stable.curves[0].color == "white"
    assert stable.curves[0].color_confidence == pytest.approx(0.94, abs=0.02)
    assert stable.curves[0].lane_type == "solid"
    assert stable.curves[0].type_confidence == pytest.approx(0.91, abs=0.02)
    assert noisy.curves[0].track_id == stable.curves[0].track_id
    assert noisy.curves[0].color == "white"
    assert noisy.curves[0].lane_type == "solid"


def test_invalid_observation_is_rejected() -> None:
    corrector = PolynomialLaneCorrector(correction_config())

    with pytest.raises(LaneCorrectionError, match="dimensions"):
        corrector.process(
            LaneObservation(np.zeros((10, 10), dtype=np.bool_)),
            metadata(1),
        )


def test_curve_renderer_preserves_source_frame() -> None:
    frame = np.full((100, 160, 3), 80, dtype=np.uint8)
    original = frame.copy()
    curve = np.asarray([[20, 90], [40, 60], [70, 20]], dtype=np.int32)

    output = LaneOverlayRenderer(
        color_bgr=(0, 200, 0),
        opacity=0.5,
        line_thickness=3,
    ).render_curves(frame, [curve])

    assert np.array_equal(frame, original)
    assert not np.array_equal(output, original)
    assert np.array_equal(output[0, 0], original[0, 0])
