from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class LaneOverlayRenderer:
    """Render one binary mask over the exact BGR frame that produced it."""

    def __init__(
        self,
        *,
        color_bgr: tuple[int, int, int] = (40, 220, 80),
        opacity: float = 0.45,
        line_thickness: int = 5,
    ) -> None:
        if not 0.0 <= opacity <= 1.0:
            raise ValueError("Lane overlay opacity must be between 0 and 1")
        if len(color_bgr) != 3 or any(value < 0 or value > 255 for value in color_bgr):
            raise ValueError("Lane overlay BGR color values must be between 0 and 255")
        if isinstance(line_thickness, bool) or not isinstance(line_thickness, int) or line_thickness < 1:
            raise ValueError("Lane overlay line thickness must be a positive integer")
        self._color = np.asarray(color_bgr, dtype=np.float32)
        self._opacity = float(opacity)
        self._line_thickness = line_thickness

    def render(self, frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
            raise ValueError("Lane overlay frame must be an HxWx3 numpy array")
        if frame_bgr.shape[2] != 3:
            raise ValueError("Lane overlay frame must contain three BGR channels")
        binary_mask = np.asarray(mask, dtype=np.bool_)
        if binary_mask.shape != frame_bgr.shape[:2]:
            raise ValueError("Lane mask dimensions must match the source frame")

        output = frame_bgr.copy()
        if binary_mask.any():
            source = output[binary_mask].astype(np.float32)
            blended = source * (1.0 - self._opacity) + self._color * self._opacity
            output[binary_mask] = np.clip(blended, 0, 255).astype(output.dtype)
        return output

    def render_curves(
        self,
        frame_bgr: np.ndarray,
        curves: Sequence[np.ndarray],
    ) -> np.ndarray:
        """Render corrected geometry without reconstructing or averaging masks."""

        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
            raise ValueError("Lane overlay frame must be an HxWx3 numpy array")
        if frame_bgr.shape[2] != 3:
            raise ValueError("Lane overlay frame must contain three BGR channels")
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("OpenCV is required to render corrected lanes") from exc

        geometry_mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        for curve in curves:
            points = np.asarray(curve)
            if points.ndim != 2 or points.shape[1] != 2:
                raise ValueError("Corrected lane curves must have Nx2 point geometry")
            if len(points) < 2:
                continue
            cv2.polylines(
                geometry_mask,
                [np.rint(points).astype(np.int32).reshape((-1, 1, 2))],
                isClosed=False,
                color=255,
                thickness=self._line_thickness,
                lineType=cv2.LINE_AA,
            )
        output = frame_bgr.copy()
        active = geometry_mask > 0
        if active.any():
            coverage = (
                geometry_mask[active].astype(np.float32) / 255.0 * self._opacity
            )
            source = output[active].astype(np.float32)
            blended = (
                source * (1.0 - coverage[:, np.newaxis])
                + self._color * coverage[:, np.newaxis]
            )
            output[active] = np.clip(blended, 0, 255).astype(output.dtype)
        return output
