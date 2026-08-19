from __future__ import annotations

import numpy as np


class LaneOverlayRenderer:
    """Render one binary mask over the exact BGR frame that produced it."""

    def __init__(
        self,
        *,
        color_bgr: tuple[int, int, int] = (40, 220, 80),
        opacity: float = 0.45,
    ) -> None:
        if not 0.0 <= opacity <= 1.0:
            raise ValueError("Lane overlay opacity must be between 0 and 1")
        if len(color_bgr) != 3 or any(value < 0 or value > 255 for value in color_bgr):
            raise ValueError("Lane overlay BGR color values must be between 0 and 255")
        self._color = np.asarray(color_bgr, dtype=np.float32)
        self._opacity = float(opacity)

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
