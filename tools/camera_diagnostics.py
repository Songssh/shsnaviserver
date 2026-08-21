from __future__ import annotations

import argparse
import json
import platform
import time
from typing import Any

try:
    import cv2  # type: ignore[import-not-found]
except ImportError as exc:  # pragma: no cover - manual tool dependency
    raise SystemExit(
        "OpenCV is required. Run this tool with the SHSNavi Server virtual environment."
    ) from exc


def decode_fourcc(raw: float) -> str | None:
    value = int(round(raw))
    if value <= 0:
        return None
    decoded = "".join(chr((value >> (8 * offset)) & 0xFF) for offset in range(4))
    return decoded if decoded.isprintable() and decoded.strip("\x00 ") else None


def backend_name(capture: Any, fallback: str) -> str:
    getter = getattr(capture, "getBackendName", None)
    if callable(getter):
        try:
            name = str(getter()).strip()
        except Exception:
            pass
        else:
            if name:
                return name
    return fallback


def inspect_backend(
    *,
    index: int,
    key: str,
    code: int,
    reads: int,
    duration_seconds: float,
    requested: dict[str, float | int] | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "index": index,
        "backend_requested": key,
        "opened": False,
        "requested": requested,
    }
    capture = cv2.VideoCapture(index, code)
    try:
        result["opened"] = bool(capture.isOpened())
        result["backend_actual"] = backend_name(capture, key.upper())
        if not result["opened"]:
            return result

        set_results: dict[str, bool] = {}
        if requested is not None:
            for label, property_id in (
                ("width", cv2.CAP_PROP_FRAME_WIDTH),
                ("height", cv2.CAP_PROP_FRAME_HEIGHT),
                ("fps", cv2.CAP_PROP_FPS),
            ):
                set_results[label] = bool(
                    capture.set(property_id, float(requested[label]))
                )
        result["set_accepted"] = set_results
        result["reported"] = {
            "width": capture.get(cv2.CAP_PROP_FRAME_WIDTH),
            "height": capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
            "fps": capture.get(cv2.CAP_PROP_FPS),
            "fourcc": decode_fourcc(capture.get(cv2.CAP_PROP_FOURCC)),
        }

        started = time.perf_counter()
        completion_times: list[float] = []
        read_latencies_ms: list[float] = []
        failures = 0
        shapes: set[tuple[int, ...]] = set()
        while len(read_latencies_ms) < reads:
            read_started = time.perf_counter()
            try:
                readable, frame = capture.read()
            except Exception as exc:  # pragma: no cover - driver-specific
                readable, frame = False, None
                result["last_read_error"] = str(exc)
            completed = time.perf_counter()
            read_latencies_ms.append((completed - read_started) * 1000.0)
            shape = getattr(frame, "shape", None)
            valid = bool(
                readable
                and frame is not None
                and getattr(frame, "size", 0) > 0
                and isinstance(shape, tuple)
                and len(shape) >= 2
                and int(shape[0]) > 0
                and int(shape[1]) > 0
            )
            if valid:
                completion_times.append(completed)
                shapes.add(tuple(int(value) for value in shape))
            else:
                failures += 1
            if completed - started >= duration_seconds:
                break

        actual_fps = None
        if len(completion_times) >= 2:
            elapsed = completion_times[-1] - completion_times[0]
            if elapsed > 0:
                actual_fps = (len(completion_times) - 1) / elapsed
        ordered_latencies = sorted(read_latencies_ms)
        result.update(
            {
                "reads": len(read_latencies_ms),
                "successes": len(completion_times),
                "failures": failures,
                "actual_fps": round(actual_fps, 3) if actual_fps is not None else None,
                "read_latency_ms": {
                    "min": round(ordered_latencies[0], 3)
                    if ordered_latencies
                    else None,
                    "median": round(
                        ordered_latencies[len(ordered_latencies) // 2],
                        3,
                    )
                    if ordered_latencies
                    else None,
                    "max": round(ordered_latencies[-1], 3)
                    if ordered_latencies
                    else None,
                    "samples": [round(value, 3) for value in read_latencies_ms[:10]],
                },
                "frame_shapes": [list(shape) for shape in sorted(shapes)],
            }
        )
        return result
    finally:
        capture.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare OpenCV camera backends and frame-read health.",
    )
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument(
        "--backend",
        choices=("all", "dshow", "msmf", "any"),
        default="all",
    )
    parser.add_argument("--reads", type=int, default=60)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--fps", type=float)
    args = parser.parse_args()
    if args.index < 0:
        parser.error("--index must be non-negative")
    if args.reads < 1:
        parser.error("--reads must be positive")
    if args.duration <= 0:
        parser.error("--duration must be positive")
    supplied_format = (args.width, args.height, args.fps)
    if any(value is not None for value in supplied_format) and not all(
        value is not None for value in supplied_format
    ):
        parser.error("--width, --height and --fps must be supplied together")
    return args


def main() -> None:
    args = parse_args()
    requested = (
        {"width": args.width, "height": args.height, "fps": args.fps}
        if args.width is not None
        else None
    )
    available = {
        "dshow": int(getattr(cv2, "CAP_DSHOW", 700)),
        "msmf": int(getattr(cv2, "CAP_MSMF", 1400)),
        "any": int(getattr(cv2, "CAP_ANY", 0)),
    }
    if args.backend == "all":
        keys = ("dshow", "msmf") if platform.system() == "Windows" else ("any",)
    else:
        keys = (args.backend,)

    for key in keys:
        result = inspect_backend(
            index=args.index,
            key=key,
            code=available[key],
            reads=args.reads,
            duration_seconds=args.duration,
            requested=requested,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
