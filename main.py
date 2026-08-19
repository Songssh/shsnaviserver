from __future__ import annotations

import sys

import uvicorn

from shsnavi_server.config import ConfigurationError, load_settings


def main() -> None:
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    from shsnavi_server.app import create_app

    port = settings.server.port
    print("SHSNavi Vehicle Server")
    print(f"Dashboard: http://localhost:{port}")
    print(f"Models:    http://localhost:{port}/models")
    print(f"Voices:    http://localhost:{port}/voices")
    print(f"Debug:     http://localhost:{port}/debug")
    print(f"Legacy:    http://localhost:{port}/control (Debug Console alias)")
    print(f"Android:   ws://<server-ip>:{port}/ws/android")
    uvicorn.run(
        create_app(settings),
        host=settings.server.host,
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
