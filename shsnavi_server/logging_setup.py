from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from shsnavi_server.config import LoggingSettings

_HANDLER_MARKER = "_shsnavi_managed_handler"


def configure_logging(settings: LoggingSettings) -> Path:
    """Configure console and rotating UTF-8 file logging for the server."""

    settings.directory.mkdir(parents=True, exist_ok=True)
    log_path = settings.directory / "server.log"
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s - %(message)s"
    )

    shutdown_logging()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    setattr(console_handler, _HANDLER_MARKER, True)

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=settings.max_file_mb * 1024 * 1024,
        backupCount=settings.backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    setattr(file_handler, _HANDLER_MARKER, True)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    return log_path


def shutdown_logging() -> None:
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            root_logger.removeHandler(handler)
            handler.flush()
            handler.close()
