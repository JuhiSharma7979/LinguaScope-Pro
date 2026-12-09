"""Structured logging.

    from linguascope_core.logs import get_logger
    log = get_logger(__name__)
    log.info("translation.done", provider="hf", latency_ms=120)

LOG_FORMAT=json prints one JSON object per line (good for servers);
the default prints ``event key=value ...``.
"""

from __future__ import annotations

import json
import logging
import sys
import time

_CONFIGURED = False


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}) or {})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class _TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, "fields", {}) or {}
        extras = " ".join(f"{k}={v!r}" if isinstance(v, str) and " " in v else f"{k}={v}"
                          for k, v in fields.items())
        base = f"{record.levelname[:4]} {record.name}: {record.getMessage()}"
        out = f"{base} {extras}".rstrip()
        if record.exc_info:
            out += "\n" + self.formatException(record.exc_info)
        return out


def configure_logging(level: str | None = None, fmt: str | None = None) -> None:
    global _CONFIGURED
    from .config import get_settings

    settings = get_settings()
    level = (level or settings.log_level or "INFO").upper()
    fmt = (fmt or settings.log_format or "text").lower()
    root = logging.getLogger("linguascope")
    root.setLevel(getattr(logging, level, logging.INFO))
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JsonFormatter() if fmt == "json" else _TextFormatter())
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


class StructuredLogger:
    """Thin wrapper so callers can pass fields as keyword arguments."""

    def __init__(self, name: str):
        self._log = logging.getLogger(name if name.startswith("linguascope") else f"linguascope.{name}")

    def _emit(self, level: int, event: str, exc_info=None, **fields):
        if not _CONFIGURED:
            configure_logging()
        if self._log.isEnabledFor(level):
            self._log.log(level, event, exc_info=exc_info, extra={"fields": fields})

    def debug(self, event: str, **fields):
        self._emit(logging.DEBUG, event, **fields)

    def info(self, event: str, **fields):
        self._emit(logging.INFO, event, **fields)

    def warning(self, event: str, **fields):
        self._emit(logging.WARNING, event, **fields)

    def error(self, event: str, exc_info=None, **fields):
        self._emit(logging.ERROR, event, exc_info=exc_info, **fields)


def get_logger(name: str) -> StructuredLogger:
    return StructuredLogger(name)
