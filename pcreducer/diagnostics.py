"""Best-effort local diagnostics without point data or metadata payloads.

Each process owns its rotating file so GUI and worker rotation cannot race.
Set PCR_LOG_DIR to redirect logs (for example, into a test temporary directory).
"""
from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import threading
import time
import traceback


MAX_LOG_BYTES = 2 * 1024 * 1024
BACKUP_COUNT = 2
STAGE_INTERVAL_SECONDS = 30.0
_lock = threading.RLock()
_logger = None
_logger_key = None
_log_path = None
_last_stages = {}


class _QuietRotatingHandler(RotatingFileHandler):
    failed = False

    def emit(self, record):
        self.failed = False
        super().emit(record)

    def handleError(self, record):
        # Logging must never raise, print an additional exception, or interrupt
        # reduction when a directory disappears or the output disk becomes full.
        self.failed = True


def _get_logger():
    global _logger, _logger_key, _log_path
    try:
        directory = Path(os.environ.get("PCR_LOG_DIR") or Path(__file__).resolve().parent.parent / "logs").expanduser()
        key = (str(directory.absolute()), os.getpid())
        with _lock:
            if key == _logger_key:
                return _logger
            if _logger is not None:
                for handler in tuple(_logger.handlers):
                    handler.close()
                    _logger.removeHandler(handler)
            _logger, _log_path, _logger_key = None, None, key
            _last_stages.clear()
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"point-cloud-reducer-{os.getpid()}.log"
            handler = _QuietRotatingHandler(path, maxBytes=MAX_LOG_BYTES, backupCount=BACKUP_COUNT,
                                            encoding="utf-8", errors="backslashreplace")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger = logging.Logger(f"point-cloud-reducer.diagnostics.{os.getpid()}", logging.INFO)
            logger.propagate = False
            logger.addHandler(handler)
            _logger, _log_path = logger, str(path.absolute())
            return logger
    except Exception:
        return None


def get_log_path():
    """Return the current process log path, or None when logs cannot be opened."""
    try:
        logger = _get_logger()
        return _log_path if logger is not None and not any(getattr(h, 'failed', False) for h in logger.handlers) else None
    except Exception:
        return None


def _scalar(value, limit=8192):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value[:limit] if isinstance(value, str) else value
    if isinstance(value, os.PathLike):
        return os.fsdecode(value)[:limit]
    return None


def log_event(event):
    """Log only diagnostic fields; never serialize an entire worker event."""
    try:
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind not in {"stage", "result", "error", "warning"}:
            return
        logger = _get_logger()
        if logger is None:
            return
        with _lock:
            if kind == "stage":
                source, phase = _scalar(event.get("file")), _scalar(event.get("phase"))
                now = time.monotonic()
                previous = _last_stages.get(source)
                if previous and previous[0] == phase and now - previous[1] < STAGE_INTERVAL_SECONDS:
                    return
                if len(_last_stages) >= 64 and source not in _last_stages:
                    _last_stages.clear()
                _last_stages[source] = (phase, now)
            record = {"type": kind}
            for key in ("file", "status", "phase", "error_type", "error_path"):
                if key in event:
                    record[key] = _scalar(event[key])
            is_error = kind in {"error", "warning"} or event.get("status") == "error"
            if is_error:
                if "message" in event:
                    record["message"] = _scalar(event["message"], 8192)
                detail = event.get("traceback", event.get("error_traceback"))
                if isinstance(detail, str):
                    record["traceback"] = detail[-65536:]
            logger.log(logging.ERROR if is_error else logging.INFO,
                       json.dumps(record, ensure_ascii=False, allow_nan=False))
    except Exception:
        # Includes malformed event fields and logger/formatter failures.
        return


def log_exception(context, exc_info=True):
    """Record a traceback without locals; accept an exception or exc_info tuple."""
    try:
        if exc_info is True:
            info = sys.exc_info()
        elif isinstance(exc_info, BaseException):
            info = (type(exc_info), exc_info, exc_info.__traceback__)
        elif isinstance(exc_info, tuple) and len(exc_info) == 3:
            info = exc_info
        else:
            info = (None, None, None)
        exc = info[1]
        event = {"type": "error", "phase": _scalar(context), "error_type": type(exc).__name__ if exc else None,
                 "message": str(exc) if exc else "Unhandled error"}
        if exc is not None:
            event["traceback"] = "".join(traceback.format_exception(*info))
            filename = getattr(exc, "filename", None)
            if filename is not None:
                event["error_path"] = os.fsdecode(filename)
        log_event(event)
    except Exception:
        return


def install_exception_hook():
    """Persist uncaught GUI exceptions while retaining the existing hook."""
    try:
        previous = sys.excepthook
        if getattr(previous, "_pcr_diagnostics_hook", False):
            return

        def hook(exc_type, value, tb):
            log_exception("gui_unhandled", (exc_type, value, tb))
            previous(exc_type, value, tb)

        hook._pcr_diagnostics_hook = True
        sys.excepthook = hook
    except Exception:
        return
