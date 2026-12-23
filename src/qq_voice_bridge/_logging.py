"""Logging configuration, secret redaction, and path-free storage status.

The helpers in this module are intentionally self-contained so they can be used
from the application entrypoint, tests, or diagnostics without importing the
rest of the bridge.
"""

from __future__ import annotations

import logging
import logging.handlers
import re
import sys
import threading
from pathlib import Path
from typing import Any, Iterable

__all__ = [
    "RedactingLogFilter",
    "configure_logging",
    "get_log_storage_status",
    "register_secret",
    "register_secrets",
]

_REDACTED = "[redacted]"
_DEFAULT_MAX_BYTES = 10 * 1024 * 1024
_DEFAULT_BACKUP_COUNT = 5
_MIN_MAX_BYTES = 1024
_MANAGED_ATTR = "_qvb_managed"

_REGISTERED_SECRETS: list[str] = []
_REGISTERED_SECRETS_LOCK = threading.Lock()

_AUTH_SCHEME_RE = re.compile(
    r"(?i)\b(bearer|basic)\s+(?!\[redacted\])[^\s,;\"']+"
)
_KEY_VALUE_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|admin[_-]?token|"
    r"auth[_-]?token|token|secret|password|passwd|pwd|key)\s*([:=])\s*"
    r"(?!\[redacted\])(?:\"[^\"]*\"|'[^']*'|[^\s,;&]+)"
)
_SK_TOKEN_RE = re.compile(r"(?i)\bsk-[a-z0-9_-]{4,}")


def register_secret(value: object) -> None:
    """Register an explicit secret value (at least 4 characters) for redaction."""
    if not isinstance(value, str):
        return
    secret = value.strip()
    if len(secret) < 4:
        return
    with _REGISTERED_SECRETS_LOCK:
        if secret not in _REGISTERED_SECRETS:
            _REGISTERED_SECRETS.append(secret)
            _REGISTERED_SECRETS.sort(key=len, reverse=True)


def register_secrets(values: Iterable[object] | None) -> None:
    if values is None:
        return
    if isinstance(values, str):
        register_secret(values)
        return
    for value in values:
        register_secret(value)


def _registered_secrets_snapshot() -> list[str]:
    with _REGISTERED_SECRETS_LOCK:
        return list(_REGISTERED_SECRETS)


class RedactingLogFilter(logging.Filter):
    """Remove credentials and registered secrets from log records."""

    def __init__(self, name: str = "", secrets: Iterable[object] | None = None) -> None:
        super().__init__(name or "")
        self._secrets: list[str] = []
        self.register_secrets(secrets)

    def register_secret(self, value: object) -> None:
        if not isinstance(value, str):
            return
        secret = value.strip()
        if len(secret) < 4:
            return
        if secret not in self._secrets:
            self._secrets.append(secret)
            self._secrets.sort(key=len, reverse=True)

    def register_secrets(self, values: Iterable[object] | None) -> None:
        if values is None:
            return
        if isinstance(values, str):
            self.register_secret(values)
            return
        for value in values:
            self.register_secret(value)

    def _all_secrets(self) -> list[str]:
        combined = _registered_secrets_snapshot()
        for secret in self._secrets:
            if secret not in combined:
                combined.append(secret)
        combined.sort(key=len, reverse=True)
        return combined

    def redact_text(self, text: object) -> str:
        if text is None:
            return ""
        try:
            result = text if isinstance(text, str) else str(text)
        except Exception:
            return ""
        try:
            for secret in self._all_secrets():
                if secret:
                    result = result.replace(secret, _REDACTED)
            result = _AUTH_SCHEME_RE.sub(
                lambda match: f"{match.group(1)} {_REDACTED}", result
            )
            result = _KEY_VALUE_RE.sub(
                lambda match: f"{match.group(1)}{match.group(2)}{_REDACTED}", result
            )
            result = _SK_TOKEN_RE.sub(_REDACTED, result)
        except Exception:
            return result
        return result

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            try:
                message = record.getMessage()
            except Exception:
                try:
                    message = str(record.msg)
                except Exception:
                    message = ""
                try:
                    if record.args:
                        message = f"{message} {record.args}"
                except Exception:
                    pass
            try:
                record.msg = self.redact_text(message)
                record.args = ()
            except Exception:
                pass
            try:
                exc_text = getattr(record, "exc_text", None)
                if isinstance(exc_text, str):
                    record.exc_text = self.redact_text(exc_text)
                stack_info = getattr(record, "stack_info", None)
                if isinstance(stack_info, str):
                    record.stack_info = self.redact_text(stack_info)
            except Exception:
                pass
        except Exception:
            pass
        return True


def _validate_limits(max_bytes: Any, backup_count: Any) -> tuple[int, int]:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise ValueError("max_bytes must be an integer")
    if max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    if 0 < max_bytes < _MIN_MAX_BYTES:
        raise ValueError("max_bytes must be at least 1024 (or 0 to disable rotation)")
    if isinstance(backup_count, bool) or not isinstance(backup_count, int):
        raise ValueError("backup_count must be an integer")
    if backup_count < 0:
        raise ValueError("backup_count must be non-negative")
    return int(max_bytes), int(backup_count)


def configure_logging(
    *,
    verbose: bool = False,
    log_file: str | Path | None = None,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    backup_count: int = _DEFAULT_BACKUP_COUNT,
    secrets: Iterable[str] = (),
    stream: Any = None,
    logger_obj: logging.Logger | str | None = None,
) -> logging.Logger:
    """Configure idempotent, redacting console and optional rotating-file logging."""
    max_bytes, backup_count = _validate_limits(max_bytes, backup_count)
    if isinstance(logger_obj, str):
        target = logging.getLogger(logger_obj)
    elif logger_obj is None:
        target = logging.getLogger()
    else:
        target = logger_obj

    level = logging.DEBUG if verbose else logging.INFO
    target.setLevel(level)

    # Replace only handlers installed by this module so repeated calls never
    # accumulate handlers or emit duplicate lines.
    for handler in list(target.handlers):
        if getattr(handler, _MANAGED_ATTR, False):
            target.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

    redactor = RedactingLogFilter(secrets=secrets)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")

    stream_handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(redactor)
    setattr(stream_handler, _MANAGED_ATTR, True)
    setattr(stream_handler, "_qvb_kind", "stream")
    target.addHandler(stream_handler)

    if log_file is not None and str(log_file).strip():
        path = Path(log_file)
        file_handler: logging.Handler | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.handlers.RotatingFileHandler(
                str(path),
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
        except (OSError, ValueError):
            file_handler = None
        if file_handler is not None:
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            file_handler.addFilter(redactor)
            setattr(file_handler, _MANAGED_ATTR, True)
            setattr(file_handler, "_qvb_kind", "file")
            target.addHandler(file_handler)

    return target


def _safe_basename(value: Any) -> str | None:
    if value is None:
        return None
    try:
        raw = str(value).strip()
    except Exception:
        return None
    if not raw:
        return None
    normalized = raw.replace("\\", "/").rstrip("/")
    if not normalized:
        return None
    name = normalized.rsplit("/", 1)[-1]
    return name or None


def get_log_storage_status(
    log_file: str | Path | None = None,
    *,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    backup_count: int = _DEFAULT_BACKUP_COUNT,
) -> dict[str, Any]:
    """Inspect log storage without ever exposing full filesystem paths."""
    max_bytes, backup_count = _validate_limits(max_bytes, backup_count)
    file_name = _safe_basename(log_file)
    status: dict[str, Any] = {
        "mode": "stream_only",
        "enabled": False,
        "file_name": None,
        "active_bytes": 0,
        "rotated_count": 0,
        "total_bytes": 0,
        "max_bytes": max_bytes,
        "backup_count": backup_count,
        "redaction_enabled": True,
    }
    if not file_name:
        return status

    status["mode"] = "rotating_file"
    status["enabled"] = True
    status["file_name"] = file_name

    path = Path(log_file)  # type: ignore[arg-type]
    active_bytes = 0
    try:
        if path.is_file() and not path.is_symlink():
            active_bytes = int(path.stat().st_size)
    except OSError:
        active_bytes = 0

    rotated: list[Path] = []
    try:
        if path.parent.is_dir():
            pattern = re.compile(rf"^{re.escape(file_name)}\.\d+$")
            for candidate in path.parent.iterdir():
                if not pattern.fullmatch(candidate.name):
                    continue
                try:
                    if candidate.is_symlink() or not candidate.is_file():
                        continue
                except OSError:
                    continue
                rotated.append(candidate)
    except OSError:
        rotated = []

    rotated_bytes = 0
    for candidate in rotated:
        try:
            rotated_bytes += int(candidate.stat().st_size)
        except OSError:
            continue

    status["active_bytes"] = active_bytes
    status["rotated_count"] = len(rotated)
    status["total_bytes"] = active_bytes + rotated_bytes
    return status
