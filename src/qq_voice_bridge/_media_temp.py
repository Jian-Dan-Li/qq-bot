"""Lifecycle management for explicitly recognised temporary media artifacts.

This module only ever touches the temporary/outbox artifacts that are created by
TTS synthesis and image generation:

    tts-*.wav, .tts-*.wav.tmp, draw-*.png, draw-*.jpg, draw-*.webp, .draw-*.tmp

Reference audio, user uploads, stickers, training data, model files and any
unrelated files are never inspected for deletion.
"""

from __future__ import annotations

import fnmatch
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

MANAGED_TEMP_PATTERNS: tuple[str, ...] = (
    "tts-*.wav",
    ".tts-*.wav.tmp",
    "draw-*.png",
    "draw-*.jpg",
    "draw-*.webp",
    ".draw-*.tmp",
)
_TMP_PATTERNS: tuple[str, ...] = (".tts-*.wav.tmp", ".draw-*.tmp")

DEFAULT_TEMP_TTL_SEC = 86400
DEFAULT_TEMP_MAX_BYTES = 128 * 1024 * 1024
DEFAULT_TEMP_CLEANUP_INTERVAL_SEC = 1800
DEFAULT_TEMP_ORPHAN_TMP_TTL_SEC = 300

TEMP_TTL_MIN = 1
TEMP_TTL_MAX = 604800
TEMP_MAX_BYTES_MIN = 1048576
TEMP_MAX_BYTES_MAX = 10737418240
TEMP_CLEANUP_INTERVAL_MIN = 30
TEMP_CLEANUP_INTERVAL_MAX = 86400
TEMP_ORPHAN_TMP_TTL_MIN = 1
TEMP_ORPHAN_TMP_TTL_MAX = 86400

_TEMP_POLICY_KEYS: frozenset[str] = frozenset(
    {"ttl_sec", "max_bytes", "cleanup_interval_sec", "orphan_tmp_ttl_sec"}
)
_TEMP_POLICY_RANGES: dict[str, tuple[int, int]] = {
    "ttl_sec": (TEMP_TTL_MIN, TEMP_TTL_MAX),
    "max_bytes": (TEMP_MAX_BYTES_MIN, TEMP_MAX_BYTES_MAX),
    "cleanup_interval_sec": (TEMP_CLEANUP_INTERVAL_MIN, TEMP_CLEANUP_INTERVAL_MAX),
    "orphan_tmp_ttl_sec": (TEMP_ORPHAN_TMP_TTL_MIN, TEMP_ORPHAN_TMP_TTL_MAX),
}


def is_managed_temp_name(name: str) -> bool:
    """Return True only for the explicit temp/outbox filename patterns."""
    if not isinstance(name, str) or not name:
        return False
    if "/" in name or "\\" in name:
        return False
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in MANAGED_TEMP_PATTERNS)


def _is_tmp_name(name: str) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in _TMP_PATTERNS)


def _valid_policy_value(key: str, value: Any) -> bool:
    # bool is a subclass of int; never accept it as a numeric policy value.
    if isinstance(value, bool):
        return False
    if type(value) not in (int, float):
        return False
    try:
        if not math.isfinite(value):
            return False
        low, high = _TEMP_POLICY_RANGES[key]
        return low <= value <= high
    except (OverflowError, TypeError, ValueError):
        return False


def temp_policy_defaults(config: Any = None) -> dict[str, Any]:
    """Return the effective default temp-media policy for a config."""
    ttl_sec: Any = DEFAULT_TEMP_TTL_SEC
    max_bytes: Any = DEFAULT_TEMP_MAX_BYTES
    cleanup_interval_sec: Any = DEFAULT_TEMP_CLEANUP_INTERVAL_SEC
    orphan_tmp_ttl_sec: Any = DEFAULT_TEMP_ORPHAN_TMP_TTL_SEC

    if config is not None:
        candidate_ttl = getattr(config, "uncertain_file_retention_sec", ttl_sec)
        if _valid_policy_value("ttl_sec", candidate_ttl):
            ttl_sec = candidate_ttl
        candidate_max = getattr(config, "temp_max_bytes", max_bytes)
        if _valid_policy_value("max_bytes", candidate_max):
            max_bytes = candidate_max
        candidate_interval = getattr(config, "temp_cleanup_interval_sec", cleanup_interval_sec)
        if _valid_policy_value("cleanup_interval_sec", candidate_interval):
            cleanup_interval_sec = candidate_interval
        candidate_orphan = getattr(config, "temp_orphan_tmp_ttl_sec", orphan_tmp_ttl_sec)
        if _valid_policy_value("orphan_tmp_ttl_sec", candidate_orphan):
            orphan_tmp_ttl_sec = candidate_orphan

    return {
        "ttl_sec": ttl_sec,
        "max_bytes": max_bytes,
        "cleanup_interval_sec": cleanup_interval_sec,
        "orphan_tmp_ttl_sec": orphan_tmp_ttl_sec,
    }


def validate_temp_policy(patch: Any) -> dict[str, Any]:
    """Validate a (partial) temp-media policy patch."""
    if not isinstance(patch, dict) or patch.keys() - _TEMP_POLICY_KEYS:
        raise ValueError("临时媒体策略字段无效。")
    result: dict[str, Any] = {}
    for key, value in patch.items():
        if not _valid_policy_value(key, value):
            raise ValueError(f"{key} 设置无效。")
        result[key] = value
    return result


def merge_temp_policy(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    return {**base, **patch}


class _LeaseContext:
    def __init__(self, manager: "TempMediaManager", path: Path | str) -> None:
        self._manager = manager
        self._path = path

    def __enter__(self) -> Path:
        return self._manager.acquire(self._path)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._manager.release(self._path)
        return False

    async def __aenter__(self) -> Path:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return self.__exit__(exc_type, exc, tb)


class TempMediaManager:
    """Thread-safe lifecycle manager for managed temp/outbox media files."""

    def __init__(
        self,
        outbox_dir: Path | str,
        settings: Any = None,
        config: Any = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._outbox_dir = Path(outbox_dir)
        self._settings = settings
        self._config = config
        # Resolve time.time() lazily so tests monkeypatching time.time work.
        self._clock: Callable[[], float] = clock or (lambda: time.time())
        self._lock = threading.RLock()
        self._leases: dict[Path, int] = {}
        self._cleaned_total = 0
        self._quota_evicted_total = 0
        self._orphan_cleaned_total = 0
        self._last_cleanup_at: float | None = None

    @property
    def outbox_dir(self) -> Path:
        return self._outbox_dir

    def _normalize(self, path: Path | str) -> Path:
        try:
            return Path(path).resolve(strict=False)
        except (OSError, RuntimeError):
            return Path(os.path.abspath(os.fspath(path)))

    def is_managed(self, path: Path | str) -> bool:
        candidate = Path(path)
        if not is_managed_temp_name(candidate.name):
            return False
        try:
            return candidate.parent.resolve(strict=False) == self._outbox_dir.resolve(strict=False)
        except (OSError, RuntimeError):
            return False

    # --- lease/pin protection -------------------------------------------------

    def acquire(self, path: Path | str) -> Path:
        key = self._normalize(path)
        with self._lock:
            self._leases[key] = self._leases.get(key, 0) + 1
        return key

    def release(self, path: Path | str) -> None:
        key = self._normalize(path)
        with self._lock:
            count = self._leases.get(key, 0)
            if count <= 1:
                self._leases.pop(key, None)
            else:
                self._leases[key] = count - 1

    def lease(self, path: Path | str) -> _LeaseContext:
        return _LeaseContext(self, path)

    def is_leased(self, path: Path | str) -> bool:
        key = self._normalize(path)
        with self._lock:
            return self._leases.get(key, 0) > 0

    # --- policy ---------------------------------------------------------------

    def policy(self) -> dict[str, Any]:
        defaults = temp_policy_defaults(self._config)
        settings = self._settings
        if settings is None:
            return defaults
        getter = getattr(settings, "get_temp_policy", None)
        if not callable(getter):
            return defaults
        try:
            policy = getter(self._config)
        except TypeError:
            try:
                policy = getter()
            except Exception:
                return defaults
        except Exception:
            return defaults
        if not isinstance(policy, dict):
            return defaults
        merged = dict(defaults)
        for key in _TEMP_POLICY_KEYS:
            if key in policy and _valid_policy_value(key, policy[key]):
                merged[key] = policy[key]
        return merged

    # --- filesystem helpers ---------------------------------------------------

    def _scan_locked(self) -> list[tuple[Path, int, float]]:
        entries: list[tuple[Path, int, float]] = []
        try:
            with os.scandir(self._outbox_dir) as iterator:
                for entry in iterator:
                    if not is_managed_temp_name(entry.name):
                        continue
                    try:
                        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                            continue
                        stat = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    entries.append(
                        (Path(entry.path), int(stat.st_size), float(stat.st_mtime))
                    )
        except (FileNotFoundError, NotADirectoryError):
            return []
        except OSError:
            return []
        return entries

    def _unlink_locked(self, path: Path) -> bool:
        try:
            path.unlink(missing_ok=True)
            return True
        except OSError as exc:
            logger.warning("Failed to remove temp media file (%s).", type(exc).__name__)
            return False

    @staticmethod
    def _coerce_override(
        value: Any, fallback: int | float, *, allow_zero: bool = True
    ) -> float:
        if value is None:
            return float(fallback)
        if isinstance(value, bool) or type(value) not in (int, float):
            raise ValueError("临时媒体清理参数无效。")
        try:
            number = float(value)
        except OverflowError:
            raise ValueError("临时媒体清理参数无效。") from None
        if not math.isfinite(number) or number < 0 or (not allow_zero and number == 0):
            raise ValueError("临时媒体清理参数无效。")
        return number

    # --- lifecycle operations -------------------------------------------------

    def recover_orphans(
        self,
        now: float | None = None,
        *,
        max_age_sec: int | float | None = None,
    ) -> int:
        """Startup recovery for leftovers from an abnormal previous exit."""
        current = float(now) if now is not None else float(self._clock())
        policy = self.policy()
        ttl_sec = float(policy["ttl_sec"])
        orphan_ttl = float(policy["orphan_tmp_ttl_sec"])
        if max_age_sec is not None:
            tmp_ttl = self._coerce_override(max_age_sec, orphan_ttl, allow_zero=True)
        elif (
            self._settings is None
            and self._config is None
            and orphan_ttl == float(DEFAULT_TEMP_ORPHAN_TMP_TTL_SEC)
        ):
            # Unconfigured legacy managers reclaimed crash leftovers immediately.
            tmp_ttl = 0.0
        else:
            tmp_ttl = orphan_ttl
        removed = 0
        with self._lock:
            for path, _size, mtime in self._scan_locked():
                key = self._normalize(path)
                if self._leases.get(key, 0) > 0:
                    continue
                threshold = tmp_ttl if _is_tmp_name(path.name) else ttl_sec
                if (current - mtime) >= threshold:
                    if self._unlink_locked(path):
                        removed += 1
                        self._orphan_cleaned_total += 1
            self._last_cleanup_at = current
        return removed

    def cleanup(
        self,
        now: float | None = None,
        ttl_sec: int | float | None = None,
        max_bytes: int | float | None = None,
    ) -> int:
        """Delete expired managed files, then evict oldest non-leased files if over quota."""
        current = float(now) if now is not None else float(self._clock())
        policy = self.policy()
        eff_ttl = self._coerce_override(ttl_sec, policy["ttl_sec"], allow_zero=True)
        eff_max = self._coerce_override(max_bytes, policy["max_bytes"], allow_zero=True)
        orphan_ttl = float(policy["orphan_tmp_ttl_sec"])
        removed = 0

        with self._lock:
            remaining: list[tuple[Path, int, float]] = []
            for path, size, mtime in self._scan_locked():
                key = self._normalize(path)
                threshold = orphan_ttl if _is_tmp_name(path.name) else eff_ttl
                if (current - mtime) >= threshold and self._leases.get(key, 0) <= 0:
                    if self._unlink_locked(path):
                        removed += 1
                        self._cleaned_total += 1
                        continue
                remaining.append((path, size, mtime))

            total = sum(size for _path, size, _mtime in remaining)
            if total > eff_max:
                candidates: list[tuple[float, str, Path, int]] = []
                for path, size, mtime in remaining:
                    key = self._normalize(path)
                    if self._leases.get(key, 0) > 0:
                        continue
                    candidates.append((mtime, path.name, path, size))
                candidates.sort(key=lambda item: (item[0], item[1]))
                for _mtime, _name, path, size in candidates:
                    if total <= eff_max:
                        break
                    if self._unlink_locked(path):
                        total -= size
                        removed += 1
                        self._quota_evicted_total += 1
            self._last_cleanup_at = current
        return removed

    def cleanup_expired_files(
        self,
        retention_sec: int | float | None = None,
        *,
        now: float | None = None,
    ) -> int:
        """Legacy-compatible TTL cleanup using one threshold for all managed files."""
        current = float(now) if now is not None else float(self._clock())
        if retention_sec is None:
            retention_sec = self.policy()["ttl_sec"]
        ttl = float(retention_sec)
        removed = 0
        with self._lock:
            for path, _size, mtime in self._scan_locked():
                key = self._normalize(path)
                if (current - mtime) >= ttl and self._leases.get(key, 0) <= 0:
                    if self._unlink_locked(path):
                        removed += 1
                        self._cleaned_total += 1
            self._last_cleanup_at = current
        return removed

    # --- metrics --------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Return a path-free live metrics snapshot."""
        policy = self.policy()
        with self._lock:
            entries = self._scan_locked()
            total_bytes = sum(size for _path, size, _mtime in entries)
            return {
                "file_count": len(entries),
                "total_bytes": total_bytes,
                "active_leases": sum(self._leases.values()),
                "max_bytes": policy["max_bytes"],
                "ttl_sec": policy["ttl_sec"],
                "cleaned_total": self._cleaned_total,
                "quota_evicted_total": self._quota_evicted_total,
                "orphan_cleaned_total": self._orphan_cleaned_total,
                "last_cleanup_at": self._last_cleanup_at,
            }
