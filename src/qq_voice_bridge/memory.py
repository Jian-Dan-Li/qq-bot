from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Literal, cast

from .models import ChatMessage, utc_now_iso


logger = logging.getLogger(__name__)
Sessions = dict[str, list[dict[str, Any]]]


class ConversationMemoryStore:
    """Persists bounded per-(account, chat) multi-turn conversation history with TTL."""

    _MAX_CHAT_CLEAR_GENERATIONS = 2048
    _ORPHAN_TMP_MAX_AGE_SEC = 60.0

    def __init__(
        self,
        memory_path: Path,
        *,
        max_turns: int = 10,
        ttl_sec: int = 7200,
    ) -> None:
        self._path = memory_path
        self._max_messages = max(2, max_turns * 2)
        self._ttl_sec = max(60, ttl_sec)
        self._lock = threading.RLock()
        self._sessions: dict[str, list[dict[str, Any]]] = {}
        self._clear_generation = 0
        self._account_clear_generations: dict[str, int] = {}
        self._chat_clear_generations: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._has_unpersisted_prune = False
        self._load()
        self._sweep_orphan_temps()

    @staticmethod
    def _session_key(account_id: str, chat_key: str) -> str:
        return f"{account_id.strip()}:{chat_key.strip()}"

    def _load(self) -> None:
        try:
            self._sessions = self._read_sessions()
        except FileNotFoundError:
            self._sessions = {}
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            self._load_failed = True
            logger.warning("Cannot load memory %s; blocking writes until recovery: %s", self._path, exc)
            return
        self._load_failed = False

    def _ensure_loaded_locked(self) -> None:
        if self._load_failed:
            self._load()
            if self._load_failed:
                raise OSError(f"Cannot safely overwrite unreadable memory file {self._path}")

    def _read_sessions(self) -> Sessions:
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("sessions"), dict):
            raise ValueError("Expected a memory object containing sessions")
        sessions = raw["sessions"]
        parsed: dict[str, list[dict[str, Any]]] = {}
        for key, items in sessions.items():
            if not isinstance(items, list):
                logger.warning("Ignoring invalid memory session %r", key)
                continue
            clean_items = []
            for index, item in enumerate(items):
                if isinstance(item, dict):
                    ts = item.get("ts", time.time())
                    if (
                        item.get("role") in ("user", "assistant")
                        and isinstance(item.get("content"), str)
                        and item["content"].strip()
                        and isinstance(ts, (int, float))
                        and not isinstance(ts, bool)
                        and -sys.float_info.max <= ts <= sys.float_info.max
                    ):
                        entry: dict[str, Any] = {
                            "role": item["role"], "content": item["content"], "ts": float(ts),
                            "timestamp": str(item.get("timestamp", utc_now_iso())),
                        }
                        ph = item.get("persona_hash")
                        if isinstance(ph, str) and ph.strip():
                            entry["persona_hash"] = ph.strip()[:32]
                        source_memory_id = item.get("source_memory_id")
                        if isinstance(source_memory_id, str) and 0 < len(source_memory_id) <= 256:
                            entry["source_memory_id"] = source_memory_id
                        clean_items.append(entry)
                        continue
                logger.warning("Ignoring invalid memory item %s in session %r", index, key)
            if clean_items:
                parsed[str(key)] = clean_items[-self._max_messages :]
        if self._prune_expired_locked(parsed, time.time()):
            self._has_unpersisted_prune = True
        return parsed

    def _prune_expired_locked(self, sessions: Sessions, now: float) -> bool:
        changed = False
        cutoff = now - self._ttl_sec
        for key in list(sessions.keys()):
            items = sessions[key]
            kept = [m for m in items if float(m.get("ts", 0.0)) >= cutoff]
            if len(kept) != len(items):
                changed = True
            if kept:
                sessions[key] = kept[-self._max_messages :]
            else:
                del sessions[key]
                changed = True
        return changed

    def get_history(
        self, account_id: str, chat_key: str, *, persona_hash: str | None = None
    ) -> list[ChatMessage]:
        key = self._session_key(account_id, chat_key)
        expected_ph = (persona_hash or "").strip()
        with self._lock:
            if self._prune_expired_locked(self._sessions, time.time()):
                self._has_unpersisted_prune = True
            items = self._sessions.get(key, [])
            result: list[ChatMessage] = []
            for item in items:
                if (
                    expected_ph
                    and item.get("role") == "assistant"
                    and item.get("persona_hash")
                    and item.get("persona_hash") != expected_ph
                ):
                    continue
                result.append(
                    ChatMessage(
                        role=cast(Literal["user", "assistant"], item["role"]),
                        content=str(item["content"]),
                        timestamp=str(item.get("timestamp", "")),
                    )
                )
            return result

    def append_turn(
        self,
        account_id: str,
        chat_key: str,
        user_text: str,
        assistant_text: str,
        *,
        expected_generation: tuple[int, int, int] | None = None,
        persona_hash: str = "",
        source_memory_id: str = "",
    ) -> None:
        u = user_text.strip()
        a = assistant_text.strip()
        if not u or not a:
            return

        key = self._session_key(account_id, chat_key)
        now = time.time()
        ts_str = utc_now_iso()
        clean_ph = persona_hash.strip()[:32]
        with self._lock:
            if (
                expected_generation is not None
                and expected_generation != self.get_clear_generation(account_id, chat_key)
            ):
                return
            self._ensure_loaded_locked()
            candidate = self._sessions.copy()
            self._prune_expired_locked(candidate, now)
            items = list(candidate.get(key, []))
            items.append({"role": "user", "content": u, "ts": now, "timestamp": ts_str})
            assistant_item: dict[str, Any] = {
                "role": "assistant", "content": a, "ts": now, "timestamp": ts_str,
            }
            if clean_ph:
                assistant_item["persona_hash"] = clean_ph
            if source_memory_id and len(source_memory_id) <= 256:
                items[-1]["source_memory_id"] = source_memory_id
                assistant_item["source_memory_id"] = source_memory_id
            items.append(assistant_item)
            candidate[key] = items[-self._max_messages :]
            self._write_atomic_locked(candidate)

    def get_clear_generation(self, account_id: str, chat_key: str) -> tuple[int, int, int]:
        """Capture the clear generations for a turn before awaiting its reply."""
        account = account_id.strip()
        chat = (account, chat_key.strip())
        with self._lock:
            chat_generation = self._chat_clear_generations.get(chat, 0)
            if chat in self._chat_clear_generations:
                self._chat_clear_generations.move_to_end(chat)
            return (
                self._clear_generation,
                self._account_clear_generations.get(account, 0),
                chat_generation,
            )

    def _bump_chat_clear_generation_locked(self, chat: tuple[str, str]) -> int:
        generation = self._chat_clear_generations.get(chat, 0) + 1
        self._chat_clear_generations[chat] = generation
        self._chat_clear_generations.move_to_end(chat)
        while len(self._chat_clear_generations) > self._MAX_CHAT_CLEAR_GENERATIONS:
            self._chat_clear_generations.popitem(last=False)
        return generation

    def _sweep_orphan_temps(
        self,
        *,
        min_age_sec: float = _ORPHAN_TMP_MAX_AGE_SEC,
        now: float | None = None,
    ) -> int:
        """Best-effort cleanup of stale atomic-write temp files left by a crash."""
        parent = self._path.parent
        prefix = f".{self._path.name}."
        try:
            if not parent.is_dir():
                return 0
            entries = list(parent.iterdir())
        except OSError:
            return 0
        current = time.time() if now is None else float(now)
        removed = 0
        for candidate in entries:
            name = candidate.name
            if not (name.startswith(prefix) and name.endswith(".tmp")):
                continue
            try:
                info = candidate.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            if current - info.st_mtime < min_age_sec:
                continue
            try:
                candidate.unlink()
                removed += 1
            except OSError:
                continue
        return removed

    @contextmanager
    def guard_generation(self, account_id, chat_key, expected):
        """Serialize a related SQLite write with short-memory invalidation."""
        with self._lock:
            yield expected == self.get_clear_generation(account_id, chat_key)

    @staticmethod
    def _revision(key: str, items: list[dict[str, Any]]) -> str:
        return hashlib.sha256(json.dumps([key, items]).encode()).hexdigest()

    def session_snapshot(self, account_id: str, chat_key: str) -> tuple[list[ChatMessage], str]:
        with self._lock:
            messages = self.get_history(account_id, chat_key)
            key = self._session_key(account_id, chat_key)
            return messages, self._revision(key, self._sessions.get(key, []))

    def delete_message(
        self, account_id: str, chat_key: str, index: int, *, expected_revision: str,
        on_deleted: Callable[[str], None] | None = None,
    ) -> bool:
        """Delete only from the snapshot whose indices the caller saw."""
        if not isinstance(expected_revision, str) or not expected_revision.strip():
            raise ValueError("请提供有效的会话版本。")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("消息索引必须为非负整数。")
        key = self._session_key(account_id, chat_key)
        chat = (account_id.strip(), chat_key.strip())
        with self._lock:
            self._ensure_loaded_locked()
            candidate = self._sessions.copy()
            self._prune_expired_locked(candidate, time.time())
            items = list(candidate.get(key, []))
            if expected_revision != self._revision(key, items):
                raise ValueError("会话已变化，请重新展开后再删除。")
            if index >= len(items):
                return False
            removed = items.pop(index)
            if items:
                candidate[key] = items
            else:
                del candidate[key]
            self._write_atomic_locked(candidate)
            self._bump_chat_clear_generation_locked(chat)
        if on_deleted is not None:
            on_deleted(removed.get("source_memory_id", ""))
        return True

    def clear_chat(self, account_id: str, chat_key: str) -> int:
        key = self._session_key(account_id, chat_key)
        chat = (account_id.strip(), chat_key.strip())
        with self._lock:
            self._ensure_loaded_locked()
            candidate = self._sessions.copy()
            pruned = self._prune_expired_locked(candidate, time.time())
            removed = len(candidate.pop(key, []))
            if removed or pruned or self._has_unpersisted_prune:
                self._write_atomic_locked(candidate)
            self._bump_chat_clear_generation_locked(chat)
            return removed

    def clear_all(self, account_id: str | None = None) -> int:
        with self._lock:
            self._ensure_loaded_locked()
            account = account_id.strip() if account_id is not None else None
            base = self._sessions.copy()
            pruned = self._prune_expired_locked(base, time.time())
            candidate = {
                key: items for key, items in base.items()
                if account is not None and not key.startswith(f"{account}:")
            }
            removed = sum(len(items) for key, items in base.items() if key not in candidate)
            if removed or pruned or self._has_unpersisted_prune:
                self._write_atomic_locked(candidate)
            if account is None:
                self._clear_generation += 1
                self._account_clear_generations.clear()
                self._chat_clear_generations.clear()
            else:
                self._account_clear_generations[account] = (
                    self._account_clear_generations.get(account, 0) + 1
                )
            return removed

    def summary(self, account_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if self._prune_expired_locked(self._sessions, time.time()):
                self._has_unpersisted_prune = True
            rows: list[dict[str, Any]] = []
            prefix = f"{account_id.strip()}:" if account_id else None
            for key, items in self._sessions.items():
                if prefix and not key.startswith(prefix):
                    continue
                acct, _, chat_key = key.partition(":")
                last = items[-1]
                rows.append(
                    {
                        "account_id": acct,
                        "chat_key": chat_key,
                        "messages": len(items),
                        "revision": self._revision(key, items),
                        "turns": len(items) // 2,
                        "last_timestamp": last.get("timestamp", ""),
                        "last_preview": str(last.get("content", ""))[:50],
                    }
                )
            rows.sort(key=lambda r: str(r["last_timestamp"]), reverse=True)
            return rows

    def _write_atomic_locked(self, candidate: Sessions) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"sessions": candidate}, ensure_ascii=False, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self._path.name}.",
            suffix=".tmp",
            dir=str(self._path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self._path)
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise
        self._sessions = candidate
        self._has_unpersisted_prune = False
