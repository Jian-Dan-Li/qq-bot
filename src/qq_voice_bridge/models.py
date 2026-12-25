from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

ReplyMode = Literal["text", "voice", "both", "text_mostly"]
VoiceLanguage = Literal["same", "ja"]
ChatType = Literal["private", "group"]
CommandName = Literal[
    "chat",
    "ping",
    "say",
    "ask",
    "draw",
    "forward_notice",
    "clear",
    "poke",
    "summary",
    "repeat",
    "digest",
    "role",
    "silent",
    "active",
    "status",
    "model",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str
    timestamp: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True)
class BilingualReply:
    text: str
    voice_text: str
    emotion: str | None = None


@dataclass(frozen=True)
class ImageAttachment:
    mime_type: str
    data_b64: str


@dataclass(frozen=True)
class CommandTask:
    request_id: str
    account_id: str
    connection_id: str
    chat_type: ChatType
    target_id: str
    sender_id: str
    message_id: str
    command: CommandName
    argument: str
    sender_name: str = ""
    wants_voice: bool = False
    voice_emotion: str = ""
    is_chime_in: bool = False
    poke_back: bool = False
    quoted_context: str = ""
    image_urls: tuple[str, ...] = ()
    ambient_context: tuple[str, ...] = ()
    enqueued_monotonic: float = 0.0
    created_at: str = field(default_factory=utc_now_iso)
    is_quote_only: bool = field(default=False, kw_only=True)
    has_message_context: bool = field(default=False, kw_only=True)
    trigger_kind: str = field(default="", kw_only=True)
    proactive_saved: bool | None = field(default=None, kw_only=True)
    is_forwarded: bool = field(default=False, kw_only=True)
    is_bot_text: bool = field(default=False, kw_only=True)
    has_quote: bool = field(default=False, kw_only=True)

    @property
    def chat_key(self) -> str:
        return f"{self.chat_type}:{self.target_id}"


@dataclass
class TaskLogEntry:
    request_id: str
    account_id: str
    chat_key: str
    command: str
    mode: str
    stage: str
    status: str
    elapsed_ms: int
    detail: str = ""
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "account_id": self.account_id,
            "chat_key": self.chat_key,
            "command": self.command,
            "mode": self.mode,
            "stage": self.stage,
            "status": self.status,
            "elapsed_ms": self.elapsed_ms,
            "detail": self.detail,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class SessionState:
    connected: bool
    authorized: bool
    account_id: str | None
    nickname: str
    connection_id: str | None
    reason: str = ""
