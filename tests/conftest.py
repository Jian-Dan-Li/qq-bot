from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any, Sequence

from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.llm_client import LLMError
from qq_voice_bridge.models import BilingualReply, ChatMessage, ChatType, CommandTask, SessionState
from qq_voice_bridge.onebot_client import OneBotUncertainSendError
from qq_voice_bridge.tts_client import TTSError


class FakeLLM:
    def __init__(
        self,
        reply: str = "大熊猫是中国特有的珍稀动物，主要以竹子为食。",
        ja_reply: str = "パンダは中国固有の動物だよ。",
        fail: bool = False,
    ) -> None:
        self.reply = reply
        self.ja_reply = ja_reply
        self.fail = fail
        self.calls: list[tuple[str, list[ChatMessage], str | None]] = []
        self.bilingual_calls: list[str] = []

    async def generate_reply(
        self,
        prompt: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        persona: str | None = None,
    ) -> str:
        self.calls.append((prompt, list(history or ()), persona))
        if self.fail:
            raise LLMError("upstream down")
        return self.reply

    async def generate_bilingual_ja_reply(
        self,
        prompt: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        persona: str | None = None,
    ) -> BilingualReply:
        self.bilingual_calls.append(prompt)
        if self.fail:
            raise LLMError("upstream down")
        return BilingualReply(text=self.reply, voice_text=self.ja_reply)


class FakeTTS:
    def __init__(
        self,
        outbox: Path,
        *,
        fail: bool = False,
        gate: asyncio.Event | None = None,
        started: asyncio.Event | None = None,
    ) -> None:
        self.outbox = outbox
        self.fail = fail
        self.gate = gate
        self.started = started
        self.calls: list[str] = []
        self.call_langs: list[str | None] = []
        self.call_emotions: list[str | None] = []
        self.emotions_list: list[str] = []
        self.created_files: list[Path] = []
        self.cleaned_files: list[Path] = []

    def available_emotions(self) -> list[str]:
        return list(self.emotions_list)

    async def synthesize(
        self,
        text: str,
        *,
        text_lang: str | None = None,
        emotion: str | None = None,
    ) -> Path:
        self.calls.append(text)
        self.call_langs.append(text_lang)
        self.call_emotions.append(emotion)
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.fail:
            raise TTSError("GPT-SoVITS offline")
        self.outbox.mkdir(parents=True, exist_ok=True)
        path = self.outbox / f"tts-{uuid.uuid4().hex}.wav"
        path.write_bytes(b"RIFF" + b"\x00" * 4 + b"WAVE" + b"\x00" * 40)
        self.created_files.append(path)
        return path

    def cleanup_file(self, path: Path) -> None:
        self.cleaned_files.append(path)
        if path.exists():
            path.unlink()


class FakeTransport:
    def __init__(self, account_id: str = "10001", conn_id: str = "conn-1") -> None:
        self._state = SessionState(
            connected=True,
            authorized=True,
            account_id=account_id,
            nickname="Bot",
            connection_id=conn_id,
            reason="ok",
        )
        self.sent_texts: list[tuple[ChatType, str, str]] = []
        self.sent_at_users: list[str | None] = []
        self.sent_voices: list[tuple[ChatType, str, Path]] = []
        self.sent_pokes: list[tuple[ChatType, str, str]] = []
        self.raise_uncertain_on_voice = False

    @property
    def session_state(self) -> SessionState:
        return self._state

    def switch_account(self, account_id: str, conn_id: str) -> tuple[SessionState, SessionState]:
        old = self._state
        self._state = SessionState(
            connected=True,
            authorized=True,
            account_id=account_id,
            nickname=f"Bot-{account_id}",
            connection_id=conn_id,
            reason="ok",
        )
        return old, self._state

    async def send_text(
        self,
        chat_type: ChatType,
        target_id: str,
        text: str,
        *,
        at_user_id: str | None = None,
    ) -> dict[str, Any]:
        self.sent_texts.append((chat_type, target_id, text))
        self.sent_at_users.append(at_user_id)
        return {"status": "ok", "retcode": 0, "data": {"message_id": "m-sent-1"}}

    async def send_voice(
        self, chat_type: ChatType, target_id: str, audio_path: Path
    ) -> dict[str, Any]:
        if self.raise_uncertain_on_voice:
            raise OneBotUncertainSendError("timeout waiting receipt")
        self.sent_voices.append((chat_type, target_id, audio_path))
        return {"status": "ok", "retcode": 0}

    async def send_poke(
        self, chat_type: ChatType, target_id: str, user_id: str
    ) -> dict[str, Any]:
        self.sent_pokes.append((chat_type, target_id, user_id))
        return {"status": "ok", "retcode": 0, "data": None}


def _task(
    command: str,
    argument: str = "",
    *,
    account_id: str = "10001",
    conn_id: str = "conn-1",
    wants_voice: bool = False,
    req_id: str | None = None,
) -> CommandTask:
    return CommandTask(
        request_id=req_id or uuid.uuid4().hex[:8],
        account_id=account_id,
        connection_id=conn_id,
        chat_type="private",
        target_id="20002",
        sender_id="20002",
        message_id=uuid.uuid4().hex[:6],
        command=command,  # type: ignore[arg-type]
        argument=argument,
        wants_voice=wants_voice,
    )


def _cfg(tmp_path: Path) -> BridgeConfig:
    return BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
    )


def pcm_wav(*durations: int, channels: int = 1, width: int = 2) -> bytes:
    """8 kHz test signal. Negative durations are quiet, in milliseconds."""
    import io
    import wave

    buf = io.BytesIO()
    zero = bytes([128]) if width == 1 else bytes(width)
    tone = bytes([192]) if width == 1 else bytes(width - 1) + b"\x40"
    with wave.open(buf, "wb") as dest:
        dest.setparams((channels, width, 8000, 0, "NONE", "not compressed"))
        for ms in durations:
            frame = zero * (channels - 1) + (tone if ms > 0 else zero)
            dest.writeframes(frame * (abs(ms) * 8))
    return buf.getvalue()
