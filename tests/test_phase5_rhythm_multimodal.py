"""Phase 5 Batch 2B tests: memory fusion, multi-bubble rhythm, coalescing/preemption, and multimodal synergy."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from qq_voice_bridge._worker_reply import (
    _align_voice_emotion,
    _filter_stickers_for_context,
    _is_aligned_ja_voice,
)
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.models import BilingualReply, CommandTask, SessionState
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.stickers import StickerStore
from qq_voice_bridge.worker import BridgeWorker


class _FakeTransport:
    def __init__(self, account_id: str = "10001") -> None:
        self.session_state = SessionState(
            connected=True,
            authorized=True,
            account_id=account_id,
            nickname="Bot",
            connection_id="conn-1",
            reason="ok",
        )
        self.sent_texts: list[tuple[str, str, str]] = []
        self.sent_voices: list[tuple[str, str, Path]] = []
        self.sent_images: list[tuple[str, str, Path]] = []

    async def send_text(self, chat_type, target_id, text, *, at_user_id=None):
        self.sent_texts.append((chat_type, target_id, text))
        return {"status": "ok", "retcode": 0, "data": {"message_id": f"m{len(self.sent_texts)}"}}

    async def send_voice(self, chat_type, target_id, audio_path):
        self.sent_voices.append((chat_type, target_id, audio_path))
        return {"status": "ok", "retcode": 0, "data": {"message_id": f"v{len(self.sent_voices)}"}}

    async def send_image(self, chat_type, target_id, image_path, *, as_sticker=True):
        self.sent_images.append((chat_type, target_id, image_path))
        return {"status": "ok", "retcode": 0, "data": {"message_id": f"i{len(self.sent_images)}"}}


class _FakeTTS:
    def __init__(self, outbox: Path) -> None:
        self._outbox = outbox
        self.calls: list[dict] = []

    def available_emotions(self) -> list[str]:
        return ["normal", "happy", "soft", "stern", "surprised"]

    async def synthesize(self, text: str, *, text_lang=None, emotion=None, tuning=None) -> Path:
        self.calls.append({"text": text, "text_lang": text_lang, "emotion": emotion})
        self._outbox.mkdir(parents=True, exist_ok=True)
        path = self._outbox / f"tts-fake-{len(self.calls)}.wav"
        path.write_bytes(b"RIFF" + b"\x00" * 44)
        return path

    def cleanup_file(self, path: Path) -> None:
        path.unlink(missing_ok=True)


class _FakeLLM:
    def __init__(self, reply: str = "好的收到啦", *, sticker: str | None = None, bilingual: BilingualReply | None = None, delay: float = 0.0) -> None:
        self.reply = reply
        self.sticker = sticker
        self.bilingual = bilingual
        self.delay = delay
        self.prompts: list[str] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()

    async def generate_reply(self, prompt: str, *, history=None, persona=None) -> str:
        self.prompts.append(prompt)
        self.started.set()
        await self.release.wait()
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        return self.reply

    async def generate_reply_with_sticker(self, prompt: str, *, history=None, persona=None, sticker_categories=None, images=None):
        self.prompts.append(prompt)
        self.started.set()
        await self.release.wait()
        chosen = self.sticker if (self.sticker and sticker_categories and self.sticker in sticker_categories) else None
        return self.reply, chosen

    async def generate_bilingual_ja_reply(self, prompt: str, *, history=None, persona=None, voice_emotions=None, images=None):
        self.prompts.append(prompt)
        return self.bilingual or BilingualReply(text=self.reply, voice_text="了解だよ！", emotion="normal")


def _cfg(tmp_path: Path) -> BridgeConfig:
    return BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "account_modes.json",
        memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "long_memory.db",
        stickers_dir=tmp_path / "stickers",
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"90001"}),
        multi_bubble_enabled=True,
        multi_bubble_delay_sec=0.0,
        sticker_cooldown_sec=0.0,
    )


def _task(arg: str, *, req_id: str = "r1", sender: str = "20002", command: str = "chat") -> CommandTask:
    return CommandTask(
        request_id=req_id,
        account_id="10001",
        connection_id="conn-1",
        chat_type="private",
        target_id=sender,
        sender_id=sender,
        sender_name="User",
        message_id=f"msg-{req_id}",
        command=command,
        argument=arg,
    )


def test_sticker_filter_and_voice_alignment_helpers() -> None:
    cats = ["happy", "laugh", "comfort"]
    assert _filter_stickers_for_context(cats, intent_name="study_tech", is_serious=True, frequency="normal", mode="natural") == []
    assert _filter_stickers_for_context(cats, intent_name="farewell", is_serious=False, frequency="normal", mode="natural") == []
    assert _filter_stickers_for_context(cats, intent_name="seeking_comfort", is_serious=False, frequency="normal", mode="natural") == ["comfort"]
    assert _filter_stickers_for_context(cats, intent_name="casual_chat", is_serious=False, frequency="off", mode="natural") == []
    assert _filter_stickers_for_context(cats, intent_name="casual_chat", is_serious=False, frequency="normal", mode="natural", last_category="happy") == ["laugh", "comfort"]

    assert _align_voice_emotion("caring", "seeking_comfort", "没事的别难过", ["normal", "soft"], lambda t, a: "normal") == "soft"
    assert _align_voice_emotion("serious", "study_tech", "步骤如下", ["normal", "stern"], lambda t, a: "normal") == "stern"

    assert _is_aligned_ja_voice("今天天气真不错呀，我们去散步吧", "今日はいい天気だね、散歩しよう！")
    assert not _is_aligned_ja_voice("今天天气真不错呀，我们去散步吧", "今天天气真不错")  # No kana
    assert not _is_aligned_ja_voice("这是一个非常详细而且完整的中文说明文本，包含很多关键步骤。", "はい")  # Way too truncated


@pytest.mark.asyncio
async def test_multi_bubble_respects_single_preference_and_serious_structure(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file, default_multi_bubble_enabled=True)
    settings.set_mode("10001", "text", active_account_id="10001")
    transport = _FakeTransport()
    long_chat_reply = "哈哈这个确实挺好玩的，我昨天也刷到了！对了周末打算怎么安排呀，要不要一起去逛逛？"

    # 1. multi_bubble_preference = single -> stays 1 bubble
    settings.set_dialogue_policy({"multi_bubble_preference": "single"})
    worker = BridgeWorker(cfg, settings, _FakeLLM(reply=long_chat_reply), _FakeTTS(cfg.outbox_dir), transport)
    await worker.process_one(_task("刚刚看到一个搞笑视频"))
    assert len(transport.sent_texts) == 1

    # 2. study_tech serious question -> preserve_structure keeps 1 bubble even under conversational preference
    transport.sent_texts.clear()
    settings.set_dialogue_policy({"multi_bubble_preference": "conversational"})
    await worker.process_one(_task("Python 里 asyncio.gather 和 wait 有什么区别？"))
    assert len(transport.sent_texts) == 1

    # 3. casual_chat under conversational -> splits naturally into >= 2 bubbles
    transport.sent_texts.clear()
    await worker.process_one(_task("今天天气真好呀"))
    assert len(transport.sent_texts) >= 2


@pytest.mark.asyncio
async def test_consecutive_message_coalescing_and_inflight_preemption(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "text", active_account_id="10001")
    transport = _FakeTransport()
    llm = _FakeLLM(reply="明白了")
    llm.release.clear()
    worker = BridgeWorker(cfg, settings, llm, _FakeTTS(cfg.outbox_dir), transport)

    # Start worker loop with first turn in-flight before delivery
    await worker.start()
    try:
        assert await worker.enqueue(_task("帮我查一下报错", req_id="r1"))
        await asyncio.wait_for(llm.started.wait(), timeout=2.0)

        # User supplements while r1 is still generating, and sends a 3rd rapid message
        assert await worker.enqueue(_task("是在 Python 3.12 下", req_id="r2"))
        assert await worker.enqueue(_task("运行 pytest 时发生的", req_id="r3"))
        # r2 and r3 should be coalesced into 1 queued task carrying r1's text too!
        assert worker.pending_count == 1
        assert "帮我查一下报错" in worker._queue[0].argument
        assert "Python 3.12" in worker._queue[0].argument
        assert "pytest" in worker._queue[0].argument

        llm.release.set()
        for _ in range(50):
            if not worker.is_busy and worker.pending_count == 0 and transport.sent_texts:
                break
            await asyncio.sleep(0.02)
        # r1 was superseded before delivery; only the merged reply is sent once!
        assert len(transport.sent_texts) == 1
        assert any(log["request_id"] == "r1" and log["detail"] == "superseded_by_followup" for log in worker.recent_logs())
    finally:
        await worker.stop()


@pytest.mark.asyncio
async def test_bilingual_ja_alignment_guard_and_sticker_synergy(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(
        cfg.settings_file,
        default_sticker_enabled=True,
        default_sticker_prob=1.0,
        default_voice_language="ja",
    )
    settings.set_mode("10001", "both", active_account_id="10001")
    transport = _FakeTransport()
    tts = _FakeTTS(cfg.outbox_dir)

    # Misaligned bilingual JA reply (too short / non-kana) must gracefully fall back to Chinese text
    bad_bi = BilingualReply(text="这是一段完整清晰的中文回复，解释了今天晚上活动的安排细节。", voice_text="ok", emotion="")
    worker = BridgeWorker(cfg, settings, _FakeLLM(bilingual=bad_bi), tts, transport)
    await worker.process_one(_task("今晚怎么安排"))
    assert len(tts.calls) == 1
    assert tts.calls[0]["text_lang"] is None
    assert "今晚" in tts.calls[0]["text"] or "中文回复" in tts.calls[0]["text"]

    # Sticker anti-repetition & serious-topic suppression
    store = StickerStore(cfg.stickers_dir)
    store.ensure_dirs()
    png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00" + b"\x00" * 16
    (cfg.stickers_dir / "happy" / "h1.png").write_bytes(png)
    (cfg.stickers_dir / "laugh" / "l1.png").write_bytes(png)
    (cfg.stickers_dir / "comfort" / "c1.png").write_bytes(png)

    settings.set_mode("10001", "text", active_account_id="10001")
    transport.sent_images.clear()
    worker2 = BridgeWorker(
        cfg, settings, _FakeLLM(reply="好呀", sticker="happy"), tts, transport,
        sticker_store=store, random_fn=lambda: 0.0,
    )
    # Serious tech question -> zero sticker
    await worker2.process_one(_task("帮我解释一下 TCP 三次握手原理"))
    assert transport.sent_images == []

    # Casual chat #1 -> sends happy; Casual chat #2 -> avoids repeating happy immediately
    await worker2.process_one(_task("哈哈今天好开心"))
    assert len(transport.sent_images) == 1
    assert transport.sent_images[0][2].parent.name == "happy"

    await worker2.process_one(_task("太棒了我们去庆祝吧"))
    assert len(transport.sent_images) == 2
    assert transport.sent_images[1][2].parent.name != "happy"
