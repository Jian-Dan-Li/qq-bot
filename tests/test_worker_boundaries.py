from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import pytest

from qq_voice_bridge import worker as worker_module
from qq_voice_bridge.llm_client import LLMError
from qq_voice_bridge.models import ChatMessage, ChatType, ImageAttachment
from qq_voice_bridge.onebot_client import OneBotSendError
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker, SUMMARY_ERROR_MESSAGE, TEXT_LLM_ERROR_MESSAGE
from tests.test_worker import FakeLLM, FakeTransport, FakeTTS, _cfg, _task


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["voice", "text", "both", "text_mostly"])
async def test_failed_chat_delivers_fallback_only_in_text_capable_modes(
    tmp_path: Path, mode: str
) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", mode)
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, FakeLLM(fail=True), tts, transport)
    task = _task("chat", "上游模型可用吗？", wants_voice=True)

    await worker.process_one(task)

    stages = [(log["stage"], log["status"]) for log in worker.recent_logs()]
    if mode == "voice":
        assert transport.sent_texts == []
        assert stages == [("llm", "failed")]
    else:
        assert transport.sent_texts == [("private", "20002", TEXT_LLM_ERROR_MESSAGE)]
        assert stages == [("llm_fallback", "ok"), ("llm", "failed")]
    assert transport.sent_voices == []
    assert tts.calls == []
    assert worker.memory.get_history(task.account_id, task.chat_key) == []


@pytest.mark.asyncio
async def test_failed_say_translation_keeps_original_text_and_uses_current_worker_bindings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    translating = asyncio.Event()
    release = asyncio.Event()

    class FailingTranslator(FakeLLM):
        async def translate_to_japanese(self, text: str, *, persona: str | None = None) -> str:
            translating.set()
            await release.wait()
            raise LLMError("translation unavailable")

    class DefaultLanguageTTS(FakeTTS):
        async def synthesize(self, text: str, *, emotion: str | None = None) -> Path:
            return await super().synthesize(text, emotion=emotion)

    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "both", voice_language="ja")
    tts = DefaultLanguageTTS(cfg.outbox_dir)
    tts.emotions_list = ["normal", "stern"]
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, FailingTranslator(), tts, transport)
    replacement_logger = logging.getLogger("test_worker.replacement_logger")
    processing = asyncio.create_task(worker.process_one(_task("say", "请听我说。")))
    try:
        await asyncio.wait_for(translating.wait(), timeout=5)
        monkeypatch.setattr(worker_module, "infer_voice_emotion", lambda _text, _emotions: "stern")
        monkeypatch.setattr(worker_module, "logger", replacement_logger)
    finally:
        release.set()
        await processing

    assert transport.sent_texts == [("private", "20002", "请听我说。")]
    assert len(transport.sent_voices) == 1
    assert tts.calls == ["请听我说。"]
    assert tts.call_emotions == ["stern"]
    assert any(
        record.name == replacement_logger.name and "translation unavailable" in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_summary_uses_plain_llm_when_specialized_method_is_missing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice")
    llm = FakeLLM(reply="大家约好周五见。")
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)
    task = replace(
        _task("summary", "最近两条"),
        chat_type="group",
        ambient_context=("周五见？", "好的。"),
    )

    await worker.process_one(task)

    assert llm.calls == [("周五见？\n好的。", [], None)]
    assert transport.sent_texts == [("group", "20002", "【群聊省流｜最近两条】\n大家约好周五见。")]
    assert tts.calls == []
    assert worker.memory.get_history(task.account_id, task.chat_key) == []


@pytest.mark.asyncio
async def test_summary_llm_error_delivers_summary_fallback_in_voice_mode(tmp_path: Path) -> None:
    class FailingSummaryLLM(FakeLLM):
        async def summarize_group_chat(self, transcript: str, *, scope_label: str = "") -> str:
            raise LLMError("summary unavailable")

    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice")
    llm = FailingSummaryLLM()
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)
    task = replace(_task("summary"), chat_type="group", ambient_context=("周五见。",))

    await worker.process_one(task)

    assert llm.calls == []
    assert transport.sent_texts == [("group", "20002", SUMMARY_ERROR_MESSAGE)]
    assert tts.calls == []
    assert worker.memory.get_history(task.account_id, task.chat_key) == []
    assert [(log["stage"], log["status"]) for log in worker.recent_logs()] == [
        ("summary_fallback", "ok"),
        ("summary_llm", "failed"),
    ]


@pytest.mark.asyncio
async def test_default_image_downloader_replacement_adds_hint_for_empty_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = replace(
        _cfg(tmp_path),
        llm_provider="gemini",
        vision_enabled=True,
        vision_max_images=1,
        vision_max_bytes=4096,
    )
    llm = FakeLLM(reply="我没看清图片。")
    transport = FakeTransport()
    worker = BridgeWorker(
        cfg, AccountSettingsStore(cfg.settings_file), llm, FakeTTS(cfg.outbox_dir), transport
    )
    urls = ("https://example.test/image.png",)
    downloads: list[tuple[tuple[str, ...], int, int]] = []

    async def download(
        image_urls: Sequence[str], *, max_images: int, max_bytes: int
    ) -> list[ImageAttachment]:
        downloads.append((tuple(image_urls), max_images, max_bytes))
        return []

    monkeypatch.setattr(worker_module, "download_images_for_vision", download)
    await worker.process_one(replace(_task("ask", "图片里是什么？"), image_urls=urls))

    assert downloads == [(urls, 1, 4096)]
    assert len(llm.calls) == 1
    assert "图片里是什么？" in llm.calls[0][0]
    assert "请坦白说明没看清这张图" in llm.calls[0][0]
    assert transport.sent_texts == [("private", "20002", "我没看清图片。")]


@pytest.mark.asyncio
async def test_injected_image_downloader_error_propagates_without_llm_fallback(tmp_path: Path) -> None:
    cfg = replace(_cfg(tmp_path), llm_provider="gemini", vision_enabled=True)
    failure = LLMError("image downloader unavailable")

    async def download(_urls: Sequence[str]) -> list[ImageAttachment]:
        raise failure

    llm = FakeLLM()
    transport = FakeTransport()
    worker = BridgeWorker(
        cfg,
        AccountSettingsStore(cfg.settings_file),
        llm,
        FakeTTS(cfg.outbox_dir),
        transport,
        image_downloader=download,
    )
    task = replace(_task("ask", "图片里是什么？"), image_urls=("https://example.test/image.png",))

    with pytest.raises(LLMError) as raised:
        await worker.process_one(task)

    assert raised.value is failure
    assert llm.calls == []
    assert transport.sent_texts == []
    assert worker.recent_logs() == []


@pytest.mark.asyncio
async def test_voice_success_commits_chat_memory_after_text_send_failure(tmp_path: Path) -> None:
    class FailingTextTransport(FakeTransport):
        async def send_text(
            self, chat_type: ChatType, target_id: str, text: str, *, at_user_id: str | None = None
        ) -> dict[str, Any]:
            raise OneBotSendError("text rejected")

    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "both")
    transport = FailingTextTransport()
    worker = BridgeWorker(
        cfg, settings, FakeLLM(reply="明天见。"), FakeTTS(cfg.outbox_dir), transport
    )
    task = _task("chat", "我们明天见吧。")

    await worker.process_one(task)

    assert len(transport.sent_voices) == 1
    assert [(log["stage"], log["status"]) for log in worker.recent_logs()] == [
        ("send_voice", "ok"),
        ("send_text", "failed"),
    ]
    history = worker.memory.get_history(task.account_id, task.chat_key)
    assert [(msg.role, msg.content) for msg in history] == [
        ("user", "我们明天见吧。"),
        ("assistant", "明天见。"),
    ]


@pytest.mark.asyncio
async def test_reconnected_session_discards_reply_after_llm_finishes(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class GatedLLM(FakeLLM):
        async def generate_reply(
            self,
            prompt: str,
            *,
            history: Sequence[ChatMessage] | None = None,
            persona: str | None = None,
        ) -> str:
            started.set()
            await release.wait()
            return await super().generate_reply(prompt, history=history, persona=persona)

    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "both")
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, GatedLLM(), tts, transport)
    task = _task("chat", "你还在吗？")
    processing = asyncio.create_task(worker.process_one(task))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await worker.on_session_change(*transport.switch_account("10001", "conn-2"))
    finally:
        release.set()
        await processing

    assert transport.sent_texts == []
    assert tts.calls == []
    assert worker.memory.get_history(task.account_id, task.chat_key) == []
    log = worker.recent_logs()[0]
    assert (log["stage"], log["status"], log["detail"]) == (
        "pre_delivery_check", "cancelled", "connection_changed"
    )


@pytest.mark.asyncio
async def test_session_is_rechecked_after_waiting_to_send(tmp_path: Path) -> None:
    first_sending = asyncio.Event()
    release_first_send = asyncio.Event()
    second_ready = asyncio.Event()

    class GatedTransport(FakeTransport):
        async def send_text(
            self, chat_type: ChatType, target_id: str, text: str, *, at_user_id: str | None = None
        ) -> dict[str, Any]:
            if chat_type == "private":
                first_sending.set()
                await release_first_send.wait()
            return await super().send_text(chat_type, target_id, text, at_user_id=at_user_id)

    def check_crowd(_group_id: str, _sender_id: str, _since_ts: float) -> bool:
        second_ready.set()
        return False

    cfg = _cfg(tmp_path)
    transport = GatedTransport()
    worker = BridgeWorker(
        cfg,
        AccountSettingsStore(cfg.settings_file),
        FakeLLM(),
        FakeTTS(cfg.outbox_dir),
        transport,
        crowd_checker=check_crowd,
    )
    first = asyncio.create_task(worker.process_one(_task("ping")))
    second_task = replace(_task("say", "这条已经过期。"), chat_type="group")
    processing = [first]
    try:
        await asyncio.wait_for(first_sending.wait(), timeout=5)
        processing.append(asyncio.create_task(worker.process_one(second_task)))
        await asyncio.wait_for(second_ready.wait(), timeout=5)
        await worker.on_session_change(*transport.switch_account("10001", "conn-2"))
    finally:
        release_first_send.set()
        await asyncio.gather(*processing)

    assert transport.sent_texts == [("private", "20002", "pong")]
    second_log = next(
        log for log in worker.recent_logs() if log["request_id"] == second_task.request_id
    )
    assert (second_log["stage"], second_log["status"], second_log["detail"]) == (
        "pre_send_check", "cancelled", "connection_changed"
    )


@pytest.mark.asyncio
async def test_stop_cancels_inflight_voice_send_and_cleans_wav(tmp_path: Path) -> None:
    sending = asyncio.Event()
    send_cancelled = asyncio.Event()

    class GatedVoiceTransport(FakeTransport):
        async def send_voice(
            self, chat_type: ChatType, target_id: str, audio_path: Path
        ) -> dict[str, Any]:
            sending.set()
            try:
                return await asyncio.Future[dict[str, Any]]()
            except asyncio.CancelledError:
                send_cancelled.set()
                raise

    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice")
    tts = FakeTTS(cfg.outbox_dir)
    transport = GatedVoiceTransport()
    worker = BridgeWorker(cfg, settings, FakeLLM(), tts, transport)
    await worker.start()
    try:
        assert await worker.enqueue(_task("ping"))
        await asyncio.wait_for(sending.wait(), timeout=5)
        assert worker.is_busy
        (wav_path,) = tts.created_files
        assert wav_path.is_file()
    finally:
        await asyncio.wait_for(worker.stop(), timeout=5)

    assert send_cancelled.is_set()
    assert not worker.is_busy
    assert not wav_path.exists()
    assert transport.sent_voices == []
    assert worker.recent_logs() == []


@pytest.mark.asyncio
async def test_callbacks_replaced_after_construction_are_used_when_sending(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    transport = FakeTransport()
    worker = BridgeWorker(
        cfg,
        AccountSettingsStore(cfg.settings_file),
        FakeLLM(),
        FakeTTS(cfg.outbox_dir),
        transport,
        crowd_checker=lambda *_args: False,
    )
    receipts: list[tuple[str, str]] = []

    def record_receipt(message_id: str, text: str) -> None:
        receipts.append((message_id, text))

    worker._crowd_checker = lambda *_args: True
    worker._on_bot_message_sent = record_receipt
    task = replace(_task("say", "欢迎！"), chat_type="group")

    await worker.process_one(task)

    assert transport.sent_texts == [("group", "20002", "欢迎！")]
    assert transport.sent_at_users == [task.sender_id]
    assert receipts == [("m-sent-1", "欢迎！")]
