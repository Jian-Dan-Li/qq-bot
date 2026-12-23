from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Collection, Sequence

import httpx
import pytest

from qq_voice_bridge import worker as worker_module
from qq_voice_bridge.llm_client import CloudLLMClient, LLMError, LLMRetryableError
from qq_voice_bridge.models import ChatMessage, ChatType, CommandTask, ImageAttachment
from qq_voice_bridge.onebot_client import OneBotSendError, OneBotWSClient
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker, SUMMARY_ERROR_MESSAGE, TEXT_LLM_ERROR_MESSAGE
from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg, _task


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["connection", "mode"])
async def test_poke_back_rechecks_session_after_waiting_for_delivery_lock(
    tmp_path: Path, change: str,
) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    sending = asyncio.Event()
    release = asyncio.Event()
    waiting_for_lock = asyncio.Event()

    class GatedTransport(FakeTransport):
        async def send_text(
            self, chat_type: ChatType, target_id: str, text: str, *, at_user_id: str | None = None
        ) -> dict[str, Any]:
            sending.set()
            await release.wait()
            return await super().send_text(chat_type, target_id, text, at_user_id=at_user_id)

    transport = GatedTransport()
    worker = BridgeWorker(cfg, settings, FakeLLM(), FakeTTS(cfg.outbox_dir), transport)

    async def change_while_holding_lock() -> None:
        waiting_for_lock.set()
        async with worker._delivery_lock:
            if change == "connection":
                transport.switch_account("10001", "conn-2")
            else:
                settings.set_mode("10001", "voice")

    processing = [asyncio.create_task(worker.process_one(replace(_task("poke", "你好"), poke_back=True)))]
    try:
        await asyncio.wait_for(sending.wait(), timeout=5)
        processing.append(asyncio.create_task(change_while_holding_lock()))
        await asyncio.wait_for(waiting_for_lock.wait(), timeout=5)
    finally:
        release.set()
        await asyncio.gather(*processing)

    assert transport.sent_texts == [("private", "20002", "你好")]
    assert transport.sent_pokes == []
    log = worker.recent_logs()[0]
    assert (log["stage"], log["status"]) == ("poke_back", "cancelled")


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["chat", "account", "all", "other_chat", "other_account"])
async def test_clear_invalidates_only_matching_inflight_memory(
    tmp_path: Path, scope: str,
) -> None:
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
    settings.set_mode("10001", "text")
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, GatedLLM(reply="答复"), FakeTTS(cfg.outbox_dir), transport)
    task = _task("chat", "旧消息")
    processing = asyncio.create_task(worker.process_one(task))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        if scope == "chat":
            assert worker.memory.clear_chat(task.account_id, task.chat_key) == 0
        elif scope == "account":
            assert worker.memory.clear_all(task.account_id) == 0
        elif scope == "all":
            assert worker.memory.clear_all() == 0
        elif scope == "other_chat":
            assert worker.memory.clear_chat(task.account_id, "private:99999") == 0
        else:
            assert worker.memory.clear_all("10002") == 0
    finally:
        release.set()
        await processing

    assert transport.sent_texts == [("private", "20002", "答复")]
    expected = ["旧消息", "答复"] if scope.startswith("other_") else []
    assert [msg.content for msg in worker.memory.get_history(task.account_id, task.chat_key)] == expected
    await worker.process_one(_task("chat", "新消息"))
    assert [msg.content for msg in worker.memory.get_history(task.account_id, task.chat_key)] == [
        *expected, "新消息", "答复",
    ]


@pytest.mark.asyncio
async def test_unexpected_worker_error_is_sanitized_in_task_and_process_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = _cfg(tmp_path)
    worker = BridgeWorker(
        cfg, AccountSettingsStore(cfg.settings_file), FakeLLM(), FakeTTS(cfg.outbox_dir),
        FakeTransport(),
    )

    async def fail(_task: CommandTask) -> None:
        raise RuntimeError("\x1b[31mfailed\x1b[0m\nAuthorization: Bearer worker-secret\x00" + "x" * 500)

    worker.process_one = fail
    await worker.enqueue(_task("ping"))
    with caplog.at_level(logging.INFO, logger=worker_module.__name__):
        await worker.start()
        try:
            await asyncio.sleep(0)
        finally:
            await worker.stop()

    detail = worker.recent_logs()[0]["detail"]
    assert isinstance(detail, str) and detail.isprintable()
    assert detail == "RuntimeError"
    assert "worker-secret" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.asyncio
async def test_busy_receipts_are_bounded_globally_and_throttled_per_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 100.0
    monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: now))
    cfg = replace(_cfg(tmp_path), max_pending_queue=1)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "text")
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, FakeLLM(), FakeTTS(cfg.outbox_dir), transport)
    task = _task("ping")
    worker._in_flight = task
    assert await worker.enqueue(task)
    try:
        async with worker._delivery_lock:
            for _ in range(5):
                assert not await worker.enqueue(task)
            for target in ("20003", "20004", "20005", "20006", "20007"):
                assert not await worker.enqueue(replace(task, target_id=target))
            await asyncio.sleep(0)
            assert transport.sent_texts == []
        await asyncio.gather(*worker._busy_notices.values())
        assert [target for _, target, _ in transport.sent_texts] == ["20002", "20003", "20004", "20005"]
        assert not await worker.enqueue(task)
        assert not await worker.enqueue(replace(task, target_id="20006"))
        await asyncio.sleep(0)
        assert [target for _, target, _ in transport.sent_texts] == [
            "20002", "20003", "20004", "20005", "20006",
        ]
        now += 10
        assert not await worker.enqueue(task)
        await asyncio.gather(*worker._busy_notices.values())
        assert [target for _, target, _ in transport.sent_texts].count("20002") == 2
    finally:
        await worker.stop()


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
        cfg, AccountSettingsStore(cfg.settings_file), llm, FakeTTS(cfg.outbox_dir), transport,
        vision_allowed_hosts={"example.test"},
    )
    urls = ("https://example.test/image.png",)
    downloads: list[tuple[tuple[str, ...], int, int]] = []

    async def download(
        image_urls: Sequence[str], *, max_images: int, max_bytes: int,
        allowed_hosts: Collection[str] | None,
    ) -> list[ImageAttachment]:
        downloads.append((tuple(image_urls), max_images, max_bytes))
        assert allowed_hosts == {"example.test"}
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
    # Voice cancellation retains the WAV for TTL cleanup, matching send_image.
    assert wav_path.exists()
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
    receipts: list[tuple[str, str, str, str, str]] = []

    def record_receipt(
        message_id: str, text: str, *, account_id: str, chat_type: ChatType, target_id: str
    ) -> None:
        receipts.append((message_id, text, account_id, chat_type, target_id))

    worker._crowd_checker = lambda *_args: True
    worker._on_bot_message_sent = record_receipt
    task = replace(_task("say", "欢迎！"), chat_type="group")

    await worker.process_one(task)

    assert transport.sent_texts == [("group", "20002", "欢迎！")]
    assert transport.sent_at_users == [task.sender_id]
    assert receipts == [("m-sent-1", "欢迎！", "10001", "group", "20002")]


@pytest.mark.asyncio
async def test_worker_text_deadline_clears_onebot_action_without_retry(tmp_path):
    cfg = replace(_cfg(tmp_path), onebot_action_timeout_sec=0.05)
    frames = []

    async def send_json(frame):
        frames.append(frame)
        await asyncio.Event().wait()

    transport = OneBotWSClient(cfg, None)
    transport._ws = SimpleNamespace(closed=False, send_json=send_json)
    transport._state = FakeTransport().session_state
    settings = AccountSettingsStore(cfg.settings_file)
    worker = BridgeWorker(cfg, settings, FakeLLM(), FakeTTS(cfg.outbox_dir), transport)
    task = _task("ping")
    mode, version = settings.get_mode_and_version(task.account_id)
    assert not await worker._deliver_text(task, "pong", mode, version, 0, stage="send_text")
    assert len(frames) == 1
    assert not transport._pending
    assert worker.recent_logs()[0]["status"] == "send_uncertain"


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["slow_llm", "delivery_timeout", "uncertain"])
async def test_deadline_releases_worker_for_next_chat(tmp_path: Path, fault: str) -> None:
    cfg = replace(_cfg(tmp_path), llm_timeout_sec=0.08, tts_timeout_sec=0.08,
                  onebot_action_timeout_sec=0.08)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice")
    finished = asyncio.Event()
    cancelled = asyncio.Event()

    class SlowLLM(FakeLLM):
        async def generate_reply(self, *args, **kwargs):
            try:
                while True:
                    await asyncio.sleep(0.005)
            finally:
                cancelled.set()

    class Transport(FakeTransport):
        async def send_voice(self, chat_type, target_id, audio_path):
            if target_id == "20003":
                result = await super().send_voice(chat_type, target_id, audio_path)
                finished.set()
                return result
            if fault == "delivery_timeout":
                await asyncio.Event().wait()
            raise worker_module.OneBotUncertainSendError("missing receipt")

    transport = Transport()
    tts = FakeTTS(cfg.outbox_dir)
    worker = BridgeWorker(cfg, settings, SlowLLM(), tts, transport)
    await worker.enqueue(_task("chat" if fault == "slow_llm" else "ping", "hello"))
    await worker.enqueue(replace(_task("ping"), target_id="20003"))
    await worker.start()
    try:
        await asyncio.wait_for(finished.wait(), 2)
    finally:
        await worker.stop()
    assert transport.sent_voices[-1][1] == "20003"
    if fault == "slow_llm":
        assert cancelled.is_set()
        assert any(log["status"] == "timeout" for log in worker.recent_logs())
    else:
        assert tts.created_files[0].exists()
        assert any(log["status"] == "send_uncertain" and "kept_file=" in log["detail"]
                   for log in worker.recent_logs())


@pytest.mark.asyncio
async def test_fallback_and_tts_share_generation_budget(tmp_path: Path) -> None:
    cfg = replace(
        _cfg(tmp_path), llm_provider="openai", llm_model="primary", llm_fallback_model="backup",
        openai_api_key="test", llm_timeout_sec=0.15, tts_timeout_sec=0.35,
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice")
    models = []

    async def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        models.append(model)
        if model == "primary":
            # Uncommitted retryable failure (HTTP 429) is safe to fall back.
            await asyncio.sleep(0.08)
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        await asyncio.sleep(0.04)
        return httpx.Response(200, json={"output_text": "reply"})

    synthesis_started = asyncio.Event()

    class SlowTTS(FakeTTS):
        async def synthesize(self, *args, **kwargs):
            synthesis_started.set()
            # Fits the configured TTS timeout alone but exceeds the remaining task budget.
            await asyncio.sleep(0.30)
            return await super().synthesize(*args, **kwargs)

    transport = FakeTransport()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        tts = SlowTTS(cfg.outbox_dir)
        worker = BridgeWorker(cfg, settings, CloudLLMClient(cfg, http), tts, transport)
        await worker.process_one(_task("chat", "hello"))
    assert synthesis_started.is_set()
    assert models == ["primary", "backup"]
    assert worker.recent_logs()[0]["status"] == "timeout"
    assert transport.sent_voices == []
    assert not tts.created_files


@pytest.mark.asyncio
async def test_committed_stream_timeout_closes_stream_without_fallback(tmp_path: Path) -> None:
    cfg = replace(
        _cfg(tmp_path), llm_provider="openai", llm_model="primary", llm_fallback_model="backup",
        openai_api_key="test", llm_timeout_sec=0.08,
    )
    models = []
    stream_closed = asyncio.Event()

    class DripStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                await asyncio.sleep(0.005)
                yield b" "

        async def aclose(self):
            stream_closed.set()

    async def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        models.append(model)
        if model == "primary":
            return httpx.Response(200, stream=DripStream())
        return httpx.Response(200, json={"output_text": "reply"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = CloudLLMClient(cfg, http)
        with pytest.raises(LLMRetryableError) as caught:
            await client._dispatch("", [], "hello")
    assert caught.value.committed
    assert stream_closed.is_set()
    assert models == ["primary"]


@pytest.mark.asyncio
async def test_voice_delivery_gets_fresh_budget_after_synthesis(tmp_path: Path) -> None:
    cfg = replace(_cfg(tmp_path), llm_timeout_sec=0.15, tts_timeout_sec=0.15,
                  onebot_action_timeout_sec=0.3)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice")

    class SlowTTS(FakeTTS):
        async def synthesize(self, *args, **kwargs):
            await asyncio.sleep(0.08)
            return await super().synthesize(*args, **kwargs)

    class SlowReceipt(FakeTransport):
        async def send_voice(self, *args):
            await asyncio.sleep(0.1)
            return await super().send_voice(*args)

    transport = SlowReceipt()
    tts = SlowTTS(cfg.outbox_dir)
    worker = BridgeWorker(cfg, settings, FakeLLM(), tts, transport)
    await worker.process_one(_task("ping"))
    assert len(transport.sent_voices) == 1
    assert tts.cleaned_files == tts.created_files
