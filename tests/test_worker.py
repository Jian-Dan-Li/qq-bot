from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import pytest

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg, _task

from qq_voice_bridge._health_stats import HealthStats
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.memory import ConversationMemoryStore
from qq_voice_bridge.models import BilingualReply, ChatMessage, CommandTask
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.tts_client import TTSError
from qq_voice_bridge.worker import BridgeWorker


@pytest.mark.asyncio
async def test_queue_priority_and_fifo(tmp_path: Path) -> None:
    cfg = replace(_cfg(tmp_path), max_pending_queue=10, group_vip_qq=frozenset({"99"}))
    worker = BridgeWorker(cfg, AccountSettingsStore(cfg.settings_file), FakeLLM(),
                          FakeTTS(cfg.outbox_dir), FakeTransport())
    group = replace(_task("chat"), chat_type="group", sender_id="88")
    tasks = [
        replace(group, request_id="chime", is_chime_in=True, sender_id="99"),
        replace(group, request_id="normal"),
        _task("chat", req_id="private"),
        replace(group, request_id="vip", sender_id="99"),
        replace(group, request_id="summary", command="summary"),
        replace(group, request_id="repeat", command="repeat", sender_id="99"),
        _task("chat", req_id="private-2"),
    ]
    for task in tasks:
        assert await worker.enqueue(task)
    assert [task.request_id for task in worker._queue] == [
        "private", "vip", "private-2", "normal", "summary", "chime", "repeat",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("command", "chime"), [("chat", True), ("repeat", False)])
async def test_full_queue_evicts_latest_low_priority_without_notice(
    tmp_path: Path, command, chime: bool,
) -> None:
    cfg = replace(_cfg(tmp_path), max_pending_queue=2, group_vip_qq=frozenset({"99"}))
    transport = FakeTransport()
    worker = BridgeWorker(cfg, AccountSettingsStore(cfg.settings_file), FakeLLM(),
                          FakeTTS(cfg.outbox_dir), transport)
    worker._in_flight = _task("chat")
    old = replace(_task("chat", req_id="old"), chat_type="group", is_chime_in=True)
    latest = replace(old, request_id="latest", command=command, is_chime_in=chime, sender_id="99")
    assert await worker.enqueue(old)
    assert await worker.enqueue(latest)
    assert not await worker.enqueue(replace(latest, request_id="rejected"))
    high = (_task("chat", req_id="high") if chime else
            replace(latest, request_id="high", command="chat"))
    assert await worker.enqueue(high)
    assert [task.request_id for task in worker._queue] == ["high", "old"]
    assert any(log["request_id"] == "latest" and log["status"] == "cancelled"
               for log in worker.recent_logs())
    await asyncio.sleep(0)
    assert transport.sent_texts == []


@pytest.mark.asyncio
async def test_text_mode_skips_tts_even_when_tts_is_down(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    llm = FakeLLM()
    tts = FakeTTS(cfg.outbox_dir, fail=True)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    await worker.process_one(_task("ping"))
    await worker.process_one(_task("ask", "用两句话介绍熊猫"))

    assert [t[2] for t in transport.sent_texts] == ["pong", llm.reply]
    assert transport.sent_voices == []
    assert tts.calls == []


@pytest.mark.asyncio
async def test_voice_mode_sends_only_voice_for_all_three_commands_and_cleans_unique_files(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice", active_account_id="10001")
    llm = FakeLLM()
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    await worker.process_one(_task("ping"))
    await worker.process_one(_task("say", "你好"))
    await worker.process_one(_task("ask", "用两句话介绍熊猫"))

    assert transport.sent_texts == []
    assert len(transport.sent_voices) == 3
    names = [p.name for _, _, p in transport.sent_voices]
    assert len(set(names)) == 3
    assert all(not p.exists() for p in tts.created_files)


@pytest.mark.asyncio
async def test_both_mode_sends_text_and_voice_and_keeps_text_if_tts_fails(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "both", active_account_id="10001")
    llm = FakeLLM(reply="我叫哈基米呀！")
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    stats = HealthStats()
    worker = BridgeWorker(cfg, settings, llm, tts, transport, health_stats=stats)

    await worker.process_one(_task("chat", "你叫什么名字？"))
    assert len(transport.sent_texts) == 1
    assert len(transport.sent_voices) == 1
    assert transport.sent_texts[0][2] == "我叫哈基米呀！"

    # Even if TTS fails, text reply is still delivered
    tts.fail = True
    await worker.process_one(_task("chat", "今天开心吗？"))
    snapshot = stats.snapshot()
    assert snapshot["replies"] == snapshot["sources"]["private"] == 2
    assert snapshot["tts_success"] == snapshot["tts_failure"] == 1
    assert len(transport.sent_texts) == 2
    assert len(transport.sent_voices) == 1


@pytest.mark.asyncio
async def test_text_mostly_mode_respects_probability_and_voice_intent(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "text_mostly", active_account_id="10001", occasional_voice_prob=0.25)
    llm = FakeLLM(reply="晚安呀！")
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()

    # Deterministic rolls: first misses (0.8 >= 0.25), second hits (0.1 < 0.25)
    rolls = iter([0.8, 0.1])
    worker = BridgeWorker(cfg, settings, llm, tts, transport, random_fn=lambda: next(rolls))

    # 1. Miss -> text only, 0 TTS calls
    await worker.process_one(_task("chat", "今天好累"))
    assert len(transport.sent_texts) == 1
    assert len(transport.sent_voices) == 0
    assert len(tts.calls) == 0

    # 2. Explicit voice intent -> text + voice regardless of probability
    await worker.process_one(_task("chat", "用语音跟我说声晚安", wants_voice=True))
    assert len(transport.sent_texts) == 2
    assert len(transport.sent_voices) == 1

    # 3. Probability hit -> text + voice
    await worker.process_one(_task("chat", "明天见"))
    assert len(transport.sent_texts) == 3
    assert len(transport.sent_voices) == 2


@pytest.mark.asyncio
async def test_multi_turn_memory_persona_and_clear_command(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_persona("你是傲娇猫娘哈基米。")
    llm = FakeLLM(reply="记住啦，你喜欢喝拿铁。")
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    await worker.process_one(_task("chat", "我最喜欢喝拿铁"))
    assert llm.calls[0][1] == []
    assert llm.calls[0][2] == "你是傲娇猫娘哈基米。"

    await worker.process_one(_task("chat", "我喜欢喝什么？"))
    assert len(llm.calls[1][1]) == 2
    assert llm.calls[1][1][0].role == "user"
    assert llm.calls[1][1][0].content == "我最喜欢喝拿铁"
    assert llm.calls[1][1][1].role == "assistant"

    # Restart persistence check
    reloaded_mem = ConversationMemoryStore(cfg.memory_file)
    assert len(reloaded_mem.get_history("10001", "private:20002")) == 4

    # Clear command wipes history
    await worker.process_one(_task("clear"))
    assert worker.memory.get_history("10001", "private:20002") == []


@pytest.mark.asyncio
async def test_voice_mode_stays_silent_when_tts_fails_and_logs_stage(tmp_path: Path, caplog) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice", active_account_id="10001")
    llm = FakeLLM()

    class BrokenTTS(FakeTTS):
        async def synthesize(self, *args, **kwargs):
            raise TTSError("HTTP 503: Traceback /private/reference.wav token=private-secret")

    tts = BrokenTTS(cfg.outbox_dir)
    transport = FakeTransport()
    stats = HealthStats()
    worker = BridgeWorker(cfg, settings, llm, tts, transport, health_stats=stats)
    caplog.set_level("INFO")

    await worker.process_one(_task("ask", "用两句话介绍熊猫"))

    assert transport.sent_texts == []
    assert transport.sent_voices == []
    logs = worker.recent_logs()
    assert logs[0]["stage"] == "tts"
    assert logs[0]["status"] == "failed"
    for fragment in ("Traceback", "reference.wav", "private-secret"):
        assert fragment not in str(logs) + str(stats.snapshot()) + caplog.text


@pytest.mark.asyncio
async def test_turning_off_voice_mid_synthesis_cancels_inflight_and_next_sends_text(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice", active_account_id="10001")
    started = asyncio.Event()
    gate = asyncio.Event()
    llm = FakeLLM()
    tts = FakeTTS(cfg.outbox_dir, gate=gate, started=started)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    first_coro = asyncio.create_task(worker.process_one(_task("say", "正在合成的语音")))
    await started.wait()

    settings.set_mode("10001", "text", active_account_id="10001")
    gate.set()
    await first_coro

    assert transport.sent_voices == []
    assert transport.sent_texts == []
    assert all(not p.exists() for p in tts.created_files)
    assert worker.recent_logs()[0]["status"] == "cancelled"

    await worker.process_one(_task("say", "下一条消息"))
    assert len(transport.sent_texts) == 1
    assert transport.sent_texts[0][2] == "下一条消息"


@pytest.mark.asyncio
async def test_account_switch_drops_queued_tasks_from_old_account(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    llm = FakeLLM()
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport(account_id="10001", conn_id="conn-a")
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    await worker.enqueue(_task("say", "A的消息", account_id="10001", conn_id="conn-a"))
    assert worker.pending_count == 1

    old_s, new_s = transport.switch_account("20002", "conn-b")
    await worker.on_session_change(old_s, new_s)

    assert worker.pending_count == 0
    assert transport.sent_texts == []


@pytest.mark.asyncio
async def test_uncertain_voice_send_keeps_wav_for_manual_check(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice", active_account_id="10001")
    llm = FakeLLM()
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    transport.raise_uncertain_on_voice = True
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    await worker.process_one(_task("ping"))

    assert len(tts.created_files) == 1
    assert tts.created_files[0].exists()
    assert worker.recent_logs()[0]["status"] == "send_uncertain"
    assert tts.created_files[0].name in worker.recent_logs()[0]["detail"]
    assert str(tmp_path) not in worker.recent_logs()[0]["detail"]


@pytest.mark.asyncio
async def test_bilingual_ja_voice_sends_chinese_text_japanese_tts_and_chinese_memory(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode(
        "10001",
        "both",
        active_account_id="10001",
        voice_language="ja",
    )
    llm = FakeLLM(reply="哼，早点睡觉啦笨蛋。", ja_reply="ふぅん、早く寝なさいよバカ。")
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    await worker.process_one(_task("chat", "晚安哈基米"))

    assert len(llm.bilingual_calls) == 1
    assert transport.sent_texts[0][2] == "哼，早点睡觉啦笨蛋。"
    assert tts.calls == ["ふぅん、早く寝なさいよバカ。"]
    assert tts.call_langs == ["all_ja"]
    assert len(transport.sent_voices) == 1

    # Multi-turn memory stores the Chinese text, keeping future Chinese context clean
    history = worker.memory.get_history("10001", "private:20002")
    assert history[-1].content == "哼，早点睡觉啦笨蛋。"


@pytest.mark.asyncio
async def test_chime_in_task_passes_ambient_context_and_logs_label(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    llm = FakeLLM(reply="火锅必须配冰阔落呀！")
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    chime_task = CommandTask(
        request_id="chime01",
        account_id="10001",
        connection_id="conn-1",
        chat_type="group",
        target_id="88888",
        sender_id="30003",
        sender_name="阿强",
        message_id="m99",
        command="chat",
        argument="那不如去楼下新开那家火锅",
        is_chime_in=True,
        ambient_context=("[小明]: 今天吃啥", "[阿强]: 那不如去楼下新开那家火锅"),
    )
    await worker.process_one(chime_task)

    assert len(llm.calls) == 1
    assert "[小明]: 今天吃啥" in llm.calls[0][0]
    assert transport.sent_texts == [("group", "88888", "火锅必须配冰阔落呀！")]
    assert worker.recent_logs()[0]["command"] == "主动插话"


@pytest.mark.asyncio
async def test_group_smart_at_only_when_crowded(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    llm = FakeLLM(reply="去吃烤肉吧！")
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    crowded_flag = [False]
    sent_ids: list[str] = []

    worker = BridgeWorker(
        cfg,
        settings,
        llm,
        tts,
        transport,
        crowd_checker=lambda _g, _u, _ts: crowded_flag[0],
        on_bot_message_sent=lambda message_id, _text, **_scope: sent_ids.append(message_id),
    )

    grp_task = CommandTask(
        request_id="g1",
        account_id="10001",
        connection_id="conn-1",
        chat_type="group",
        target_id="88888",
        sender_id="30003",
        sender_name="小明",
        message_id="m1",
        command="chat",
        argument="今天吃啥",
    )

    # Quiet group -> no @
    await worker.process_one(grp_task)
    assert transport.sent_at_users[-1] is None
    assert sent_ids == ["m-sent-1"]

    # Crowded group -> @sender
    crowded_flag[0] = True
    await worker.process_one(grp_task)
    assert transport.sent_at_users[-1] == "30003"

    # Chime-in -> never @sender even when crowded
    chime_task = CommandTask(
        request_id="g2",
        account_id="10001",
        connection_id="conn-1",
        chat_type="group",
        target_id="88888",
        sender_id="30003",
        sender_name="小明",
        message_id="m2",
        command="chat",
        argument="大家晚上去哪玩",
        is_chime_in=True,
        ambient_context=("[小明]: 大家晚上去哪玩",),
    )
    await worker.process_one(chime_task)
    assert transport.sent_at_users[-1] is None


@pytest.mark.asyncio
async def test_poke_task_skips_llm_and_tts_and_triggers_poke_back(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "both")
    llm = FakeLLM()
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    poke_task = CommandTask(
        request_id="p1",
        account_id="10001",
        connection_id="conn-1",
        chat_type="group",
        target_id="88888",
        sender_id="30003",
        message_id="",
        command="poke",
        argument="啧，戳我干嘛，毛都要被你搓乱啦！",
        poke_back=True,
    )
    await worker.process_one(poke_task)

    assert len(llm.calls) == 0
    assert len(llm.bilingual_calls) == 0
    assert len(tts.calls) == 0
    assert transport.sent_texts == [("group", "88888", "啧，戳我干嘛，毛都要被你搓乱啦！")]
    assert transport.sent_pokes == [("group", "88888", "30003")]
    logs = worker.recent_logs()
    assert any(log["command"] == "拍一拍" and log["stage"] == "poke_back" and log["status"] == "ok" for log in logs)


@pytest.mark.asyncio
async def test_worker_includes_quoted_context_in_llm_prompt(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "text")
    llm = FakeLLM(reply="那换成烤肉吧！")
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    task = CommandTask(
        request_id="q1",
        account_id="10001",
        connection_id="conn-1",
        chat_type="group",
        target_id="88888",
        sender_id="30003",
        message_id="m9",
        command="chat",
        argument="你觉得靠谱吗",
        quoted_context="（对方引用了 群友#0004 的消息：「今晚去吃烤鱼吧」）",
    )
    await worker.process_one(task)
    assert len(llm.calls) == 1
    assert "今晚去吃烤鱼吧" in llm.calls[0][0]
    assert "你觉得靠谱吗" in llm.calls[0][0]


@pytest.mark.asyncio
async def test_say_always_attaches_voice_in_text_mostly_even_when_prob_zero(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
        occasional_voice_prob=0.0,
    )
    settings = AccountSettingsStore(cfg.settings_file, default_voice_prob=0.0)
    settings.set_mode("10001", "text_mostly", occasional_voice_prob=0.0)
    llm = FakeLLM()
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport, random_fn=lambda: 0.99)

    await worker.process_one(_task("say", "笨蛋"))
    assert transport.sent_texts == [("private", "20002", "笨蛋")]
    assert len(transport.sent_voices) == 1
    assert tts.calls == ["笨蛋"]


@pytest.mark.asyncio
async def test_say_and_bilingual_chat_route_voice_emotions(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "both", voice_language="ja")

    class EmoLLM(FakeLLM):
        async def generate_bilingual_ja_reply(
            self,
            prompt: str,
            *,
            history: Sequence[ChatMessage] | None = None,
            persona: str | None = None,
            voice_emotions: Sequence[str] | None = None,
        ) -> BilingualReply:
            self.bilingual_calls.append(prompt)
            assert voice_emotions is not None and "surprised" in voice_emotions
            return BilingualReply(text="诶！？吓我一跳！", voice_text="えっ！？びっくりした！", emotion="surprised")

        async def translate_to_japanese(self, text: str, *, persona: str | None = None) -> str:
            return "我が灯火が邪悪を払う！"

    llm = EmoLLM()
    tts = FakeTTS(cfg.outbox_dir)
    tts.emotions_list = ["normal", "intense", "stern", "surprised"]
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    # 1. Explicit /say #威严 override
    t_explicit = CommandTask(
        request_id="emo1",
        account_id="10001",
        connection_id="conn-1",
        chat_type="private",
        target_id="20002",
        sender_id="20002",
        message_id="m1",
        command="say",
        argument="今天天气不错",
        voice_emotion="stern",
    )
    await worker.process_one(t_explicit)
    # 2. Implicit /say auto-inferred intense
    await worker.process_one(_task("say", "我的灯将净化邪恶！"))
    # 3. Bilingual chat picks LLM emotion
    await worker.process_one(_task("chat", "突然吓你一下"))

    assert tts.call_emotions == ["stern", "intense", "surprised"]





@pytest.mark.asyncio
async def test_health_counts_delivered_replies_by_source(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    stats = HealthStats()
    worker = BridgeWorker(
        cfg, AccountSettingsStore(cfg.settings_file), FakeLLM(), FakeTTS(cfg.outbox_dir),
        FakeTransport(), health_stats=stats,
    )
    await worker.process_one(_task("chat", "hello"))
    for command in ("chat", "summary", "repeat", "poke"):
        await worker.process_one(replace(_task(command, "hello"), chat_type="group"))
    await worker.process_one(_task("chat", "ignored", conn_id="stale"))
    assert stats.snapshot()["sources"] == {
        "private": 1, "group": 1, "summary": 1, "repeat": 1, "poke": 1,
    }
    assert stats.snapshot()["replies"] == 5


@pytest.mark.asyncio
async def test_group_persona_follows_preset_edits_and_falls_back(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file, default_persona="global")
    llm = FakeLLM()
    worker = BridgeWorker(cfg, settings, llm, FakeTTS(cfg.outbox_dir), FakeTransport())
    settings.save_persona_preset("friend", "friendly")
    settings.set_group_policy("88", {"persona_preset": "friend", "chime_enabled": False})
    settings.set_group_policy("99", {"persona": "custom"})
    group = replace(_task("chat", "你好"), chat_type="group", target_id="88")
    await worker.process_one(group)
    settings.save_persona_preset("friend", "edited")
    await worker.process_one(replace(group, request_id="second"))
    await worker.process_one(replace(group, target_id="99", request_id="third"))
    await worker.process_one(_task("ask", "你好"))
    settings.delete_persona_preset("friend")
    await worker.process_one(replace(group, request_id="fourth"))
    assert [call[2] for call in llm.calls] == ["friendly", "edited", "custom", "global", "global"]
    assert AccountSettingsStore(cfg.settings_file).get_group_policies()["88"] == {"chime_enabled": False}
