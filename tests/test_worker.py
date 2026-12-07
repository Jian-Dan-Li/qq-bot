from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Sequence
import uuid

import pytest

from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.llm_client import LLMError
from qq_voice_bridge.memory import ConversationMemoryStore
from qq_voice_bridge.models import BilingualReply, ChatMessage, ChatType, CommandTask, SessionState
from qq_voice_bridge.onebot_client import OneBotUncertainSendError
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.tts_client import TTSError
from qq_voice_bridge.worker import BridgeWorker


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
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    await worker.process_one(_task("chat", "你叫什么名字？"))
    assert len(transport.sent_texts) == 1
    assert len(transport.sent_voices) == 1
    assert transport.sent_texts[0][2] == "我叫哈基米呀！"

    # Even if TTS fails, text reply is still delivered
    tts.fail = True
    await worker.process_one(_task("chat", "今天开心吗？"))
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
async def test_voice_mode_stays_silent_when_tts_fails_and_logs_stage(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice", active_account_id="10001")
    llm = FakeLLM()
    tts = FakeTTS(cfg.outbox_dir, fail=True)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    await worker.process_one(_task("ask", "用两句话介绍熊猫"))

    assert transport.sent_texts == []
    assert transport.sent_voices == []
    logs = worker.recent_logs()
    assert logs[0]["stage"] == "tts"
    assert logs[0]["status"] == "failed"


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
        on_bot_message_sent=sent_ids.append,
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



