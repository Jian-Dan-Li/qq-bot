import asyncio
import time
from dataclasses import replace

import pytest

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg, _task
from qq_voice_bridge._llm_context import ContextBuilder, ContextInput
from qq_voice_bridge.agy_client import AgyCliClient, _persona_hash
from qq_voice_bridge.handlers import MessageHandler
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.models import ChatMessage
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker


@pytest.fixture
def setup(tmp_path):
    config = replace(
        _cfg(tmp_path), allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"30001", "30002"}), long_memory_file=tmp_path / "facts.db",
        agy_sandbox_dir=tmp_path / "sandbox",
    )
    settings = AccountSettingsStore(config.settings_file, allowed_private_qq=config.allowed_private_qq)
    for group in config.allowed_group_ids:
        settings.set_group_policy(group, {"long_memory_enabled": True})
    store = LongTermMemoryStore(config.long_memory_file)
    transport = FakeTransport()
    return config, settings, store, transport


def build_worker(setup, llm, agy=None):
    config, settings, store, transport = setup
    return BridgeWorker(config, settings, llm, FakeTTS(config.outbox_dir), transport,
                        long_memory=store, agy_client=agy)


def group_task(text, *, speaker="101234", group="30001"):
    return replace(_task("chat", text), chat_type="group", target_id=group, sender_id=speaker)


@pytest.mark.asyncio
async def test_group_plain_memory_command_routes_without_mention(setup):
    config, settings, store, transport = setup
    llm = FakeLLM(fail=True)
    worker = build_worker(setup, llm)

    async def dispatch(task):
        await worker.process_one(task)
        return True

    handler = MessageHandler(config, dispatch, settings=settings)
    event = {
        "post_type": "message", "message_type": "group", "self_id": "10001", "group_id": "30001",
        "user_id": "101234", "message_id": "command-1",
        "message": [{"type": "text", "data": {"text": "帮我记住我喜欢喝桂花茶"}}],
    }
    assert await handler.handle_event(event, transport.session_state)
    assert llm.calls == []
    fact = store.query_facts("10001", chat_key="group:30001")["items"][0]
    assert fact.subject_id == "101234" and fact.content == "我喜欢喝桂花茶"
    assert not handler._group_summary_log["30001"]
    await worker.stop()


@pytest.mark.asyncio
async def test_commands_and_group_permissions_without_model_calls(setup):
    _, settings, store, transport = setup
    llm = FakeLLM(fail=True)
    worker = build_worker(setup, llm)
    await worker.process_one(_task("chat", "长期记住我叫阿星"))
    await worker.process_one(_task("chat", "把我的昵称改成小星"))
    current = store.query_facts("10001", chat_key="private:20002", status="active")["items"][0]
    assert "小星" in current.content and current.retention == "permanent"
    assert current.supersedes_id is not None
    await worker.process_one(_task("chat", "忘掉昵称"))
    assert not store.query_facts("10001", chat_key="private:20002", status="active")["items"]
    await worker.process_one(_task("chat", "记住我的密码是synthetic"))
    assert "隐私" in transport.sent_texts[-1][2]
    await worker.process_one(replace(_task("chat", "记住我喜欢喝茶"), sender_id="20003", target_id="20003"))
    assert "未开放" in transport.sent_texts[-1][2]

    persona = _persona_hash(settings.get_persona())
    chat = "group:30001"
    own = store.add_fact("10001", chat, "我喜欢喝拿铁", slot="food_like", kind="preference",
                         subject_id="101234", persona_key=persona)
    other = store.add_fact("10001", chat, "我喜欢喝拿铁", slot="food_like", kind="preference",
                           subject_id="201234", persona_key=persona)
    shared = store.add_fact("10001", chat, "本群约定周五讨论", subject_id=chat, slot="schedule")
    own_second = store.add_fact("10001", chat, "我喜欢喝美式", slot="food_like", kind="preference",
                                subject_id="101234", persona_key=persona)
    for guarded in (other, shared):
        await worker.process_one(group_task(f"忘记 #{guarded.id}"))
        assert "没有找到" in transport.sent_texts[-1][2]
        await worker.process_one(group_task(f"更正 #{guarded.id} 为我喜欢喝茶"))
        assert "没有找到" in transport.sent_texts[-1][2]
    await worker.process_one(group_task("更正我喜欢喝茶"))
    response = transport.sent_texts[-1][2]
    assert f"#{own.id}" in response and f"#{own_second.id}" in response
    assert f"#{other.id}" not in response
    await worker.process_one(group_task(f"忘记 #{own.id}"))
    assert {fact.id for fact in store.query_facts("10001", chat_key=chat)["items"]} == {
        other.id, shared.id, own_second.id,
    }
    assert llm.calls == []
    assert worker.memory.get_history("10001", chat) == []
    await worker.stop()


@pytest.mark.asyncio
async def test_evidence_dedup_explicit_correction_and_conflict(setup):
    _, _, store, _ = setup
    worker = build_worker(setup, FakeLLM())
    for text in ("我喜欢喝拿铁", "平时最爱喝拿铁咖啡", "我不喝拿铁"):
        await worker.process_one(_task("chat", text))
    assert not store.recall_facts("10001", "private:20002", "拿铁")
    rows = store.query_facts("10001", status="conflict")["items"]
    assert len(rows) == 2 and rows[0].conflict_id == rows[1].conflict_id
    assert max(row.confirmation_count for row in rows) == 2
    await worker.process_one(group_task("我住在杭州"))
    await worker.process_one(group_task("其实我不再住在杭州"))
    rows = store.query_facts("10001", chat_key="group:30001")["items"]
    assert rows[0].polarity == -1 and rows[0].supersedes_id == rows[1].id
    assert rows[1].status == "superseded"
    await worker.stop()


@pytest.mark.asyncio
async def test_non_evidence_and_chatter_gate(setup):
    _, _, store, _ = setup
    llm = FakeLLM(reply="我喜欢吃香菜")
    worker = build_worker(setup, llm)
    for text in ("我喜欢吃辣吗", "我大概喜欢吃辣", "假装我是医生", "我喜欢吃辣，开玩笑",
                 "群友说我喜欢吃辣", "「我喜欢吃辣」", "哈哈哈哈"):
        await worker.process_one(_task("chat", text))
    await worker.process_one(replace(_task("chat", "我叫引用人"), is_quote_only=True, quoted_context="引用"))
    assert not store.query_facts("10001")["items"]
    assert len(llm.calls) == 8
    assert store.telemetry_snapshot()["recall_skipped"] >= 1
    assert store.telemetry_snapshot()["injected_facts"] == 0
    await worker.stop()


@pytest.mark.asyncio
async def test_reply_subject_persona_group_account_and_expiry_isolation(setup):
    _, settings, store, _ = setup
    llm = FakeLLM()
    worker = build_worker(setup, llm)
    persona = _persona_hash(settings.get_persona())
    for account, group, subject, profile, content in (
        ("10001", "30001", "101234", persona, "杭州咖啡店的本人成员偏好"),
        ("10001", "30001", "group:30001", "", "杭州咖啡店的群公共预订"),
        ("10001", "30001", "201234", persona, "杭州咖啡店的他人偏好"),
        ("10001", "30001", "101234", "different", "杭州咖啡店的另一人设"),
        ("10001", "30002", "101234", persona, "杭州咖啡店的另一个群"),
        ("10002", "30001", "101234", persona, "杭州咖啡店的另一个账号"),
    ):
        store.add_fact(account, f"group:{group}", content, subject_id=subject, persona_key=profile)
    store.add_fact("10001", "group:30001", "杭州咖啡店的过期临时状态", kind="temporary_state",
                   subject_id="101234", expires_at=time.time() - 1)
    await asyncio.gather(
        worker.process_one(group_task("杭州咖啡店有什么偏好？")),
        worker.process_one(group_task("杭州咖啡店有什么偏好？", speaker="201234")),
    )
    contexts = [call[2] for call in llm.calls]
    assert sum("本人成员偏好" in prompt for prompt in contexts) == 1
    assert sum("他人偏好" in prompt for prompt in contexts) == 1
    assert all("群公共预订" in prompt for prompt in contexts)
    assert not any(word in prompt for prompt in contexts for word in ("另一个", "另一人设", "过期临时状态"))
    assert store.telemetry_snapshot()["injected_facts"] == 4
    await worker.stop()


def test_budget_retained_history_summary_and_handoff_dedup():
    builder = ContextBuilder(recent_turns=1)
    old = ChatMessage("user", "用户准备在周六去图书馆归还资料。")
    recent = ChatMessage("user", "我喜欢喝拿铁")
    items = (
        {"id": 1, "revision": 1, "content": "我喜欢喝拿铁咖啡"},
        {"id": 2, "revision": 1, "content": "用户准备在周六去图书馆归还资料"},
        {"id": 3, "revision": 1, "content": "用户喜欢拍摄夜景"},
        {"id": 4, "revision": 1, "content": "保留必要的第三条事实"},
        {"id": 5, "revision": 1, "content": "较长的普通记忆内容" * 30},
    )
    source = ContextInput(
        "当前问题", "稳定人格前缀", history=(old, recent), quotes=("必要引用内容",),
        handoff_summary="用户喜欢拍摄夜景", memory_items=items, memory_token_budget=40,
    )
    built = builder.build(source, max_chars=800)
    assert built.memory_count == 1 and 0 < built.memory_tokens <= 40
    assert "保留必要的第三条事实" in built.leading_context and "拿铁咖啡" not in built.leading_context
    assert built.leading_context.count("用户准备在周六去图书馆归还资料") == 1
    assert built.leading_context.count("用户喜欢拍摄夜景") == 1
    assert "当前问题" in built.dynamic_input and "必要引用内容" in built.dynamic_input
    assert built.stable_prefix == "稳定人格前缀"
    cut = builder.build(replace(source, history=(old, ChatMessage("user", "重复历史" * 90)),
                                memory_items=(items[1],), handoff_summary=""), max_chars=76,
                        summary_enabled=False)
    assert not cut.history and cut.memory_count == 1
    revised = builder.build(replace(source, memory_items=(*items[:3], {**items[3], "revision": 2}, items[4])),
                            max_chars=800)
    assert built.memory_fingerprint != revised.memory_fingerprint


@pytest.mark.asyncio
@pytest.mark.parametrize("invalidate", ["mute", "clear"])
async def test_bridge_recheck_during_reply(setup, invalidate):
    _, settings, store, transport = setup
    started, resume = asyncio.Event(), asyncio.Event()

    class BlockingModel(FakeLLM):
        async def generate_reply(self, prompt, **kwargs):
            assert "群聊见闻" in kwargs["persona"]
            started.set()
            await resume.wait()
            return "这里有过时的桥接内容"

    worker = build_worker(setup, BlockingModel())
    store.add_fact("10001", "group:30001", "群里刚刚举办了机器人比赛", category="moment", importance=.9,
                   subject_id="group:30001")
    job = asyncio.create_task(worker.process_one(_task("chat", "刚刚的机器人比赛怎么样？")))
    await asyncio.wait_for(started.wait(), 2)
    if invalidate == "mute":
        settings.patch_group_policy("30001", {"muted": True})
    else:
        store.clear_chat_facts("10001", "group:30001")
    resume.set()
    await job
    assert transport.sent_texts == []
    assert worker.memory.get_history("10001", "private:20002") == []
    await worker.stop()


@pytest.mark.asyncio
async def test_agy_forgets_previous_bridge_session_and_handoff(setup, monkeypatch):
    cfg, settings, store, transport = setup
    cfg = replace(cfg, agy_enabled=True, agy_private_enabled=True, agy_bin_path="fake-agy", agy_warm_pool_size=0)
    agy = AgyCliClient(cfg, long_memory=store)
    calls = []

    async def exchange(prompt, *, conversation_id, **kwargs):
        calls.append((conversation_id, prompt))
        return "本轮回复", f"conv-{len(calls)}"

    monkeypatch.setattr(agy, "_run_oneshot_turn", exchange)
    worker = build_worker((cfg, settings, store, transport), FakeLLM(fail=True), agy)
    store.add_fact("10001", "group:30001", "群里刚刚举办了机器人比赛", category="moment", importance=.9,
                   subject_id="group:30001")
    await worker.process_one(_task("chat", "机器人比赛怎么样？"))
    assert "机器人比赛" in calls[0][1] and "群聊见闻" in calls[0][1]
    saved = store.get_agy_session("10001", "private:20002")
    store.save_agy_session("10001", "private:20002", saved.conversation_id, saved.model, saved.turn_count,
                           persona_hash=saved.persona_hash, handoff_summary="旧桥接摘要标识")
    settings.patch_group_policy("30001", {"muted": True})
    await worker.process_one(_task("chat", "早安"))
    assert len(calls) == 2 and calls[1][0] is None
    assert all(text not in calls[1][1] for text in ("机器人比赛", "旧桥接摘要标识", "群聊见闻"))
    await worker.stop()
    await agy.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["short_delete", "long_clear", "cancel", "exception"])
async def test_background_single_flight_clean_exit_and_no_revival(setup, operation):
    _, _, store, _ = setup
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    class ExtractModel(FakeLLM):
        async def extract_long_term_facts(self, system_prompt, user_prompt):
            nonlocal calls
            calls += 1
            assert "助手伪造证词" not in user_prompt
            started.set()
            await release.wait()
            if operation == "exception":
                raise RuntimeError("offline extraction failure")
            return '[{"fact": "Atlas meets every Tuesday.", "importance": 0.8}]'

    worker = build_worker(setup, ExtractModel())
    scope = ("10001", "private:20002")
    worker.memory.append_turn(*scope, "旧的短期轮次", "助手伪造证词")
    task = _task("chat", "Atlas meets every Tuesday.")
    short_generation = worker.memory.get_clear_generation(*scope)
    long_generation = store.get_clear_generation(*scope)
    for _ in range(8):
        await worker._maybe_update_long_memory(task, task.argument, short_generation,
                                               long_memory_generation=long_generation)
    await asyncio.wait_for(started.wait(), 2)
    assert calls == 1 and len(worker._extract_tasks) == 1
    job = next(iter(worker._extract_tasks))
    if operation == "short_delete":
        _, revision = worker.memory.session_snapshot(*scope)
        worker.memory.delete_message(*scope, 0, expected_revision=revision)
    elif operation == "long_clear":
        store.clear_chat_facts(*scope)
    elif operation == "cancel":
        job.cancel()
    release.set()
    await asyncio.gather(job, return_exceptions=True)
    assert not worker._extract_tasks and not worker._extract_scopes
    assert not store.query_facts(scope[0])["items"]
    await worker.stop()
