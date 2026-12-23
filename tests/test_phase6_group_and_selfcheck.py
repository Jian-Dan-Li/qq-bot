from contextlib import closing
from dataclasses import replace
from datetime import datetime
import json
import socket
import sqlite3
from types import SimpleNamespace

import pytest

from qq_voice_bridge._diagnostics import run_config_self_check
from qq_voice_bridge._group_policy import GroupPolicy
from qq_voice_bridge._group_understanding import GroupContextTracker, evaluate_chime_in
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.settings import AccountSettingsStore


def decide(tracker, text="大家周末想吃什么？", *, now=20, policy=None, **kwargs):
    return evaluate_chime_in(
        tracker, "group", "alice", text, now,
        policy or GroupPolicy.from_config(BridgeConfig(group_chime_prob=0.5)),
        random_fn=kwargs.pop("random_fn", lambda: 0.0), **kwargs,
    )


@pytest.mark.parametrize(("policy_patch", "flags", "reason"), [
    ({"muted": True}, {"banned": True, "admin_allowed": False}, "muted"),
    ({}, {"banned": True, "admin_allowed": False}, "banned"),
    ({}, {"admin_allowed": False}, "admin_restricted"),
    ({}, {"natural_chat_enabled": False}, "disabled"),
    ({"chime_enabled": False}, {}, "disabled"),
])
def test_hard_policy_gates_run_before_detection_and_random(policy_patch, flags, reason):
    policy = replace(GroupPolicy.from_config(BridgeConfig()), **policy_patch)
    result = decide(GroupContextTracker(), "紧急通知，闭嘴！", policy=policy,
                    ignored_bot_qq={"alice"}, random_fn=lambda: pytest.fail("rolled"), **flags)
    assert not result.allowed
    assert result.reason == reason
    assert result.effective_prob == 0


@pytest.mark.parametrize("flags", [
    {"mentions": {"bob"}, "bot_id": "bot"},
    {"is_reply": True, "quoted_sender_id": "bob", "bot_id": "bot"},
])
def test_member_directed_messages(flags):
    tracker = GroupContextTracker()
    assert decide(tracker, **flags).reason == "member_dialogue"
    tracker.record_message("group", "alice", "大家周末想吃什么？", 20,
                           **{key: value for key, value in flags.items() if key != "bot_id"})
    assert decide(tracker, bot_id="bot").reason == "member_dialogue"


def test_dense_conversation_between_two_members():
    tracker = GroupContextTracker()
    for now, sender in enumerate(("alice", "bob", "alice", "bob"), start=16):
        tracker.record_message("group", sender, f"先讨论这个方案{now}", now)
    assert decide(tracker).reason == "member_dialogue"
    assert decide(tracker, now=60).allowed
    tracker.record_message("group", "carol", "我也来讨论这个方案", 20)
    assert decide(tracker, now=21).allowed


@pytest.mark.parametrize(("text", "reason"), [
    ("你闭嘴，别装了", "conflict_scene"),
    ("大家别吵架，有病吧", "conflict_scene"),
    ("紧急通知，有人报警了", "serious_scene"),
    ("正式公告，发布开会纪要", "serious_scene"),
    ("发布讣告，集体悼念", "serious_scene"),
])
def test_sensitive_scenes(text, reason):
    assert decide(GroupContextTracker(), text).reason == reason


def test_relevance_density_and_probability_cap():
    tracker = GroupContextTracker()
    unrelated = decide(tracker, "今天窗外天气不错")
    open_chat = decide(tracker)
    nickname = decide(tracker, "星喵你觉得呢？", bot_nickname="星喵")
    assert 0 < unrelated.effective_prob < open_chat.effective_prob < nickname.effective_prob == 0.5
    assert not decide(tracker, random_fn=lambda: 0.5).allowed
    assert decide(tracker, "星喵你觉得呢？", trigger_keywords={"星喵"}).effective_prob == 0.5
    for now in range(18):
        tracker.record_message("group", str(now % 3), f"普通群聊消息{now}", now)
    busy = decide(tracker, "星喵你觉得呢？", bot_nickname="星喵")
    assert busy.relevance_score == nickname.relevance_score
    assert 0 < busy.effective_prob < nickname.effective_prob


def test_reply_relevance_and_topic_limit_reset():
    tracker = GroupContextTracker()
    tracker.record_bot_reply("group", "火锅推荐蘑菇汤底", 10)
    assert decide(tracker, "火锅推荐蘑菇汤底不错").relevance_score == 0.8
    for now in (21, 23):
        tracker.record_message("group", "alice", "周末去吃火锅怎么样", now - 1)
        tracker.record_bot_reply("group", "我也觉得不错", now, is_chime_in=True, target_sender_id="alice")
    assert decide(tracker, "周末去吃火锅怎么样", now=24).reason == "topic_limit"
    assert decide(tracker, "周末去吃火锅怎么样", now=210).allowed
    assert decide(tracker, "大家推荐哪部电影？", now=25).allowed
    tracker.record_message("group", "alice", "大家推荐哪部电影？", 25)
    tracker.record_bot_reply("group", "我推荐一部纪录片", 26, is_chime_in=True, target_sender_id="alice")
    assert decide(tracker, "大家推荐哪部电影？", now=27).allowed


@pytest.mark.parametrize("mode", ["known_bot", "echo", "directed"])
def test_loop_guard_cooldown_and_group_isolation(mode):
    tracker = GroupContextTracker()
    for now in range(4):
        sender = "a" if now % 2 else "b"
        text = "自动回复测试" if mode == "echo" else f"自动回复{sender}"
        tracker.record_message("group", sender, text, now, is_bot=(mode == "known_bot" and sender == "a"),
                               mentions={"a" if sender == "b" else "b"} if mode == "directed" else ())
    assert decide(tracker).reason == "bot_loop_guard"
    assert decide(tracker, now=94).allowed
    assert decide(tracker, now=94, ignored_bot_qq={"alice"}).reason == "bot_loop_guard"
    assert evaluate_chime_in(tracker, "other", "alice", "大家周末去哪里？", 20,
                             GroupPolicy.from_config(BridgeConfig()), random_fn=lambda: 0).allowed


def test_group_capacity_evicts_least_recently_used_state():
    tracker = GroupContextTracker(max_groups=2)
    for key in ("group", "second"):
        for now, sender in enumerate(("a", "b", "a", "b")):
            tracker.record_message(key, sender, "自动回声测试", now)
    tracker.record_message("second", "alice", "普通消息", 5)
    tracker.record_message("third", "alice", "第三个群", 6)
    assert len(tracker) == 2
    assert decide(tracker).allowed
    default_tracker = GroupContextTracker()
    for index in range(257):
        default_tracker.record_message(str(index), "alice", "容量测试消息", 0)
    assert len(default_tracker) == 256


def create_db(path, sql):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(sql)


@pytest.fixture
def release(tmp_path):
    for name in ("outbox", "stickers"):
        (tmp_path / name).mkdir()
    memory_schema = "CREATE TABLE facts (id TEXT, account_id TEXT, content TEXT);"
    create_db(tmp_path / "memory.db", memory_schema)
    create_db(tmp_path / "memory.backup-v2-100.db", memory_schema
              + "CREATE TABLE memory_generations (scope_key TEXT, gen INTEGER);")
    create_db(tmp_path / "budget.db", "CREATE TABLE attempts (id INTEGER);")
    config = BridgeConfig(
        admin_token="fake-admin-token-secret", onebot_token="fake-onebot-token-secret",
        onebot_ws_url="ws://127.0.0.1:3001/?token=fake-url-token-secret",
        gemini_api_key="fake-gemini-api-key-secret", allowed_private_qq=frozenset({"7777777777"}),
        tts_ref_audio=str(tmp_path / "private-audio.wav"), settings_file=tmp_path / "settings.json",
        memory_file=tmp_path / "short-memory.json", long_memory_file=tmp_path / "memory.db",
        llm_budget_file=tmp_path / "budget.db", outbox_dir=tmp_path / "outbox",
        stickers_dir=tmp_path / "stickers",
    )
    return config, AccountSettingsStore(config.settings_file)


def item_map(result):
    return {item["key"]: item for item in result["items"]}


def test_config_self_check_ok_no_network_no_writes_or_secret_leaks(release, tmp_path, monkeypatch):
    config, settings = release
    calls = []

    def unexpected(*args, **kwargs):
        calls.append("attempt")
        raise AssertionError("a local check attempted network I/O")

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, unexpected)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    result = run_config_self_check(config, settings)
    assert result["overall"] == "ok"
    assert result["counts"] == {"ok": 9, "warning": 0, "error": 0}
    assert result["network_calls"] == 0 and not calls
    assert datetime.fromisoformat(result["checked_at"]).utcoffset() is not None
    assert set(item_map(result)) == {
        "required_config", "llm_providers", "paid_model_auth", "storage_and_dbs",
        "scheduler_config", "timezone_and_quiet_hours", "proactive_policy",
        "voice_and_media", "backup_and_recovery",
    }
    assert all(set(item) == {"key", "title", "status", "summary", "details"}
               and all(isinstance(detail, str) for detail in item["details"]) for item in result["items"])
    assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    serialized = json.dumps(result)
    assert all(secret not in serialized for secret in (
        config.admin_token, config.onebot_token, config.gemini_api_key, "fake-url-token-secret",
        "7777777777", str(tmp_path), tmp_path.as_posix(), "private-audio.wav",
    ))


def test_config_self_check_warnings(release):
    config, settings = release
    settings.set_llm_policy({"model_cost_classes": {"gemini:paid-alternate": "paid"}}, revision=0)
    config = replace(config, llm_fallback_model=config.llm_model, llm_strong_model="paid-alternate",
                     agy_strong_model="agy-alternate", tts_fallback_to_text=False)
    proactive = SimpleNamespace(_policy={
        "enabled": True, "paused": True, "allow_users": ["7777777777"], "deny_users": ["7777777777"],
        "hourly_limit": 2, "daily_limit": 4, "min_interval_sec": 120,
        "timezone": "UTC+08:00", "quiet_start": "23:00", "quiet_end": "08:00",
    })
    result = run_config_self_check(config, settings, proactive=proactive)
    assert result["overall"] == "warning"
    items = item_map(result)
    for key in ("llm_providers", "paid_model_auth", "proactive_policy", "voice_and_media"):
        assert items[key]["status"] == "warning"
    assert any("跨午夜" in detail for detail in items["timezone_and_quiet_hours"]["details"])
    assert any("已暂停" in detail for detail in items["proactive_policy"]["details"])
    assert "7777777777" not in json.dumps(result)
    authorized = run_config_self_check(replace(config, llm_paid_models_allowed=frozenset({"paid-alternate"})),
                                       settings)
    assert item_map(authorized)["paid_model_auth"]["status"] == "ok"


def test_config_self_check_errors_are_redacted(release, tmp_path):
    config, settings = release
    config.long_memory_file.write_bytes(b"broken database")
    (tmp_path / "memory.backup-v2-100.db").write_bytes(b"broken backup")
    config = replace(config, admin_host="192.0.2.1", admin_token="", allowed_private_qq=frozenset(),
                     onebot_ws_url="invalid://fake-ws-secret", llm_provider="fake-provider-secret",
                     tts_url="https://a:fake-tts-secret", tts_max_concurrency=True,
                     long_memory_backup_keep_count=True)
    result = run_config_self_check(
        config, settings, scheduler={"db_path": tmp_path / "missing.db"},
        proactive={"enabled": True, "hourly_limit": True, "timezone": "Fake/Secret-Location",
                   "quiet_start": "25:00", "quiet_end": "08:00"},
    )
    items = item_map(result)
    assert result["overall"] == "error"
    assert result["counts"] == {"ok": 1, "warning": 0, "error": 8}
    assert items["paid_model_auth"]["status"] == "ok"
    serialized = json.dumps(result)
    assert all(secret not in serialized for secret in (
        "fake-ws-secret", "fake-provider-secret", "fake-tts-secret", "Secret-Location",
        config.onebot_token, tmp_path.as_posix(),
    ))


def test_scheduler_counts_and_live_wal_integrity_are_read_only(release, tmp_path):
    from threading import RLock

    config, settings = release
    path = tmp_path / "scheduler.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE scheduled_tasks (
                status, last_status, next_run_at, claim_token, missed_policy, max_catchup_sec
            );
            CREATE TABLE task_executions (status);
            INSERT INTO scheduled_tasks VALUES ('active', 'failed', 1, NULL, 'skip', 60);
            INSERT INTO scheduled_tasks VALUES ('active', 'sent', 1, NULL, 'catch_up_once', 99999999999);
        """)
        store = SimpleNamespace(_db=db, _lock=RLock())
        scheduler = SimpleNamespace(store=store)
        before = db.total_changes
        result = run_config_self_check(config, settings, scheduler=scheduler)
        assert before == db.total_changes
    items = item_map(result)
    assert items["scheduler_config"]["status"] == "warning"
    assert "异常任务 1 项，过期积压 1 项。" in items["scheduler_config"]["details"]
    assert "scheduler 目录可读写。" in items["storage_and_dbs"]["details"]
