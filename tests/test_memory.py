from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from qq_voice_bridge import memory
from qq_voice_bridge.memory import ConversationMemoryStore
from qq_voice_bridge.models import ChatMessage


TIMESTAMP = "2026-01-01T00:00:00+00:00"


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: clock.now))
    monkeypatch.setattr(memory, "utc_now_iso", lambda: TIMESTAMP)
    return clock


def test_missing_memory_and_blank_turns_do_not_write(tmp_path):
    path = tmp_path / "nested" / "memory.json"
    store = ConversationMemoryStore(path)

    assert store.get_history("10", "private:20") == []
    assert store.summary() == []
    assert store.clear_chat("10", "private:20") == 0
    assert store.clear_all() == 0
    store.append_turn("10", "private:20", " \t", "reply")
    store.append_turn("10", "private:20", "question", "\n")
    assert store.get_history("10", "private:20") == []
    assert not path.parent.exists()


def test_turn_round_trips_and_sessions_are_isolated(tmp_path, clock):
    path = tmp_path / "nested" / "memory.json"
    store = ConversationMemoryStore(path)
    reply = "\u56de\u590d" * 30
    store.append_turn(" 10 ", " private:20 ", " question ", f" {reply} ")

    history = store.get_history("10", "private:20")
    assert history == [
        ChatMessage("user", "question", TIMESTAMP),
        ChatMessage("assistant", reply, TIMESTAMP),
    ]
    assert store.get_history("10", "private:21") == []
    assert store.get_history("11", "private:20") == []
    history.clear()

    reloaded = ConversationMemoryStore(path)
    assert reloaded.get_history("10", "private:20") == store.get_history("10", "private:20")
    assert reloaded.summary(" 10 ") == [
        {
            "account_id": "10",
            "chat_key": "private:20",
            "messages": 2,
            "turns": 1,
            "last_timestamp": TIMESTAMP,
            "last_preview": reply[:50],
            "revision": reloaded.session_snapshot("10", "private:20")[1],
        }
    ]
    assert reloaded.summary("11") == []


@pytest.mark.parametrize(
    "contents",
    [
        pytest.param(b'{"sessions":', id="truncated-json"),
        pytest.param(b"\xff", id="invalid-utf8"),
        pytest.param(b"[]", id="invalid-root"),
        pytest.param(b'{"sessions": []}', id="invalid-sessions"),
    ],
)
def test_corrupt_file_blocks_write(tmp_path, contents):
    path = tmp_path / "memory.json"
    path.write_bytes(contents)

    store = ConversationMemoryStore(path)
    assert store.summary() == []
    assert path.read_bytes() == contents

    with pytest.raises(OSError):
        store.append_turn("10", "private:20", "question", "reply")
    assert path.read_bytes() == contents


def test_read_os_error_is_treated_as_empty(tmp_path, monkeypatch):
    path = tmp_path / "memory.json"
    path.write_text('{"sessions": {}}', encoding="utf-8")
    read_text = Path.read_text

    def unreadable(self, *args, **kwargs):
        if self == path:
            raise PermissionError("read denied")
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unreadable)

    assert ConversationMemoryStore(path).summary() == []


def test_load_filters_invalid_entries_and_prunes_expired_sessions(tmp_path, clock):
    path = tmp_path / "memory.json"
    path.write_text(
        json.dumps(
            {
                "sessions": {
                    "10:private:20": [
                        None,
                        {"role": "system", "content": "ignored"},
                        {"role": "user", "content": 42},
                        {"role": "assistant", "content": " "},
                        {"role": "user", "content": "old", "ts": 939.5},
                        {"role": "user", "content": "cutoff", "ts": 940},
                        {"role": "assistant", "content": "current"},
                    ],
                    "10:private:21": [{"role": "user", "content": "old", "ts": 939}],
                    "10:private:22": "invalid",
                }
            }
        ),
        encoding="utf-8",
    )

    store = ConversationMemoryStore(path, ttl_sec=60)

    assert store.get_history("10", "private:20") == [
        ChatMessage("user", "cutoff", TIMESTAMP),
        ChatMessage("assistant", "current", TIMESTAMP),
    ]
    assert [row["chat_key"] for row in store.summary()] == ["private:20"]


def test_ttl_floor_keeps_exact_cutoff_and_removes_expired_turns(tmp_path, clock):
    path = tmp_path / "memory.json"
    store = ConversationMemoryStore(path, ttl_sec=1)
    store.append_turn("10", "private:20", "old question", "old reply")
    clock.now += 1
    store.append_turn("10", "private:20", "new question", "new reply")
    store.append_turn("10", "private:21", "other question", "other reply")

    clock.now = 1060.0
    assert len(store.get_history("10", "private:20")) == 4
    clock.now += 0.5
    assert [message.content for message in store.get_history("10", "private:20")] == [
        "new question",
        "new reply",
    ]
    clock.now += 1
    assert store.summary() == []

    store.append_turn("10", "private:22", "fresh question", "fresh reply")
    assert set(json.loads(path.read_text(encoding="utf-8"))["sessions"]) == {"10:private:22"}


def test_capacity_limits_new_turns_and_reloaded_history(tmp_path, clock):
    path = tmp_path / "memory.json"
    store = ConversationMemoryStore(path, max_turns=2)
    for index in range(3):
        store.append_turn("10", "private:20", f"question {index}", f"reply {index}")
    store.append_turn("10", "private:21", "other question", "other reply")

    history = store.get_history("10", "private:20")
    assert [message.content for message in history] == [
        "question 1", "reply 1", "question 2", "reply 2"
    ]
    assert ConversationMemoryStore(path, max_turns=2).get_history("10", "private:20") == history
    minimum = ConversationMemoryStore(path, max_turns=0)
    assert minimum.get_history("10", "private:20") == history[-2:]
    assert len(minimum.get_history("10", "private:21")) == 2

    minimum.append_turn("10", "private:20", "final question", "final reply")
    assert [message.content for message in minimum.get_history("10", "private:20")] == [
        "final question", "final reply"
    ]


def test_clear_counts_messages_and_invalidates_generations_by_scope(tmp_path):
    path = tmp_path / "memory.json"
    store = ConversationMemoryStore(path)
    sessions = [("10", "private:20"), ("10", "private:21"), ("100", "private:20")]
    for account, chat in sessions:
        store.append_turn(account, chat, "question", "reply")
    generations = [store.get_clear_generation(*key) for key in sessions]

    assert store.clear_chat(" 10 ", " private:20 ") == 2
    assert store.get_clear_generation(*sessions[0]) != generations[0]
    assert store.get_clear_generation(*sessions[1]) == generations[1]
    assert store.clear_all(" 10 ") == 2
    assert store.get_clear_generation(*sessions[1]) != generations[1]
    assert store.get_clear_generation(*sessions[2]) == generations[2]
    assert store.clear_all() == 2

    for (account, chat), generation in zip(sessions, generations):
        store.append_turn(account, chat, "stale", "reply", expected_generation=generation)
    assert ConversationMemoryStore(path).summary() == []
    assert store.summary() == []


@pytest.mark.parametrize("replace_fails", [False, True], ids=["replacement", "replace-error"])
def test_atomic_write_replaces_complete_temp_file_and_cleans_up(
    tmp_path, clock, monkeypatch, replace_fails
):
    path = tmp_path / "memory.json"
    store = ConversationMemoryStore(path)
    store.append_turn("10", "private:20", "first", "reply")
    original = path.read_bytes()
    real_replace = memory.os.replace
    replacements = []

    def replace(source, destination):
        assert destination == path
        assert source.parent == path.parent
        assert source != path
        assert path.read_bytes() == original
        pending = json.loads(source.read_text(encoding="utf-8"))["sessions"]["10:private:20"]
        assert [item["content"] for item in pending] == ["first", "reply", "second", "reply"]
        replacements.append(source)
        if replace_fails:
            raise OSError("replace failed")
        real_replace(source, destination)

    monkeypatch.setattr(memory, "os", SimpleNamespace(
        fdopen=memory.os.fdopen, fsync=memory.os.fsync, replace=replace
    ))

    if replace_fails:
        with pytest.raises(OSError, match="replace failed"):
            store.append_turn("10", "private:20", "second", "reply")
        assert path.read_bytes() == original
    else:
        store.append_turn("10", "private:20", "second", "reply")
        assert len(ConversationMemoryStore(path).get_history("10", "private:20")) == 4

    assert len(replacements) == 1
    assert list(tmp_path.iterdir()) == [path]

@pytest.mark.parametrize("operation", ["chat", "account", "all", "append"])
def test_failed_mutation_can_retry(tmp_path, monkeypatch, operation):
    path = tmp_path / "memory.json"
    store = ConversationMemoryStore(path)
    key = ("1", "private:2")
    store.append_turn(*key, "old", "reply")
    history = store.get_history(*key)
    generation = store.get_clear_generation(*key)
    mutate = {
        "chat": lambda: store.clear_chat(*key),
        "account": lambda: store.clear_all("1"),
        "all": store.clear_all,
        "append": lambda: store.append_turn(*key, "new", "reply", expected_generation=generation),
    }[operation]

    def fail(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(memory.os, "replace", fail)
        with pytest.raises(OSError, match="disk full"):
            mutate()
    assert store.get_clear_generation(*key) == generation
    assert store.get_history(*key) == ConversationMemoryStore(path).get_history(*key) == history
    mutate()
    expected = ["old", "reply", "new", "reply"] if operation == "append" else []
    assert [msg.content for msg in store.get_history(*key)] == expected
    assert ConversationMemoryStore(path).get_history(*key) == store.get_history(*key)


def test_retries_unreadable_file_before_write(tmp_path, monkeypatch):
    path = tmp_path / "memory.json"
    ConversationMemoryStore(path).append_turn("1", "chat", "old", "reply")
    original = path.read_bytes()

    def denied(*args, **kwargs):
        raise PermissionError("read denied")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", denied)
        store = ConversationMemoryStore(path)
        with pytest.raises(OSError):
            store.append_turn("2", "chat", "new", "reply")
        assert path.read_bytes() == original
    store.append_turn("2", "chat", "new", "reply")
    assert ConversationMemoryStore(path).get_history("1", "chat")[0].content == "old"


def test_invalid_timestamps_skip_individual_messages(tmp_path, clock, caplog):
    path = tmp_path / "memory.json"
    timestamps = [True, "1000", float("nan"), float("inf"), 10**400, 1000]
    items = [{"role": "user", "content": str(i), "ts": ts} for i, ts in enumerate(timestamps)]
    path.write_text(json.dumps({"sessions": {"1:g": items}}))
    assert [m.content for m in ConversationMemoryStore(path).get_history("1", "g")] == ["5"]
    assert len(caplog.records) == 5


def test_delete_one_message_is_atomic_and_invalidates_pending_turn(tmp_path, monkeypatch):
    path = tmp_path / "memory.json"
    store = ConversationMemoryStore(path)
    chat = ("1", "private:2")
    store.append_turn(*chat, "question", "answer")
    before = store.get_clear_generation(*chat)
    messages, revision = store.session_snapshot(*chat)
    with pytest.raises(TypeError):
        store.delete_message(*chat, 0)
    for invalid in (None, False, 1, "", "  "):
        with pytest.raises(ValueError):
            store.delete_message(*chat, 0, expected_revision=invalid)
    assert not store.delete_message(*chat, 2, expected_revision=revision)
    for invalid in (True, -1, 0.0):
        with pytest.raises(ValueError):
            store.delete_message(*chat, invalid, expected_revision=revision)

    def fail(candidate):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_write_atomic_locked", fail)
        with pytest.raises(OSError):
            store.delete_message(*chat, 0, expected_revision=revision)
    assert store.session_snapshot(*chat) == (messages, revision)
    assert store.get_clear_generation(*chat) == before
    assert store.delete_message(*chat, 0, expected_revision=revision)
    assert store.get_clear_generation(*chat) != before
    store.append_turn(*chat, "late", "reply", expected_generation=before)
    assert ConversationMemoryStore(path).get_history(*chat) == messages[1:]
    with pytest.raises(ValueError):
        store.delete_message(*chat, 0, expected_revision=revision)
    assert store.delete_message(*chat, 0, expected_revision=store.session_snapshot(*chat)[1])
    assert ConversationMemoryStore(path).summary() == []
