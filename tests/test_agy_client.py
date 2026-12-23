from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
import pytest

from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.agy_client import (
    AgyCliClient,
    AgyError,
    build_agy_subprocess_env,
    ensure_agy_sandbox,
    probe_agy_health,
)
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.memory import ConversationMemoryStore
from qq_voice_bridge.models import CommandTask, ImageAttachment, SessionState
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker


class _FakeStreamWriter:
    def __init__(self, on_write) -> None:
        self._on_write = on_write
        self._closed = False

    def is_closing(self) -> bool:
        return self._closed

    def write(self, data: bytes) -> None:
        self._on_write(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self._closed = True


class _FakeWarmProc:
    def __init__(self, replies: list[dict[str, Any]], *, fail_after: int | None = None) -> None:
        self._replies = list(replies)
        self._fail_after = fail_after
        self._writes: list[dict[str, Any]] = []
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()
        self.returncode: int | None = None
        self.stdin = _FakeStreamWriter(self._handle_write)
        self.stdout = self
        self.stderr = asyncio.StreamReader()

    def _handle_write(self, data: bytes) -> None:
        payload = json.loads(data.decode("utf-8").strip())
        self._writes.append(payload)
        idx = len(self._writes)
        if self._fail_after is not None and idx >= self._fail_after:
            self.returncode = 1
            self.stderr.feed_eof()
            self._queue.put_nowait(b"")
            return
        reply = self._replies.pop(0)
        self._queue.put_nowait((json.dumps(reply, ensure_ascii=False) + "\n").encode("utf-8"))

    async def readline(self) -> bytes:
        return await self._queue.get()

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode or 0


class _FakeOneshotProc:
    def __init__(self, stdout_lines: list[str], *, returncode: int = 0, stderr: str = "") -> None:
        self._stdout = ("\n".join(stdout_lines) + "\n").encode("utf-8")
        self._stderr = stderr.encode("utf-8")
        self.returncode: int | None = returncode

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, self._stderr

    def terminate(self) -> None:
        return None

    def kill(self) -> None:
        return None

    async def wait(self) -> int:
        return self.returncode or 0


def test_sandbox_guard_hook_fail_closed_and_web_search_policy(tmp_path: Path) -> None:
    sandbox = ensure_agy_sandbox(tmp_path / "agy-sandbox", allow_web_search=True)
    guard = sandbox / ".agents" / "plugins" / "qq-bot-sandbox" / "guard_hook.py"
    assert guard.is_file()

    env = build_agy_subprocess_env(
        sandbox_dir=sandbox,
        allow_web_search=True,
        base_env={
            "PATH": "/usr/bin",
            "HOME": str(tmp_path),
            "GEMINI_API_KEY": "secret-gemini-key",
            "ADMIN_TOKEN": "secret-admin-token",
            "ONEBOT_TOKEN": "secret-onebot",
        },
    )
    assert env["XDG_SESSION_TYPE"] == "tty"
    assert env["SSH_CONNECTION"] == "1"
    assert "GEMINI_API_KEY" not in env
    assert "ADMIN_TOKEN" not in env
    assert "ONEBOT_TOKEN" not in env

    def _run_hook(payload: dict[str, Any], *, allow_web: bool = True) -> dict[str, Any]:
        run_env = dict(env, QQ_BOT_AGY_ALLOW_WEB_SEARCH="1" if allow_web else "0")
        proc = subprocess.run(
            [sys.executable, str(guard)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            env=run_env,
            check=True,
        )
        return json.loads(proc.stdout)

    # Allowed: search_web when enabled (up to 2 calls per turn, 3rd denied; new turn resets budget)
    turn1_search = {"tool_name": "search_web", "conversationId": "c1", "lastUserInput": "today tech news"}
    assert _run_hook(turn1_search)["decision"] == "allow"
    assert _run_hook(turn1_search)["decision"] == "allow"
    over_limit = _run_hook(turn1_search)
    assert over_limit["decision"] == "deny"
    assert "Do NOT call any more tools" in over_limit["reason"]
    turn2_search = {"tool_name": "search_web", "conversationId": "c1", "lastUserInput": "tomorrow weather"}
    assert _run_hook(turn2_search)["decision"] == "allow"
    # Denied: search_web when disabled
    assert _run_hook({"tool_name": "search_web"}, allow_web=False)["decision"] == "deny"
    # Denied: swarm, shell, file write, subagent, arbitrary file read
    swarm_res = _run_hook({"tool_name": "swarm", "tool_input": {"action": "add", "name": "gta7"}})
    assert swarm_res["decision"] == "deny"
    assert "Do NOT attempt any other tools" in swarm_res["reason"]
    assert _run_hook({"tool_name": "run_command", "tool_input": {"CommandLine": "id"}})["decision"] == "deny"
    assert _run_hook({"tool_name": "write_to_file", "tool_input": {"Path": "x.txt"}})["decision"] == "deny"
    assert _run_hook({"tool_name": "invoke_subagent", "tool_input": {"TypeName": "self"}})["decision"] == "deny"
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert _run_hook({"tool_name": "view_file", "tool_input": {"Path": str(outside)}})["decision"] == "deny"
    # Only the listed attachment is readable, even inside tmp_media.
    inside_dir = sandbox / "tmp_media" / "turn1"
    inside_dir.mkdir(parents=True)
    inside_img = inside_dir / "img_1.png"
    inside_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    inside_read = {"tool_name": "view_file", "tool_input": {"Path": str(inside_img)}}
    assert _run_hook(inside_read)["decision"] == "deny"
    allowlist = sandbox / "tmp_media" / ".read-test.json"
    allowlist.write_text(json.dumps([os.path.normcase(str(inside_img))]), encoding="utf-8")
    env["QQ_BOT_AGY_MEDIA_ALLOWLIST"] = str(allowlist)
    assert _run_hook({"tool_name": "view_file", "tool_input": {"Path": str(inside_img)}})["decision"] == "allow"
    other_image = sandbox / "tmp_media" / "other-turn.png"
    other_image.write_bytes(inside_img.read_bytes())
    assert _run_hook({"tool_name": "view_file", "tool_input": {"Path": str(other_image)}})["decision"] == "deny"
    # Denied: non-image file inside tmp_media
    inside_txt = inside_dir / "note.txt"
    inside_txt.write_text("hi", encoding="utf-8")
    assert _run_hook({"tool_name": "view_file", "tool_input": {"Path": str(inside_txt)}})["decision"] == "deny"
    assert _run_hook({"tool_name": "FINISH"})["decision"] == "allow"
    assert _run_hook({"tool_name": "wait"})["decision"] == "deny"
    assert _run_hook({"tool_name": "finish", "padding": "x" * 524288})["decision"] == "deny"
    assert _run_hook({"tool_name": "READ_FILE", "args": {"path": str(inside_img)}})["decision"] == "allow"
    for args in (
        {"path": str(inside_img), "Path": str(inside_img)},
        {"path": "tmp_media/turn1/img_1.png"},
        {"path": str(inside_img) + "\0"},
        {"path": "//server/share/x.png"},
        {"path": r"\\server\share\x.png"},
        {"path": str(inside_dir / ".." / "turn1" / "img_1.png")},
    ):
        assert _run_hook({"tool_name": "read_file", "args": args})["decision"] == "deny"
    link = inside_dir / "link.png"
    try:
        link.symlink_to(inside_img)
    except OSError:
        pass  # Windows can require elevated symlink privileges.
    else:
        assert _run_hook({"tool_name": "view_file", "args": {"path": str(link)}})["decision"] == "deny"
    allowlist.unlink()
    assert _run_hook(inside_read)["decision"] == "deny"


@pytest.mark.asyncio
async def test_agy_client_warm_session_rotation_and_oneshot_fallback(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        agy_enabled=True,
        agy_bin_path="fake-agy",
        agy_sandbox_dir=tmp_path / "sandbox",
        agy_max_turns_per_session=2,
        agy_warm_pool_size=2,
    )
    long_mem = LongTermMemoryStore(tmp_path / "long_memory.db")
    spawned: list[tuple[tuple[str, ...], Any]] = []

    warm1 = _FakeWarmProc([
        {"event": "result", "result": {"conversation_id": "conv-1", "status": "SUCCESS", "response": "第一轮回复 [EMO:happy]"}},
        {"event": "result", "result": {"conversation_id": "conv-1", "status": "SUCCESS", "response": "第二轮回复"}},
    ])
    warm2 = _FakeWarmProc([
        {"event": "result", "result": {"conversation_id": "conv-2", "status": "SUCCESS", "response": "轮换新会话回复"}},
    ])

    grants = []

    async def fake_spawn(*args, **kwargs):
        proc = warm1 if len(spawned) == 0 else warm2
        spawned.append((args, kwargs))
        allowlist = Path(kwargs["env"]["QQ_BOT_AGY_MEDIA_ALLOWLIST"])

        def capture_grant(data):
            grants.append(json.loads(allowlist.read_text(encoding="utf-8")) if allowlist.exists() else [])
            proc._handle_write(data)

        proc.stdin = _FakeStreamWriter(capture_grant)
        return proc

    client = AgyCliClient(cfg, long_memory=long_mem, subprocess_factory=fake_spawn)
    try:
        # Turn 1
        reply1, sticker1 = await client.generate_reply_with_sticker(
            "你好",
            account_id="10001",
            chat_key="private:20001",
            sticker_categories=["happy", "tsundere"],
            images=[
                ImageAttachment(
                    mime_type="image/png",
                    data_b64=base64.b64encode(b"\x89PNG\r\n\x1a\n1234").decode("ascii"),
                )
            ],
        )
        assert reply1 == "第一轮回复"
        assert sticker1 == "happy"
        assert len(spawned) == 1
        assert "--input-format" in spawned[0][0]
        assert re.search(r"tmp_media[\\/][0-9a-f]{32}[\\/]img_1", warm1._writes[0]["message"]["content"])
        assert "--model=gemini-helium-low" in spawned[0][0]
        assert "--settings" not in spawned[0][0]
        assert "--effort" not in spawned[0][0]  # model already has -low suffix
        # Staged images must be cleaned up
        assert list((tmp_path / "sandbox" / "tmp_media").rglob("*")) == []

        # Turn 2 reuses the same warm process
        reply2, _ = await client.generate_reply_with_sticker(
            "再聊一句",
            account_id="10001",
            chat_key="private:20001",
        )
        assert reply2 == "第二轮回复"
        assert len(spawned) == 1
        assert len(grants[0]) == 1 and Path(grants[0][0]).name.startswith("img_1.")
        assert grants[1] == []
        rec = long_mem.get_agy_session("10001", "private:20001")
        assert rec is not None and rec.turn_count == 2

        # Turn 3 exceeds max_turns=2 -> rotates to a fresh conversation without --conversation
        reply3, _ = await client.generate_reply_with_sticker(
            "第三轮应该换新会话",
            account_id="10001",
            chat_key="private:20001",
            long_memory_block="【关于当前会话的长期记忆参考】\n- 喜欢火锅",
        )
        assert reply3 == "轮换新会话回复"
        assert len(spawned) == 2
        assert not any(a.startswith("--conversation") for a in spawned[1][0])
        assert "喜欢火锅" in warm2._writes[0]["message"]["content"]
    finally:
        await client.close()
        long_mem.close()


@pytest.mark.asyncio
async def test_probe_agy_health_redacts_email(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        agy_enabled=True,
        agy_bin_path="fake-agy",
        agy_model="gemini-4-neon-low",
        agy_sandbox_dir=tmp_path / "sandbox",
    )

    async def fake_spawn_ok(*args, **kwargs):
        assert args[1:] == ("login", "--status")
        assert kwargs["env"]["XDG_SESSION_TYPE"] == "tty"
        assert kwargs["env"]["SSH_CONNECTION"] == "1"
        return _FakeOneshotProc(["Signed in as private-user@example.com (Google OAuth)."], returncode=0)

    res = await probe_agy_health(cfg, subprocess_factory=fake_spawn_ok)
    assert res["status"] == "ok"
    assert res["signed_in"] is True
    assert "private-user@example.com" not in json.dumps(res)

    async def fake_spawn_fail(*args, **kwargs):
        return _FakeOneshotProc([], returncode=1, stderr="Error: not signed in")

    res_fail = await probe_agy_health(cfg, subprocess_factory=fake_spawn_fail)
    assert res_fail["status"] == "error"
    assert res_fail["signed_in"] is False


class _StubTransport:
    def __init__(self, account_id: str = "10001") -> None:
        self.session_state = SessionState(
            connected=True, authorized=True, account_id=account_id, nickname="Bot", connection_id="conn-1"
        )
        self.sent: list[tuple[str, str, str]] = []

    async def send_text(self, chat_type, target_id, text, *, at_user_id=None):
        self.sent.append((chat_type, target_id, text))
        return {"status": "ok", "retcode": 0, "data": {"message_id": "m1"}}

    async def send_voice(self, chat_type, target_id, audio_path):
        return {"status": "ok", "retcode": 0}


class _StubCloudLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def generate_reply(self, prompt: str, *, history=None, persona=None) -> str:
        self.calls.append((prompt, persona or ""))
        return "云端回复"


class _StubTTS:
    def available_emotions(self) -> list[str]:
        return []


class _StubAgy:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict[str, Any]] = []
        self.reset_calls: list[tuple[str, str]] = []

    async def generate_reply_with_sticker(self, prompt: str, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        if self.fail:
            raise AgyError("agy unavailable")
        return "AGY高智商回复", None

    async def reset_session(self, account_id: str, chat_key: str) -> bool:
        self.reset_calls.append((account_id, chat_key))
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", ["line", "bytes", "events", "text"])
@pytest.mark.parametrize("pool_size", [0, 1])
async def test_agy_stream_limit_discards_process_and_worker_recovers(tmp_path, monkeypatch, budget, pool_size):
    from qq_voice_bridge import agy_client

    cfg = BridgeConfig(
        agy_enabled=True, agy_private_enabled=True, agy_bin_path="fake-agy",
        agy_warm_pool_size=pool_size, agy_sandbox_dir=tmp_path / "sandbox",
        allowed_private_qq=frozenset({"20001"}), settings_file=tmp_path / "settings.json",
        memory_file=tmp_path / "memory.json", long_memory_file=tmp_path / "memory.db",
    )
    result = {"event": "result", "result": {"status": "SUCCESS", "response": "Recovered"}}
    delta = {"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "abc"}}
    fields = {
        "line": ("MAX_AGY_LINE_BYTES", 128, [b" " * 129]),
        "bytes": ("MAX_AGY_TURN_BYTES", 200, [b" " * 101] * 2),
        "events": ("MAX_AGY_TURN_EVENTS", 2, [b"{}\n"] * 3),
        "text": ("MAX_AGY_TEXT_DELTA_CHARS", 5, [(json.dumps(delta) + "\n").encode()] * 2),
    }
    limit_name, limit, lines = fields[budget]
    monkeypatch.setattr(agy_client, limit_name, limit)
    bad_proc = _FakeWarmProc([])
    def write_bad_output(_):
        for line in lines:
            bad_proc._queue.put_nowait(line)

    bad_proc.stdin = _FakeStreamWriter(write_bad_output)
    good_proc = _FakeWarmProc([result])
    processes = iter([bad_proc, good_proc])

    async def spawn(*args, **kwargs):
        return next(processes)

    transport = _StubTransport()
    agy = AgyCliClient(cfg, subprocess_factory=spawn)
    worker = BridgeWorker(
        cfg, AccountSettingsStore(cfg.settings_file), _StubCloudLLM(), _StubTTS(), transport,
        agy_client=agy,
    )

    async def send(message_id):
        await worker.process_one(CommandTask(
            request_id=message_id, account_id="10001", connection_id="conn-1", chat_type="private",
            target_id="20001", sender_id="20001", message_id=message_id, command="chat", argument="Hello",
        ))

    try:
        await send("m1")
        assert bad_proc.returncode is not None
        assert not agy._warm_pool
        assert transport.sent[-1][2] == "云端回复"
        assert not good_proc._writes
        await send("m2")
        assert transport.sent[-1][2] == "Recovered"
    finally:
        await agy.close()
        worker.long_memory.close()


def test_attachment_write_failure_removes_partial_turn(tmp_path, monkeypatch):
    sandbox = ensure_agy_sandbox(tmp_path / "sandbox")
    client = AgyCliClient(BridgeConfig(agy_sandbox_dir=sandbox))
    image = ImageAttachment(
        mime_type="image/png",
        data_b64=base64.b64encode(b"\x89PNG\r\n\x1a\n1234").decode("ascii"),
    )
    write_bytes = Path.write_bytes

    def partial_write(path, raw):
        if path.stem == "img_2":
            write_bytes(path, raw[:2])
            raise OSError("synthetic write failure")
        return write_bytes(path, raw)

    monkeypatch.setattr(Path, "write_bytes", partial_write)
    with pytest.raises(AgyError, match="stage agy attachments"):
        client._stage_turn_images(sandbox, [image, image])
    assert list((sandbox / "tmp_media").iterdir()) == []


@pytest.mark.asyncio
async def test_agy_retry_shares_turn_event_budget(tmp_path, monkeypatch):
    from qq_voice_bridge import agy_client

    monkeypatch.setattr(agy_client, "MAX_AGY_TURN_EVENTS", 2)
    warm = _FakeWarmProc([])
    retry = _FakeWarmProc([{"event": "result", "response": "retry"}])

    def warm_output(_):
        warm._queue.put_nowait(b"{}\n")
        warm._queue.put_nowait(b'{"event":"error"}\n')

    warm.stdin = _FakeStreamWriter(warm_output)
    processes = iter([warm, retry])

    async def spawn(*args, **kwargs):
        return next(processes)

    cfg = BridgeConfig(agy_bin_path="fake", agy_sandbox_dir=tmp_path, agy_warm_pool_size=1)
    client = AgyCliClient(cfg, subprocess_factory=spawn)
    try:
        with pytest.raises(agy_client.AgyOutputLimitError, match="event limit"):
            await client.generate_reply_with_sticker("Hello", account_id="1", chat_key="private:2")
        assert warm.returncode is not None and retry.returncode is not None
        assert not client._warm_pool
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_worker_hybrid_routing_and_fallback_and_long_memory(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20001"}),
        allowed_group_ids=frozenset({"30001", "30002"}),
        memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "long_memory.db",
        settings_file=tmp_path / "account_modes.json",
        agy_enabled=True,
        agy_private_enabled=True,
        long_memory_enabled=True,
    )
    settings = AccountSettingsStore(cfg.settings_file, allowed_private_qq=cfg.allowed_private_qq)
    # Core group 30001 opts into Agy + long memory; noisy group 30002 stays on cloud default
    settings.set_group_policy("30001", {"llm_route": "agy", "long_memory_enabled": True})
    long_mem = LongTermMemoryStore(cfg.long_memory_file)
    long_mem.add_fact("10001", "private:20001", "用户最喜欢猫系搭子和抹茶蛋糕", importance=0.9, source="manual")

    transport = _StubTransport()
    cloud_llm = _StubCloudLLM()
    agy = _StubAgy(fail=False)
    worker = BridgeWorker(
        config=cfg,
        settings=settings,
        llm_client=cloud_llm,
        tts_client=_StubTTS(),
        transport=transport,
        memory=ConversationMemoryStore(cfg.memory_file),
        long_memory=long_mem,
        agy_client=agy,  # type: ignore[arg-type]
    )
    try:
        # 1. Private chat -> routes to Agy + receives recalled long memory + extracts rule fact
        await worker.process_one(
            CommandTask(
                request_id="r1", account_id="10001", connection_id="conn-1",
                chat_type="private", target_id="20001", sender_id="20001", message_id="m1",
                command="chat", argument="我最喜欢吃抹茶蛋糕",
            )
        )
        assert len(agy.calls) == 1
        assert "用户最喜欢猫系搭子" in agy.calls[0]["long_memory_block"]
        assert transport.sent[-1][2] == "AGY高智商回复"
        # Rule extraction saved new fact
        facts = long_mem.list_facts("10001", chat_key="private:20001")
        assert any(f.content == "我最喜欢吃抹茶蛋糕" for f in facts)

        # 2. Core group 30001 -> routes to Agy
        await worker.process_one(
            CommandTask(
                request_id="r2", account_id="10001", connection_id="conn-1",
                chat_type="group", target_id="30001", sender_id="20001", message_id="m2",
                command="chat", argument="核心小群问个问题",
            )
        )
        assert len(agy.calls) == 2

        # 3. Default group 30002 -> stays on CloudLLM (zero Agy quota used)
        await worker.process_one(
            CommandTask(
                request_id="r3", account_id="10001", connection_id="conn-1",
                chat_type="group", target_id="30002", sender_id="20001", message_id="m3",
                command="chat", argument="普通水群聊天",
            )
        )
        assert len(agy.calls) == 2
        assert len(cloud_llm.calls) == 1
        assert transport.sent[-1][2] == "云端回复"

        # 4. Agy failure seamlessly falls back to CloudLLM with long-memory injected
        agy.fail = True
        await worker.process_one(
            CommandTask(
                request_id="r4", account_id="10001", connection_id="conn-1",
                chat_type="private", target_id="20001", sender_id="20001", message_id="m4",
                command="chat", argument="你记得我喜欢什么吗",
            )
        )
        assert len(cloud_llm.calls) == 2
        assert "用户最喜欢猫系搭子" in cloud_llm.calls[1][1]
        assert transport.sent[-1][2] == "云端回复"

        # 5. /clear resets Agy session binding
        await worker.process_one(
            CommandTask(
                request_id="r5", account_id="10001", connection_id="conn-1",
                chat_type="private", target_id="20001", sender_id="20001", message_id="m5",
                command="clear", argument="",
            )
        )
        assert ("10001", "private:20001") in agy.reset_calls
    finally:
        await worker.stop()
        long_mem.close()


@pytest.mark.asyncio
async def test_admin_long_memory_endpoints(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        admin_token="tok-secret",
        allowed_private_qq=frozenset({"20001"}),
        allowed_group_ids=frozenset({"30001"}),
        memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "long_memory.db",
        settings_file=tmp_path / "account_modes.json",
        stickers_dir=tmp_path / "stickers",
    )
    settings = AccountSettingsStore(cfg.settings_file, allowed_private_qq=cfg.allowed_private_qq)
    long_mem = LongTermMemoryStore(cfg.long_memory_file)
    transport = _StubTransport("10001")
    worker = BridgeWorker(
        config=cfg,
        settings=settings,
        llm_client=_StubCloudLLM(),
        tts_client=_StubTTS(),
        transport=transport,
        memory=ConversationMemoryStore(cfg.memory_file),
        long_memory=long_mem,
    )
    admin = AdminServer(config=cfg, settings=settings, transport=transport, worker=worker)
    headers = {"Authorization": "Bearer tok-secret"}
    try:
        async with TestClient(TestServer(admin.app)) as client:
            # Unauthenticated rejected
            r0 = await client.get("/api/long-memory")
            assert r0.status == 401

            # Add manual long-term fact
            r1 = await client.post(
                "/api/long-memory/add",
                headers=headers,
                json={"chat_key": "private:20001", "content": "用户不吃香菜"},
            )
            assert r1.status == 200
            fact_id = (await r1.json())["fact"]["id"]

            # Invalid chat_key rejected
            r_bad = await client.post(
                "/api/long-memory/add",
                headers=headers,
                json={"chat_key": "invalid:abc", "content": "测试"},
            )
            assert r_bad.status == 400

            # List returns added fact
            r2 = await client.get("/api/long-memory", headers=headers)
            assert r2.status == 200
            facts = (await r2.json())["facts"]
            assert len(facts) == 1 and facts[0]["content"] == "用户不吃香菜"

            # Delete fact (rejects bool as int)
            r_bool = await client.post("/api/long-memory/delete", headers=headers, json={"id": True})
            assert r_bool.status == 400
            r3 = await client.post(
                "/api/long-memory/delete", headers=headers, json={"id": fact_id, "revision": facts[0]["revision"]},
            )
            assert r3.status == 200
            assert (await r3.json())["deleted"] is True

            # Status includes new summary & group policy fields
            r_status = await client.get("/api/status", headers=headers)
            assert r_status.status == 200
            status_body = await r_status.json()
            assert status_body["agy_model"] == "gemini-helium-low"
            assert "long_memory_summary" in status_body
            assert status_body["group_policy_defaults"]["llm_route"] == "default"
            assert status_body["group_policy_defaults"]["long_memory_enabled"] is False
    finally:
        await worker.stop()
        long_mem.close()

def test_sandbox_roots_boundary_and_stale_cleanup(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    with pytest.raises(ValueError):
        ensure_agy_sandbox(home)
    for marker in (".env", "pyproject.toml"):
        (tmp_path / marker).touch()
        with pytest.raises(ValueError):
            ensure_agy_sandbox(tmp_path)
        (tmp_path / marker).unlink()
    root = ensure_agy_sandbox(tmp_path / "sandbox with spaces")
    boundary = root / ".git"
    assert boundary.is_dir()
    boundary.rmdir()
    boundary.write_text("existing")
    media = root / "tmp_media"
    old = media / "old"
    old.mkdir()
    (old / "img.png").touch()
    leftover = media / "leftover.png"
    leftover.touch()
    fresh = media / "fresh"
    fresh.mkdir()
    past = time.time() - 610
    for path in (old, leftover):
        os.utime(path, (past, past))
    ensure_agy_sandbox(root)
    assert list(media.iterdir()) == [fresh]
    assert boundary.read_text() == "existing"


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [OSError()])
async def test_stream_failure_retries_over_stdin(tmp_path: Path, error: Exception) -> None:
    cfg = BridgeConfig(agy_bin_path="fake", agy_sandbox_dir=tmp_path, agy_warm_pool_size=1)
    warm = _FakeWarmProc([{}])
    single = _FakeWarmProc([{"event": "result", "response": "ok"}])

    async def fail_read():
        raise error

    warm.readline = fail_read
    calls = []

    async def spawn(*args, **kwargs):
        calls.append((args, kwargs))
        return warm if len(calls) == 1 else single

    client = AgyCliClient(cfg, subprocess_factory=spawn)
    try:
        answer, _ = await client.generate_reply_with_sticker(
            "private-prompt", account_id="1", chat_key="private:2", long_memory_block="private-memory",
        )
        assert answer == "ok" and len(calls) == 2
        for args, kwargs in calls:
            assert kwargs["limit"] == 2 * 1024 * 1024
            assert kwargs["stdin"] == asyncio.subprocess.PIPE
            assert args[args.index("--input-format") + 1] == "stream-json"
            assert args[args.index("--output-format") + 1] == "stream-json"
            assert all("--print" not in a and "private-" not in a for a in args)
        assert single._writes == warm._writes
        content = single._writes[0]["message"]["content"]
        assert "private-prompt" in content and "private-memory" in content
        assert single.stdin.is_closing() and warm.returncode is not None
        assert not client._warm_pool
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_warm_real_pipe_drains_and_stops(tmp_path: Path) -> None:
    cfg = BridgeConfig(agy_bin_path="fake", agy_sandbox_dir=tmp_path, agy_warm_pool_size=1)
    script = """
import sys
sys.stdin.buffer.readline()
sys.stderr.buffer.write(b'x' * (5 * 1024 * 1024) + b'end')
sys.stderr.buffer.flush()
print('{"event":"result","response":"ok","padding":"' + 'x' * 100000 + '"}', flush=True)
sys.stdin.buffer.read()
"""

    async def spawn(*args, **kwargs):
        return await asyncio.create_subprocess_exec(sys.executable, "-c", script, **kwargs)

    client = AgyCliClient(cfg, subprocess_factory=spawn)
    try:
        reply = await asyncio.wait_for(
            client.generate_reply_with_sticker("test", account_id="1", chat_key="chat"), 10,
        )
        assert reply == ("ok", None)
        entry = client._warm_pool["1:chat"]
        assert len(entry.stderr_tail) == 4096
        assert entry.stderr_task is not None and not entry.stderr_task.done()
    finally:
        await client.close()
    assert entry.stderr_task.done() and entry.proc.returncode is not None


@pytest.mark.asyncio
async def test_health_timeout_reaps_child(tmp_path: Path) -> None:
    cfg = BridgeConfig(agy_enabled=True, agy_bin_path="fake", agy_sandbox_dir=tmp_path)
    events = []

    class Hung:
        returncode = None

        async def communicate(self):
            await asyncio.Event().wait()

        def kill(self):
            events.append("kill")

        async def wait(self):
            events.append("wait")
            return -9

    async def spawn(*args, **kwargs):
        return Hung()

    result = await probe_agy_health(cfg, subprocess_factory=spawn, timeout_sec=0.01)
    assert result["status"] == "error" and events == ["kill", "wait"]


@pytest.mark.asyncio
async def test_admin_clear_evicts_matching_sessions(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        agy_bin_path="fake", agy_sandbox_dir=tmp_path / "sandbox", agy_warm_pool_size=4,
        admin_token="test-token", memory_file=tmp_path / "memory.json",
        settings_file=tmp_path / "settings.json", stickers_dir=tmp_path / "stickers",
    )
    store = LongTermMemoryStore(tmp_path / "long.db")
    procs = []

    async def spawn(*args, **kwargs):
        proc = _FakeWarmProc([{"event": "result", "response": "ok", "conversation_id": str(len(procs))}])
        procs.append(proc)
        return proc

    agy = AgyCliClient(cfg, store, subprocess_factory=spawn)
    settings = AccountSettingsStore(cfg.settings_file, allowed_private_qq=cfg.allowed_private_qq)
    transport = _StubTransport(account_id="1")
    worker = BridgeWorker(
        config=cfg, settings=settings, llm_client=_StubCloudLLM(), tts_client=_StubTTS(),
        transport=transport, memory=ConversationMemoryStore(cfg.memory_file), long_memory=store, agy_client=agy,
    )
    admin = AdminServer(config=cfg, settings=settings, transport=transport, worker=worker)
    headers = {"Authorization": "Bearer test-token"}
    try:
        await agy.generate_reply_with_sticker("test", account_id="1", chat_key="chat")
        store.clear_agy_session("1", "chat")
        for account in ("1", "11"):
            await agy.generate_reply_with_sticker("test", account_id=account, chat_key="chat")
        assert len(procs) == 3 and procs[0].returncode is not None
        async with TestClient(TestServer(admin.app)) as client:
            # Cross-account clear for non-active account must be rejected (active-account isolation).
            denied = await client.post("/api/memory/clear", headers=headers, json={"scope": "account", "account_id": "11"})
            assert denied.status == 409
            assert store.get_agy_session("11", "chat") is not None

            resp = await client.post("/api/memory/clear", headers=headers, json={"scope": "account", "account_id": "1"})
            assert resp.status == 200
            assert set(agy._warm_pool) == {"11:chat"}
            assert procs[1].returncode is not None and procs[2].returncode is None
            assert store.get_agy_session("1", "chat") is None
            assert store.get_agy_session("11", "chat") is not None

            # Switch active account to 11 so scope=all clears active account 11 only.
            transport.session_state = SessionState(
                connected=True, authorized=True, account_id="11", nickname="Bot11", connection_id="conn-2"
            )
            resp = await client.post("/api/memory/clear", headers=headers, json={"scope": "all", "confirm": True})
            assert resp.status == 200
            assert not agy._warm_pool and procs[2].returncode is not None
            assert store.get_agy_session("11", "chat") is None
    finally:
        await agy.close()
        await worker.stop()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("pool_size", [0, 1])
async def test_reset_during_turn_blocks_retry_and_session_restore(tmp_path: Path, pool_size: int) -> None:
    cfg = BridgeConfig(agy_bin_path="fake", agy_sandbox_dir=tmp_path, agy_warm_pool_size=pool_size)
    store = LongTermMemoryStore(tmp_path / "long.db")
    started = asyncio.Event()
    release = asyncio.Event()
    spawned = []

    async def spawn(*args, **kwargs):
        proc = _FakeWarmProc([{"event": "result", "conversation_id": "old", "response": "late"}])
        spawned.append(proc)

        async def delayed_read():
            started.set()
            await release.wait()
            if pool_size:
                return b""
            return await proc._queue.get()

        proc.readline = delayed_read
        return proc

    client = AgyCliClient(cfg, store, subprocess_factory=spawn)
    task = asyncio.create_task(client.generate_reply_with_sticker("test", account_id="1", chat_key="chat"))
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert await client.reset_all_sessions(" 1 ") == 0
        release.set()
        with pytest.raises(AgyError, match="reset"):
            await asyncio.wait_for(task, 2)
        assert len(spawned) == 1 and spawned[0].returncode is not None
        assert store.get_agy_session("1", "chat") is None
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await client.close()
        store.close()


@pytest.mark.asyncio
async def test_warm_eof_reports_only_stderr_tail(tmp_path: Path) -> None:
    cfg = BridgeConfig(agy_bin_path="fake", agy_sandbox_dir=tmp_path, agy_warm_pool_size=1)
    proc = _FakeWarmProc([], fail_after=1)
    proc.stderr.feed_data(b"discard-me" + b"x" * 6000 + b"diagnostic")

    async def spawn(*args, **kwargs):
        return proc

    client = AgyCliClient(cfg, subprocess_factory=spawn)
    try:
        with pytest.raises(AgyError) as caught:
            await client._run_warm_turn(
                "1:chat", "test", conversation_id=None, sandbox_root=tmp_path,
                binary="fake", model="model", effort="", timeout_sec=2,
            )
        assert "discard-me" not in str(caught.value)
        assert "eof" not in str(caught.value)
        assert not client._warm_pool
    finally:
        await client.close()


def test_agy_error_redaction_env_and_arg_validation(tmp_path: Path) -> None:
    err = AgyError("Login failed for alice@example.com at /home/azureuser/.gemini/token and C:\\Users\\bob\\secret.txt")
    msg = str(err)
    assert "alice@example.com" not in msg
    assert "/home/azureuser" not in msg
    assert "C:\\Users\\bob" not in msg
    assert "[redacted-email]" in msg
    assert "[redacted-path]" in msg

    env = build_agy_subprocess_env(
        sandbox_dir=tmp_path,
        allow_web_search=True,
        base_env={
            "PATH": "/usr/bin",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
            "ADMIN_TOKEN": "secret",
        },
    )
    assert "DBUS_SESSION_BUS_ADDRESS" not in env
    assert "ADMIN_TOKEN" not in env

    cfg = BridgeConfig(agy_bin_path="fake", agy_sandbox_dir=tmp_path / "sb")
    client = AgyCliClient(cfg)
    with pytest.raises(AgyError, match="model"):
        client._build_base_args(model="--dangerously-skip-permissions", effort="", conversation_id=None, sandbox_root=tmp_path)
    with pytest.raises(AgyError, match="conversation"):
        client._build_base_args(model="gemini-4-neon-low", effort="", conversation_id="--evil", sandbox_root=tmp_path)


def test_stage_turn_images_rejects_non_image_and_oversized_and_cleans_empty_dir(tmp_path: Path) -> None:
    sandbox_root = ensure_agy_sandbox(tmp_path / "sb")
    cfg = BridgeConfig(agy_bin_path="fake", agy_sandbox_dir=sandbox_root, vision_max_bytes=64)
    client = AgyCliClient(cfg)
    bad_payload = ImageAttachment(
        mime_type="image/png",
        data_b64=base64.b64encode(b"not-a-real-png-script").decode("ascii"),
    )
    png_header = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
    oversized = ImageAttachment(
        mime_type="image/png",
        data_b64=base64.b64encode(png_header).decode("ascii"),
    )
    staged = client._stage_turn_images(sandbox_root, [bad_payload, oversized])
    assert staged == []
    # Empty turn_dir must be removed immediately when nothing is staged
    assert list((sandbox_root / "tmp_media").iterdir()) == []


@pytest.mark.asyncio
async def test_background_extraction_respects_long_memory_clear_generation(tmp_path: Path) -> None:
    from qq_voice_bridge.models import ChatMessage

    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20001"}),
        memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "long_memory.db",
        settings_file=tmp_path / "account_modes.json",
        stickers_dir=tmp_path / "stickers",
    )
    settings = AccountSettingsStore(cfg.settings_file, allowed_private_qq=cfg.allowed_private_qq)
    long_mem = LongTermMemoryStore(cfg.long_memory_file)
    started = asyncio.Event()
    release = asyncio.Event()

    class _SlowExtractLLM(_StubCloudLLM):
        async def extract_long_term_facts(self, system_prompt: str, user_prompt: str) -> str:
            started.set()
            await release.wait()
            return '[{"fact": "用户喜欢吃草莓蛋糕", "importance": 0.8}]'

    worker = BridgeWorker(
        config=cfg,
        settings=settings,
        llm_client=_SlowExtractLLM(),
        tts_client=_StubTTS(),
        transport=_StubTransport("10001"),
        memory=ConversationMemoryStore(cfg.memory_file),
        long_memory=long_mem,
    )
    try:
        short_gen = worker.memory.get_clear_generation("10001", "private:20001")
        long_gen = long_mem.get_clear_generation("10001", "private:20001")
        bg = asyncio.create_task(
            worker._extract_facts_background(
                "10001",
                "private:20001",
                "20001",
                [ChatMessage(role="user", content="我平时很喜欢吃草莓蛋糕")],
                short_gen,
                long_gen,
            )
        )
        await asyncio.wait_for(started.wait(), 2.0)
        # Admin clears long-term memory while background extraction is in flight
        long_mem.clear_chat_facts("10001", "private:20001")
        release.set()
        await asyncio.wait_for(bg, 2.0)
        assert long_mem.list_facts("10001", chat_key="private:20001") == []
    finally:
        release.set()
        await worker.stop()
        long_mem.close()


def test_demo_mode_disables_agy_client(tmp_path: Path) -> None:
    from qq_voice_bridge.app import BridgeApplication

    cfg = BridgeConfig(
        agy_enabled=True,
        agy_bin_path="fake",
        agy_sandbox_dir=tmp_path / "sb",
    )
    app = BridgeApplication(cfg, demo_mode=True)
    try:
        assert app.config.agy_enabled is False
        assert app._agy is None
    finally:
        if app._demo_dir is not None:
            app._demo_dir.cleanup()


@pytest.mark.asyncio
async def test_admin_long_memory_chat_key_ascii_validation(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        admin_token="tok-secret",
        allowed_private_qq=frozenset({"20001"}),
        memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "long_memory.db",
        settings_file=tmp_path / "account_modes.json",
        stickers_dir=tmp_path / "stickers",
    )
    settings = AccountSettingsStore(cfg.settings_file, allowed_private_qq=cfg.allowed_private_qq)
    long_mem = LongTermMemoryStore(cfg.long_memory_file)
    transport = _StubTransport("10001")
    worker = BridgeWorker(
        config=cfg,
        settings=settings,
        llm_client=_StubCloudLLM(),
        tts_client=_StubTTS(),
        transport=transport,
        memory=ConversationMemoryStore(cfg.memory_file),
        long_memory=long_mem,
    )
    admin = AdminServer(config=cfg, settings=settings, transport=transport, worker=worker)
    headers = {"Authorization": "Bearer tok-secret"}
    try:
        async with TestClient(TestServer(admin.app)) as client:
            # Unicode Arabic-Indic digits must be rejected
            r1 = await client.post(
                "/api/long-memory/add",
                headers=headers,
                json={"chat_key": "private:\u0661\u0662\u0663", "content": "测试有效事实内容"},
            )
            assert r1.status == 400
            r2 = await client.post(
                "/api/long-memory/clear",
                headers=headers,
                json={"chat_key": "arbitrary-key"},
            )
            assert r2.status == 400
            r3 = await client.post(
                "/api/agy/reset-session",
                headers=headers,
                json={"chat_key": "arbitrary-key"},
            )
            assert r3.status == 400
            r4 = await client.get("/api/long-memory?chat_key=bad-key", headers=headers)
            assert r4.status == 400
    finally:
        await worker.stop()
        long_mem.close()
