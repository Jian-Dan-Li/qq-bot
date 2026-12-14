from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.agy_client import AgyCircuitOpenError, AgyCliClient, AgyError
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.handlers import MessageDeduplicator, MessageHandler
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.models import CommandTask, SessionState
from qq_voice_bridge.settings import AccountSettingsStore, validate_agy_model
from qq_voice_bridge.worker import BridgeWorker


SESSION = SessionState(
    connected=True,
    authorized=True,
    account_id="10001",
    nickname="Bot",
    connection_id="conn-1",
    reason="ok",
)


class _DummyStream:
    def __init__(self, payload: bytes) -> None:
        self._lines = payload.splitlines(keepends=True)
        self._pos = 0

    async def readline(self) -> bytes:
        if self._pos >= len(self._lines):
            return b""
        line = self._lines[self._pos]
        self._pos += 1
        return line

    async def read(self, _n: int = -1) -> bytes:
        if self._pos >= len(self._lines):
            return b""
        rest = b"".join(self._lines[self._pos :])
        self._pos = len(self._lines)
        return rest


class _DummyStdin:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self._closing = False

    def write(self, data: bytes) -> None:
        self.chunks.append(data)

    async def drain(self) -> None:
        return

    def write_eof(self) -> None:
        return

    def close(self) -> None:
        self._closing = True

    def is_closing(self) -> bool:
        return self._closing


class _DummyProc:
    def __init__(self, stdout: bytes, stderr: bytes = b"", returncode: int = 0) -> None:
        self.stdin = _DummyStdin()
        self.stdout = _DummyStream(stdout)
        self.stderr = _DummyStream(stderr)
        self.returncode: int | None = returncode

    async def wait(self) -> int:
        return 0 if self.returncode is None else self.returncode

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


class _FakeTransport:
    def __init__(self) -> None:
        self.session_state = SESSION
        self.sent: list[tuple[str, str, str]] = []

    async def start(self) -> None:
        return

    async def stop(self) -> None:
        return

    async def send_text(self, chat_type: str, target_id: str, text: str, *, at_user_id: str | None = None) -> dict[str, Any]:
        self.sent.append((chat_type, target_id, text))
        return {"status": "ok", "retcode": 0, "data": {"message_id": f"m{len(self.sent)}"}}

    async def send_voice(self, chat_type: str, target_id: str, audio_path: Path) -> dict[str, Any]:
        return {"status": "ok", "retcode": 0, "data": {"message_id": "v1"}}


class _FailIfCalledLLM:
    async def generate_reply(self, *_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("Owner quick commands must NEVER invoke LLM!")


class _DummyTTS:
    async def synthesize(self, *_args: Any, **_kwargs: Any) -> Path:
        raise AssertionError("Owner quick commands must NEVER invoke TTS!")


def test_settings_agy_model_persistence_and_patch_group_policy(tmp_path: Path) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path, allowed_private_qq=frozenset({"20002"}))
    assert store.get_agy_model("gemini-4-neon-low") == "gemini-4-neon-low"
    assert store.get_agy_model_override() == ""

    assert store.set_agy_model("gemini-4-hydrogen-medium") == "gemini-4-hydrogen-medium"
    assert store.get_agy_model("gemini-4-neon-low") == "gemini-4-hydrogen-medium"

    with pytest.raises(ValueError):
        validate_agy_model("--evil-flag")
    with pytest.raises(ValueError):
        store.set_agy_model("bad model name")

    # Reload from disk preserves agy_model
    reloaded = AccountSettingsStore(path, allowed_private_qq=frozenset({"20002"}))
    assert reloaded.get_agy_model_override() == "gemini-4-hydrogen-medium"

    # Patch group policy keeps unrelated keys intact
    reloaded.save_persona_preset("星空猫娘", "软萌猫娘设定")
    reloaded.set_group_policy("88888", {"digest_enabled": True, "other_cooldown_sec": 30})
    reloaded.patch_group_policy("88888", {"muted": True})
    gp = reloaded.get_group_policies()["88888"]
    assert gp["muted"] is True
    assert gp["digest_enabled"] is True
    assert gp["other_cooldown_sec"] == 30

    reloaded.patch_group_policy("88888", {"persona_preset": "星空猫娘"}, unset=("persona",))
    assert reloaded.get_group_policies()["88888"]["persona_preset"] == "星空猫娘"
    assert reloaded.get_group_policies()["88888"]["digest_enabled"] is True

    # Reset agy_model removes override cleanly
    reloaded.set_agy_model("")
    assert reloaded.get_agy_model("gemini-4-neon-low") == "gemini-4-neon-low"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "agy_model" not in raw


@pytest.mark.asyncio
async def test_agy_client_hot_model_switch_and_circuit_breaker(tmp_path: Path) -> None:
    now_box = [1000.0]
    spawned_args: list[tuple[str, ...]] = []
    outcomes: list[tuple[bytes, bytes, int]] = []

    async def fake_spawn(*args: Any, **_kwargs: Any) -> _DummyProc:
        spawned_args.append(tuple(str(a) for a in args))
        stdout, stderr, rc = outcomes.pop(0)
        return _DummyProc(stdout, stderr, rc)

    settings = AccountSettingsStore(tmp_path / "settings.json")
    long_mem = LongTermMemoryStore(tmp_path / "long_memory.db")
    cfg = BridgeConfig(
        agy_enabled=True,
        agy_bin_path=str(tmp_path / "fake-agy"),
        agy_sandbox_dir=tmp_path / "sandbox",
        agy_model="gemini-4-neon-low",
        agy_warm_pool_size=0,
    )
    (tmp_path / "fake-agy").write_text("", encoding="utf-8")

    client = AgyCliClient(
        cfg,
        long_memory=long_mem,
        subprocess_factory=fake_spawn,
        clock=lambda: now_box[0],
        settings=settings,
        rate_limit_cooldown_sec=180.0,
        failure_threshold=2,
        failure_cooldown_sec=60.0,
    )

    # 1. Normal call uses default model
    ok_line = (
        json.dumps({"event": "result", "result": {"conversation_id": "conv-1", "status": "SUCCESS", "response": "你好呀"}}).encode()
        + b"\n"
    )
    outcomes.append((ok_line, b"", 0))
    reply, _ = await client.generate_reply_with_sticker("hi", account_id="10001", chat_key="private:20002")
    assert reply == "你好呀"
    assert "--model=gemini-4-neon-low" in spawned_args[0]

    # 2. Hot-switch model -> next call uses new model and rotates session (no --conversation=conv-1)
    settings.set_agy_model("gemini-4-hydrogen-medium")
    ok_line2 = (
        json.dumps({"event": "result", "result": {"conversation_id": "conv-2", "status": "SUCCESS", "response": "切换成功"}}).encode()
        + b"\n"
    )
    outcomes.append((ok_line2, b"", 0))
    reply2, _ = await client.generate_reply_with_sticker("test", account_id="10001", chat_key="private:20002")
    assert reply2 == "切换成功"
    assert "--model=gemini-4-hydrogen-medium" in spawned_args[1]
    assert "--conversation=conv-1" not in spawned_args[1]

    # 3. 429 rate limit opens circuit breaker immediately; next call fails fast without spawning!
    outcomes.append((b"", b"HTTP 429 RESOURCE_EXHAUSTED quota exceeded", 1))
    with pytest.raises(AgyError):
        await client.generate_reply_with_sticker("boom", account_id="10001", chat_key="private:20002")
    status = client.circuit_status()
    assert status["open"] is True
    assert status["reason"] == "rate_limited"
    assert status["remaining_sec"] == 180

    spawn_count_before = len(spawned_args)
    with pytest.raises(AgyCircuitOpenError):
        await client.generate_reply_with_sticker("fast-fail", account_id="10001", chat_key="private:20002")
    assert len(spawned_args) == spawn_count_before

    # 4. After cooldown expires -> half-open probe succeeds and clears failure count
    now_box[0] += 181.0
    assert client.circuit_status()["open"] is False
    outcomes.append((ok_line2, b"", 0))
    reply3, _ = await client.generate_reply_with_sticker("recover", account_id="10001", chat_key="private:20002")
    assert reply3 == "切换成功"
    assert client.circuit_status()["consecutive_failures"] == 0

    # 5. Consecutive non-429 failures reach threshold=2 -> opens 60s circuit
    outcomes.append((b"", b"temporary network error", 1))
    with pytest.raises(AgyError):
        await client.generate_reply_with_sticker("fail1", account_id="10001", chat_key="private:20002")
    assert client.circuit_status()["open"] is False
    outcomes.append((b"", b"temporary network error", 1))
    with pytest.raises(AgyError):
        await client.generate_reply_with_sticker("fail2", account_id="10001", chat_key="private:20002")
    assert client.circuit_status()["open"] is True
    assert client.circuit_status()["reason"] == "consecutive_failures"
    client.reset_circuit()
    assert client.circuit_status()["open"] is False


@pytest.mark.asyncio
async def test_owner_quick_commands_in_group_and_private_enforce_permissions(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"88888"}),
        group_vip_qq=frozenset({"20003"}),  # VIP but NOT owner
        agy_enabled=True,
        agy_model="gemini-4-neon-low",
        settings_file=tmp_path / "settings.json",
        memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "long_memory.db",
    )
    settings = AccountSettingsStore(cfg.settings_file, allowed_private_qq=cfg.allowed_private_qq)
    settings.save_persona_preset("星空猫娘", "软萌猫娘设定")
    settings.set_group_policy("88888", {"digest_enabled": True})
    transport = _FakeTransport()
    worker = BridgeWorker(
        cfg,
        settings,
        _FailIfCalledLLM(),  # type: ignore[arg-type]
        _DummyTTS(),  # type: ignore[arg-type]
        transport,  # type: ignore[arg-type]
    )
    await worker.start()
    try:
        handler = MessageHandler(cfg, worker.enqueue, MessageDeduplicator(), settings=settings)

        async def wait_sent(expected_count: int) -> str:
            for _ in range(100):
                if len(transport.sent) >= expected_count:
                    return transport.sent[expected_count - 1][2]
                await asyncio.sleep(0.01)
            raise AssertionError(f"Expected {expected_count} messages, got {len(transport.sent)}")

        # 1. Non-owner VIP in group tries /silent, /role, /model, /status -> ALL ignored!
        for idx, cmd_text in enumerate(("/silent", "/role 星空猫娘", "/model gemini-4-hydrogen-low", "/status")):
            evt = {
                "post_type": "message",
                "message_type": "group",
                "self_id": "10001",
                "user_id": "20003",
                "group_id": "88888",
                "message_id": f"non-owner-{idx}",
                "message": [{"type": "text", "data": {"text": cmd_text}}],
            }
            assert not await handler.handle_event(evt, SESSION)
        assert settings.resolve_group_policy("88888", cfg).muted is False
        assert settings.get_agy_model_override() == ""

        # 2. Owner in group runs /silent -> mutes group while preserving digest_enabled
        assert await handler.handle_event(
            {
                "post_type": "message",
                "message_type": "group",
                "self_id": "10001",
                "user_id": "20002",
                "group_id": "88888",
                "message_id": "own-1",
                "message": [{"type": "text", "data": {"text": "/silent"}}],
            },
            SESSION,
        )
        assert "静默模式" in await wait_sent(1)
        assert settings.resolve_group_policy("88888", cfg).muted is True
        assert settings.get_group_policies()["88888"]["digest_enabled"] is True

        # 3. While group is muted, owner sends /active (even without @bot) -> unmutes!
        assert await handler.handle_event(
            {
                "post_type": "message",
                "message_type": "group",
                "self_id": "10001",
                "user_id": "20002",
                "group_id": "88888",
                "message_id": "own-2",
                "message": [{"type": "text", "data": {"text": "/active"}}],
            },
            SESSION,
        )
        assert "活跃模式" in await wait_sent(2)
        assert settings.resolve_group_policy("88888", cfg).muted is False

        # 4. Owner binds group persona preset and switches AGY model + checks /status
        assert await handler.handle_event(
            {
                "post_type": "message",
                "message_type": "group",
                "self_id": "10001",
                "user_id": "20002",
                "group_id": "88888",
                "message_id": "own-3",
                "message": [{"type": "text", "data": {"text": "/role 星空猫娘"}}],
            },
            SESSION,
        )
        assert "星空猫娘" in await wait_sent(3)
        assert settings.get_group_policies()["88888"]["persona_preset"] == "星空猫娘"

        assert await handler.handle_event(
            {
                "post_type": "message",
                "message_type": "private",
                "self_id": "10001",
                "user_id": "20002",
                "message_id": "own-4",
                "message": [{"type": "text", "data": {"text": "/model gemini-4-hydrogen-medium"}}],
            },
            SESSION,
        )
        assert "gemini-4-hydrogen-medium" in await wait_sent(4)
        assert settings.get_agy_model_override() == "gemini-4-hydrogen-medium"

        assert await handler.handle_event(
            {
                "post_type": "message",
                "message_type": "group",
                "self_id": "10001",
                "user_id": "20002",
                "group_id": "88888",
                "message_id": "own-5",
                "message": [{"type": "text", "data": {"text": "/status"}}],
            },
            SESSION,
        )
        status_reply = await wait_sent(5)
        assert "gemini-4-hydrogen-medium" in status_reply
        assert "星空猫娘" in status_reply
        assert "20002" not in status_reply
        assert "88888" not in status_reply
    finally:
        await worker.stop()


@pytest.mark.asyncio
async def test_admin_api_agy_model_and_circuit_endpoints(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        admin_token="secret-token",
        agy_enabled=True,
        agy_model="gemini-4-neon-low",
        settings_file=tmp_path / "settings.json",
        memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "long_memory.db",
        stickers_dir=tmp_path / "stickers",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    transport = _FakeTransport()
    agy = AgyCliClient(cfg, settings=settings)
    agy._record_circuit_failure("429 quota exceeded")
    worker = BridgeWorker(
        cfg,
        settings,
        _FailIfCalledLLM(),  # type: ignore[arg-type]
        _DummyTTS(),  # type: ignore[arg-type]
        transport,  # type: ignore[arg-type]
        agy_client=agy,
    )
    server = AdminServer(cfg, settings, transport, worker)  # type: ignore[arg-type]
    headers = {"Authorization": "Bearer secret-token", "Host": "127.0.0.1"}

    async with TestClient(TestServer(server.app)) as client:
        # Unauthenticated rejected
        r0 = await client.post("/api/agy/model", json={"model": "gemini-4-hydrogen-medium"}, headers={"Host": "127.0.0.1"})
        assert r0.status == 401

        # Status reflects open circuit
        r_status = await client.get("/api/status", headers=headers)
        assert r_status.status == 200
        st = await r_status.json()
        assert st["agy_circuit"]["open"] is True
        assert st["agy_model"] == "gemini-4-neon-low"

        # Invalid model name rejected with 400
        r_bad = await client.post("/api/agy/model", json={"model": "--bad"}, headers=headers)
        assert r_bad.status == 400

        # Valid hot switch succeeds and clears circuit breaker
        r_ok = await client.post("/api/agy/model", json={"model": "gemini-4-hydrogen-medium"}, headers=headers)
        assert r_ok.status == 200
        body = await r_ok.json()
        assert body["agy_model"] == "gemini-4-hydrogen-medium"
        assert body["agy_model_override"] == "gemini-4-hydrogen-medium"
        assert body["agy_circuit"]["open"] is False

        # Reset to default
        r_reset = await client.post("/api/agy/model", json={"reset": True}, headers=headers)
        assert r_reset.status == 200
        body2 = await r_reset.json()
        assert body2["agy_model"] == "gemini-4-neon-low"
        assert body2["agy_model_override"] == ""

        # Explicit circuit reset rejects extra keys and works on empty body
        agy._record_circuit_failure("429 quota")
        assert (await client.post("/api/agy/reset-circuit", json={"extra": 1}, headers=headers)).status == 400
        r_rc = await client.post("/api/agy/reset-circuit", json={}, headers=headers)
        assert r_rc.status == 200
        assert (await r_rc.json())["agy_circuit"]["open"] is False

        # Empty model string rejected with 400 (must use reset: true)
        assert (await client.post("/api/agy/model", json={"model": "   "}, headers=headers)).status == 400

    # When agy_enabled=False, both AGY endpoints return 409 without mutating settings
    disabled_cfg = BridgeConfig(
        admin_token="secret-token",
        agy_enabled=False,
        settings_file=tmp_path / "settings_disabled.json",
        memory_file=tmp_path / "memory_d.json",
        long_memory_file=tmp_path / "long_memory_d.db",
        stickers_dir=tmp_path / "stickers_d",
    )
    disabled_settings = AccountSettingsStore(disabled_cfg.settings_file)
    disabled_worker = BridgeWorker(
        disabled_cfg,
        disabled_settings,
        _FailIfCalledLLM(),  # type: ignore[arg-type]
        _DummyTTS(),  # type: ignore[arg-type]
        transport,  # type: ignore[arg-type]
    )
    disabled_server = AdminServer(disabled_cfg, disabled_settings, transport, disabled_worker)  # type: ignore[arg-type]
    async with TestClient(TestServer(disabled_server.app)) as client:
        assert (await client.post("/api/agy/model", json={"model": "gemini-4-hydrogen-medium"}, headers=headers)).status == 409
        assert (await client.post("/api/agy/reset-circuit", json={}, headers=headers)).status == 409
    assert disabled_settings.get_agy_model_override() == ""


@pytest.mark.asyncio
async def test_phase2_security_audit_half_open_single_flight_and_settings_io_error(tmp_path: Path) -> None:
    # P2-M3: Half-open recovery allows only ONE concurrent probe
    now_box = [1000.0]
    gate = asyncio.Event()
    entered = asyncio.Event()
    spawn_calls = 0

    class _SlowStdout:
        async def readline(self) -> bytes:
            entered.set()
            await gate.wait()
            return json.dumps(
                {"event": "result", "result": {"conversation_id": "conv-probe", "status": "SUCCESS", "response": "恢复成功"}}
            ).encode() + b"\n"

    class _SlowProc(_DummyProc):
        def __init__(self) -> None:
            super().__init__(b"", b"", 0)
            self.stdout = _SlowStdout()  # type: ignore[assignment]

    async def slow_spawn(*_args: Any, **_kwargs: Any) -> _DummyProc:
        nonlocal spawn_calls
        spawn_calls += 1
        return _SlowProc()

    cfg = BridgeConfig(
        agy_enabled=True,
        agy_bin_path=str(tmp_path / "fake-agy"),
        agy_sandbox_dir=tmp_path / "sandbox",
        agy_warm_pool_size=0,
    )
    (tmp_path / "fake-agy").write_text("", encoding="utf-8")
    client = AgyCliClient(
        cfg,
        subprocess_factory=slow_spawn,
        clock=lambda: now_box[0],
        rate_limit_cooldown_sec=60.0,
    )
    client._record_circuit_failure("429 quota")
    now_box[0] += 61.0  # Cooldown expired -> enters half-open

    probe_task = asyncio.create_task(
        client.generate_reply_with_sticker("probe", account_id="10001", chat_key="private:20002")
    )
    await entered.wait()
    assert client.circuit_status()["probing"] is True

    # Second concurrent turn on a different chat must fast-fail without spawning!
    with pytest.raises(AgyCircuitOpenError):
        await client.generate_reply_with_sticker("second", account_id="10001", chat_key="group:88888")
    assert spawn_calls == 1

    gate.set()
    probe_reply, _ = await probe_task
    assert probe_reply == "恢复成功"
    assert client.circuit_status()["probing"] is False
    assert client.circuit_status()["open"] is False

    # P2-M1 + P2-L1: Corrupted settings file triggers sanitized OSError reply without leaking local path
    corrupt_path = tmp_path / "secret_dir_name" / "account_modes.json"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_text("{broken json", encoding="utf-8")
    corrupt_cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"88888"}),
        settings_file=corrupt_path,
        memory_file=tmp_path / "m.json",
        long_memory_file=tmp_path / "lm.db",
    )
    corrupt_settings = AccountSettingsStore(corrupt_path, allowed_private_qq=corrupt_cfg.allowed_private_qq)
    transport = _FakeTransport()
    worker = BridgeWorker(
        corrupt_cfg,
        corrupt_settings,
        _FailIfCalledLLM(),  # type: ignore[arg-type]
        _DummyTTS(),  # type: ignore[arg-type]
        transport,  # type: ignore[arg-type]
    )
    await worker.start()
    try:
        handler = MessageHandler(corrupt_cfg, worker.enqueue, MessageDeduplicator(), settings=corrupt_settings)
        assert await handler.handle_event(
            {
                "post_type": "message",
                "message_type": "group",
                "self_id": "10001",
                "user_id": "20002",
                "group_id": "88888",
                "message_id": "corrupt-1",
                "message": [{"type": "text", "data": {"text": "/silent"}}],
            },
            SESSION,
        )
        for _ in range(100):
            if transport.sent:
                break
            await asyncio.sleep(0.01)
        assert len(transport.sent) == 1
        err_reply = transport.sent[0][2]
        assert "不可写" in err_reply
        assert "secret_dir_name" not in err_reply
    finally:
        await worker.stop()
