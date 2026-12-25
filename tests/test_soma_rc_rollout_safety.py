"""Release-candidate regression tests for Soma rollout safety.

Covers all 26 required scenarios using real AccountSettingsStore,
ConfigHistoryStore, SomaEngine, and AdminServer HTTP routes via aiohttp
TestClient (isolated temporary directories, synthetic accounts only).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from qq_voice_bridge._config_history import ConfigHistoryStore, ConfigRevisionConflictError
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.memory import ConversationMemoryStore
from qq_voice_bridge.models import SessionState
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.soma import SomaClock, SomaEngine, SomaScope


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_stack(
    tmp_path: Path,
    payload: dict,
    *,
    active_account: str = "1",
    allowed_private: tuple[str, ...] = ("2", "3", "5", "6", "7"),
    allowed_groups: tuple[str, ...] = ("100",),
):
    sf = tmp_path / "settings.json"
    _write_json(sf, payload)
    cfg = BridgeConfig(
        settings_file=sf,
        memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "facts.db",
        stickers_dir=tmp_path / "stickers",
        soma_db_file=tmp_path / "soma.db",
        allowed_private_qq=frozenset(allowed_private),
        allowed_group_ids=frozenset(allowed_groups),
        admin_token="rc-test-token",
    )
    settings = AccountSettingsStore(sf)
    history = ConfigHistoryStore(tmp_path / "config_history.json")
    engine = SomaEngine(
        cfg.soma_db_file,
        policy_provider=settings.get_soma_policy,
        rollout_provider=settings.get_soma_rollout,
        clock=SomaClock(lambda: 1_760_000_000.0, lambda: 100.0),
    )
    settings.bind_soma_policy(engine.update_policy)
    settings.bind_soma_rollout(engine.update_rollout)
    session = SessionState(
        connected=True,
        authorized=True,
        account_id=active_account,
        nickname="",
        connection_id="rc-conn-1",
    )
    transport = SimpleNamespace(session_state=session)
    worker = SimpleNamespace(
        memory=ConversationMemoryStore(cfg.memory_file),
        long_memory=LongTermMemoryStore(cfg.long_memory_file),
        reset_agy_session=AsyncMock(),
        reset_all_agy_sessions=AsyncMock(),
    )
    admin = AdminServer(
        cfg,
        settings,
        transport,
        worker,
        config_history=history,
        soma_engine=engine,
    )
    return SimpleNamespace(
        sf=sf, cfg=cfg, settings=settings, history=history, engine=engine,
        transport=transport, session=session, admin=admin,
    )


def _mode(engine: SomaEngine, account: str, user: str) -> str:
    return engine.effective_mode(SomaScope(account, "default", f"private:{user}", user, "private"))


def _reload_engine(tmp_path: Path, sf: Path) -> tuple[AccountSettingsStore, SomaEngine]:
    reloaded = AccountSettingsStore(sf)
    eng = SomaEngine(
        tmp_path / "soma.db",
        policy_provider=reloaded.get_soma_policy,
        rollout_provider=reloaded.get_soma_rollout,
        clock=SomaClock(lambda: 1_760_000_000.0, lambda: 100.0),
    )
    return reloaded, eng


# ---------------------------------------------------------------------------
# 4.1 Multi-account integrity (Cases 1–15)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rc_01_to_05_http_update_account_a_preserves_corrupt_account_b_and_reloads(tmp_path):
    """Exact Codex repro via real HTTP /api/soma/rollout + reload + restart."""
    stack = _build_stack(tmp_path, {
        "soma_policy": {"mode": "active"},
        "soma_rollout": {
            "accounts": {
                "1": {"scope_mode": "scoped", "active_private_users": ["2"]},
                "4": {"scope_mode": "scoped", "active_private_users": ["bad"]},
            }
        },
    }, active_account="1")
    auth = {"Authorization": "Bearer rc-test-token", "X-Soma-Account": "1"}
    try:
        # 1. Initial: A(1) user 2=active, user 3=off; B(4) user 5=shadow.
        assert _mode(stack.engine, "1", "2") == "active"
        assert _mode(stack.engine, "1", "3") == "off"
        assert _mode(stack.engine, "4", "5") == "shadow"

        async with TestClient(TestServer(stack.admin.app)) as client:
            # 2. Modify account 1's active users -> ["3"] via real HTTP route.
            rev = stack.history.current_revision()
            async with client.post(
                "/api/soma/rollout",
                headers=auth,
                json={"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["3"],
                      "expected_revision": rev},
            ) as resp:
                assert resp.status == 200
                body = await resp.json()
                assert body["rollout_invalid"] is False  # Account 1 itself is healthy
            assert _mode(stack.engine, "1", "2") == "off"
            assert _mode(stack.engine, "1", "3") == "active"
            assert _mode(stack.engine, "4", "5") == "shadow"  # B MUST stay fail-closed!
            assert stack.settings.soma_rollout_invalid is True

            # 3. Modify account 1's fallback_mode -> "shadow"; B still shadow.
            rev = stack.history.current_revision()
            async with client.post(
                "/api/soma/rollout",
                headers=auth,
                json={"scope_mode": "scoped", "fallback_mode": "shadow", "active_private_users": ["3"],
                      "expected_revision": rev},
            ) as resp:
                assert resp.status == 200
            assert _mode(stack.engine, "1", "2") == "shadow"
            assert _mode(stack.engine, "1", "3") == "active"
            assert _mode(stack.engine, "4", "5") == "shadow"

            # 4. Modify account 1's scope_mode -> "global"; B STILL keeps corrupt protection!
            rev = stack.history.current_revision()
            async with client.post(
                "/api/soma/rollout",
                headers=auth,
                json={"scope_mode": "global", "fallback_mode": "off", "active_private_users": [],
                      "expected_revision": rev},
            ) as resp:
                assert resp.status == 200
            assert _mode(stack.engine, "1", "2") == "active"
            assert _mode(stack.engine, "1", "3") == "active"
            assert _mode(stack.engine, "4", "5") == "shadow"

        # 5. Reload from disk and restart engine -> B MUST still be shadow & corrupt entry preserved!
        disk = json.loads(stack.sf.read_text(encoding="utf-8"))
        assert disk["soma_rollout"]["accounts"]["4"] == {"scope_mode": "scoped", "active_private_users": ["bad"]}
        reloaded, eng2 = _reload_engine(tmp_path, stack.sf)
        try:
            assert reloaded.soma_rollout_invalid is True
            assert _mode(eng2, "1", "2") == "active"
            assert _mode(eng2, "4", "5") == "shadow"
        finally:
            eng2.stop()
    finally:
        stack.engine.stop()


def test_rc_06_to_09_three_accounts_two_corrupt_partial_repair_add_and_delete(tmp_path):
    stack = _build_stack(tmp_path, {
        "soma_policy": {"mode": "active"},
        "soma_rollout": {
            "accounts": {
                "1": {"scope_mode": "scoped", "active_private_users": ["2"]},
                "4": {"scope_mode": "scoped", "active_private_users": ["bad4"]},
                "9": {"scope_mode": "scoped", "fallback_mode": "bad9"},
            }
        },
    })
    try:
        # 6. Two corrupt accounts (4 & 9) both degraded; valid account 1 works.
        assert _mode(stack.engine, "1", "2") == "active"
        assert _mode(stack.engine, "1", "3") == "off"
        assert _mode(stack.engine, "4", "5") == "shadow"
        assert _mode(stack.engine, "9", "6") == "shadow"

        # 7. Repair account 4 only -> account 9 stays corrupt & shadow!
        stack.settings.update_soma_rollout_account(
            "4", {"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["5"]},
        )
        assert stack.settings.soma_rollout_invalid is True
        assert _mode(stack.engine, "4", "5") == "active"
        assert _mode(stack.engine, "4", "6") == "off"
        assert _mode(stack.engine, "9", "6") == "shadow"

        # 8. Add new account 7 -> does NOT disturb corrupt account 9 or healthy 1/4.
        stack.settings.update_soma_rollout_account(
            "7", {"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["7"]},
        )
        assert _mode(stack.engine, "7", "7") == "active"
        assert _mode(stack.engine, "7", "2") == "off"
        assert _mode(stack.engine, "9", "6") == "shadow"

        # 9. Delete account 1's rollout -> account 1 returns to global active, account 9 still shadow!
        stack.settings.update_soma_rollout_account("1", None)
        assert _mode(stack.engine, "1", "3") == "active"
        assert _mode(stack.engine, "4", "5") == "active"
        assert _mode(stack.engine, "9", "6") == "shadow"
        assert stack.settings.soma_rollout_invalid is True

        # Repairing last corrupt account 9 clears invalid state cleanly.
        stack.settings.update_soma_rollout_account(
            "9", {"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["6"]},
        )
        assert stack.settings.soma_rollout_invalid is False
        assert _mode(stack.engine, "9", "6") == "active"
    finally:
        stack.engine.stop()


@pytest.mark.asyncio
async def test_rc_10_global_corrupt_blocks_ordinary_per_account_save(tmp_path):
    stack = _build_stack(tmp_path, {
        "soma_policy": {"mode": "active"},
        "soma_rollout": {"accounts": ["not-a-dict"]},
    }, active_account="1")
    auth = {"Authorization": "Bearer rc-test-token", "X-Soma-Account": "1"}
    try:
        assert _mode(stack.engine, "1", "2") == "shadow"
        assert _mode(stack.engine, "4", "5") == "shadow"
        async with TestClient(TestServer(stack.admin.app)) as client:
            # Ordinary single-account save MUST be refused (400), never silently clearing global protection.
            async with client.post(
                "/api/soma/rollout",
                headers=auth,
                json={"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["2"]},
            ) as resp:
                assert resp.status == 400
                err = await resp.json()
                assert "全局灰度配置结构异常" in err["error"]
                assert "not-a-dict" not in err["error"]
            assert stack.settings.soma_rollout_invalid is True
            assert _mode(stack.engine, "1", "2") == "shadow"
            assert _mode(stack.engine, "4", "5") == "shadow"

            # Explicit confirmed global reset recovers cleanly.
            async with client.post(
                "/api/soma/rollout",
                headers=auth,
                json={"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["2"],
                      "confirm_reset_corrupt": True},
            ) as resp:
                assert resp.status == 200
                ok = await resp.json()
                assert ok["rollout_invalid"] is False
            assert _mode(stack.engine, "1", "2") == "active"
            assert _mode(stack.engine, "1", "3") == "off"
    finally:
        stack.engine.stop()


@pytest.mark.asyncio
async def test_rc_11_to_15_unrelated_save_write_failure_history_rollback_conflict_and_account_switch(tmp_path, monkeypatch):
    stack = _build_stack(tmp_path, {
        "soma_policy": {"mode": "active"},
        "soma_rollout": {
            "accounts": {
                "1": {"scope_mode": "scoped", "active_private_users": ["2"]},
                "4": {"scope_mode": "scoped", "active_private_users": ["bad"]},
            }
        },
    }, active_account="1")
    try:
        # 11. Saving ordinary settings preserves corrupt account 4.
        stack.settings.set_mode("1", "text")
        stack.settings.set_soma_policy({"body_intensity": 0.9})
        assert _mode(stack.engine, "4", "5") == "shadow"
        disk = json.loads(stack.sf.read_text(encoding="utf-8"))
        assert disk["soma_rollout"]["accounts"]["4"] == {"scope_mode": "scoped", "active_private_users": ["bad"]}

        # 12. settings atomic write failure leaves memory & disk intact.
        real_write = stack.settings._write_atomic

        def fail_write(_payload):
            raise OSError("simulated disk full")

        monkeypatch.setattr(stack.settings, "_write_atomic", fail_write)
        with pytest.raises(OSError):
            stack.settings.update_soma_rollout_account(
                "1", {"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["3"]},
            )
        monkeypatch.setattr(stack.settings, "_write_atomic", real_write)
        assert _mode(stack.engine, "1", "2") == "active"
        assert _mode(stack.engine, "1", "3") == "off"
        assert _mode(stack.engine, "4", "5") == "shadow"

        # 13. ConfigHistory write failure rolls back disk, settings memory, AND SomaEngine consistently!
        real_record = stack.history.record_change

        def fail_history(*args, **kwargs):
            raise OSError("simulated history write failure")

        monkeypatch.setattr(stack.history, "record_change", fail_history)
        with pytest.raises(OSError):
            stack.settings.versioned_change(
                stack.history,
                "soma_rollout",
                stack.history.current_revision(),
                lambda: stack.settings.update_soma_rollout_account(
                    "1", {"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["3"]},
                ),
            )
        monkeypatch.setattr(stack.history, "record_change", real_record)
        assert _mode(stack.engine, "1", "2") == "active"
        assert _mode(stack.engine, "1", "3") == "off"
        assert _mode(stack.engine, "4", "5") == "shadow"
        disk_after_rb = json.loads(stack.sf.read_text(encoding="utf-8"))
        assert disk_after_rb["soma_rollout"]["accounts"]["1"]["active_private_users"] == ["2"]
        assert disk_after_rb["soma_rollout"]["accounts"]["4"]["active_private_users"] == ["bad"]

        # 14. Version conflict (409) modifies neither account 1 nor account 4.
        async with TestClient(TestServer(stack.admin.app)) as client:
            auth1 = {"Authorization": "Bearer rc-test-token", "X-Soma-Account": "1"}
            async with client.post(
                "/api/soma/rollout",
                headers=auth1,
                json={"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["3"],
                      "expected_revision": 9999},
            ) as resp:
                assert resp.status == 409
            assert _mode(stack.engine, "1", "2") == "active"
            assert _mode(stack.engine, "1", "3") == "off"
            assert _mode(stack.engine, "4", "5") == "shadow"

            # 15. Account switch rejects stale account header (409) and modifies nothing.
            stack.transport.session_state = SessionState(
                connected=True, authorized=True, account_id="4", nickname="", connection_id="rc-conn-2",
            )
            async with client.post(
                "/api/soma/rollout",
                headers=auth1,
                json={"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["3"]},
            ) as resp:
                assert resp.status == 409
            assert _mode(stack.engine, "1", "2") == "active"
            assert _mode(stack.engine, "4", "5") == "shadow"
    finally:
        stack.engine.stop()


# ---------------------------------------------------------------------------
# 4.2 Null & empty rollout semantics (Cases 16–26)
# ---------------------------------------------------------------------------


def test_rc_16_17_missing_field_and_valid_empty_accounts(tmp_path):
    # 16. Field missing -> valid legacy global active.
    s1 = _build_stack(tmp_path / "missing", {"soma_policy": {"mode": "active"}})
    try:
        assert s1.settings.soma_rollout_invalid is False
        assert _mode(s1.engine, "1", "2") == "active"
        assert _mode(s1.engine, "4", "5") == "active"
    finally:
        s1.engine.stop()

    # 17. Valid empty {"accounts": {}} -> valid global active.
    s2 = _build_stack(tmp_path / "empty", {"soma_policy": {"mode": "active"}, "soma_rollout": {"accounts": {}}})
    try:
        assert s2.settings.soma_rollout_invalid is False
        assert _mode(s2.engine, "1", "2") == "active"
        assert _mode(s2.engine, "4", "5") == "active"
    finally:
        s2.engine.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("rollout_value,expect_acct4_active", [
    (None, False),                      # 18. soma_rollout: null -> global fail-closed
    ({"accounts": None}, False),        # 19. accounts: null -> global fail-closed
    ({"accounts": {"1": None}}, True),  # 20. single account 1: null -> account 1 fail-closed, 4 independent
])
async def test_rc_18_to_26_explicit_null_variants_fail_closed_persistence_and_http(
    tmp_path, rollout_value, expect_acct4_active
):
    stack = _build_stack(tmp_path, {
        "soma_policy": {"mode": "active"},
        "soma_rollout": rollout_value,
    }, active_account="1")
    try:
        # 21. Active mode safely degrades damaged scope to shadow (zero formal Active expansion).
        assert stack.settings.soma_rollout_invalid is True
        assert _mode(stack.engine, "1", "2") == "shadow"
        assert _mode(stack.engine, "1", "3") == "shadow"
        assert _mode(stack.engine, "4", "5") == ("active" if expect_acct4_active else "shadow")

        # 22. Off mode ALWAYS takes highest precedence over null rollout.
        stack.settings.set_soma_policy({"mode": "off"})
        assert _mode(stack.engine, "1", "2") == "off"
        assert _mode(stack.engine, "4", "5") == "off"

        # 23. Saving unrelated settings MUST preserve explicit null on disk (never converts to valid empty!).
        stack.settings.set_soma_policy({"mode": "active"})
        stack.settings.set_mode("1", "text")
        disk = json.loads(stack.sf.read_text(encoding="utf-8"))
        assert "soma_rollout" in disk
        assert disk["soma_rollout"] == rollout_value

        # 24. Reload / restart preserves corrupt null state!
        reloaded, eng2 = _reload_engine(tmp_path, stack.sf)
        try:
            assert reloaded.soma_rollout_invalid is True
            assert _mode(eng2, "1", "2") == "shadow"
            assert _mode(eng2, "4", "5") == ("active" if expect_acct4_active else "shadow")
        finally:
            eng2.stop()

        # 26 & 25. Admin status matches effective_mode & explicit repair restores normal operation!
        auth = {"Authorization": "Bearer rc-test-token", "X-Soma-Account": "1"}
        async with TestClient(TestServer(stack.admin.app)) as client:
            async with client.get("/api/soma/status", headers=auth) as resp:
                assert resp.status == 200
                st = await resp.json()
                assert st["rollout_invalid"] is True
                assert st["scope_info"]["account_scope_mode"] == "corrupt"
                assert st["scope_info"]["current_persona_mode"] == "shadow"
                assert st["has_active_targets"] is False
                assert "灰度配置异常" in st["inactive_reason"]
                # Default form values for damaged account are safe scoped+shadow (never auto-global).
                assert st["rollout"]["scope_mode"] == "scoped"
                assert st["rollout"]["fallback_mode"] == "shadow"

            repair_body = {
                "scope_mode": "scoped",
                "fallback_mode": "off",
                "active_private_users": ["2"],
            }
            if not expect_acct4_active:
                # Global null must reject unconfirmed single-account save.
                async with client.post("/api/soma/rollout", headers=auth, json=repair_body) as resp:
                    assert resp.status == 400
                repair_body["confirm_reset_corrupt"] = True

            async with client.post("/api/soma/rollout", headers=auth, json=repair_body) as resp:
                assert resp.status == 200
                fixed = await resp.json()
                assert fixed["rollout_invalid"] is False
                assert fixed["has_active_targets"] is True
            assert stack.settings.soma_rollout_invalid is False
            assert _mode(stack.engine, "1", "2") == "active"
            assert _mode(stack.engine, "1", "3") == "off"
    finally:
        stack.engine.stop()
