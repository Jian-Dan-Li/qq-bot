"""Pre-launch Soma audit remediation regression tests.

Covers fail-closed rollout parsing & preservation, effective_mode parity,
Shadow active-target isolation, Off/group-toggle precedence, overlapping
rollout scope summaries, diagnostics redaction, timezone error clarity,
and clean temporary directory isolation.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from qq_voice_bridge._diagnostics import run_config_self_check
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.memory import ConversationMemoryStore
from qq_voice_bridge.models import SessionState
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.soma import SomaClock, SomaEngine, SomaPolicy, SomaScope, parse_soma_rollout_fail_closed


def _write_settings(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _engine_from_settings(tmp_path: Path, settings: AccountSettingsStore, *,
                          allowed_private=("2", "3", "5"), allowed_groups=("100",)) -> SomaEngine:
    def allowed(scope: SomaScope) -> bool:
        if scope.chat_type == "private":
            uid = scope.scope_key.removeprefix("private:") or scope.sender_id
            return uid in set(allowed_private)
        if scope.chat_type == "group":
            gid = scope.scope_key.removeprefix("group:")
            return gid in set(allowed_groups)
        return False

    engine = SomaEngine(
        tmp_path / "soma.db",
        policy_provider=settings.get_soma_policy,
        rollout_provider=settings.get_soma_rollout,
        access_checker=allowed,
        clock=SomaClock(lambda: 1_760_000_000.0, lambda: 100.0),
    )
    settings.bind_soma_policy(engine.update_policy)
    settings.bind_soma_rollout(engine.update_rollout)
    return engine


def _modes_matrix(engine: SomaEngine) -> tuple[str, str, str]:
    s_u2 = SomaScope("1", "default", "private:2", "2", "private")
    s_u3 = SomaScope("1", "default", "private:3", "3", "private")
    s_u5 = SomaScope("4", "default", "private:5", "5", "private")
    return engine.effective_mode(s_u2), engine.effective_mode(s_u3), engine.effective_mode(s_u5)


def test_01_global_active_valid_scoped_account(tmp_path):
    sf = tmp_path / "settings.json"
    _write_settings(sf, {
        "soma_policy": {"mode": "active"},
        "soma_rollout": {"accounts": {
            "1": {"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["2"]},
        }},
    })
    settings = AccountSettingsStore(sf)
    assert settings.soma_rollout_invalid is False
    engine = _engine_from_settings(tmp_path, settings)
    try:
        assert _modes_matrix(engine) == ("active", "off", "active")
    finally:
        engine.stop()


@pytest.mark.parametrize("corrupt_rollout,expected_reason", [
    ("not-a-dict", "invalid_rollout_structure"),
    (["1"], "invalid_rollout_structure"),
    ({"accounts": ["1"]}, "invalid_accounts_map"),
    ({"unknown_key": {}}, "invalid_rollout_structure"),
    ({"accounts": {"bad-acct": {"scope_mode": "scoped"}}}, "invalid_account_id"),
])
def test_02_global_active_globally_corrupt_rollout_fail_closed(tmp_path, corrupt_rollout, expected_reason):
    sf = tmp_path / "settings.json"
    _write_settings(sf, {"soma_policy": {"mode": "active"}, "soma_rollout": corrupt_rollout})
    settings = AccountSettingsStore(sf)
    assert settings.soma_rollout_invalid is True
    parsed = settings.get_soma_rollout()
    assert parsed["_invalid"] is True
    assert parsed["_global_invalid"] is True
    assert parsed["_error_reason"] == expected_reason
    engine = _engine_from_settings(tmp_path, settings)
    try:
        # Global corruption blocks ALL formal Active injection across ALL accounts.
        assert _modes_matrix(engine) == ("shadow", "shadow", "shadow")
        info = engine.effective_scope_info("1", "default")
        assert info["rollout_invalid"] is True
        assert info["has_active_targets"] is False
        assert info["account_scope_mode"] == "corrupt"
    finally:
        engine.stop()


@pytest.mark.parametrize("bad_account_cfg", [
    # 3. Invalid user ID (non-numeric / int / bool)
    {"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["abc"]},
    {"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": [True]},
    # 4. Invalid persona ID
    {"scope_mode": "scoped", "fallback_mode": "off", "active_personas": ["bad persona!"]},
    # 5. Invalid fallback_mode / scope_mode / group ID / unknown key
    {"scope_mode": "scoped", "fallback_mode": "active", "active_private_users": ["2"]},
    {"scope_mode": "invalid_scope", "fallback_mode": "off", "active_private_users": ["2"]},
    {"scope_mode": "scoped", "fallback_mode": "off", "active_groups": ["not_a_group"]},
    {"scope_mode": "scoped", "fallback_mode": "off", "extra_field": 1},
])
def test_03_to_06_single_account_corrupt_never_expands_active(tmp_path, bad_account_cfg):
    sf = tmp_path / "settings.json"
    _write_settings(sf, {
        "soma_policy": {"mode": "active"},
        "soma_rollout": {"accounts": {
            "1": bad_account_cfg,
            "4": {"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["5"]},
        }},
    })
    settings = AccountSettingsStore(sf)
    assert settings.soma_rollout_invalid is True
    engine = _engine_from_settings(tmp_path, settings)
    try:
        # Bot 1 is damaged -> NEVER expands to active (both user 2 and user 3 degraded to shadow).
        # Unrelated valid Bot 4 keeps its valid scoped config (user 5 -> active).
        assert _modes_matrix(engine) == ("shadow", "shadow", "active")
        info1 = engine.effective_scope_info("1", "default")
        assert info1["rollout_invalid"] is True
        assert info1["rollout_account_invalid"] is True
        assert info1["has_active_targets"] is False
        info4 = engine.effective_scope_info("4", "default")
        assert info4["rollout_invalid"] is False
        assert info4["has_active_targets"] is True
    finally:
        engine.stop()


def test_07_08_09_corrupt_rollout_restart_unrelated_save_and_repair(tmp_path):
    sf = tmp_path / "settings.json"
    bad_rollout = {"accounts": {"1": {"scope_mode": "scoped", "fallback_mode": "broken", "active_private_users": ["2"]}}}
    _write_settings(sf, {"soma_policy": {"mode": "active"}, "soma_rollout": bad_rollout})

    # Load -> save unrelated settings -> must preserve original corrupt rollout on disk!
    settings1 = AccountSettingsStore(sf)
    assert settings1.soma_rollout_invalid is True
    settings1.set_mode("1", "text")
    settings1.set_persona("一段新的普通人设描述")
    settings1.set_soma_policy({"body_intensity": 0.8})

    on_disk = json.loads(sf.read_text(encoding="utf-8"))
    assert on_disk["soma_rollout"] == bad_rollout

    # Restart (fresh AccountSettingsStore + SomaEngine) -> still fail-closed!
    settings2 = AccountSettingsStore(sf)
    assert settings2.soma_rollout_invalid is True
    engine = _engine_from_settings(tmp_path, settings2)
    try:
        assert _modes_matrix(engine) == ("shadow", "shadow", "active")

        # Repair via set_soma_rollout -> immediately recovers and persists valid config.
        settings2.set_soma_rollout({"accounts": {
            "1": {"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["2"]},
        }})
        assert settings2.soma_rollout_invalid is False
        assert _modes_matrix(engine) == ("active", "off", "active")

        # Reload after repair -> healthy.
        settings3 = AccountSettingsStore(sf)
        assert settings3.soma_rollout_invalid is False
        engine3 = _engine_from_settings(tmp_path, settings3)
        try:
            assert _modes_matrix(engine3) == ("active", "off", "active")
        finally:
            engine3.stop()
    finally:
        engine.stop()


def test_10_11_shadow_only_listed_user_active_and_others_uninjected(tmp_path):
    sf = tmp_path / "settings.json"
    _write_settings(sf, {
        "soma_policy": {"mode": "shadow"},
        "soma_rollout": {"accounts": {
            "1": {"scope_mode": "scoped", "fallback_mode": "shadow", "active_private_users": ["2"]},
        }},
    })
    settings = AccountSettingsStore(sf)
    engine = _engine_from_settings(tmp_path, settings)
    try:
        assert _modes_matrix(engine) == ("active", "shadow", "shadow")
        # User 3 (shadow) receives zero actual injected tokens.
        sc3 = SomaScope("1", "default", "private:3", "3", "private")
        snap3 = engine.snapshot(sc3, advance=True)
        plan3 = engine.build_expression(snap3, intent="emotional_venting")
        assert plan3.inject is False
        assert plan3.actual_injected is False
        assert plan3.actual_tokens == 0
        # User 2 (active target under global shadow) can inject.
        sc2 = SomaScope("1", "default", "private:2", "2", "private")
        snap2 = engine.snapshot(sc2, advance=True)
        plan2 = engine.build_expression(snap2, intent="emotional_venting")
        assert plan2.inject is True
        assert plan2.actual_injected is True
        assert plan2.actual_tokens > 0
        # Summary reflects active targets + quick-off hint.
        info = engine.effective_scope_info("1", "default")
        assert info["has_active_targets"] is True
        assert info["current_persona_mode"] == "per_session"
        assert info["current_persona_mode_label"] == "按会话生效"
        assert "关闭模式" in info["quick_off_hint"]
    finally:
        engine.stop()


def test_12_13_14_off_group_disabled_and_overlap_scope_info(tmp_path):
    sf = tmp_path / "settings.json"
    _write_settings(sf, {
        "soma_policy": {"mode": "off", "group_state_enabled": False},
        "soma_rollout": {"accounts": {
            "1": {
                "scope_mode": "scoped",
                "fallback_mode": "shadow",
                "active_private_users": ["2"],
                "active_groups": ["100"],
                "active_personas": ["preset:p1"],
            },
        }},
    })
    settings = AccountSettingsStore(sf)
    engine = _engine_from_settings(tmp_path, settings)
    try:
        # 12. Off overrides all rollout lists while keeping rollout persisted.
        assert _modes_matrix(engine) == ("off", "off", "off")
        assert settings.get_soma_rollout()["accounts"]["1"]["active_private_users"] == ["2"]

        # 13. Group state disabled overrides active_groups even in Active.
        settings.set_soma_policy({"mode": "active", "group_state_enabled": False})
        grp = SomaScope("1", "default", "group:100", "2", "group")
        assert engine.effective_mode(grp) == "off"

        # 14. Overlapping persona + private target counts are reported per category,
        # and default persona (not in active_personas) shows per_session while preset:p1 shows active.
        info_default = engine.effective_scope_info("1", "default")
        assert info_default["active_private_count"] == 1
        assert info_default["active_group_count"] == 0
        assert info_default["configured_group_count"] == 1
        assert info_default["active_persona_count"] == 1
        assert info_default["current_persona_mode"] == "per_session"

        info_p1 = engine.effective_scope_info("1", "preset:p1")
        assert info_p1["current_persona_mode"] == "active"
        assert info_p1["current_persona_mode_label"] == "正式"
    finally:
        engine.stop()


@pytest.mark.asyncio
async def test_19_20_diagnostics_and_admin_timezone_and_rollout_repair(tmp_path):
    sf = tmp_path / "settings.json"
    _write_settings(sf, {
        "soma_policy": {"mode": "active"},
        "soma_rollout": {"accounts": {"10001": {"scope_mode": "scoped", "active_private_users": ["bad!"]}}},
    })
    cfg = BridgeConfig(
        settings_file=sf,
        memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "facts.db",
        stickers_dir=tmp_path / "stickers",
        soma_db_file=tmp_path / "soma.db",
        allowed_private_qq=frozenset({"20001"}),
        allowed_group_ids=frozenset({"80001"}),
        admin_token="prelaunch-tok",
    )
    settings = AccountSettingsStore(sf)
    engine = SomaEngine(cfg.soma_db_file, policy_provider=settings.get_soma_policy,
                        rollout_provider=settings.get_soma_rollout)
    settings.bind_soma_policy(engine.update_policy)
    settings.bind_soma_rollout(engine.update_rollout)
    try:
        # 20. Self-check reports corrupt rollout cleanly without leaking QQ IDs or paths.
        report = run_config_self_check(cfg, settings, soma_engine=engine)
        soma_check = next(item for item in report["items"] if item["key"] == "soma")
        assert soma_check["status"] == "error"
        assert "灰度配置异常" in json.dumps(soma_check, ensure_ascii=False)
        assert "10001" not in json.dumps(soma_check, ensure_ascii=False)
        assert str(tmp_path) not in json.dumps(soma_check, ensure_ascii=False)

        # Admin status exposes rollout_invalid & scope_info; invalid timezone gives clear error;
        # POST /api/soma/rollout repairs rollout cleanly.
        session = SessionState(connected=True, authorized=True, account_id="10001", nickname="", connection_id="c1")
        worker = SimpleNamespace(
            memory=ConversationMemoryStore(cfg.memory_file),
            long_memory=LongTermMemoryStore(cfg.long_memory_file),
            reset_agy_session=AsyncMock(),
            reset_all_agy_sessions=AsyncMock(),
        )
        admin = AdminServer(cfg, settings, SimpleNamespace(session_state=session), worker, soma_engine=engine)
        auth = {"Authorization": "Bearer prelaunch-tok", "X-Soma-Account": "10001"}
        async with TestClient(TestServer(admin.app)) as client:
            async with client.get("/api/soma/status", headers=auth) as resp:
                assert resp.status == 200
                st = await resp.json()
                assert st["rollout_invalid"] is True
                assert st["scope_info"]["account_scope_mode"] == "corrupt"
                assert st["has_active_targets"] is False
                assert "灰度配置异常" in st["inactive_reason"]

            async with client.post("/api/soma/policy", headers=auth,
                                   json={"policy": {"timezone": "Mars/Olympus_Mons"}}) as resp:
                assert resp.status == 400
                err = await resp.json()
                assert "时区" in err["error"]
                assert "Asia/Shanghai" in err["error"]

            async with client.post(
                "/api/soma/rollout",
                headers=auth,
                json={"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": ["20001"]},
            ) as resp:
                assert resp.status == 200
                fixed = await resp.json()
                assert fixed["rollout_invalid"] is False
                assert fixed["scope_info"]["active_private_count"] == 1
                assert fixed["has_active_targets"] is True
    finally:
        engine.stop()


def test_22_parse_fail_closed_never_leaves_cwd_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = parse_soma_rollout_fail_closed({"accounts": {"1": {"fallback_mode": "oops"}}})
    assert res["_invalid"] is True
    assert res["_invalid_accounts"] == ["1"]
    assert list(tmp_path.iterdir()) == []
