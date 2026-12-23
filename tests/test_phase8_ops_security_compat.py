from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

import run as run_module
from qq_voice_bridge import _backup_manager as backup_module
from qq_voice_bridge import config as config_module
from qq_voice_bridge._backup_manager import BackupManager
from qq_voice_bridge._config_history import (
    ConfigHistoryStore,
    compute_config_diff,
    sanitize_config_snapshot,
    validate_cross_field_config,
)
from qq_voice_bridge._llm_budget import BudgetLedger, UsageReport
from qq_voice_bridge._llm_runtime import LLMRuntime
from qq_voice_bridge._logging import configure_logging, get_log_storage_status
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.models import SessionState
from qq_voice_bridge.settings import AccountSettingsStore

AUTH = {"Authorization": "Bearer test-secret"}
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def _config(tmp_path: Path, **overrides) -> BridgeConfig:
    values = dict(
        admin_token="test-secret",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
        stickers_dir=tmp_path / "stickers",
        outbox_dir=tmp_path / "outbox",
        allowed_private_qq=frozenset({"20002"}),
        gemini_api_key="test-key",
    )
    values.update(overrides)
    return BridgeConfig(**values)


def _admin(tmp_path: Path, cfg: BridgeConfig | None = None, **kwargs) -> AdminServer:
    cfg = cfg or _config(tmp_path)
    transport = SimpleNamespace(session_state=SessionState(
        connected=True, authorized=True, account_id="42", nickname="",
        connection_id="1", reason="",
    ))
    return AdminServer(
        cfg,
        AccountSettingsStore(cfg.settings_file),
        transport,
        SimpleNamespace(),
        backup_manager=kwargs.pop("backup_manager", BackupManager(tmp_path)),
        config_history=kwargs.pop("config_history", ConfigHistoryStore(tmp_path / "history.json")),
        **kwargs,
    )


def test_config_snapshot_preserves_policy_fields_and_redacts_secrets():
    data = {
        "keyword_enabled": False,
        "proactive_daily_token_limit": 12345,
        "tokens": 99,
        "max_tokens": 50,
        "input_tokens": 1,
        "output_tokens": 2,
        "cached_input_tokens": 3,
        "input_per_1m": 2.0,
        "output_per_1m": 4.0,
        "cached_input_per_1m": 0.5,
        "cost_estimation": {
            "enabled": True,
            "currency": "CNY",
            "models": {"m": {"billing_mode": "pay_as_you_go", "input_per_1m": 1,
                             "output_per_1m": 2, "cached_input_per_1m": 0}},
        },
        "token": "secret-token-value",
        "api_key": "secret-key-value",
        "secret": "secret-value",
        "password": "hunter2-secret",
        "authorization": "Bearer abcdef",
        "cookie": "session=cookie-secret",
        "credential": "cred-value",
        "persona": "private-persona-text",
        "path": "/private/path",
        "ref_audio": "/private/audio.wav",
        "ref_text": "private ref text",
        "some_file": "/private/file",
        "some_dir": "/private/dir",
        "some_url": "https://secret.example/abc",
        "note": "secret-token-value",
    }
    sanitized = sanitize_config_snapshot(data)
    for key in (
        "keyword_enabled", "proactive_daily_token_limit", "tokens", "max_tokens",
        "input_tokens", "output_tokens", "cached_input_tokens", "input_per_1m",
        "output_per_1m", "cached_input_per_1m", "cost_estimation",
    ):
        assert key in sanitized and sanitized[key] == data[key]
    for key in (
        "token", "api_key", "secret", "password", "authorization", "cookie",
        "credential", "persona", "path", "ref_audio", "ref_text", "some_file",
        "some_dir", "some_url", "note",
    ):
        assert key not in sanitized
    serialized = json.dumps(sanitized)
    for secret in ("secret-token-value", "secret-key-value", "hunter2-secret",
                   "cookie-secret", "private-persona-text", "private ref text"):
        assert secret not in serialized


def test_config_rollback_round_trips_policy_fields_and_preserves_hidden_group_fields(tmp_path):
    store = AccountSettingsStore(tmp_path / "settings.json")
    store.set_group_policy("88", {"keyword_enabled": False, "persona": "private-persona"})
    store.set_proactive_policy({"proactive_daily_token_limit": 1234})
    store.set_llm_policy({
        "limits": {"global": {"tokens": 100, "calls": 5}, "models": {"m": {"tokens": 200}}},
    }, revision=0)

    base = store.export_sanitized_snapshot()
    assert base["group_policies"]["88"]["keyword_enabled"] is False
    assert "persona" not in base["group_policies"]["88"]
    assert base["proactive_policy"]["proactive_daily_token_limit"] == 1234
    assert base["llm_policy"]["limits"]["global"]["tokens"] == 100
    assert base["llm_policy"]["limits"]["models"]["m"]["tokens"] == 200

    history = ConfigHistoryStore(tmp_path / "history.json")
    history.record_change("base", {}, base, expected_revision=0)

    store.set_group_policy("88", {"keyword_enabled": True, "persona": "new-persona"})
    store.set_proactive_policy({"proactive_daily_token_limit": 9999})
    store.set_llm_policy({
        "limits": {"global": {"tokens": 500, "calls": 9}, "models": {"m": {"tokens": 900}}},
    }, revision=1)
    changed = store.export_sanitized_snapshot()
    history.record_change("change", base, changed, expected_revision=1)

    diff = history.diff_revisions(1, 2)
    paths = {(item["path"], item["before"], item["after"]) for item in diff}
    assert ("group_policies.88.keyword_enabled", False, True) in paths
    assert ("proactive_policy.proactive_daily_token_limit", 1234, 9999) in paths
    assert ("llm_policy.limits.global.tokens", 100, 500) in paths
    assert ("llm_policy.limits.models.m.tokens", 200, 900) in paths

    patch = history.prepare_rollback(1, changed)
    assert patch["group_policies"]["88"]["keyword_enabled"] is False
    assert patch["proactive_policy"]["proactive_daily_token_limit"] == 1234
    assert patch["llm_policy"]["limits"]["global"]["tokens"] == 100

    # A group created after the target revision must keep its hidden persona.
    store.set_group_policy("99", {"keyword_enabled": False, "persona": "other-persona"})
    store.apply_rollback_snapshot(history.get_revision(1)["after"], runtime_config=BridgeConfig())

    assert store.get_group_policies()["88"]["keyword_enabled"] is False
    assert store.get_group_policies()["88"]["persona"] == "new-persona"
    assert store.get_group_policies()["99"] == {"persona": "other-persona"}
    assert store.get_proactive_policy()["proactive_daily_token_limit"] == 1234
    llm_policy = store.get_llm_policy()
    assert llm_policy["limits"]["global"]["tokens"] == 100
    assert llm_policy["limits"]["models"]["m"]["tokens"] == 200


def test_live_db_audit_busy_quick_check_and_prune_per_source(tmp_path, monkeypatch):
    class BusyError(sqlite3.OperationalError):
        sqlite_errorcode = sqlite3.SQLITE_BUSY

    class LockedError(sqlite3.OperationalError):
        sqlite_errorcode = sqlite3.SQLITE_LOCKED

    class CorruptError(sqlite3.DatabaseError):
        sqlite_errorcode = sqlite3.SQLITE_CORRUPT

    assert backup_module._status(BusyError("locked")) == "busy"
    assert backup_module._status(LockedError("locked")) == "busy"
    assert backup_module._status(CorruptError("corrupt")) == "corrupt"
    assert backup_module._status(sqlite3.OperationalError("other")) == "unavailable"

    live_dir = tmp_path / "live"
    live_dir.mkdir()
    path = live_dir / "long_memory.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE facts (id INTEGER PRIMARY KEY, content TEXT)")
        db.execute("INSERT INTO facts VALUES (1, 'ok')")
        db.commit()
    manager = BackupManager(live_dir)

    with monkeypatch.context() as patch:
        patch.setattr(backup_module, "_open", lambda *a, **k: (_ for _ in ()).throw(BusyError("locked")))
        reports = manager.audit_databases()
    assert reports["long_memory.db"]["status"] == "busy"

    statements = []
    timeouts = []
    real_connect = sqlite3.connect

    class RecordingConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            statements.append(sql)
            return super().execute(sql, *args, **kwargs)

    def recording_connect(*args, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        kwargs.pop("factory", None)
        return real_connect(*args, factory=RecordingConnection, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", recording_connect)
        backup_module._inspect(path, ("facts",), live=True)
        assert timeouts and all(value == 2.0 for value in timeouts)
        assert any("quick_check" in sql.lower() for sql in statements)
        assert not any("integrity_check" in sql.lower() for sql in statements)
        statements.clear()
        backup_module._inspect(path, ("facts",), live=False)
        assert any("integrity_check" in sql.lower() for sql in statements)
        assert not any("quick_check" in sql.lower() for sql in statements)

    prune_dir = tmp_path / "prune"
    prune_dir.mkdir()
    memory = prune_dir / "memory.json"
    modes = prune_dir / "account_modes.json"
    memory.write_text(json.dumps({"x": "memory"}))
    modes.write_text(json.dumps({"x": "modes"}))
    pruner = BackupManager(prune_dir, policy={"keep_count": 1})
    memory_old = pruner.create_backup(memory)
    time.sleep(0.002)
    memory_new = pruner.create_backup(memory)
    time.sleep(0.002)
    modes_old = pruner.create_backup(modes)
    time.sleep(0.002)
    modes_new = pruner.create_backup(modes)
    memory_new.write_bytes(b"!")

    removed = pruner.prune_backups()
    assert removed == [modes_old.name]
    assert memory_old.exists() and memory_new.exists()
    assert not modes_old.exists() and modes_new.exists()


@pytest.mark.asyncio
async def test_admin_overview_busy_not_fault_and_single_audit_in_backups(tmp_path, monkeypatch):
    admin = _admin(tmp_path)
    manager = admin._backup_manager
    calls = []

    def fake_audit(db_paths=None):
        calls.append(db_paths)
        return {
            source.name: {"status": "busy", "size_bytes": 0, "wal_bytes": 0}
            for source in manager.sources.values() if source.suffix == ".db"
        }

    monkeypatch.setattr(manager, "audit_databases", fake_audit)
    overview = await admin._overview()
    assert all(item["status"] == "busy" for item in overview["sqlite"].values())
    assert overview["components"]["sqlite"]["status"] != "fault"
    assert overview["logging"]["mode"] == "stream_only"

    calls.clear()
    backups = admin._backups()
    assert len(calls) == 1
    assert backups["sqlite"]["long_memory.db"]["status"] == "busy"

    def corrupt_audit(db_paths=None):
        return {
            source.name: {"status": "corrupt", "size_bytes": 0, "wal_bytes": 0}
            for source in manager.sources.values() if source.suffix == ".db"
        }

    monkeypatch.setattr(manager, "audit_databases", corrupt_audit)
    overview = await admin._overview()
    assert overview["components"]["sqlite"]["status"] == "fault"


@pytest.mark.asyncio
async def test_admin_self_check_includes_backup_manager_and_proactive_state(tmp_path):
    cfg = _config(tmp_path)
    cfg.outbox_dir.mkdir(parents=True)
    cfg.stickers_dir.mkdir(parents=True)
    transport = SimpleNamespace(session_state=SessionState(
        connected=True, authorized=True, account_id="42", nickname="",
        connection_id="1", reason="",
    ))
    worker = SimpleNamespace(proactive_state=SimpleNamespace(integrity_ok=lambda: True))
    admin = AdminServer(
        cfg, AccountSettingsStore(cfg.settings_file), transport, worker,
        backup_manager=BackupManager(tmp_path),
        config_history=ConfigHistoryStore(tmp_path / "history.json"),
    )
    async with TestClient(TestServer(admin.app), headers=AUTH) as client:
        response = await client.get("/api/config/self-check")
        assert response.status == 200
        result = await response.json()
    keys = {item["key"] for item in result["items"]}
    assert {"proactive_state", "backup_manager"} <= keys
    assert len(result["items"]) == 11


@pytest.mark.asyncio
async def test_security_headers_on_sticker_and_tts_preview(tmp_path):
    cfg = _config(tmp_path)
    tts = SimpleNamespace(
        synthesize_bytes=AsyncMock(return_value=b"RIFF" + b"\x00" * 4 + b"WAVE" + b"\x00" * 40),
    )
    admin = _admin(tmp_path, cfg, tts_client=tts)
    image = admin._stickers.save_upload("happy", "test.png", PNG_BYTES)
    async with TestClient(TestServer(admin.app)) as client:
        sticker = await client.get(f"/api/stickers/happy/{image['name']}", headers=AUTH)
        assert sticker.status == 200
        assert sticker.headers["X-Content-Type-Options"] == "nosniff"
        preview = await client.post("/api/tts/preview", headers=AUTH, json={"text": "你好"})
        assert preview.status == 200
        assert preview.headers["Content-Type"].startswith("audio/wav")
        assert preview.headers["X-Content-Type-Options"] == "nosniff"
        await preview.read()


def test_log_config_rotation_and_ops_overview(tmp_path, monkeypatch):
    for field in fields(BridgeConfig):
        monkeypatch.setenv(field.name.upper(), "")
        monkeypatch.delenv(field.name.upper())
    monkeypatch.setattr(config_module, "load_dotenv", lambda *a, **k: False)

    default_cfg = BridgeConfig.from_env()
    assert default_cfg.log_file is None
    assert default_cfg.log_max_bytes == 10 * 1024 * 1024
    assert default_cfg.log_backup_count == 5

    log_path = tmp_path / "logs" / "bridge.log"
    monkeypatch.setenv("LOG_FILE", f" {log_path} ")
    monkeypatch.setenv("LOG_MAX_BYTES", "2048")
    monkeypatch.setenv("LOG_BACKUP_COUNT", "3")
    cfg = BridgeConfig.from_env()
    assert cfg.log_file == log_path
    assert cfg.log_max_bytes == 2048
    assert cfg.log_backup_count == 3

    monkeypatch.setenv("LOG_MAX_BYTES", "512")
    with pytest.raises(ValueError):
        BridgeConfig.from_env()
    monkeypatch.setenv("LOG_MAX_BYTES", "2048")
    monkeypatch.setenv("LOG_BACKUP_COUNT", "-1")
    with pytest.raises(ValueError):
        BridgeConfig.from_env()

    with pytest.raises(ValueError):
        BridgeConfig(log_max_bytes=512).validate()
    with pytest.raises(ValueError):
        BridgeConfig(log_max_bytes=True).validate()
    with pytest.raises(ValueError):
        BridgeConfig(log_backup_count=-1).validate()
    with pytest.raises(ValueError):
        BridgeConfig(log_backup_count=True).validate()
    with pytest.raises(ValueError):
        BridgeConfig(llm_model="").validate()
    with pytest.raises(ValueError):
        BridgeConfig(llm_fallback_model="bad model").validate()
    BridgeConfig(log_file=tmp_path / "x.log", log_max_bytes=1024, log_backup_count=0).validate()

    secret_log = tmp_path / "host-secret-dir" / "bridge.log"
    logger = logging.getLogger(f"qvb-phase8-ops-{uuid.uuid4().hex}")
    try:
        configure_logging(
            log_file=secret_log, max_bytes=1024, backup_count=2,
            stream=io.StringIO(), logger_obj=logger,
        )
        for _ in range(60):
            logger.info("%s", "x" * 200)
        status = get_log_storage_status(secret_log, max_bytes=1024, backup_count=2)
        assert status["mode"] == "rotating_file"
        assert status["rotated_count"] >= 1
    finally:
        for handler in list(logger.handlers):
            if getattr(handler, "_qvb_managed", False):
                logger.removeHandler(handler)
                handler.close()

    captured = []
    monkeypatch.setattr(
        "qq_voice_bridge._logging.configure_logging",
        lambda **kwargs: captured.append(kwargs),
    )
    run_module._configure_logging(True, BridgeConfig(
        admin_token="secret-admin-token", onebot_token="secret-onebot-token",
        log_file=log_path, log_max_bytes=2048, log_backup_count=3,
    ))
    assert captured and captured[-1]["verbose"] is True
    assert captured[-1]["log_file"] == log_path
    assert captured[-1]["max_bytes"] == 2048 and captured[-1]["backup_count"] == 3
    secrets = list(captured[-1]["secrets"])
    assert "secret-admin-token" in secrets and "secret-onebot-token" in secrets

    overview_cfg = _config(tmp_path, log_file=secret_log, log_max_bytes=1024, log_backup_count=2)
    admin = _admin(tmp_path, overview_cfg)
    async def fetch_overview():
        async with TestClient(TestServer(admin.app), headers=AUTH) as client:
            response = await client.get("/api/ops/overview")
            assert response.status == 200
            return response, await response.json()
    response, result = asyncio.run(fetch_overview())
    status = result["logging"]
    assert status["mode"] == "rotating_file"
    assert status["enabled"] is True
    assert status["file_name"] == "bridge.log"
    assert status["active_bytes"] > 0
    assert status["rotated_count"] >= 1
    assert status["total_bytes"] >= status["active_bytes"]
    assert status["max_bytes"] == 1024 and status["backup_count"] == 2
    serialized = json.dumps(result)
    assert str(tmp_path) not in serialized and "host-secret-dir" not in serialized


@pytest.mark.asyncio
async def test_cost_estimation_api_trends_and_rollback(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    admin = _admin(tmp_path, cfg)
    settings = admin._settings
    assert settings.get_cost_estimation() == {"enabled": False, "currency": "USD", "models": {}}

    now = 1_800_000_000
    ledger = BudgetLedger(clock=lambda: now)
    admin._llm_runtime = LLMRuntime(cfg, settings, ledger=ledger)
    try:
        for attempt, model, input_tokens, output_tokens in (
            ("free", "free-model", 100, 50),
            ("sub", "sub-model", 100, 50),
            ("paid", "paid-model", 1_000_000, 500_000),
            ("unknown", "unknown-model", 10, 5),
        ):
            ledger.reserve(
                attempt, account_id="42", scope_group_id="", scope_user_id="",
                model_id=model, purpose="summary", estimated_input_tokens=5,
                estimated_output_tokens=3, limits={},
            )
            ledger.settle(
                attempt, usage=UsageReport(input_tokens, output_tokens, source="actual"),
                status="success", latency_ms=5,
            )

        async with TestClient(TestServer(admin.app)) as client:
            assert (await client.get("/api/ops/cost-pricing")).status == 401
            initial = await client.get("/api/ops/cost-pricing", headers=AUTH)
            assert initial.status == 200
            assert await initial.json() == {
                "policy": {"enabled": False, "currency": "USD", "models": {}},
                "revision": 0,
            }
            disabled_trends = await (await client.get("/api/ops/trends?range=24h", headers=AUTH)).json()
            assert disabled_trends["by_model"]["paid-model"] == {
                "calls": 1, "tokens": 1_500_000,
            }
            disabled_cost = disabled_trends["cost_estimation"]
            assert disabled_cost["enabled"] is False
            assert disabled_cost["total_estimated_cost"] is None
            assert disabled_cost["has_unknown"] is False
            assert disabled_cost["by_model"]["paid-model"]["status"] == "disabled"

            policy = {
                "enabled": True,
                "currency": "CNY",
                "models": {
                    "free-model": {"billing_mode": "free"},
                    "sub-model": {"billing_mode": "subscription"},
                    "paid-model": {
                        "billing_mode": "pay_as_you_go",
                        "input_per_1m": 2, "output_per_1m": 4, "cached_input_per_1m": 0.5,
                    },
                    "unknown-model": {"billing_mode": "unknown"},
                },
            }
            bad = await client.post("/api/ops/cost-pricing", headers=AUTH, json={
                "expected_revision": 0,
                "policy": {"enabled": "yes", "currency": "CNY", "models": {}},
            })
            assert bad.status == 400
            saved = await client.post("/api/ops/cost-pricing", headers=AUTH, json={
                "expected_revision": 0, "policy": policy,
            })
            assert saved.status == 200
            saved_body = await saved.json()
            assert saved_body["revision"] == 1
            assert saved_body["policy"]["enabled"] is True
            assert settings.get_cost_estimation()["currency"] == "CNY"
            assert settings.export_sanitized_snapshot()["cost_estimation"] == settings.get_cost_estimation()
            assert (await client.get("/api/ops/cost-pricing", headers=AUTH)).status == 200
            conflict = await client.post("/api/ops/cost-pricing", headers=AUTH, json={
                "expected_revision": 0, "policy": policy,
            })
            assert conflict.status == 409

            trends = await (await client.get("/api/ops/trends?range=24h", headers=AUTH)).json()
            assert trends["by_scene"]["summary"]["tokens"] == 1_500_315
            cost = trends["cost_estimation"]
            assert cost["enabled"] is True
            assert cost["currency"] == "CNY"
            assert "非真实账单" in cost["disclaimer"]
            assert cost["total_estimated_cost"] == 4.0
            assert cost["has_unknown"] is True
            assert cost["by_model"]["free-model"]["status"] == "free"
            assert cost["by_model"]["free-model"]["estimated_cost"] == 0.0
            assert cost["by_model"]["sub-model"]["status"] == "subscription"
            assert cost["by_model"]["sub-model"]["estimated_cost"] is None
            assert cost["by_model"]["paid-model"]["status"] == "estimated"
            assert cost["by_model"]["paid-model"]["estimated_cost"] == 4.0
            assert cost["by_model"]["unknown-model"]["status"] == "unknown"
            assert cost["by_model"]["unknown-model"]["estimated_cost"] is None

            second = await client.post("/api/ops/cost-pricing", headers=AUTH, json={
                "expected_revision": 1,
                "policy": {"enabled": False, "currency": "USD", "models": {}},
            })
            assert second.status == 200
            assert (await second.json())["revision"] == 2
            rollback = await client.post("/api/config/rollback", headers=AUTH, json={
                "target_revision": 1, "expected_revision": 2, "confirm": True,
            })
            assert rollback.status == 200, await rollback.text()
            restored = settings.get_cost_estimation()
            assert restored["enabled"] is True and restored["currency"] == "CNY"
            assert restored["models"]["paid-model"]["input_per_1m"] == 2
    finally:
        await admin._llm_runtime.close()
        ledger.close()

    valid = validate_cross_field_config({"cost_estimation": policy})
    assert valid["ok"] and "cost_estimation" in valid["hot_fields"]
    assert not validate_cross_field_config({"cost_estimation": {"enabled": "yes"}})["ok"]
    changes = compute_config_diff(
        {"cost_estimation": {"enabled": False, "currency": "USD", "models": {}}},
        {"cost_estimation": policy},
    )
    paths = {item["path"] for item in changes}
    assert "cost_estimation.enabled" in paths and "cost_estimation.currency" in paths


def test_legacy_config_and_db_upgrade_compatibility(tmp_path, monkeypatch):
    path = tmp_path / "account_modes.json"
    path.write_text(json.dumps({
        "account_modes": {"10001": "voice"},
        "group_policies": {"88": {"keyword_enabled": False}},
        "backup_policy": {"keep_count": 3},
    }), encoding="utf-8")
    store = AccountSettingsStore(path)
    assert store.get_mode("10001") == "voice"
    assert store.get_group_policies()["88"] == {"keyword_enabled": False}
    assert store.get_cost_estimation() == {"enabled": False, "currency": "USD", "models": {}}
    assert store.get_backup_policy()["keep_count"] == 3
    store.set_cost_estimation({
        "enabled": True, "currency": "USD",
        "models": {"m": {"billing_mode": "free"}},
    })
    reloaded = AccountSettingsStore(path)
    assert reloaded.get_mode("10001") == "voice"
    assert reloaded.get_group_policies()["88"] == {"keyword_enabled": False}
    assert reloaded.get_cost_estimation()["enabled"] is True

    for field in fields(BridgeConfig):
        monkeypatch.setenv(field.name.upper(), "")
        monkeypatch.delenv(field.name.upper())
    monkeypatch.setattr(config_module, "load_dotenv", lambda *a, **k: False)
    legacy_cfg = BridgeConfig.from_env()
    assert legacy_cfg.log_file is None and legacy_cfg.log_backup_count == 5
    assert legacy_cfg.llm_model and legacy_cfg.llm_fallback_model == ""

    ledger_path = tmp_path / "legacy_budget.db"
    ledger = BudgetLedger(ledger_path, clock=lambda: 1000)
    ledger.reserve(
        "legacy", account_id="a", scope_group_id="", scope_user_id="", model_id="m",
        purpose="ask", estimated_input_tokens=7, estimated_output_tokens=5, limits={},
    )
    ledger._db.execute("ALTER TABLE attempts DROP COLUMN instance_id")
    ledger.close()
    upgraded = BudgetLedger(ledger_path, clock=lambda: 1001)
    try:
        upgraded.reserve(
            "new", account_id="a", scope_group_id="", scope_user_id="", model_id="m",
            purpose="ask", estimated_input_tokens=7, estimated_output_tokens=5, limits={},
        )
        upgraded.release("new", committed=True)
        assert upgraded.ops_usage_detailed() == [("m", 1, 7, 5, 0, 0, 0, 7, 5, 0)]
    finally:
        upgraded.close()

    memory_path = tmp_path / "legacy_memory.db"
    with closing(sqlite3.connect(memory_path)) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, account_id TEXT NOT NULL,
                chat_key TEXT NOT NULL, speaker_id TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL, norm_hash TEXT NOT NULL, tokens TEXT NOT NULL DEFAULT '',
                importance REAL NOT NULL DEFAULT 0.6, source TEXT NOT NULL DEFAULT 'auto',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL, last_hit_at TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0, UNIQUE(account_id, chat_key, norm_hash));
            CREATE TABLE agy_sessions (
                account_id TEXT NOT NULL, chat_key TEXT NOT NULL, conversation_id TEXT NOT NULL,
                model TEXT NOT NULL, turn_count INTEGER NOT NULL, updated_ts REAL NOT NULL,
                persona_hash TEXT NOT NULL, PRIMARY KEY(account_id, chat_key));
            INSERT INTO facts(id, account_id, chat_key, content, norm_hash, created_at, updated_at, last_hit_at)
            VALUES (42, 'a', 'private:u', '我喜欢喝拿铁', 'old-hash', '2025-01-01', '2025-01-01', '2025-01-01');
            """
        )
    memory_store = LongTermMemoryStore(memory_path)
    assert memory_store.add_fact("a", "private:u", "用户喜欢喝拿铁") is not None
    backups = memory_store.list_backups()
    assert backups and backups[0]["verified"] is True
