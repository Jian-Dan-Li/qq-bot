"""Phase 8 pre-release compatibility, migration, backup, and rollback drill tests.

Runs strictly against isolated temporary directories and synthetic databases.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from qq_voice_bridge._backup_manager import BackupManager
from qq_voice_bridge._config_history import (
    ConfigHistoryStore,
    ConfigRevisionConflictError,
    compute_config_diff,
    sanitize_config_snapshot,
    validate_cross_field_config,
)
from qq_voice_bridge._diagnostics import run_config_self_check
from qq_voice_bridge._llm_budget import BudgetLedger, UsageReport
from qq_voice_bridge._proactive import ProactiveEngine, ProactiveStateStore
from qq_voice_bridge._scheduler import ScheduledTaskStore
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.memory import ConversationMemoryStore
from qq_voice_bridge.settings import AccountSettingsStore


def _base_config(root: Path) -> BridgeConfig:
    return BridgeConfig(
        onebot_ws_url="ws://127.0.0.1:3001",
        admin_host="127.0.0.1",
        admin_port=8787,
        admin_token="drill-admin-token-0001",
        gemini_api_key="synthetic-drill-api-key",
        allowed_private_qq=frozenset({"10001"}),
        allowed_group_ids=frozenset({"20001"}),
        settings_file=root / "account_modes.json",
        memory_file=root / "memory.json",
        long_memory_file=root / "long_memory.db",
        llm_budget_file=root / "llm_budget.db",
        outbox_dir=root / "outbox",
        stickers_dir=root / "stickers",
    )


def test_fresh_install_initialization_and_self_check(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    cfg = _base_config(root)
    settings = AccountSettingsStore(cfg.settings_file)
    memory = ConversationMemoryStore(cfg.memory_file)
    long_mem = LongTermMemoryStore(cfg.long_memory_file)
    ledger = BudgetLedger(cfg.llm_budget_file)
    sched_store = ScheduledTaskStore(root / "scheduler.db")
    proactive_state = ProactiveStateStore(root / "proactive_state.db")
    proactive = ProactiveEngine(settings.get_proactive_policy(), state_store=proactive_state)
    backup_mgr = BackupManager(
        root,
        sources={
            "long_memory.db": cfg.long_memory_file,
            "llm_budget.db": cfg.llm_budget_file,
            "scheduler.db": root / "scheduler.db",
            "proactive_state.db": root / "proactive_state.db",
            "account_modes.json": cfg.settings_file,
            "memory.json": cfg.memory_file,
        },
        proactive_tables=("proactive_opt_outs", "proactive_history", "proactive_send_log"),
    )

    try:
        # Fresh defaults keep proactive outreach, smart routing, and cost estimation OFF.
        assert settings.get_proactive_policy()["enabled"] is False
        assert settings.get_cost_estimation()["enabled"] is False
        assert settings.get_llm_policy().get("smart_routing_enabled", False) is False
        assert not settings.get_llm_policy().get("paid_models_allowed")
        assert cfg.log_file is None
        assert cfg.log_max_bytes == 10 * 1024 * 1024
        assert cfg.log_backup_count == 5

        cfg.outbox_dir.mkdir(parents=True, exist_ok=True)
        cfg.stickers_dir.mkdir(parents=True, exist_ok=True)
        report = run_config_self_check(
            cfg,
            settings=settings,
            long_memory=long_mem,
            scheduler=SimpleNamespace(store=sched_store),
            proactive=proactive,
            backup_manager=backup_mgr,
            proactive_state=proactive_state,
        )
        errors = [item for item in report["items"] if item["status"] == "error"]
        assert not errors, f"Unexpected self-check errors: {errors}"
        assert report["overall"] in {"ok", "warning"}
        assert memory.summary("10001") == []
    finally:
        long_mem.close()
        ledger.close()
        sched_store.close()
        proactive_state.close()


def test_legacy_config_upgrade_and_missing_new_fields_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path.resolve()
    settings_path = root / "account_modes.json"
    # Phase 1 style minimal JSON with none of Phase 2-8 keys.
    legacy_payload = {
        "account_modes": {"10001": "text_mostly"},
        "persona": "Legacy Persona",
        "group_policies": {
            "20001": {
                "muted": False,
                "keyword_enabled": False,
                "chime_enabled": True,
            }
        },
    }
    settings_path.write_text(json.dumps(legacy_payload, ensure_ascii=False), encoding="utf-8")

    store = AccountSettingsStore(settings_path)
    assert store.get_mode("10001") == "text_mostly"
    assert store.get_persona() == "Legacy Persona"
    assert store.get_group_policies()["20001"]["keyword_enabled"] is False
    # All newly introduced policies fall back safely to disabled / default states.
    assert store.get_proactive_policy()["enabled"] is False
    assert store.get_cost_estimation()["enabled"] is False
    assert not store.get_llm_policy().get("paid_models_allowed")

    # Minimal .env upgrade defaults.
    for key in ("LOG_FILE", "LOG_MAX_BYTES", "LOG_BACKUP_COUNT", "LLM_SMART_ROUTING_ENABLED", "LLM_PAID_MODELS_ALLOWED"):
        monkeypatch.delenv(key, raising=False)
    env_file = root / ".env.minimal"
    env_file.write_text(
        "ONEBOT_WS_URL=ws://127.0.0.1:3001\nADMIN_HOST=127.0.0.1\nADMIN_PORT=8787\n",
        encoding="utf-8",
    )
    cfg = BridgeConfig.from_env(env_file=env_file)
    assert cfg.log_file is None
    assert cfg.log_max_bytes == 10 * 1024 * 1024
    assert cfg.log_backup_count == 5
    assert cfg.llm_smart_routing_enabled is False
    assert cfg.llm_paid_models_allowed == frozenset()


def test_legacy_sqlite_db_migrations_preserve_data_and_allow_phase7_read(tmp_path: Path) -> None:
    root = tmp_path.resolve()

    # 1) Legacy Phase 1/2 long_memory.db (schema user_version=1, no memory_generations table)
    mem_db = root / "long_memory.db"
    with closing(sqlite3.connect(mem_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id TEXT NOT NULL,
                chat_key TEXT NOT NULL,
                content TEXT NOT NULL,
                norm_hash TEXT NOT NULL,
                tokens TEXT NOT NULL DEFAULT '',
                importance REAL NOT NULL DEFAULT 0.6,
                source TEXT NOT NULL DEFAULT 'auto',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_hit_at TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0,
                UNIQUE(account_id, chat_key, norm_hash)
            );
            INSERT INTO facts(account_id, chat_key, content, norm_hash, tokens, importance, source,
                              created_at, updated_at, last_hit_at, hit_count)
            VALUES ('10001', 'private:10001', '我喜欢喝热美式', 'legacyhash001', '热美式 咖啡', 0.8, 'manual',
                    '2026-01-01T10:00:00+08:00', '2026-01-01T10:00:00+08:00', '2026-01-01T10:00:00+08:00', 0);
            PRAGMA user_version=1;
            """
        )
        conn.commit()

    lm = LongTermMemoryStore(mem_db)
    try:
        recalled = lm.recall_facts("10001", "private:10001", "美式咖啡", limit=5)
        assert any("热美式" in item.content for item in recalled)
        # Pre-migration v1 backup must exist and be marked verified so pruning works.
        backups = lm.list_backups()
        assert backups and backups[0]["verified"] is True
    finally:
        lm.close()

    # 2) Legacy Phase 2 llm_budget.db (missing cache_source, count, last_ts, instance_id)
    budget_db = root / "llm_budget.db"
    with closing(sqlite3.connect(budget_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE attempts (
                id TEXT PRIMARY KEY, ts REAL NOT NULL, day TEXT NOT NULL, account TEXT NOT NULL,
                group_id TEXT NOT NULL, user_id TEXT NOT NULL, model TEXT NOT NULL, purpose TEXT NOT NULL,
                input INTEGER NOT NULL, output INTEGER NOT NULL, cached INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'estimated', status TEXT NOT NULL DEFAULT 'reserved',
                committed INTEGER NOT NULL DEFAULT 0, latency REAL NOT NULL DEFAULT 0,
                cache_hit INTEGER NOT NULL DEFAULT 0, coalesced INTEGER NOT NULL DEFAULT 0,
                logical_id TEXT NOT NULL DEFAULT '', submitted INTEGER NOT NULL DEFAULT 0,
                error_kind TEXT NOT NULL DEFAULT '', degraded_from TEXT NOT NULL DEFAULT ''
            );
            INSERT INTO attempts(id, ts, day, account, group_id, user_id, model, purpose, input, output,
                                 cached, source, status, committed, submitted)
            VALUES ('legacy-1', 1700000000.0, '2026-12-23', '10001', '', '10001', 'gemini-2.5-flash',
                    'chat', 120, 40, 20, 'actual', 'success', 1, 1);
            CREATE TABLE logical_requests (
                id TEXT PRIMARY KEY, ts REAL NOT NULL, account TEXT NOT NULL, model TEXT NOT NULL,
                cache_hit INTEGER NOT NULL, coalesced INTEGER NOT NULL, failed INTEGER NOT NULL
            );
            CREATE TABLE events (
                ts REAL NOT NULL, account TEXT NOT NULL, kind TEXT NOT NULL, reason TEXT NOT NULL
            );
            INSERT INTO events(ts, account, kind, reason) VALUES (1700000000.0, '10001', 'budget_denied', 'global');
            """
        )
        conn.commit()

    ledger = BudgetLedger(budget_db, clock=lambda: 1700000100.0)
    try:
        # Phase 8 columns migrated cleanly and legacy rows remain intact.
        usage, rows = ledger.ops_usage(hours=24, account_id="10001")
        assert rows and rows[0][0] == "gemini-2.5-flash"
        # Simulate Phase 7 code reading the Phase 8 upgraded DB (code rollback compatibility):
        with closing(sqlite3.connect(budget_db)) as ro:
            p7_row = ro.execute(
                "SELECT id, model, input, output, cached, cache_source, status FROM attempts WHERE id='legacy-1'"
            ).fetchone()
            assert p7_row == ("legacy-1", "gemini-2.5-flash", 120, 40, 20, "actual", "success")
    finally:
        ledger.close()


def test_config_update_failure_conflict_and_rollback_drill(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    settings = AccountSettingsStore(root / "account_modes.json")
    history = ConfigHistoryStore(root / "config_history.json")

    settings.versioned_change(
        history,
        "group_policies",
        0,
        lambda: settings.set_group_policy("20001", {"keyword_enabled": False}),
    )
    assert history.list_history()[0]["revision"] == 1

    settings.versioned_change(
        history,
        "proactive_policy",
        1,
        lambda: settings.set_proactive_policy({"proactive_daily_token_limit": 42000}),
    )
    assert history.list_history()[0]["revision"] == 2

    # Stale expected_revision triggers conflict and preserves current config intact.
    with pytest.raises(ConfigRevisionConflictError):
        settings.versioned_change(
            history,
            "cost_estimation",
            1,
            lambda: settings.set_cost_estimation({"enabled": True, "currency": "USD", "models": {}}),
        )
    assert settings.get_cost_estimation()["enabled"] is False

    # Invalid update raises ValueError and leaves valid settings untouched.
    with pytest.raises(ValueError):
        settings.versioned_change(
            history,
            "cost_estimation",
            2,
            lambda: settings.set_cost_estimation({"enabled": "not-a-bool"}),  # type: ignore[arg-type]
        )
    assert settings.get_proactive_policy()["proactive_daily_token_limit"] == 42000
    assert settings.get_group_policies()["20001"]["keyword_enabled"] is False

    # Diff detects non-secret policy keys (P1-1 regression check) and rollback restores rev1 cleanly.
    r1_snap = history.get_revision(1)["after"]
    r2_snap = history.get_revision(2)["after"]
    changes = compute_config_diff(r1_snap, r2_snap)
    assert any("proactive_daily_token_limit" in c["path"] for c in changes)

    settings.versioned_change(
        history,
        "rollback",
        2,
        lambda: settings.apply_rollback_snapshot(r1_snap),
    )
    assert history.list_history()[0]["revision"] == 3
    assert settings.get_group_policies()["20001"]["keyword_enabled"] is False
    assert settings.get_proactive_policy()["proactive_daily_token_limit"] != 42000

    # Sanitization still blocks secrets even with new non-secret exemptions.
    sanitized = sanitize_config_snapshot(
        {"admin_token": "super-secret-xyz", "proactive_daily_token_limit": 1234, "keyword_enabled": True}
    )
    assert "admin_token" not in sanitized
    assert sanitized["proactive_daily_token_limit"] == 1234
    assert sanitized["keyword_enabled"] is True

    validation = validate_cross_field_config(settings.export_sanitized_snapshot(), _base_config(root))
    assert validation["ok"] is True


def test_backup_integrity_corrupt_preservation_and_restore_drill(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    cfg = _base_config(root)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "both")
    ledger = BudgetLedger(cfg.llm_budget_file, clock=lambda: 1700001000.0)
    try:
        ledger.reserve(
            "a1",
            account_id="10001",
            scope_group_id="",
            scope_user_id="10001",
            model_id="gemini-2.5-flash",
            purpose="chat",
            estimated_input_tokens=100,
            estimated_output_tokens=50,
            limits={},
        )
        ledger.settle("a1", usage=UsageReport(100, 40, 10, "actual", "actual"), status="success", latency_ms=25.0)
    finally:
        ledger.close()

    mgr = BackupManager(
        root,
        sources={
            "llm_budget.db": cfg.llm_budget_file,
            "account_modes.json": cfg.settings_file,
        },
    )
    db_backup = mgr.create_backup("llm_budget.db")
    json_backup = mgr.create_backup("account_modes.json")
    assert mgr.verify_backup(db_backup) is True
    assert mgr.verify_backup(json_backup) is True

    drill = mgr.run_restore_drill(db_backup)
    assert drill["ok"] is True
    assert drill["row_counts"]["attempts"] == 1

    # Corrupt backup fails verification & drill.
    bad_backup = mgr.backup_dir / db_backup.name.replace("llm_budget.db", "llm_budget.db").replace(
        db_backup.name[:23], "qvb-1000000000000000000"
    )
    bad_backup.write_bytes(b"corrupted-not-a-sqlite-db")
    assert mgr.verify_backup(bad_backup) is False
    assert mgr.run_restore_drill(bad_backup)["ok"] is False

    # Corrupt live DB is reported as corrupt and preserved byte-for-byte without overwrite.
    corrupt_live = root / "corrupt_live.db"
    corrupt_bytes = b"CORRUPT-LIVE-DATA-MUST-STAY-INTACT"
    corrupt_live.write_bytes(corrupt_bytes)
    audit = mgr.audit_databases([corrupt_live])
    assert audit["corrupt_live.db"]["status"] == "corrupt"
    assert corrupt_live.read_bytes() == corrupt_bytes
