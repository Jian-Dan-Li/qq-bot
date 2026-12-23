"""Phase 5 Dashboard tests for /api/dialogue/policy, /api/dialogue/decisions, and admin-dialogue.js."""

from __future__ import annotations

from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from qq_voice_bridge._llm_budget import BudgetLedger
from qq_voice_bridge._llm_runtime import LLMRuntime
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.app import DemoOneBotTransport
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.llm_client import CloudLLMClient
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.tts_client import GPTSoVITSClient
from qq_voice_bridge.worker import BridgeWorker


class _StubWorker(BridgeWorker):
    pass


def _make_server(tmp_path: Path):
    cfg = BridgeConfig(
        admin_host="127.0.0.1",
        admin_port=8787,
        admin_token="secret-token",
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"90001"}),
        settings_file=tmp_path / "account_modes.json",
        memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "long_memory.db",
        llm_budget_file=tmp_path / "llm_budget.db",
        outbox_dir=tmp_path / "outbox",
        stickers_dir=tmp_path / "stickers",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    ledger = BudgetLedger(cfg.llm_budget_file)
    llm = CloudLLMClient(cfg)
    runtime = LLMRuntime(cfg, settings, ledger=ledger, cloud_llm=llm)
    tts = GPTSoVITSClient(cfg, settings=settings)
    transport = DemoOneBotTransport(account_id="10001")
    worker = _StubWorker(cfg, settings, llm, tts, transport, llm_runtime=runtime)
    server = AdminServer(
        config=cfg,
        settings=settings,
        transport=transport,
        worker=worker,
        llm_runtime=runtime,
        tts_client=tts,
    )
    return server, runtime, ledger, worker


@pytest.mark.asyncio
async def test_dialogue_policy_and_decisions_api(tmp_path: Path) -> None:
    server, runtime, ledger, worker = _make_server(tmp_path)
    headers = {"Authorization": "Bearer secret-token", "Host": "127.0.0.1:8787"}
    try:
        async with TestClient(TestServer(server.app)) as client:
            # Asset served cleanly
            js_resp = await client.get("/assets/admin-dialogue.js", headers={"Host": "127.0.0.1:8787"})
            assert js_resp.status == 200
            assert "refreshDialoguePanel" in await js_resp.text()

            # Unauthenticated rejected
            unauth = await client.get("/api/dialogue/policy", headers={"Host": "127.0.0.1:8787"})
            assert unauth.status == 401

            # GET defaults
            resp = await client.get("/api/dialogue/policy", headers=headers)
            assert resp.status == 200
            data = await resp.json()
            assert data["dialogue_policy"]["mode"] == "natural"
            assert data["dialogue_policy"]["emotion_enabled"] is True

            # POST update
            upd = await client.post(
                "/api/dialogue/policy",
                headers=headers,
                json={
                    "dialogue_policy": {
                        "mode": "raw",
                        "conciseness": "concise",
                        "emotion_enabled": False,
                        "sticker_frequency": "low",
                    }
                },
            )
            assert upd.status == 200
            upd_data = await upd.json()
            assert upd_data["dialogue_policy"]["mode"] == "raw"
            assert upd_data["dialogue_policy"]["conciseness"] == "concise"
            assert upd_data["dialogue_policy"]["emotion_enabled"] is False
            assert upd_data["dialogue_policy"]["sticker_frequency"] == "low"

            # POST invalid rejected with 400
            bad = await client.post(
                "/api/dialogue/policy",
                headers=headers,
                json={"dialogue_policy": {"mode": "invalid_mode"}},
            )
            assert bad.status == 400

            bad_bool = await client.post(
                "/api/dialogue/policy",
                headers=headers,
                json={"dialogue_policy": {"emotion_enabled": "yes"}},
            )
            assert bad_bool.status == 400

            # POST reset restores defaults
            rst = await client.post("/api/dialogue/policy", headers=headers, json={"reset": True})
            assert rst.status == 200
            rst_data = await rst.json()
            assert rst_data["dialogue_policy"] == rst_data["defaults"]

            # Sanitized decisions endpoint contains ZERO raw text or PII
            runtime.dialogue_engine.plan(
                account_id="10001",
                chat_key="private:20002",
                message="今天好难过，我的手机号 13800138000",
                chat_type="private",
                memory_injected=True,
                record=True,
            )
            dec_resp = await client.get("/api/dialogue/decisions", headers=headers)
            assert dec_resp.status == 200
            dec_body = await dec_resp.json()
            assert len(dec_body["decisions"]) == 1
            item = dec_body["decisions"][0]
            assert item["intent"] == "emotional_venting"
            assert item["emotion"] == "caring"
            assert item["memory_mode"] == "injected"
            assert "13800138000" not in str(dec_body)
            assert "今天好难过" not in str(dec_body)
    finally:
        ledger.close()
        if worker.long_memory is not None:
            worker.long_memory.close()
