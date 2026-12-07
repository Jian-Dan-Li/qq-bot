from __future__ import annotations

from pathlib import Path
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
import pytest

from qq_voice_bridge.admin_server import ADMIN_HTML, AdminServer
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.models import ChatType, SessionState
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker


class DummyTransport:
    def __init__(self, account_id: str = "123456789") -> None:
        self.state = SessionState(
            connected=True,
            authorized=True,
            account_id=account_id,
            nickname="Tester",
            connection_id="c-1",
            reason="ok",
        )

    @property
    def session_state(self) -> SessionState:
        return self.state

    async def send_text(self, chat_type: ChatType, target_id: str, text: str) -> dict[str, Any]:
        return {"status": "ok", "retcode": 0}

    async def send_voice(
        self, chat_type: ChatType, target_id: str, audio_path: Path
    ) -> dict[str, Any]:
        return {"status": "ok", "retcode": 0}


class DummyLLM:
    async def generate_reply(self, prompt: str) -> str:
        return "ok"


class DummyTTS:
    async def synthesize(self, text: str) -> Path:
        raise RuntimeError("unused")

    def cleanup_file(self, path: Path) -> None:
        return


@pytest.mark.asyncio
async def test_admin_auth_mode_save_and_account_conflict(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
        stickers_dir=tmp_path / "stickers",
        admin_token="secret-token",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    transport = DummyTransport("123456789")
    worker = BridgeWorker(cfg, settings, DummyLLM(), DummyTTS(), transport)
    admin = AdminServer(cfg, settings, transport, worker)

    async with TestClient(TestServer(admin.app)) as client:
        # GET status works without token
        resp = await client.get("/api/status")
        assert resp.status == 200
        status_json = await resp.json()
        assert status_json["session"]["account_id"] == "123456789"
        assert status_json["current_mode"] == "text"

        # POST mode without token rejected (401)
        resp = await client.post(
            "/api/mode",
            json={"account_id": "123456789", "mode": "voice"},
        )
        assert resp.status == 401

        # POST mode with valid token succeeds (including text_mostly + prob + voice_language)
        resp = await client.post(
            "/api/mode",
            headers={"Authorization": "Bearer secret-token"},
            json={
                "account_id": "123456789",
                "mode": "text_mostly",
                "occasional_voice_prob": 0.4,
                "voice_language": "ja",
            },
        )
        assert resp.status == 200
        body = await resp.json()
        assert body["mode"] == "text_mostly"
        assert body["occasional_voice_prob"] == 0.4
        assert body["voice_language"] == "ja"
        assert settings.get_mode("123456789") == "text_mostly"
        assert settings.get_voice_language() == "ja"

        # POST persona updates live persona
        resp = await client.post(
            "/api/persona",
            headers={"Authorization": "Bearer secret-token"},
            json={"persona": "你是温柔的猫娘助手哈基米。"},
        )
        assert resp.status == 200
        assert settings.get_persona() == "你是温柔的猫娘助手哈基米。"

        # Clear memory endpoint works
        worker.memory.append_turn("123456789", "private:20002", "你好", "你好呀")
        resp = await client.post(
            "/api/memory/clear",
            headers={"Authorization": "Bearer secret-token"},
            json={"account_id": "123456789", "chat_key": "private:20002"},
        )
        assert resp.status == 200
        assert (await resp.json())["cleared"] == 2

        # Account switched -> stale account_id rejected with 409 Conflict
        transport.state = SessionState(
            connected=True,
            authorized=True,
            account_id="987654321",
            nickname="Other",
            connection_id="c-2",
            reason="ok",
        )
        resp = await client.post(
            "/api/mode",
            headers={"Authorization": "Bearer secret-token"},
            json={"account_id": "123456789", "mode": "text"},
        )
        assert resp.status == 409
        assert settings.get_mode("123456789") == "text_mostly"


@pytest.mark.asyncio
async def test_demo_application_end_to_end_ping(tmp_path: Path) -> None:
    import asyncio
    from qq_voice_bridge.app import BridgeApplication

    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
        stickers_dir=tmp_path / "stickers",
        admin_token="demo-secret",
    )
    app = BridgeApplication(cfg, demo_mode=True)
    await app._worker.start()
    try:
        async with TestClient(TestServer(app._admin.app)) as client:
            r1 = await client.get("/api/status")
            assert r1.status == 200
            assert (await r1.json())["demo_mode"] is True

            r2 = await client.post(
                "/api/demo/simulate",
                headers={"Authorization": "Bearer demo-secret"},
                json={"text": "/ping"},
            )
            assert r2.status == 200
            assert (await r2.json())["accepted"] is True

            await asyncio.sleep(0.05)
            r3 = await client.get("/api/status")
            status_body = await r3.json()
            assert len(status_body["demo_sent"]) == 1
            assert status_body["demo_sent"][0]["kind"] == "text"
            assert status_body["demo_sent"][0]["content"] == "pong"
    finally:
        await app._worker.stop()
        await app._llm.close()
        await app._tts.close()


@pytest.mark.asyncio
async def test_admin_index_get_and_head_serve_external_template(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
        stickers_dir=tmp_path / "stickers",
        admin_token="secret-token",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    transport = DummyTransport("123456789")
    worker = BridgeWorker(cfg, settings, DummyLLM(), DummyTTS(), transport)
    admin = AdminServer(cfg, settings, transport, worker)

    async with TestClient(TestServer(admin.app)) as client:
        resp = await client.get("/")
        assert resp.status == 200
        assert resp.content_type == "text/html"
        assert resp.charset == "utf-8"
        body = await resp.text()
        assert body == ADMIN_HTML
        for element_id in (
            'id="adminToken"',
            'id="saveModeBtn"',
            'id="savePersonaBtn"',
            'id="stickerTabs"',
            'id="logsBody"',
        ):
            assert element_id in body

        head_resp = await client.head("/")
        assert head_resp.status == 200
        assert await head_resp.read() == b""


