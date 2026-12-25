from __future__ import annotations

import argparse
import asyncio
import importlib.util
import re
import runpy
import shutil
import subprocess
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
import pytest

from qq_voice_bridge import admin_server, memory, stickers
from qq_voice_bridge.admin_server import ADMIN_HTML, AdminServer
from qq_voice_bridge.app import BridgeApplication
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.handlers import MessageHandler
from qq_voice_bridge.models import ChatType, SessionState
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.stickers import StickerStore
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


AUTH = {"Authorization": "Bearer secret-token"}
PNG = b"\x89PNG\r\n\x1a\n" + bytes(32)


@pytest.mark.asyncio
async def test_group_policy_admin_api_validates_and_updates_running_handler(config) -> None:
    cfg = replace(config, allowed_group_ids=frozenset({"99", "88"}), group_chime_enabled=True)
    settings = AccountSettingsStore(cfg.settings_file)
    transport = DummyTransport()
    worker = BridgeWorker(cfg, settings, DummyLLM(), DummyTTS(), transport)
    admin = AdminServer(cfg, settings, transport, worker)
    handler = MessageHandler(cfg, worker.enqueue, settings=settings)
    route = "/api/group-policy"
    payload = {"group_id": "88", "policy": {"muted": True}}
    event = {
        "post_type": "message", "message_type": "group", "group_id": 88, "user_id": 12,
        "message": [{"type": "at", "data": {"qq": "123456789"}},
                    {"type": "text", "data": {"text": "/ping"}}],
    }
    async with TestClient(TestServer(admin.app)) as client:
        response = await client.get("/api/status", headers=AUTH)
        status = await response.json()
        assert status["allowed_group_ids"] == ["88", "99"]
        assert status["group_policies"] == {}
        assert len(status["group_policy_defaults"]) == 23
        assert status["group_policy_defaults"]["llm_route"] == "default"
        assert status["group_policy_defaults"]["long_memory_enabled"] is False
        assert status["group_policy_defaults"]["persona"] == ""
        assert status["group_policy_defaults"]["chime_enabled"] is True
        assert (await client.post(route, json=payload)).status == 401
        assert (await client.post(route, json=payload, headers={**AUTH, "Host": "evil.test"})).status == 403
        assert (await client.post(route, data="{", headers=AUTH)).status == 400
        for invalid in (
            [], {}, {"group_id": 88}, {"group_id": "８８"}, {"group_id": "77", "policy": {}},
            {"group_id": "88", "reset": 1}, {"group_id": "88", "policy": []},
            {"group_id": "88", "policy": {"chime_prob": True}},
            {"group_id": "88", "policy": {"unknown": False}},
            {"group_id": "88", "reset": True, "policy": {}},
        ):
            assert (await client.post(route, json=invalid, headers=AUTH)).status == 400
        response = await client.post(route, json=payload, headers=AUTH)
        assert response.status == 200
        saved = await response.json()
        assert saved["overrides"] == {"muted": True}
        assert saved["effective"]["muted"] and saved["effective"]["chime_enabled"]
        assert saved["group_policies"] == {"88": {"muted": True}}
        assert not await handler.handle_event(event, transport.state)
        response = await client.post(route, json={"group_id": "88", "reset": True}, headers=AUTH)
        assert response.status == 200
        reset = await response.json()
        assert reset["overrides"] == reset["group_policies"] == {}
        assert not reset["effective"]["muted"]
        assert await handler.handle_event(event, transport.state)


@pytest.fixture
def config(tmp_path: Path) -> BridgeConfig:
    return BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
        stickers_dir=tmp_path / "stickers",
        tts_emotion_refs_file=tmp_path / "voice_refs.json",
        admin_token="secret-token",
        admin_allowed_hosts=frozenset({"admin.example.test", "2001:db8::7", "100.64.0.7"}),
    )


@pytest.fixture
def admin_parts(config: BridgeConfig) -> tuple[AdminServer, BridgeWorker, StickerStore]:
    settings = AccountSettingsStore(config.settings_file)
    transport = DummyTransport()
    store = StickerStore(config.stickers_dir)
    worker = BridgeWorker(config, settings, DummyLLM(), DummyTTS(), transport, sticker_store=store)
    return AdminServer(config, settings, transport, worker, sticker_store=store), worker, store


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
        resp = await client.get("/api/status")
        assert resp.status == 401
        assert resp.headers["Cache-Control"] == "no-store"
        resp = await client.get("/api/status", headers={"Authorization": "Bearer wrong-token"})
        assert resp.status == 401
        resp = await client.get("/api/status", headers=AUTH)
        assert resp.status == 200
        assert resp.headers["Cache-Control"] == "no-store"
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
            json={"persona": "你是温柔的猫娘助手小星喵。"},
        )
        assert resp.status == 200
        assert settings.get_persona() == "你是温柔的猫娘助手小星喵。"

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
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
        stickers_dir=tmp_path / "stickers",
        admin_token="production-secret",
    )
    app = BridgeApplication(cfg, demo_mode=True, demo_token="demo-secret")
    headers = {"Authorization": "Bearer demo-secret"}
    await app._worker.start()
    try:
        async with TestClient(TestServer(app._admin.app)) as client:
            r1 = await client.get("/api/status", headers=headers)
            assert r1.status == 200
            assert (await r1.json())["demo_mode"] is True

            r2 = await client.post(
                "/api/demo/simulate",
                headers=headers,
                json={"text": "/ping"},
            )
            assert r2.status == 200
            assert (await r2.json())["accepted"] is True

            await asyncio.sleep(0.05)
            r3 = await client.get("/api/status", headers=headers)
            status_body = await r3.json()
            assert len(status_body["demo_sent"]) == 1
            assert status_body["demo_sent"][0]["kind"] == "text"
            assert status_body["demo_sent"][0]["content"] == "pong"
    finally:
        await app.stop()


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
        csp = resp.headers["Content-Security-Policy"]
        for directive in (
            "default-src 'self'", "script-src 'self'", "style-src 'self'", "img-src 'self' blob: data:",
            "object-src 'none'", "base-uri 'none'", "frame-ancestors 'none'",
        ):
            assert directive in csp.split("; ")
        assert "'unsafe-inline'" not in csp
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["Referrer-Policy"] == "no-referrer"
        body = await resp.text()
        assert body == ADMIN_HTML
        assert '<link rel="manifest" href="/manifest.json">' in body
        assert 'name="theme-color"' in body and 'name="apple-mobile-web-app-capable"' in body
        assert not re.search(r"<style\b|\sstyle\s*=", body, re.I)
        for element_id in (
            'id="adminToken"',
            'id="rememberDevice"',
            'id="clearTokenBtn"',
            'id="saveModeBtn"',
            'id="savePersonaBtn"',
            'id="stickerTabs"',
            'id="logsBody"',
        ):
            assert element_id in body
        assert re.search(r'<input\b[^>]*id="adminToken"[^>]*autocomplete="current-password"', body)
        assert re.search(r'<input\b[^>]*type="checkbox"[^>]*id="rememberDevice"', body)
        assert "记住此设备" in body and "退出并清除" in body

        head_resp = await client.head("/")
        assert head_resp.status == 200
        assert await head_resp.read() == b""

        scripts = ['admin', 'admin-nav', 'admin-editors', 'admin-groups', 'admin-memory', 'admin-stickers',
                   'admin-llm', 'admin-voice', 'admin-dialogue', 'admin-proactive', 'admin-ops', 'admin-soma',
                   'admin-status']
        for panel in ("sec-proactive", "proactivePolicyForm", "schedulerTasksTable", "configSelfCheckResults",
                      "sec-soma", "somaTabs", "somaContent"):
            assert f'id="{panel}"' in body
        assert re.findall(r"<script\b[^>]*>", body) == [
            f'<script src="/assets/{name}.js" defer>' for name in scripts
        ]
        assert not re.search(r"(?:src|href)=[\"'](?:https?:)?//|\son\w+\s*=", body, re.I)
        js = ""
        for name in scripts:
            script = await client.get(f"/assets/{name}.js")
            assert script.status == 200
            assert script.content_type in {"text/javascript", "application/javascript"}
            assert script.headers["X-Content-Type-Options"] == "nosniff"
            js += await script.text()
        assert 'readToken("localStorage")' in js and 'readToken("sessionStorage")' in js
        assert 'rememberDevice.addEventListener("change", syncStoredToken)' in js
        assert 'clearTokenBtn.addEventListener("click"' in js
        assert 'headers.set("Authorization", "Bearer " + token)' in js
        assert 'id="memoryMsg" role="status"' in body
        assert "window.confirm(" in js
        assert "clearMemory({ account_id: m.account_id, chat_key: m.chat_key }" in js
        assert not re.search(r"\b(?:onclick|innerHTML|insertAdjacentHTML)\b|unpkg\.com", js, re.I)
        assert "createObjectURL" in js and "revokeObjectURL" in js
        assert '<link rel="stylesheet" href="/assets/admin.css">' in body
        stylesheet = await client.get("/assets/admin.css")
        assert stylesheet.status == 200
        assert stylesheet.content_type == "text/css"
        assert stylesheet.headers["X-Content-Type-Options"] == "nosniff"
        css = await stylesheet.text()
        assert "min-height: 44px" in css
        assert 'href="#sec-ops"' in body and body.count('role="tabpanel"') >= 4
        assert 'data-scroll-left="true"' in css and 'data-scroll-right="true"' in css
        assert "mask-image: linear-gradient(" in css
        assert "gradient(" not in css.replace("mask-image: linear-gradient(", "")


@pytest.mark.asyncio
@pytest.mark.parametrize("host", [
    "unknown.test", "admin.example.test.evil", "admin.example.test:0", "[2001:db8::8]",
    "localhost.evil.test", "localhost@127.0.0.1", "127.0.0.1:65536",
    "localhost:", "localhost:abc", "::1", "[::1]:-1", "localhost, 127.0.0.1",
])
async def test_admin_rejects_invalid_host(admin_parts, host: str) -> None:
    admin, _, _ = admin_parts
    async with TestClient(TestServer(admin.app)) as client:
        response = await client.get("/healthz", headers={"Host": host})
        assert response.status == 403
        response = await client.get("/", headers=[("Host", "localhost"), ("Host", host)])
        assert response.status == 403


@pytest.mark.asyncio
async def test_manifest_and_api_through_allowed_hosts(admin_parts) -> None:
    admin, _, _ = admin_parts
    async with TestClient(TestServer(admin.app)) as client:
        for host in ("ADMIN.EXAMPLE.TEST:443", "[2001:0db8::7]:443", "100.64.0.7"):
            headers = {"Host": host}
            response = await client.get("/manifest.json", headers=headers)
            assert response.status == 200
            assert response.content_type == "application/manifest+json"
            assert response.headers["X-Content-Type-Options"] == "nosniff"
            manifest = await response.json()
            assert set(manifest) == {
                "name", "short_name", "lang", "start_url", "scope", "display",
                "theme_color", "background_color", "icons",
            }
            assert manifest["start_url"] == manifest["scope"] == "/"
            assert manifest["display"] == "standalone"
            icon = await client.get(manifest["icons"][0]["src"], headers=headers)
            assert icon.status == 200 and icon.content_type == "image/svg+xml"
            assert (await client.get("/api/status", headers=headers)).status == 401
            assert (await client.get("/api/status", headers={**headers, **AUTH})).status == 200
        assert (await client.get("/manifest.json", headers={"Host": "unknown.test"})).status == 403


@pytest.mark.asyncio
async def test_anonymous_healthz_and_release_id_precedence(admin_parts, tmp_path, monkeypatch) -> None:
    admin, _, _ = admin_parts
    release_file = tmp_path / ".release_id"
    monkeypatch.setattr(admin_server, "_RELEASE_ID_PATH", release_file)
    monkeypatch.delenv("QQ_BRIDGE_RELEASE_ID", raising=False)
    async with TestClient(TestServer(admin.app)) as client:
        response = await client.get("/healthz")
        assert response.status == 200
        assert await response.json() == {"status": "ok", "release_id": "dev"}

        release_file.write_text("file-release\n", encoding="utf-8")
        response = await client.get("/healthz")
        assert await response.json() == {"status": "ok", "release_id": "file-release"}

        monkeypatch.setenv("QQ_BRIDGE_RELEASE_ID", "env-release")
        for host in ("admin.example.test:8080", "localhost", "LOCALHOST:80", "127.0.0.1", "[::1]:8080"):
            response = await client.get("/healthz", headers={"Host": host})
            assert response.status == 200
            assert await response.json() == {"status": "ok", "release_id": "env-release"}
        head = await client.head("/healthz")
        assert head.status == 200
        assert await head.read() == b""
        assert (await client.post("/healthz")).status == 405


@pytest.mark.asyncio
async def test_admin_sticker_reads_require_auth_and_disable_cache(admin_parts) -> None:
    admin, _, store = admin_parts
    image = store.save_upload("happy", "test.png", PNG)
    path = f"/api/stickers/happy/{image['name']}"
    async with TestClient(TestServer(admin.app)) as client:
        for request in (client.get, client.head):
            response = await request(path)
            assert response.status == 401
            assert response.headers["Cache-Control"] == "no-store"
            response = await request(path, headers=AUTH)
            assert response.status == 200
            assert response.headers["Cache-Control"] == "no-store"
        assert await (await client.get(path, headers=AUTH)).read() == PNG
        missing = await client.get("/api/stickers/happy/missing.png", headers=AUTH)
        assert missing.status == 404
        assert missing.headers["Cache-Control"] == "no-store"


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [
    "{", "[]", "null", "{}", '{"chat_key":"private:42"}', '{"account_id":"123"}',
    '{"account_id":"123","chat_key":" "}', '{"account_id":[],"chat_key":"private:42"}',
    '{"account_id":"123:private","chat_key":"42"}',
    '{"scope":"account","account_id":"123","chat_key":"private:42"}',
    '{"scope":"all"}', '{"scope":"all","confirm":1}', '{"scope":"all","confirm":"true"}',
    '{"scope":"all","confirm":true,"account_id":"123"}',
])
async def test_clear_memory_rejects_ambiguous_requests(admin_parts, payload: str) -> None:
    admin, worker, _ = admin_parts
    worker.memory.append_turn("123", "private:42", "hello", "hi")
    worker.memory.append_turn("456", "private:42", "hello", "hi")
    before = worker.memory.summary()
    async with TestClient(TestServer(admin.app)) as client:
        result = await client.post("/api/memory/clear", data=payload, headers=AUTH)
        assert result.status == 400
    assert worker.memory.summary() == before


@pytest.mark.asyncio
async def test_clear_memory_explicit_scopes_and_size_limit(admin_parts) -> None:
    admin, worker, _ = admin_parts
    active = "123456789"
    for account, chat in ((active, "private:42"), (active, "private:43"), ("456", "private:42")):
        worker.memory.append_turn(account, chat, "hello", "hi")
    async with TestClient(TestServer(admin.app)) as client:
        # Cross-account clears are rejected and leave the other account untouched.
        for payload in (
            {"account_id": "456", "chat_key": "private:42"},
            {"account_id": "456", "scope": "account"},
        ):
            response = await client.post("/api/memory/clear", json=payload, headers=AUTH)
            assert response.status == 409
        status = await (await client.get("/api/status", headers=AUTH)).json()
        assert {(r["account_id"], r["chat_key"], r["messages"]) for r in status["memories"]} == {
            (active, "private:42", 2), (active, "private:43", 2),
        }
        response = await client.post(
            "/api/memory/clear", json={"account_id": int(active), "chat_key": "private:42"}, headers=AUTH,
        )
        assert response.status == 200
        assert await response.json() == {"cleared": 2}
        response = await client.post(
            "/api/memory/clear", json={"account_id": active, "scope": "account"}, headers=AUTH,
        )
        assert response.status == 200
        assert await response.json() == {"cleared": 2}
        # "all" only clears the active account; other accounts remain intact.
        worker.memory.append_turn(active, "private:44", "again", "ok")
        response = await client.post(
            "/api/memory/clear", json={"scope": "all", "confirm": True}, headers=AUTH,
        )
        assert response.status == 200
        assert await response.json() == {"cleared": 2}
        remaining = worker.memory.summary()
        assert [(r["account_id"], r["chat_key"]) for r in remaining] == [("456", "private:42")]
        # Without an active account, status hides memories and clears return 409.
        admin._transport.state = replace(admin._transport.session_state, authorized=False)
        status = await (await client.get("/api/status", headers=AUTH)).json()
        assert status["memories"] == []
        for payload in (
            {"account_id": active, "chat_key": "private:42"},
            {"account_id": active, "scope": "account"},
            {"scope": "all", "confirm": True},
        ):
            assert (await client.post("/api/memory/clear", json=payload, headers=AUTH)).status == 409
        assert len(worker.memory.summary()) == 1


@pytest.mark.asyncio
async def test_clear_memory_rejects_oversized_body(admin_parts) -> None:
    admin, _, _ = admin_parts
    async with TestClient(TestServer(admin.app)) as client:
        response = await client.post(
            "/api/memory/clear", data=b" " * (20 * 1024 * 1024 + 1), headers=AUTH,
        )
        assert response.status == 413


def upload_form(files: list[bytes]) -> FormData:
    form = FormData()
    form.add_field("category", "happy")
    for content in files:
        form.add_field("file", content, filename="sticker.png")
    return form


@pytest.mark.asyncio
@pytest.mark.parametrize("file_sizes", [
    [40, 5 * 1024 * 1024 + 1],
    [5 * 1024 * 1024] * 4,
    [40] * 11,
])
async def test_upload_rejects_file_request_and_count_limits(admin_parts, file_sizes: list[int]) -> None:
    admin, _, store = admin_parts

    async def write_in_chunks():
        yield b'--demo\r\nContent-Disposition: form-data; name="category"\r\n\r\nhappy\r\n'
        for size in file_sizes:
            yield b'--demo\r\nContent-Disposition: form-data; name="file"; filename="s.png"\r\n\r\n'
            yield PNG
            for start in range(len(PNG), size, 65536):
                yield bytes(min(65536, size - start))
            yield b"\r\n"
        yield b"--demo--\r\n"

    async with TestClient(TestServer(admin.app)) as client:
        response = await client.post(
            "/api/stickers/upload", data=write_in_chunks(),
            headers={**AUTH, "Content-Type": "multipart/form-data; boundary=demo"},
        )
        assert response.status == 413
        assert response.headers["Cache-Control"] == "no-store"
        await response.read()
    assert store.summary()["total"] == 0


@pytest.mark.asyncio
async def test_timeout_closes_socket_while_client_body_is_unfinished(admin_parts, monkeypatch) -> None:
    admin, _, _ = admin_parts
    monkeypatch.setattr(admin_server, "_UPLOAD_READ_TIMEOUT_SECONDS", 0.1)
    async with TestServer(admin.app) as server:
        reader, writer = await asyncio.open_connection(server.host, server.port)
        try:
            writer.write(
                b"POST /api/stickers/upload HTTP/1.1\r\nHost: localhost\r\n"
                b"Authorization: Bearer secret-token\r\nContent-Length: 1024\r\n"
                b"Content-Type: multipart/form-data; boundary=demo\r\n\r\n--demo\r\n"
            )
            await writer.drain()
            # read() waits for EOF, even after receiving the full response body.
            reply = await asyncio.wait_for(reader.read(), timeout=2)
            assert reply.startswith(b"HTTP/1.1 408 ")
            assert b"connection: close\r\n" in reply.lower()
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.mark.asyncio
async def test_upload_deadline_releases_slots(admin_parts, monkeypatch) -> None:
    admin, _, store = admin_parts
    monkeypatch.setattr(admin_server, "_UPLOAD_READ_TIMEOUT_SECONDS", 0.15)

    async def trickle_body():
        yield b'--demo\r\nContent-Disposition: form-data; name="category"\r\n\r\n'
        while True:
            await asyncio.sleep(0.02)
            yield b"x"

    async with TestClient(TestServer(admin.app)) as client:
        headers = {**AUTH, "Content-Type": "multipart/form-data; boundary=demo"}
        responses = await asyncio.wait_for(asyncio.gather(*(
            client.post("/api/stickers/upload", data=trickle_body(), headers=headers)
            for _ in range(2)
        )), timeout=5)
        for response in responses:
            assert response.status == 408
            assert response.headers["Connection"].lower() == "close"
            await response.read()
        assert store.summary()["total"] == 0
        response = await client.post("/api/stickers/upload", data=upload_form([PNG]), headers=AUTH)
        assert response.status == 200


@pytest.mark.asyncio
async def test_upload_limits_concurrent_requests(admin_parts, monkeypatch) -> None:
    admin, _, _ = admin_parts
    release = asyncio.Event()
    started = asyncio.Event()
    active = 0
    content_type = "multipart/form-data; boundary=demo"
    original_read = admin._read_sticker_upload

    async def record_upload(request):
        nonlocal active
        active += 1
        if active == 2:
            started.set()
        return await original_read(request)

    monkeypatch.setattr(admin, "_read_sticker_upload", record_upload)

    async def slow_form():
        yield b'--demo\r\nContent-Disposition: form-data; name="category"\r\n\r\nhappy\r\n'
        await release.wait()
        yield b'--demo\r\nContent-Disposition: form-data; name="file"; filename="s.png"\r\n\r\n'
        yield PNG + b"\r\n--demo--\r\n"

    async with TestClient(TestServer(admin.app)) as client:
        pending = [asyncio.create_task(client.post(
            "/api/stickers/upload", data=slow_form(), headers={**AUTH, "Content-Type": content_type},
        )) for _ in range(2)]
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            result = await asyncio.wait_for(client.post(
                "/api/stickers/upload", data=upload_form([PNG]), headers=AUTH,
            ), timeout=5)
            assert result.status == 429
        finally:
            release.set()
            completed = await asyncio.wait_for(asyncio.gather(*pending), timeout=5)
        assert [response.status for response in completed] == [200, 200]
        assert (await client.post("/api/stickers/upload", data=upload_form([PNG]), headers=AUTH)).status == 200


@pytest.mark.asyncio
async def test_upload_save_timeout_returns_504_without_holding_slots(admin_parts, monkeypatch) -> None:
    admin, _, _ = admin_parts
    release = threading.Event()

    def slow_save(category, pending_files):
        release.wait(2)
        return None

    async with TestClient(TestServer(admin.app)) as client:
        with monkeypatch.context() as patch:
            patch.setattr(admin_server, "_UPLOAD_SAVE_TIMEOUT_SECONDS", 0.05)
            patch.setattr(admin, "_save_sticker_upload", slow_save)
            try:
                response = await asyncio.wait_for(
                    client.post("/api/stickers/upload", data=upload_form([PNG]), headers=AUTH),
                    timeout=5,
                )
                assert response.status == 504
                assert "超时" in (await response.json())["error"]
                assert not admin._upload_slots.locked()
            finally:
                release.set()
        assert (await client.post(
            "/api/stickers/upload", data=upload_form([PNG]), headers=AUTH,
        )).status == 200


@pytest.mark.asyncio
async def test_slow_save_does_not_hold_upload_read_slots(admin_parts, monkeypatch) -> None:
    admin, _, _ = admin_parts
    release = threading.Event()
    lock = threading.Lock()
    state = {"active": 0}
    both = threading.Event()
    original_save = admin._save_sticker_upload

    def blocking_save(category, pending_files):
        with lock:
            state["active"] += 1
            slot = state["active"]
            if slot == 2:
                both.set()
        if slot <= 2:
            release.wait(5)
        return original_save(category, pending_files)

    monkeypatch.setattr(admin, "_save_sticker_upload", blocking_save)
    async with TestClient(TestServer(admin.app)) as client:
        pending = [
            asyncio.create_task(client.post(
                "/api/stickers/upload", data=upload_form([PNG]), headers=AUTH,
            ))
            for _ in range(2)
        ]
        try:
            assert await asyncio.to_thread(both.wait, 5)
            result = await asyncio.wait_for(client.post(
                "/api/stickers/upload", data=upload_form([PNG]), headers=AUTH,
            ), timeout=5)
            assert result.status == 200
        finally:
            release.set()
            completed = await asyncio.wait_for(asyncio.gather(*pending), timeout=5)
        assert [response.status for response in completed] == [200, 200]


def test_gallery_limits_and_refreshes_after_mutation(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(stickers, "MAX_STICKERS_PER_CATEGORY", 2)
    monkeypatch.setattr(stickers, "MAX_STICKERS_TOTAL", 3)
    store = StickerStore(tmp_path / "stickers")
    assert store.summary()["total"] == 0
    first = store.save_upload("happy", "first.png", PNG)
    store.save_upload("happy", "second.png", PNG)
    assert store.summary()["counts"]["happy"] == 2
    with pytest.raises(ValueError):
        store.save_upload("happy", "third.png", PNG)
    store.save_upload("angry", "third.png", PNG)
    with pytest.raises(ValueError):
        store.save_upload("laugh", "fourth.png", PNG)
    assert store.delete("happy", str(first["name"]))
    store.save_upload("laugh", "fourth.png", PNG)
    assert store.summary()["counts"]["happy"] == 1
    assert store.summary()["counts"]["laugh"] == 1


def test_gallery_reuses_disk_listing_until_a_mutation(tmp_path, monkeypatch) -> None:
    store = StickerStore(tmp_path / "stickers")
    store.summary()
    original_scandir = stickers.os.scandir
    scans = []

    def record_scan(path):
        scans.append(path)
        return original_scandir(path)

    with monkeypatch.context() as patch:
        patch.setattr(stickers.os, "scandir", record_scan)
        assert store.summary()["total"] == 0
        assert scans == []
        store.save_upload("happy", "one.png", PNG)
        assert store.summary()["total"] == 1
        assert scans == [store.root_dir / "happy"]
        assert store.summary()["total"] == 1
        assert len(scans) == 1


def test_legacy_stickers_beyond_the_gallery_view_remain_eligible(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(stickers, "MAX_STICKERS_PER_CATEGORY", 2)
    store = StickerStore(tmp_path / "stickers")
    category = store.root_dir / "happy"
    for name in ("third.png", "first.png", "second.png"):
        (category / name).write_bytes(PNG)
    assert store.summary()["counts"]["happy"] == 2
    assert store.pick("happy", "private:42", random_fn=lambda: 0.99) == category / "third.png"


@pytest.mark.asyncio
async def test_demo_isolates_files_and_generates_per_instance_token(config, monkeypatch, tmp_path) -> None:
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    config.settings_file.write_text("{}", encoding="utf-8")
    config.memory_file.write_text("{}", encoding="utf-8")
    config.tts_emotion_refs_file.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ADMIN_TOKEN", "environment-production-token")
    first = BridgeApplication(config, demo_mode=True)
    second = BridgeApplication(config, demo_mode=True, demo_token=config.admin_token)
    try:
        assert first.config.admin_token not in ("", config.admin_token, "environment-production-token")
        assert len(first.config.admin_token) == 32
        assert first.config.admin_token != second.config.admin_token
        assert second.config.admin_token != config.admin_token
        first_root = first.config.stickers_dir.parent
        assert first_root != second.config.stickers_dir.parent
        for attr in ("outbox_dir", "settings_file", "memory_file", "stickers_dir", "tts_emotion_refs_file"):
            assert getattr(first.config, attr).parent == first_root
            assert getattr(first.config, attr) != getattr(config, attr)
        async with TestClient(TestServer(first._admin.app)) as client:
            assert (await client.get("/api/status", headers=AUTH)).status == 401
            headers = {"Authorization": f"Bearer {first.config.admin_token}"}
            response = await client.post("/api/persona", json={"persona": "demo persona"}, headers=headers)
            assert response.status == 200
        assert config.settings_file.read_text(encoding="utf-8") == "{}"
        assert config.memory_file.read_text(encoding="utf-8") == "{}"
        assert not config.stickers_dir.exists()
        assert not config.outbox_dir.exists()
    finally:
        await first.stop()
        await second.stop()
    assert not first_root.exists()
    assert not second.config.stickers_dir.parent.exists()


@pytest.mark.asyncio
async def test_production_does_not_register_demo_routes(config) -> None:
    app = BridgeApplication(config)
    try:
        async with TestClient(TestServer(app._admin.app)) as client:
            response = await client.post("/api/demo/simulate", headers=AUTH, json={"text": "/ping"})
            assert response.status == 404
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_demo_cli_prints_only_the_temporary_token(config, monkeypatch, capsys) -> None:
    app_started = asyncio.get_running_loop().create_future()

    async def record_start(app: BridgeApplication) -> None:
        app_started.set_result(app)

    monkeypatch.setattr(BridgeConfig, "from_env", classmethod(lambda cls, **kwargs: config))
    monkeypatch.setattr(BridgeApplication, "start", record_start)
    cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / "run.py"))
    run_task = asyncio.create_task(cli["_run"](argparse.Namespace(env=None, demo=True)))
    try:
        app = await asyncio.wait_for(app_started, timeout=5)
        output = capsys.readouterr().out
        assert "Demo 临时会话 Token" in output
        assert app.config.admin_token in output
        assert config.admin_token not in output
    finally:
        run_task.cancel()
        await run_task


@pytest.mark.asyncio
async def test_json_routes_require_an_object(config, admin_parts) -> None:
    admin, worker, store = admin_parts

    async def simulate(text: str, sender: str) -> dict[str, Any]:
        pytest.fail("An invalid JSON body reached the demo callback")

    demo = AdminServer(config, admin._settings, DummyTransport(), worker, sticker_store=store, demo_simulate=simulate)
    async with TestClient(TestServer(demo.app)) as client:
        for route in ("mode", "persona", "memory/clear", "stickers/settings", "demo/simulate"):
            for body in ("[]", '"str"', "123", "null"):
                response = await client.post(
                    f"/api/{route}", data=body, headers={**AUTH, "Content-Type": "application/json"},
                )
                assert response.status == 400, (route, body)
                assert "JSON 对象" in (await response.json())["error"]


@pytest.mark.asyncio
async def test_demo_simulate_validates_field_types_and_body_size(config, admin_parts) -> None:
    admin, worker, store = admin_parts
    received: list[tuple[str, str]] = []

    async def simulate(text: str, sender: str) -> dict[str, Any]:
        received.append((text, sender))
        return {"accepted": True, "text": text, "sender_id": sender}

    demo = AdminServer(
        config, admin._settings, DummyTransport(), worker, sticker_store=store, demo_simulate=simulate,
    )
    async with TestClient(TestServer(demo.app)) as client:
        for body in (
            {}, {"text": None}, {"text": "   "},
            {"text": {"a": 1}}, {"text": ["/ping"]}, {"text": 123}, {"text": True},
            {"text": "/ping", "sender_id": {"qq": 1}}, {"text": "/ping", "sender_id": 20002},
        ):
            response = await client.post("/api/demo/simulate", json=body, headers=AUTH)
            assert response.status == 400, body
        assert not received
        response = await client.post(
            "/api/demo/simulate", json={"text": "/ping", "padding": "x" * 4096}, headers=AUTH,
        )
        assert response.status == 413
        assert not received
        response = await client.post(
            "/api/demo/simulate", json={"text": "  /ping  ", "sender_id": " 20002 "}, headers=AUTH,
        )
        assert response.status == 200
        assert await response.json() == {"accepted": True, "text": "/ping", "sender_id": "20002"}
        assert received == [("/ping", "20002")]


@pytest.mark.asyncio
async def test_sticker_settings_reject_non_boolean_enabled(admin_parts) -> None:
    admin, _, _ = admin_parts
    async with TestClient(TestServer(admin.app)) as client:
        for enabled in ("false", 0, None, [], {}):
            response = await client.post("/api/stickers/settings", json={"enabled": enabled}, headers=AUTH)
            assert response.status == 400, enabled
        response = await client.post("/api/stickers/settings", json={"enabled": False}, headers=AUTH)
        assert response.status == 200
        assert (await response.json())["sticker_enabled"] is False


@pytest.mark.asyncio
async def test_tokens_with_non_ascii_or_invalid_utf8(admin_parts, monkeypatch) -> None:
    admin, _, _ = admin_parts
    monkeypatch.setattr(admin, "_config", replace(admin._config, admin_token="管理密钥"))
    async with TestClient(TestServer(admin.app)) as client:
        response = await client.get("/api/status", headers={"Authorization": "Bearer 管理密钥"})
        assert response.status == 200
        response = await client.get("/api/status", headers={"X-Admin-Token": "错误密钥"})
        assert response.status == 401

        reader, writer = await asyncio.open_connection(client.host, client.port)
        try:
            request = b"GET /api/status HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer \xff\r\n\r\n"
            writer.write(request)
            await writer.drain()
            assert b" 401 " in await asyncio.wait_for(reader.readline(), timeout=5)
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [OSError, ValueError])
async def test_internal_failures_return_a_correlatable_redacted_error(
    admin_parts, monkeypatch, caplog, error_type,
) -> None:
    admin, worker, _ = admin_parts
    detail = "internal path /private/settings.json"

    def fail(*args, **kwargs):
        raise error_type(detail)

    monkeypatch.setattr(admin._settings, "_write_atomic", fail)
    monkeypatch.setattr(worker.memory, "summary", fail)
    async with TestClient(TestServer(admin.app)) as client:
        responses = [
            await client.post("/api/mode", json={"account_id": "123456789", "mode": "voice"}, headers=AUTH),
            await client.post("/api/persona", json={"persona": "new persona"}, headers=AUTH),
            await client.post("/api/stickers/settings", json={"enabled": False}, headers=AUTH),
            await client.get("/api/status", headers=AUTH),
        ]
        ids = set()
        for response in responses:
            assert response.status == 500
            assert detail not in await response.text()
            body = await response.json()
            assert body["code"] == "internal_error"
            assert body["error"]
            assert body["request_id"] in caplog.text
            ids.add(body["request_id"])
        assert len(ids) == len(responses)
        assert detail not in caplog.text
        assert f"stage=handler status=500 error={error_type.__name__}" in caplog.text
        assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.asyncio
async def test_auth_failure_limit_uses_peer_and_allows_valid_login(admin_parts, monkeypatch):
    from types import SimpleNamespace

    admin, _, _ = admin_parts
    now = [100.0]
    monkeypatch.setattr(admin_server, "monotonic", lambda: now[0])
    monkeypatch.setattr(admin_server, "_AUTH_FAILURE_LIMIT", 2)
    monkeypatch.setattr(admin_server, "_MAX_AUTH_FAILURE_SOURCES", 2)
    async with TestClient(TestServer(admin.app)) as client:
        assert (await client.get("/api/status", headers=AUTH)).status == 200
        for address in ("192.0.2.1", "192.0.2.2"):
            response = await client.get("/api/status", headers={"X-Forwarded-For": address})
            assert response.status == 401
        response = await client.get("/api/status", headers={"X-Forwarded-For": "192.0.2.3"})
        assert response.status == 429
        assert int(response.headers["Retry-After"]) > 0
        assert (await client.get("/api/status", headers=AUTH)).status == 429
        other = SimpleNamespace(remote="192.0.2.9", headers=AUTH)
        assert admin._check_auth(other) is None
        assert admin._check_auth(SimpleNamespace(remote=other.remote, headers={})).status == 401
        assert admin._check_auth(SimpleNamespace(remote="192.0.2.10", headers={})).status == 429
        assert len(admin._auth_failures) == 2
        now[0] += admin_server._AUTH_FAILURE_WINDOW
        assert (await client.get("/api/status", headers=AUTH)).status == 200
        assert (await client.get("/api/status")).status == 401
        assert len(admin._auth_failures) == 1


@pytest.mark.parametrize("asset", ["admin.html", *(name for _, name in admin_server._ADMIN_ASSET_FILES.values())])
def test_missing_admin_asset_fails_at_initialization(config, monkeypatch, asset) -> None:
    real_read_text = Path.read_text

    def read_text(path: Path, *args, **kwargs) -> str:
        if path.name == asset:
            raise FileNotFoundError(path)
        return real_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    spec = importlib.util.spec_from_file_location("qq_voice_bridge._admin_import_test", admin_server.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if asset != "admin.html":
        assert module.ADMIN_HTML == ADMIN_HTML
    with pytest.raises(RuntimeError, match=rf"(?i)admin.*{re.escape(asset)}"):
        module.AdminServer(config, AccountSettingsStore(config.settings_file), DummyTransport(), None)

@pytest.mark.asyncio
async def test_diagnostic_auth_validation_and_cooldown(admin_parts):
    server, _, _ = admin_parts
    async with TestClient(TestServer(server.app)) as client:
        path = "/api/diagnostics"
        assert (await client.post(path)).status == 401
        assert (await client.post(path, headers={**AUTH, "Host": "foreign.test"})).status == 403
        assert (await client.post(path, headers=AUTH, json={"include_llm": "no"})).status == 400
        response = await client.post(path, headers=AUTH, json={"include_tts": False})
        assert response.status == 200
        result = await response.json()
        assert result["onebot"]["authorized"]
        dirs = result["storage"]["directories"]
        assert dirs["settings"] == {"status": "ok", "readable": True, "writable": True}
        assert dirs["outbox"] == {"status": "error", "readable": False, "writable": False}
        assert result["storage"]["status"] == "error"
        assert result["tts"]["status"] == "skipped"
        assert result["primary"]["status"] == result["fallback"]["status"] == "unconfigured"
        assert (await client.post(path, headers=AUTH)).status == 429
        status = await (await client.get("/api/status", headers=AUTH)).json()
        assert status["health_stats"]["replies"] == 0


@pytest.mark.asyncio
async def test_independent_model_and_tts_diagnostics(config, monkeypatch):
    from qq_voice_bridge import _diagnostics as diagnostics
    import httpx

    config = replace(config, deepseek_api_key="private-token", llm_provider="deepseek",
                     llm_model="main", llm_fallback_model="backup", tts_url="http://localhost:9880/tts?q=abc")
    models = []
    async def generate(client, *args, **kwargs):
        models.append(client._config.llm_model)
        assert client._config.llm_fallback_model == ""
        if client._config.llm_model == "main":
            raise RuntimeError("private-token secret session conversation")
        return "private reply"

    async def head(client, url):
        assert url == "http://localhost:9880/"
        return httpx.Response(405)

    monkeypatch.setattr(diagnostics.CloudLLMClient, "_dispatch_with_model", generate)
    monkeypatch.setattr(httpx.AsyncClient, "head", head)
    monkeypatch.setattr(diagnostics.GPTSoVITSClient, "available_emotions", lambda self: ["normal"])
    result = await diagnostics.run_diagnostics(config, {}, include_llm=True, include_tts=True)
    assert set(models) == {"main", "backup"}
    assert result["primary"]["status"] == "error"
    assert result["fallback"]["status"] == result["tts"]["status"] == "ok"
    assert result["tts"]["available_emotions"] == 1
    assert result["tts"]["status_code"] == 405
    assert "private" not in str(result)
    models.clear()
    result = await diagnostics.run_diagnostics(config, {}, include_llm=False, include_tts=False)
    assert not models
    assert all(result[key]["status"] == "skipped" for key in ("primary", "fallback", "tts"))
    result = await diagnostics.run_diagnostics(config, {}, include_llm=True, include_tts=True, demo_mode=True)
    assert not models
    assert all(result[key] == {"status": "skipped", "reason": "demo_mode"} for key in ("primary", "fallback", "tts"))


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [True, False])
async def test_tts_diagnostic_failure(config, monkeypatch, timeout):
    import httpx
    from qq_voice_bridge import _diagnostics as diagnostics

    async def head(client, url):
        if timeout:
            await asyncio.sleep(1)
        raise httpx.ConnectError("private endpoint secret")

    monkeypatch.setattr(httpx.AsyncClient, "head", head)
    result = await diagnostics._tts(replace(config, tts_timeout_sec=0.05 if timeout else 10), True)
    assert result["status"] == "error"
    assert result["available_emotions"] == 0
    assert "private" not in result["error"]
    assert result["latency_ms"] >= 0


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 401, 403, 404, 502])
async def test_tts_probe_uses_runtime_proxy_policy_and_classifies_http(config, monkeypatch, status):
    import httpx
    from qq_voice_bridge import _diagnostics as diagnostics

    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:8080")

    async def head(client, url):
        assert not client.trust_env
        assert url == "http://127.0.0.2:9880/"
        return httpx.Response(status, text="private response")

    monkeypatch.setattr(httpx.AsyncClient, "head", head)
    result = await diagnostics._tts(replace(config, tts_url="http://127.0.0.2:9880/tts?token=secret"), True)
    assert result["status"] == ("ok" if status == 200 else "error")
    assert result["http_status"] == status
    assert "secret" not in str(result) and "private" not in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["http://localhost/healthz", "http://foreign.test/healthz", "//foreign.test/healthz"])
async def test_admin_rejects_absolute_and_authority_targets(admin_parts, target):
    admin, _, _ = admin_parts
    async with TestServer(admin.app) as server:
        reader, writer = await asyncio.open_connection(server.host, server.port)
        try:
            writer.write(f"GET {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode())
            await writer.drain()
            assert (await asyncio.wait_for(reader.readline(), 2)).startswith(b"HTTP/1.1 403 ")
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("headers, body, status", [
    (b"Content-Length: 25\r\n", b"{", 408),
    (b"Content-Length: 10000\r\n", b"", 413),
    (b"Transfer-Encoding: chunked\r\n", b"2000\r\n" + b"x" * 8192 + b"\r\n", 413),
], ids=["timeout", "content-length", "chunked"])
async def test_diagnostics_bounds_unfinished_request_body(admin_parts, monkeypatch, headers, body, status):
    admin, _, _ = admin_parts
    monkeypatch.setattr(admin_server, "_DIAGNOSTICS_READ_TIMEOUT_SECONDS", 0.05, raising=False)
    async with TestServer(admin.app) as server:
        reader, writer = await asyncio.open_connection(server.host, server.port)
        try:
            writer.write(b"POST /api/diagnostics HTTP/1.1\r\nHost: localhost\r\n"
                         b"Authorization: Bearer secret-token\r\n" + headers + b"\r\n" + body)
            await writer.drain()
            reply = await asyncio.wait_for(reader.read(), 2)
            assert reply.startswith(f"HTTP/1.1 {status} ".encode())
            assert b"connection: close\r\n" in reply.lower()
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.mark.asyncio
async def test_diagnostic_local_checks_do_not_stack_after_timeout(config, monkeypatch):
    import httpx
    from qq_voice_bridge import _diagnostics as diagnostics

    release = threading.Event()
    attempts = []

    def slow_check(name, result):
        attempts.append(name)
        release.wait(5)
        return result

    async def head(url):
        return httpx.Response(200)

    async def fake_client(_self):
        return SimpleNamespace(head=head)

    monkeypatch.setattr(diagnostics.GPTSoVITSClient, "_client", fake_client)
    monkeypatch.setattr(diagnostics, "_STORAGE_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(diagnostics, "_storage", lambda _: slow_check("storage", {}))
    monkeypatch.setattr(diagnostics.GPTSoVITSClient, "available_emotions",
                        lambda _: slow_check("emotions", ["normal"]))
    config = replace(config, tts_timeout_sec=0.1)

    async def probe():
        return await diagnostics.run_diagnostics(config, {}, include_llm=False, include_tts=True)

    try:
        first = await probe()
        assert first["storage"]["status"] == "error"
        assert first["tts"]["available_emotions"] is None
        second = await probe()
        assert second["storage"]["status"] == "skipped"
        assert second["tts"]["available_emotions"] is None
        assert sorted(attempts) == ["emotions", "storage"]
    finally:
        release.set()
        await asyncio.gather(*diagnostics._local_checks.values())
    third = await probe()
    assert third["storage"]["status"] == "ok"
    assert third["tts"]["available_emotions"] == 1


def test_admin_script_authentication_lifecycle():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the admin script behavior test")
    subprocess.run([node, str(Path(__file__).with_name("test_admin_js.cjs"))], check=True, timeout=10)


@pytest.mark.parametrize(("method", "route"), [
    ("POST", "/api/tts/preview"), ("POST", "/api/tts/tuning"),
    ("GET", "/api/memory/session"), ("POST", "/api/memory/delete-item"),
    ("POST", "/api/persona-presets"),
])
async def test_editor_routes_require_token_and_trusted_host(admin_parts, method, route) -> None:
    admin, _, _ = admin_parts
    async with TestClient(TestServer(admin.app)) as client:
        assert (await client.request(method, route)).status == 401
        headers = {**AUTH, "Host": "evil.test"}
        assert (await client.request(method, route, headers=headers)).status == 403


async def test_preview_unset_uses_defaults_without_persisting_or_writing_files(config):
    import json
    import httpx
    from conftest import pcm_wav
    from qq_voice_bridge.tts_client import GPTSoVITSClient

    config = replace(config, tts_top_k=6, tts_ref_audio="ref.wav", tts_ref_text="ref")
    settings = AccountSettingsStore(config.settings_file)
    saved = {"top_k": 10, "speed_factor": 1.3, "temperature": 1.2}
    settings.set_tts_tuning(saved)
    payloads = []
    audio = pcm_wav(100, -3000, 100)

    def respond(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, content=audio)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        tts = GPTSoVITSClient(config, http, settings=settings)
        transport = DummyTransport()
        worker = BridgeWorker(config, settings, DummyLLM(), tts, transport)
        admin = AdminServer(config, settings, transport, worker, tts_client=tts)
        async with TestClient(TestServer(admin.app)) as client:
            route = "/api/tts/preview"
            body = {"text": "hi", "tuning": {"top_p": 0.7}}
            for bad in ("top_k", [1], ["ref_audio"], ["top_p"], ["top_k", "top_k"]):
                assert (await client.post(route, headers=AUTH, json={**body, "unset": bad})).status == 400
            body["unset"] = ["top_k", "speed_factor"]
            response = await client.post(route, headers=AUTH, json=body)
            assert response.status == 200 and await response.read() == pcm_wav(100, -450, 100)
            assert not config.outbox_dir.exists()
            assert settings.get_tts_tuning() == saved
            settings.set_tts_tuning({"temperature": 1.2, "top_p": 0.7})
            tts.cleanup_file(await tts.synthesize("hi"))
            assert payloads[0] == payloads[1]


async def test_preview_redacts_unexpected_provider_errors(admin_parts, caplog):
    admin, _, _ = admin_parts
    admin._tts = SimpleNamespace(synthesize=AsyncMock(side_effect=RuntimeError("private-provider-body")))
    async with TestClient(TestServer(admin.app)) as client:
        response = await client.post("/api/tts/preview", headers=AUTH, json={"text": "hi"})
        assert response.status == 503
        assert "private-provider-body" not in await response.text() + caplog.text


async def test_preview_validation_single_flight_cooldown_and_cleanup(config, monkeypatch) -> None:
    config = replace(config, tts_top_k=8)
    settings = AccountSettingsStore(config.settings_file)
    transport = DummyTransport()
    started, release = asyncio.Event(), asyncio.Event()
    wav = config.outbox_dir / "preview.wav"
    audio = b"RIFF" + bytes(4) + b"WAVE" + bytes(40)
    cleaned = []
    calls = []
    now = 100.0
    monkeypatch.setattr(admin_server, "monotonic", lambda: now)

    async def synthesize(text, **kwargs):
        calls.append((text, kwargs))
        started.set()
        await release.wait()
        wav.parent.mkdir(exist_ok=True)
        wav.write_bytes(audio)
        return wav

    def cleanup(path):
        cleaned.append(path)
        path.unlink()

    tts = SimpleNamespace(synthesize=synthesize, cleanup_file=cleanup, available_emotions=lambda: ["soft"])
    worker = BridgeWorker(config, settings, DummyLLM(), tts, transport)
    admin = AdminServer(config, settings, transport, worker, tts_client=tts)
    preview, tuning = "/api/tts/preview", "/api/tts/tuning"
    async with TestClient(TestServer(admin.app)) as client:
        for invalid in ({"text": ""}, {"text": " "}, {"text": 1}, {"text": "文" * 81},
                        {"text": "文", "tuning": {"speed_factor": True}}, {"text": "文", "emotion": []}):
            assert (await client.post(preview, headers=AUTH, json=invalid)).status == 400
        assert not calls
        assert (await client.post(tuning, headers=AUTH, json={"top_k": True})).status == 400
        assert (await client.post(tuning, headers=AUTH, json={"top_k": 101})).status == 400
        oversized = {"text": "hi", "tuning": {"top_k": 101}}
        assert (await client.post(preview, headers=AUTH, json=oversized)).status == 400
        assert (await client.post(tuning, headers=AUTH, json={"tuning": {"top_k": 5}})).status == 200
        status = await (await client.get("/api/status", headers=AUTH)).json()
        assert status["tts_emotions"] == ["soft"]
        assert status["tts_tuning_defaults"]["top_k"] == 8
        assert status["tts_tuning"] == {"top_k": 5}
        payload = {"text": "文" * 80, "emotion": "soft", "text_lang": "zh", "tuning": {"top_p": 0.7}}
        pending = asyncio.create_task(client.post(preview, headers=AUTH, json=payload))
        await asyncio.wait_for(started.wait(), 2)
        now += 4
        assert (await client.post(preview, headers=AUTH, json=payload)).status == 429
        release.set()
        response = await pending
        assert response.content_type == "audio/wav" and response.headers["Cache-Control"] == "no-store"
        assert await response.read() == audio
        assert cleaned == [wav] and not wav.exists()
        assert calls == [(payload["text"], {"emotion": "soft", "text_lang": "zh", "tuning": {"top_p": 0.7}})]
        assert settings.get_tts_tuning() == {"top_k": 5}
        assert (await client.post(preview, headers=AUTH, json=payload)).status == 200
        assert (await client.post(preview, headers=AUTH, json=payload)).status == 429
        now += 3
        with monkeypatch.context() as patch:
            original_open = Path.open

            def fail_read(path, mode="r", *args, **kwargs):
                if path == wav and mode == "rb":
                    raise OSError("cannot read")
                return original_open(path, mode, *args, **kwargs)

            patch.setattr(Path, "open", fail_read)
            assert (await client.post(preview, headers=AUTH, json=payload)).status == 503
        assert cleaned == [wav] * 3 and not wav.exists()
        assert (await client.post(tuning, headers=AUTH, json={"reset": True})).status == 200
        assert AccountSettingsStore(config.settings_file).get_tts_tuning() == {}

    demo = AdminServer(config, settings, transport, worker, tts_client=tts, demo_simulate=AsyncMock())
    async with TestClient(TestServer(demo.app)) as client:
        assert (await client.post(preview, headers=AUTH, json=payload)).status == 503
    assert len(calls) == 3


@pytest.mark.parametrize("route", ["tts/tuning", "tts/preview", "persona-presets", "memory/delete-item", "mode", "group-digest/trigger"])
async def test_json_timeout_closes_unfinished_request(admin_parts, monkeypatch, route):
    admin, _, _ = admin_parts
    admin._tts = DummyTTS()
    monkeypatch.setattr(admin_server, "_JSON_READ_TIMEOUT_SECONDS", 0.05, raising=False)
    async with TestServer(admin.app) as server:
        reader, writer = await asyncio.open_connection(server.host, server.port)
        try:
            writer.write(f"POST /api/{route} HTTP/1.1\r\nHost: localhost\r\n".encode()
                         + b"Authorization: Bearer secret-token\r\nContent-Length: 20\r\n\r\n{")
            await writer.drain()
            reply = await asyncio.wait_for(reader.read(), 2)
            assert reply.startswith(b"HTTP/1.1 408 ")
            assert b"connection: close\r\n" in reply.lower()
        finally:
            writer.close()
            await writer.wait_closed()


async def test_memory_session_and_delete_are_scoped_to_active_account(admin_parts) -> None:
    admin, worker, _ = admin_parts
    chat = "private:42"
    worker.memory.append_turn("123456789", chat, "hello", "hi")
    worker.memory.append_turn("other", chat, "secret", "private")
    route = "/api/memory/session"
    delete = "/api/memory/delete-item"
    async with TestClient(TestServer(admin.app)) as client:
        params = {"chat_key": chat}
        spoof = {**params, "account_id": "other"}
        assert (await client.get(route, params=spoof, headers=AUTH)).status == 400
        result = await (await client.get(route, params=params, headers=AUTH)).json()
        assert result["account_id"] == "123456789"
        assert [m["content"] for m in result["messages"]] == ["hello", "hi"]
        assert set(result["messages"][0]) == {"role", "content", "timestamp", "index"}
        item = {**params, "index": 0, "revision": result["revision"]}
        for bad in ({**item, **spoof}, {**item, "index": True}, {**item, "index": -1},
                    {**params, "index": 0}, *({**item, "revision": v} for v in (None, True, 1, [], "", " \t"))):
            assert (await client.post(delete, json=bad, headers=AUTH)).status == 400
        admin._transport.state = replace(admin._transport.session_state, account_id="other")
        assert (await client.post(delete, json=item, headers=AUTH)).status == 409
        admin._transport.state = replace(admin._transport.session_state, account_id="123456789")
        replies = await asyncio.gather(*(client.post(delete, json=item, headers=AUTH) for _ in range(2)))
        assert sorted(reply.status for reply in replies) == [200, 409]
        assert [m.content for m in worker.memory.get_history("123456789", chat)] == ["hi"]
        assert len(worker.memory.get_history("other", chat)) == 2
        admin._transport.state = replace(admin._transport.session_state, authorized=False)
        assert (await client.get(route, params=params, headers=AUTH)).status == 409
        assert (await client.post(delete, json=item, headers=AUTH)).status == 409


async def test_memory_delete_rejects_index_shift_after_ttl(admin_parts, monkeypatch):
    admin, worker, _ = admin_parts
    now = 1000
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    chat = ("123456789", "private:42")
    worker.memory.append_turn(*chat, "old", "first")
    now += 10
    worker.memory.append_turn(*chat, "new", "second")
    params = {"chat_key": chat[1]}
    async with TestClient(TestServer(admin.app)) as client:
        snapshot = await (await client.get("/api/memory/session", params=params, headers=AUTH)).json()
        now += worker.memory._ttl_sec - 5
        item = {**params, "index": 0, "revision": snapshot["revision"]}
        assert (await client.post("/api/memory/delete-item", json=item, headers=AUTH)).status == 409
        assert [m.content for m in worker.memory.get_history(*chat)] == ["new", "second"]


async def test_persona_presets_crud(admin_parts) -> None:
    admin, _, _ = admin_parts
    route = "/api/persona-presets"
    async with TestClient(TestServer(admin.app)) as client:
        for text in ("first", "updated"):
            body = {"action": "save", "name": "friend", "persona": text}
            response = await client.post(route, headers=AUTH, json=body)
            assert (await response.json())["persona_presets"] == {"friend": text}
        apply = {"action": "apply", "name": "friend"}
        assert (await client.post(route, headers=AUTH, json=apply)).status == 200
        status = await (await client.get("/api/status", headers=AUTH)).json()
        assert status["persona"] == status["persona_presets"]["friend"] == "updated"
        delete = {"action": "delete", "name": "friend"}
        response = await client.post(route, headers=AUTH, json=delete)
        assert (await response.json())["persona_presets"] == {}
        assert (await client.post(route, headers=AUTH, json=apply)).status == 400


@pytest.mark.asyncio
async def test_digest_trigger_expected_target_guard(config) -> None:
    cfg = replace(
        config,
        allowed_group_ids=frozenset({"88"}),
        allowed_private_qq=frozenset({"20001", "20002"}),
    )
    settings = AccountSettingsStore(cfg.settings_file, allowed_private_qq=cfg.allowed_private_qq)
    transport = DummyTransport()
    worker = BridgeWorker(cfg, settings, DummyLLM(), DummyTTS(), transport)
    admin = AdminServer(cfg, settings, transport, worker)
    route = "/api/group-digest/trigger"
    async with TestClient(TestServer(admin.app)) as client:
        assert (await client.post("/api/group-policy", json={
            "group_id": "88", "policy": {"digest_target": "private", "digest_private_qq": "20002"},
        }, headers=AUTH)).status == 200
        for invalid in (
            {"group_id": "88", "expected_target": 123},
            {"group_id": "88", "expected_target": "private:"},
            {"group_id": "88", "expected_target": "private:abc"},
            {"group_id": "88", "expected_target": "private:20002", "extra": True},
        ):
            assert (await client.post(route, json=invalid, headers=AUTH)).status == 400
        for expected in ("group", "private:20001"):
            response = await client.post(
                route, json={"group_id": "88", "expected_target": expected}, headers=AUTH,
            )
            assert response.status == 409
            assert await response.json() == {"error": "该群日报投递目标已变更，请刷新后重新确认。"}
        assert not worker.pending_count
        # Backward-compatible payload without expected_target still succeeds.
        response = await client.post(route, json={"group_id": "88"}, headers=AUTH)
        assert response.status == 200
        assert worker._queue[0].target_id == "20002"
        # Matching expected_target also succeeds once the trial state is cleared.
        worker._queue.clear()
        worker.daily_digest._manual_next.clear()
        worker.daily_digest._status.clear()
        response = await client.post(
            route, json={"group_id": "88", "expected_target": "private:20002"}, headers=AUTH,
        )
        assert response.status == 200
        assert worker._queue[0].target_id == "20002"
        # Changing the policy target flips the effective target and triggers 409.
        assert (await client.post("/api/group-policy", json={
            "group_id": "88", "policy": {"digest_target": "group"},
        }, headers=AUTH)).status == 200
        worker._queue.clear()
        worker.daily_digest._manual_next.clear()
        worker.daily_digest._status.clear()
        response = await client.post(
            route, json={"group_id": "88", "expected_target": "private:20002"}, headers=AUTH,
        )
        assert response.status == 409
        response = await client.post(
            route, json={"group_id": "88", "expected_target": "group"}, headers=AUTH,
        )
        assert response.status == 200


@pytest.mark.asyncio
async def test_admin_rejects_overflow_and_bool_probabilities(admin_parts) -> None:
    admin, _, _ = admin_parts
    huge = 10**400
    async with TestClient(TestServer(admin.app)) as client:
        for value in (True, False, huge):
            assert (await client.post("/api/mode", json={
                "account_id": "123456789", "mode": "text", "occasional_voice_prob": value,
            }, headers=AUTH)).status == 400
            assert (await client.post("/api/stickers/settings", json={
                "enabled": True, "prob": value,
            }, headers=AUTH)).status == 400
        response = await client.post(
            "/api/media-tools", json={"image_gen_user_cooldown_sec": huge}, headers=AUTH,
        )
        assert response.status == 400
        assert admin._settings.get_media_tools(admin._config)["image_gen_enabled"] is False


@pytest.mark.asyncio
async def test_config_write_routes_enforce_json_size_limits(admin_parts) -> None:
    admin, _, _ = admin_parts
    headers = {**AUTH, "Content-Type": "application/json"}
    async with TestClient(TestServer(admin.app)) as client:
        for route in ("/api/mode", "/api/group-policy", "/api/memory/clear", "/api/stickers/settings"):
            response = await client.post(route, data=b" " * (64 * 1024 + 1), headers=headers)
            assert response.status == 413, route
        response = await client.post("/api/persona", data=b" " * (32 * 1024 + 1), headers=headers)
        assert response.status == 413
