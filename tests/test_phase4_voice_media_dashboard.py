from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker

API = "/api/voice-media/"
AUTH = {"Authorization": "Bearer synthetic-dashboard-token"}
PRIVATE = "/internal/reference.wav"
pytestmark = pytest.mark.asyncio


@pytest.fixture
def dashboard(tmp_path):
    config = replace(_cfg(tmp_path), admin_token="synthetic-dashboard-token", stickers_dir=tmp_path / "stickers")
    settings = AccountSettingsStore(config.settings_file)
    transport = FakeTransport()
    worker = BridgeWorker(config, settings, FakeLLM(), FakeTTS(config.outbox_dir), transport)
    temp = Mock()
    temp.snapshot.return_value = {"file_count": 3, "path": PRIVATE, "last_cleanup_at": PRIVATE}
    temp.cleanup.return_value = 2
    tts = Mock(temp_manager=temp, check_health=AsyncMock(return_value=True), warmup=AsyncMock(return_value=False))
    tts.metrics_snapshot.return_value = {
        "status": "ready", "service_status": PRIVATE, "total": 5, "queued": PRIVATE,
        "failure_reasons": {"timeout": 1, PRIVATE: 2}, "reference": PRIVATE,
    }
    return AdminServer(config, settings, transport, worker, tts_client=tts), tts, temp


async def test_status_and_asset(dashboard):
    admin, _, _ = dashboard
    async with TestClient(TestServer(admin.app)) as client:
        asset = await client.get("/assets/admin-voice.js")
        assert asset.status == 200 and "refreshVoiceMediaStatus" in await asset.text()
        response = await client.get(API + "status", headers=AUTH)
        assert response.status == 200
        body = await response.json()
        assert set(body) == {"tts", "temp_files", "voice_policy", "temp_policy"}
        assert body["tts"]["service_status"] == "ready"
        assert body["tts"]["failure_reasons"] == {"timeout": 1}
        assert body["temp_files"]["file_count"] == 3
        assert PRIVATE not in str(body)


async def test_policy_validation_and_persistence(dashboard):
    admin, _, _ = dashboard
    async with TestClient(TestServer(admin.app)) as client:
        url = API + "policy"
        patch = {"voice_policy": {"max_queue": 7, "private": {"max_chars": 81}},
                 "temp_policy": {"max_bytes": 3145729}}
        response = await client.post(url, headers=AUTH, json=patch)
        assert response.status == 200
        body = await response.json()
        assert body["voice_policy"]["private"]["max_chars"] == 81
        assert body["temp_policy"]["max_bytes"] == 3145729
        for invalid in (
            {}, [], {"other": 1}, {"voice_policy": None}, {"voice_policy": {"max_queue": True}},
            {"voice_policy": {"timeout_sec": float("nan")}}, {"voice_policy": {"group": {"unknown": 1}}},
            {"voice_policy": {"max_queue": 1}, "temp_policy": {"ttl_sec": False}},
            {"temp_policy": {"max_bytes": -1}},
        ):
            assert (await client.post(url, headers=AUTH, json=invalid)).status == 400
        assert (await client.post(url, headers=AUTH, data=b"")).status == 400
        assert (await client.post(url, headers=AUTH, data=b"x" * 4097)).status == 413
        persisted = AccountSettingsStore(admin._config.settings_file)
        assert persisted.get_voice_policy()["max_queue"] == 7
        assert persisted.get_temp_policy()["max_bytes"] == 3145729


async def test_actions_and_demo(dashboard):
    admin, tts, temp = dashboard
    async with TestClient(TestServer(admin.app)) as client:
        url = API + "actions"
        for invalid in ({}, {"action": []}, {"action": "unknown"}, {"action": "warmup", "extra": True}):
            assert (await client.post(url, headers=AUTH, json=invalid)).status == 400
        for index, action in enumerate(("reset_circuit", "check_health", "warmup", "cleanup_temp")):
            temp.snapshot.return_value["file_count"] = index
            response = await client.post(url, headers=AUTH, json={"action": action})
            assert response.status == 200
            body = await response.json()
            assert body["action"] == action and body["detail"]
            assert body["ok"] is (action != "warmup")
            assert body["status"]["temp_files"]["file_count"] == index
            assert PRIVATE not in str(body)
        assert body["removed"] == 2
        temp.cleanup.assert_called_once_with()
        temp.cleanup.side_effect = OSError(PRIVATE)
        failed = await client.post(url, headers=AUTH, json={"action": "cleanup_temp"})
        assert failed.status == 503 and PRIVATE not in await failed.text()
        admin._demo_simulate = AsyncMock()
        for action in ("warmup", "check_health"):
            assert (await client.post(url, headers=AUTH, json={"action": action})).status == 503
        tts.reset_circuit.assert_called_once_with()
        tts.check_health.assert_awaited_once_with()
        tts.warmup.assert_awaited_once_with(force=True)


async def test_missing_services_and_access(dashboard):
    admin, _, _ = dashboard
    admin._tts = admin._temp_media = None
    async with TestClient(TestServer(admin.app)) as client:
        for route in ("status", "actions", "policy"):
            request = client.get if route == "status" else client.post
            assert (await request(API + route)).status == 401
            assert (await request(API + route, headers={**AUTH, "Host": "invalid.example"})).status == 403
        body = await (await client.get(API + "status", headers=AUTH)).json()
        assert body["tts"]["service_status"] == "unavailable"
        assert body["temp_files"]["total_bytes"] == 0
        for action in ("reset_circuit", "warmup", "check_health", "cleanup_temp"):
            assert (await client.post(API + "actions", headers=AUTH, json={"action": action})).status == 503
