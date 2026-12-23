from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from aiohttp.test_utils import TestClient, TestServer
import pytest

from qq_voice_bridge import _admin_settings
from qq_voice_bridge._proactive import ProactiveEngine, ProactiveRequest
from qq_voice_bridge._scheduler import ScheduledTaskStore, TaskScope
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.models import SessionState
from qq_voice_bridge.settings import AccountSettingsStore


AUTH = {"Authorization": "Bearer synthetic-admin-secret"}
TASKS = "/api/scheduler/tasks"
PRIVATE = "20001"
GROUP = "30001"
SECRET_TEXT = "synthetic-private-task-content"


@pytest.fixture
def dashboard(tmp_path):
    config = BridgeConfig(
        admin_token="synthetic-admin-secret", onebot_token="synthetic-onebot-secret",
        openai_api_key="synthetic-model-secret", outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "settings.json", memory_file=tmp_path / "memory.json",
        stickers_dir=tmp_path / "stickers", tts_emotion_refs_file=tmp_path / "refs.json",
        allowed_private_qq=frozenset({PRIVATE}), allowed_group_ids=frozenset({GROUP}),
        group_chime_enabled=True, group_chime_prob=0.2, group_chime_cooldown_sec=30,
    )
    settings = AccountSettingsStore(config.settings_file)
    engine = ProactiveEngine()
    transport = SimpleNamespace(session_state=SessionState(
        connected=True, authorized=True, account_id="10001", nickname="Test bot", connection_id="conn-1",
    ))
    store = ScheduledTaskStore(clock=lambda: 1_800_000_000)
    scheduler = SimpleNamespace(store=store, wake=Mock())
    admin = AdminServer(config, settings, transport, SimpleNamespace(), proactive=engine, scheduler=scheduler)
    yield admin, transport, scheduler, engine
    store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "path"), [
    ("GET", "/api/proactive/status"), ("POST", "/api/proactive/policy"), ("POST", "/api/proactive/pause"),
    ("GET", TASKS), ("POST", TASKS), ("POST", TASKS + "/update"), ("POST", TASKS + "/toggle"),
    ("POST", TASKS + "/delete"), ("GET", "/api/config/self-check"),
])
async def test_new_dashboard_routes_require_host_and_auth(dashboard, method, path):
    admin, *_ = dashboard
    async with TestClient(TestServer(admin.app)) as client:
        for headers, expected in [({}, 401), ({**AUTH, "Host": "bad.example"}, 403)]:
            response = await client.request(method, path, headers=headers)
            assert response.status == expected
            assert response.headers["Cache-Control"] == "no-store"


@pytest.mark.asyncio
async def test_proactive_status_policy_pause_and_reset(dashboard):
    admin, _, _, engine = dashboard
    event = ProactiveRequest(kind="chime_in", account_id="10001", group_id=GROUP, user_id=PRIVATE)
    async with TestClient(TestServer(admin.app)) as client:
        for invalid in ({"reset": 1}, {"reset": True, "enabled": True}, {"daily_limit": True}, {"x": 3}):
            response = await client.post("/api/proactive/policy", headers=AUTH, json=invalid)
            assert response.status == 400
        response = await client.post("/api/proactive/policy", headers=AUTH, json={
            "quiet_hours_enabled": False, "group_overrides": {GROUP: {"paused": True}},
        })
        assert response.status == 200
        assert engine.evaluate(event).reason == "paused"
        response = await client.post("/api/proactive/policy", headers=AUTH, json={"reset": True})
        assert (await response.json())["policy"]["group_overrides"] == {}
        assert engine.evaluate(event).allowed

        response = await client.post("/api/proactive/pause", headers=AUTH, json={"paused": 1})
        assert response.status == 400
        for paused in (True, False):
            response = await client.post("/api/proactive/pause", headers=AUTH, json={"paused": paused})
            assert response.status == 200
            assert (await response.json())["policy"]["paused"] is paused
            assert AccountSettingsStore(admin._config.settings_file).get_proactive_policy()["paused"] is paused
            assert engine.evaluate(event).allowed is not paused

        response = await client.get("/api/proactive/status", headers=AUTH)
        status = await response.json()
        assert response.headers["Cache-Control"] == "no-store"
        assert status["stats"]["paused"] == 2
        assert status["groups"] == [{"group_id": GROUP, "chime_enabled": True, "chime_prob": 0.2,
                                     "chime_cooldown_sec": 30, "muted": False}]
        assert PRIVATE not in repr(status["decisions"]) and GROUP not in repr(status["decisions"])


@pytest.mark.asyncio
async def test_scheduler_lifecycle_masking_and_account_isolation(dashboard):
    admin, transport, scheduler, _ = dashboard
    payload = {"chat_type": "private", "target_id": PRIVATE, "content": SECRET_TEXT,
               "title": "synthetic-private-title", "schedule_type": "interval", "schedule_spec": {"seconds": 60}}
    async with TestClient(TestServer(admin.app)) as client:
        for invalid in ({}, {**payload, "target_id": "40001"}, {**payload, "schedule_spec": {"seconds": True}},
                        {**payload, "kind": "invalid"}, {**payload, "account_id": "10002"}):
            assert (await client.post(TASKS, headers=AUTH, json=invalid)).status == 400
        created = await client.post(TASKS, headers=AUTH, json=payload)
        assert created.status == 201 and created.headers["Cache-Control"] == "no-store"
        task = (await created.json())["task"]
        task_id = task["task_id"]
        assert task["content_masked"] == task["target_id"] == "[已隐藏]"
        assert task["next_run_at"] == 1_800_000_060
        assert SECRET_TEXT not in await created.text()
        assert "synthetic-private-title" not in await created.text()
        assert scheduler.wake.call_count == 1

        updated = await client.post(TASKS + "/update", headers=AUTH, json={
            "task_id": task_id, "content": "new-private-content", "missed_policy": "catch_up_once",
            "schedule_type": "weekly", "schedule_spec": {"weekday": 1, "hour": 8, "minute": 30},
        })
        assert updated.status == 200
        task = (await updated.json())["task"]
        assert task["schedule_type"] == "weekly" and task["missed_policy"] == "catch_up_once"
        assert "new-private-content" not in await updated.text()
        for action, status in (("pause", "paused"), ("resume", "active")):
            response = await client.post(TASKS + "/toggle", headers=AUTH, json={"task_id": task_id, "action": action})
            assert (await response.json())["task"]["status"] == status

        scope = TaskScope(account_id="10001", chat_type="private", target_id=PRIVATE, creator_id=PRIVATE)
        stored = scheduler.store.get_task(task_id, scope=scope)
        claim = scheduler.store.claim_due_tasks("test", now=stored["next_run_at"])[0]
        scheduler.store.complete_execution(claim["exec_id"], status="failed", error="synthetic-upstream-secret",
                                           now=stored["next_run_at"])
        listing = await client.get(TASKS, headers=AUTH)
        task = (await listing.json())["tasks"][0]
        assert task["last_status"] == "failed" and task["last_error"] == "[已隐藏]"
        assert "synthetic-upstream-secret" not in await listing.text()

        original = transport.session_state
        transport.session_state = replace(original, account_id="10002")
        assert (await (await client.get(TASKS, headers=AUTH)).json())["tasks"] == []
        for suffix, extra in (("/update", {"content": "test"}), ("/toggle", {"action": "pause"}), ("/delete", {})):
            response = await client.post(TASKS + suffix, headers=AUTH, json={"task_id": task_id, **extra})
            assert response.status == 404
        transport.session_state = original
        deleted = await client.post(TASKS + "/delete", headers=AUTH, json={"task_id": task_id})
        assert (await deleted.json())["task"]["status"] == "cancelled"
        assert scheduler.wake.call_count == 5

        transport.session_state = replace(original, connected=False)
        offline = await (await client.get(TASKS, headers=AUTH)).json()
        assert offline["tasks"] == [] and offline["message"] and not offline["available"]
        assert (await client.post(TASKS, headers=AUTH, json=payload)).status == 503
        transport.session_state = original
        admin._scheduler = None
        unavailable = await (await client.get(TASKS, headers=AUTH)).json()
        assert unavailable["tasks"] == [] and not unavailable["available"]


@pytest.mark.asyncio
async def test_release_config_self_check_is_local_and_redacted(dashboard, monkeypatch):
    admin, *_ = dashboard
    check = _admin_settings.run_config_self_check

    def check_with_network_guard(*args, **kwargs):
        with patch("socket.socket.connect", side_effect=AssertionError) as connect, \
                patch("socket.getaddrinfo", side_effect=AssertionError) as resolve:
            result = check(*args, **kwargs)
            connect.assert_not_called()
            resolve.assert_not_called()
            return result

    monkeypatch.setattr(_admin_settings, "run_config_self_check", check_with_network_guard)
    async with TestClient(TestServer(admin.app)) as client:
        response = await client.get("/api/config/self-check", headers=AUTH)
        assert response.status == 200 and response.headers["Cache-Control"] == "no-store"
        raw = await response.text()
        for value in ("synthetic-onebot-secret", "synthetic-admin-secret", "synthetic-model-secret"):
            assert value not in raw
        result = await response.json()
        assert result["network_calls"] == 0 and len(result["items"]) == 9
        assert sum(result["counts"].values()) == 9
        assert result["overall"] in ("ok", "warning", "error")
