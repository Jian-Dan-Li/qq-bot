import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from qq_voice_bridge import admin_server
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.memory import ConversationMemoryStore
from qq_voice_bridge.models import SessionState
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.soma.engine import SomaEngine
from qq_voice_bridge.soma.models import SomaDecisionRecord, SomaScope

pytestmark = pytest.mark.asyncio
AUTH = {"Authorization": "Bearer soma-test-key"}
ACCOUNT = "10001"
OTHER = "10002"
PERSONA = "default"


@pytest.fixture
def runtime(tmp_path):
    config = BridgeConfig(
        settings_file=tmp_path / "settings.json", memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "facts.db", stickers_dir=tmp_path / "stickers", admin_token="soma-test-key",
        allowed_private_qq=frozenset({"77", "12345"}), allowed_group_ids=frozenset({"88", "99"}),
    )
    settings = AccountSettingsStore(config.settings_file)
    session = SessionState(connected=True, authorized=True, account_id=ACCOUNT, nickname="", connection_id="first")
    transport = SimpleNamespace(session_state=session)
    worker = SimpleNamespace(
        memory=ConversationMemoryStore(config.memory_file),
        long_memory=LongTermMemoryStore(config.long_memory_file),
        reset_agy_session=AsyncMock(), reset_all_agy_sessions=AsyncMock(),
    )
    db_path = tmp_path / "soma.db"
    engine = SomaEngine(db_path, policy_provider=settings.get_soma_policy)
    admin = AdminServer(config, settings, transport, worker, soma_engine=engine)
    yield SimpleNamespace(admin=admin, engine=engine, transport=transport, settings=settings,
                          worker=worker, db_path=db_path)
    engine.stop()


async def get(client, suffix, *, status=200, **kwargs):
    async with client.get("/api/soma/" + suffix, headers=AUTH, **kwargs) as response:
        assert response.status == status, await response.text()
        return await response.json()


async def post(client, suffix, body, *, status=200):
    async with client.post("/api/soma/" + suffix, headers=AUTH, json=body) as response:
        assert response.status == status, await response.text()
        return await response.json()


def interact(engine, account, persona, chat, event, *, pending=False):
    chat_type, target = chat.split(":")
    scope = SomaScope(account, persona, chat, "77" if chat_type == "group" else target, chat_type)
    generation, category = engine.on_user_input(scope, stable_event_id=event, source_memory_id=event,
                                                text="今天一起看电影", intent="casual_chat")
    assert category
    if not pending:
        assert engine.on_delivery_committed(scope, stable_event_id=event, expected_generation=generation)
    return scope


async def test_security_and_static_asset(runtime, monkeypatch):
    monkeypatch.setattr(admin_server, "_JSON_READ_TIMEOUT_SECONDS", .05)
    async with TestClient(TestServer(runtime.admin.app)) as client:
        for method, routes in (
            ("GET", ("status", "policy", "rollout", "relations", "diagnostics")),
            ("POST", ("mode", "policy", "rollout", "relations/reset", "rhythm/regenerate", "state/reset")),
        ):
            for route in routes:
                path = "/api/soma/" + route
                assert (await client.request(method, path)).status == 401
                assert (await client.request(method, path, headers={**AUTH, "Host": "other.test"})).status == 403
        for wire, expected in [
            (b"GET http://localhost/api/soma/status HTTP/1.1\r\n", b"403"),
            (b"POST /api/soma/policy HTTP/1.1\r\nContent-Length: 15\r\n", b"408"),
        ]:
            reader, writer = await asyncio.open_connection(client.host, client.port)
            try:
                writer.write(wire + b"Host: localhost\r\nAuthorization: Bearer soma-test-key\r\n\r\n")
                await writer.drain()
                assert (await asyncio.wait_for(reader.readline(), 2)).startswith(b"HTTP/1.1 " + expected)
            finally:
                writer.close()
                await writer.wait_closed()
        route = "/api/soma/policy"
        assert (await client.post(route, headers=AUTH, data="a" * 4097)).status == 413
        for invalid in ("{", '[1]', '{"policy":{"body_intensity":NaN}}',
                        '{"policy":{"emotion_recovery_speed":1e999}}'):
            assert (await client.post(route, headers=AUTH, data=invalid)).status == 400
        for patch in ({"body_intensity": True}, {"timezone": "C:/private/key"}, {"nonexistent": 1}):
            await post(client, "policy", {"policy": patch}, status=400)
        await post(client, "mode", {"mode": []}, status=400)
        await post(client, "mode", {"mode": "shadow", "expected_revision": False}, status=400)
        await post(client, "policy", {"reset_defaults": 1, "confirm": True}, status=400)
        script = await client.get("/assets/admin-soma.js")
        assert script.status == 200 and script.content_type == "application/javascript"
        assert "script-src 'self'" in script.headers["Content-Security-Policy"]
        assert "const somaDashboard" in await script.text()
        assert "script-src 'self'" in (await client.get("/")).headers["Content-Security-Policy"]


async def test_status_policy_and_resets(runtime):
    admin, engine, settings = runtime.admin, runtime.engine, runtime.settings
    settings.save_persona_preset("测试角色", "SECRET PERSONA PROMPT")
    settings.apply_persona_preset("测试角色")
    selected = settings.resolve_stable_persona_id()[0]
    async with TestClient(TestServer(admin.app)) as client:
        status = await get(client, "status")
        assert status["persona_id"] == selected and status["persona_label"] == "测试角色"
        assert len(status["body"]["levels"]) == 9 and len(status["mind"]["levels"]) == 7
        assert status["rhythm_plan"]["activities"] and status["next_transition_at"] > status["now_ts"]
        assert "SECRET PERSONA PROMPT" not in repr(status)
        assert not runtime.db_path.exists()
        policy = await get(client, "policy")
        revision = policy["revision"]
        mode = await post(client, "mode", {"mode": "shadow", "expected_revision": revision})
        assert mode["mode"] == engine.get_policy().mode == settings.get_soma_policy()["mode"] == "shadow"
        assert admin._config_history.list_history()[0]["section"] == "soma_policy"
        await post(client, "mode", {"mode": "active", "expected_revision": revision}, status=409)
        patch = {"policy": {"timezone": "UTC", "emotion_sensitivity": .4}}
        await post(client, "policy", {**patch, "expected_revision": revision}, status=409)
        saved = await post(client, "policy", {**patch, "expected_revision": mode["revision"]})
        assert saved["policy"]["timezone"] == engine.get_policy().timezone == "UTC"
        persisted_settings = AccountSettingsStore(settings.path)
        assert persisted_settings.get_soma_policy() == saved["policy"]
        restored = await post(client, "policy", {"reset_defaults": True, "confirm": True,
                                                "expected_revision": saved["revision"]})
        assert restored["policy"] == policy["defaults"]
        await post(client, "mode", {"mode": "active"})
        scope = interact(engine, ACCOUNT, selected, "private:77", "first")
        interact(engine, ACCOUNT, "retired-persona", "private:77", "retired")
        interact(engine, OTHER, "other-persona", "private:77", "hidden")
        interact(engine, ACCOUNT, selected, "private:77", "pending", pending=True)
        pending = engine.health().pending_events
        before = engine.store.get_persona(ACCOUNT, selected)
        relation = engine.store.get_relation(ACCOUNT, selected, scope.target_key)
        current = await get(client, "status")
        assert current["revision"] == before.revision and current["timeline"][0]["event_type"] == "simulated"
        assert {item["persona_id"] for item in current["personas"]} == {PERSONA, selected, "retired-persona"}
        assert engine.health().pending_events == pending
        assert engine.store.get_persona(ACCOUNT, selected) == before
        assert engine.store.get_relation(ACCOUNT, selected, scope.target_key) == relation
        body = {"persona_id": selected}
        for route in ("state/reset", "rhythm/regenerate", "relations/reset"):
            for invalid in (body, {**body, "confirm": False}, {**body, "confirm": 1}):
                await post(client, route, invalid, status=400)
            await post(client, route, {**body, "confirm": True, "expected_revision": 0}, status=409)
        confirmed = {**body, "confirm": True}
        regenerated = await post(client, "rhythm/regenerate", {**confirmed, "expected_revision": before.revision})
        assert engine.store.get_persona(ACCOUNT, selected).rhythm.seed != before.rhythm.seed
        reset = await post(client, "state/reset", {**confirmed, "expected_revision": regenerated["revision"]})
        assert reset["reset_generation"] == before.reset_generation + 1
        await post(client, "mode", {"mode": "off"})
        offline = await get(client, "status")
        assert offline["mode"] == "off" and offline["revision"] > 0


async def test_relations_and_diagnostics_are_account_and_persona_scoped(runtime):
    engine = runtime.engine
    async with TestClient(TestServer(runtime.admin.app)) as client:
        await post(client, "mode", {"mode": "active"})
        private = interact(engine, ACCOUNT, PERSONA, "private:77", "private")
        interact(engine, ACCOUNT, PERSONA, "group:88", "group")
        interact(engine, ACCOUNT, "retired", "private:79", "different-persona")
        interact(engine, OTHER, PERSONA, "private:99", "different-account")
        raw = "raw chat SECRET_API_KEY C:\\Users\\private\\soma.db Traceback"
        engine.record_decision(SomaDecisionRecord(engine.clock.now(), ACCOUNT, PERSONA, "private",
                                                 intent=raw, body_impact=raw, relation_impact=raw,
                                                 voice_hint=raw, skip_reason=raw, estimated_tokens=12))
        first = await get(client, "relations?page_size=1")
        second = await get(client, "relations?page_size=1&page=2")
        assert first["total"] == second["total"] == 2
        assert first["items"][0]["target_key"] != second["items"][0]["target_key"]
        filtered = await get(client, "relations?chat_type=private&page_size=999")
        item, = filtered["items"]
        assert filtered["page_size"] == 50 and item["target_key"] == private.target_key
        assert (await get(client, "relations?search=" + item["target_label"]))["items"] == [item]
        assert (await get(client, "relations?search=group:88"))["total"] == 1
        await get(client, "relations?chat_type=unknown", status=400)
        await get(client, "relations?page=0", status=400)
        await get(client, "diagnostics?limit=101", status=400)
        diag = await get(client, "diagnostics?limit=1")
        decision, = diag["decisions"]
        assert decision["intent"] == decision["body_impact"] == decision["voice_hint"] == ""
        assert decision["estimated_tokens"] == 12 and diag["token_measurement"] == "estimated"
        assert all(fragment not in repr(diag) for fragment in ("raw chat", "SECRET_API_KEY", "soma.db", "Traceback"))
        params = {"persona_id": PERSONA, "confirm": True}
        await post(client, "relations/reset", {**params, "target_key": private.target_key,
                                              "expected_revision": 0}, status=409)
        assert (await post(client, "relations/reset", {**params, "target_key": private.target_key,
                                                      "expected_revision": item["revision"]}))["cleared"] == 1
        interact(engine, ACCOUNT, PERSONA, "private:77", "recreated")
        await post(client, "relations/reset", {**params, "target_key": private.target_key,
                                              "expected_revision": item["revision"]}, status=409)
        await post(client, "relations/reset", {**params, "expected_revision": filtered["revision"]}, status=409)
        group = await get(client, "relations?chat_type=group")
        assert (await post(client, "relations/reset", {**params, "chat_type": "group",
                                                      "expected_revision": group["revision"]}))["cleared"] == 1
        runtime.transport.session_state = replace(runtime.transport.session_state, account_id=OTHER, connection_id="two")
        assert (await client.get("/api/soma/relations", headers={**AUTH, "X-Soma-Account": ACCOUNT})).status == 409
        assert [row["target_key"] for row in (await get(client, "relations"))["items"]] == ["private:99"]
        assert all(row["estimated_tokens"] != 12 for row in (await get(client, "diagnostics"))["decisions"])
        assert (await get(client, "relations?persona_id=retired"))["items"] == []
        runtime.transport.session_state = replace(runtime.transport.session_state, authorized=False)
        await get(client, "status", status=409)


async def test_corrupt_database_is_redacted(runtime):
    raw = b"secret chat text and local path"
    runtime.db_path.write_bytes(raw)
    async with TestClient(TestServer(runtime.admin.app)) as client:
        status = await get(client, "status")
        assert status["health"]["status"] == "corrupt"
        assert status["health"]["corrupt_detected"] and not status["health"]["db_ok"]
        assert status["inactive_reason"] == "存储降级"
        assert str(runtime.db_path) not in repr(status) and raw.decode() not in repr(status)
        await post(client, "state/reset", {"persona_id": PERSONA, "confirm": True}, status=503)
        await post(client, "mode", {"mode": "shadow"})
        assert (await get(client, "status"))["mode"] == runtime.engine.get_policy().mode == "shadow"
        assert runtime.db_path.read_bytes() == raw


async def test_admin_memory_deletes_invalidate_soma(runtime):
    engine, worker = runtime.engine, runtime.worker
    async with TestClient(TestServer(runtime.admin.app)) as client:
        await post(client, "mode", {"mode": "active"})
        chat = "private:77"
        scope = interact(engine, ACCOUNT, PERSONA, chat, "single", pending=True)
        interact(engine, ACCOUNT, PERSONA, chat, "keep", pending=True)
        other = interact(engine, OTHER, PERSONA, chat, "single", pending=True)
        worker.memory.append_turn(ACCOUNT, chat, "My favorite color is blue", "I see", source_memory_id="single")
        # The link survives a reload and stays out of the admin memory response.
        worker.memory = ConversationMemoryStore(runtime.worker.memory._path)
        memory = await (await client.get("/api/memory/session", headers=AUTH, params={"chat_key": chat})).json()
        assert "source_memory_id" not in repr(memory)
        request = {"chat_key": chat, "index": 0, "revision": memory["revision"]}
        assert (await client.post("/api/memory/delete-item", headers=AUTH, json=request)).status == 200
        assert engine.store.input_event(scope, "single") is None
        assert engine.store.input_event(scope, "keep") and engine.store.input_event(other, "single")
        clear = {"account_id": ACCOUNT, "chat_key": chat}
        assert (await client.post("/api/memory/clear", headers=AUTH, json=clear)).status == 200
        assert engine.store.input_event(scope, "keep") is None

        interact(engine, ACCOUNT, PERSONA, chat, "evidence", pending=True)
        fact = worker.long_memory.add_fact(ACCOUNT, chat, "我喜欢喝茉莉花茶", event_id="evidence")
        assert fact is not None
        result = await client.post("/api/long-memory/delete", headers=AUTH,
                                   json={"id": fact.id, "revision": fact.revision})
        assert result.status == 200, await result.text()
        assert engine.store.input_event(scope, "evidence") is None
        interact(engine, ACCOUNT, PERSONA, chat, "account-clear", pending=True)
        result = await client.post("/api/memory/clear", headers=AUTH, json={"account_id": ACCOUNT, "scope": "account"})
        assert result.status == 200
        assert engine.store.input_event(scope, "account-clear") is None
        assert engine.store.input_event(other, "single")


async def test_rollout_api_allowlists_isolation_and_conflict(runtime):
    settings, engine, admin = runtime.settings, runtime.engine, runtime.admin
    settings.set_soma_rollout({"accounts": {OTHER: {"scope_mode": "scoped", "fallback_mode": "off",
                                                    "active_groups": ["99"]}}})
    engine.update_rollout(settings.get_soma_rollout())
    async with TestClient(TestServer(admin.app)) as client:
        initial = await get(client, "rollout")
        assert initial["rollout"]["scope_mode"] == "global"
        assert initial["rollout"]["allowed_private_qq"] == ["77", "12345"]
        assert initial["rollout"]["allowed_group_ids"] == ["88", "99"]
        assert "accounts" not in initial["rollout"]
        assert OTHER not in repr(initial)
        revision = initial["revision"]

        # Mismatched X-Soma-Account and stale expected_revision both return redacted 409.
        conflict = await client.post("/api/soma/rollout", headers={**AUTH, "X-Soma-Account": OTHER}, json={
            "scope_mode": "scoped", "expected_revision": revision})
        assert conflict.status == 409 and "error" in await conflict.json()
        stale = await client.post("/api/soma/rollout", headers={**AUTH, "X-Soma-Account": OTHER},
                                  json={"scope_mode": "scoped", "expected_revision": revision})
        assert stale.status == 409
        for route in ("mode", "policy"):
            payload = {"mode": "shadow"} if route == "mode" else {"policy": {"mode": "shadow"}}
            bad_header = await client.post("/api/soma/" + route,
                                           headers={**AUTH, "X-Soma-Account": OTHER}, json=payload)
            assert bad_header.status == 409

        # Unauthorized targets and malformed payloads are rejected without echoing input.
        for patch in (
            {"active_private_users": ["55555"]},
            {"active_groups": ["77777"]},
            {"active_private_users": "77"},
            {"active_personas": ["bad id"]},
            {"scope_mode": "all"},
            {"fallback_mode": "active"},
            {"unexpected": 1},
        ):
            response = await client.post("/api/soma/rollout", headers=AUTH,
                                         json={"expected_revision": revision, **patch})
            assert response.status == 400
            text = await response.text()
            assert "55555" not in text and "77777" not in text and "Traceback" not in text
        assert admin._config_history.current_revision() == revision

        saved = await post(client, "rollout", {
            "scope_mode": "scoped", "fallback_mode": "shadow",
            "active_private_users": ["12345"], "active_personas": [PERSONA], "active_groups": ["88"],
            "expected_revision": revision,
        })
        assert saved["revision"] == revision + 1
        assert saved["rollout"]["scope_mode"] == "scoped"
        assert saved["rollout"]["active_private_users"] == ["12345"]
        assert "12345" not in saved["effective_scope_summary"]
        # Only this account's entry changed; OTHER's rollout is preserved and never serialized.
        assert settings.get_soma_rollout()["accounts"][OTHER] == {
            "scope_mode": "scoped", "fallback_mode": "off", "active_groups": ["99"],
            "active_private_users": [], "active_personas": [],
        }
        assert "accounts" not in saved["rollout"]
        assert admin._config_history.list_history()[0]["section"] == "soma_rollout"

        await post(client, "mode", {"mode": "shadow"})
        shadow_scope = await get(client, "rollout")
        assert "1 个私聊对象" in shadow_scope["effective_scope_summary"]
        assert "12345" not in shadow_scope["effective_scope_summary"]
        await post(client, "mode", {"mode": "active"})
        target = SomaScope(ACCOUNT, PERSONA, "private:12345", "12345", "private")
        other_chat = SomaScope(ACCOUNT, "other-p", "private:77", "77", "private")
        assert engine.effective_mode(target) == "active"
        assert engine.effective_mode(other_chat) == "shadow"  # fallback_mode=shadow
        other_account_scope = SomaScope(OTHER, "other-p", "group:88", "88", "group")
        assert engine.effective_mode(other_account_scope) == "off"  # OTHER non-target -> fallback off
        unconfigured_scope = SomaScope("10003", "other-p", "group:88", "88", "group")
        assert engine.effective_mode(unconfigured_scope) == "active"  # unconfigured account unaffected

        # Empty scoped config normalizes to defaults and remains isolated to current account.
        latest = await get(client, "rollout")
        cleared = await post(client, "rollout", {
            "scope_mode": "global", "fallback_mode": "off",
            "active_private_users": [], "active_personas": [], "active_groups": [],
            "expected_revision": latest["revision"],
        })
        assert cleared["rollout"]["active_private_users"] == []
        assert cleared["rollout"]["scope_mode"] == "global"
        assert OTHER in settings.get_soma_rollout()["accounts"]


async def test_status_scope_health_and_inactive_reasons(runtime):
    admin, engine = runtime.admin, runtime.engine
    async with TestClient(TestServer(admin.app)) as client:
        off = await get(client, "status")
        assert off["inactive_reason"] == "全局已关闭"
        assert off["effective_mode"] == "off" and off["effective_scope_summary"]
        assert off["global_policy_scope_note"].startswith("以下为全局策略")
        assert set(("code", "last_error", "last_tick_at", "chat_state_count", "event_count",
                    "pending_invalidations")) <= set(off["health"])
        assert "last_advanced_at" in off and off["last_advanced_at"] == 0

        await post(client, "mode", {"mode": "shadow"})
        shadow = await get(client, "status")
        assert shadow["effective_mode"] == "shadow" and shadow["inactive_reason"] == "仅影子运行"

        scoped = await post(client, "rollout", {
            "scope_mode": "scoped", "fallback_mode": "off", "active_private_users": [],
            "active_personas": [], "active_groups": [], "expected_revision": shadow["rollout_revision"],
        })
        assert scoped["effective_scope_summary"]
        await post(client, "mode", {"mode": "active"})
        unselected = await get(client, "status")
        assert unselected["effective_mode"] == "off"
        assert unselected["inactive_reason"] == "当前角色未纳入灰度"

        await post(client, "rollout", {
            "scope_mode": "scoped", "fallback_mode": "off", "active_private_users": [],
            "active_personas": [PERSONA], "active_groups": [],
            "expected_revision": unselected["rollout_revision"],
        })
        active = await get(client, "status")
        assert active["effective_mode"] == "active" and active["inactive_reason"] == ""

        interact(engine, ACCOUNT, PERSONA, "private:77", "adv-1")
        engine.tick_once()
        advanced = await get(client, "status")
        assert advanced["last_advanced_at"] > 0 and advanced["health"]["last_tick_at"] > 0
        assert "persona_count" in advanced["health"] and "relation_count" in advanced["health"]

        engine._degrade(RuntimeError("synthetic failure"))
        degraded = await get(client, "status")
        assert degraded["health"]["status"] == "degraded" and degraded["inactive_reason"] == "存储降级"
        assert degraded["health"]["code"] and "synthetic failure" not in repr(degraded)


async def test_relations_stage_live_decay_and_shadow_diagnostics(runtime):
    engine = runtime.engine
    async with TestClient(TestServer(runtime.admin.app)) as client:
        await post(client, "mode", {"mode": "active"})
        interact(engine, ACCOUNT, PERSONA, "private:77", "rel-1")
        interact(engine, ACCOUNT, PERSONA, "private:77", "rel-2")
        stored = engine.store.get_relation(ACCOUNT, PERSONA, "private:77")
        now = engine.clock.now()
        past = now - 3600
        engine.store.save_relation(ACCOUNT, PERSONA, replace(
            stored, hurt=30.0, tension=30.0, updated_at=past, last_interaction=past,
        ), expected_revision=stored.revision)
        raw_after = engine.store.get_relation(ACCOUNT, PERSONA, "private:77")

        before_persona = engine.store.get_persona(ACCOUNT, PERSONA)
        data = await get(client, "relations?chat_type=private")
        after_persona = engine.store.get_persona(ACCOUNT, PERSONA)
        assert engine.store.get_relation(ACCOUNT, PERSONA, "private:77") == raw_after
        assert before_persona.revision == after_persona.revision  # zero revision bump
        assert data["decayed_at"] > 0 and data["revision"] >= 0
        item, = data["items"]
        assert item["scored_count"] >= 1 and item["interaction_count"] >= 1
        assert item["hurt"] < raw_after.hurt and item["tension"] < raw_after.tension
        assert item["stage_code"] in {"acquaintance", "warming", "casual", "close", "familiar", "bonded"}
        assert item["stage_label"] and item["stage_desc"]

        engine.record_decision(SomaDecisionRecord(
            now, ACCOUNT, PERSONA, "private", intent="casual_chat", mode="shadow",
            delivery_result="partial", skip_reason="shadow", would_inject=True,
            would_use_voice_hint="gentle", would_expression_tendency="gentle",
            would_body_summary="sleepy", would_relation_summary="warming",
            estimated_candidate_tokens=72, actual_injected=False, actual_tokens=0,
            factors="sleepy,relation_warming",
        ))
        engine.record_decision(SomaDecisionRecord(
            now, ACCOUNT, PERSONA, "private", intent="casual_chat", mode="active",
            delivery_result="partial", actual_injected=True, actual_tokens=40,
        ))
        diag = await get(client, "diagnostics?limit=2")
        active_rec, shadow_rec = diag["decisions"]
        assert active_rec["delivery_result"] == "partial" and active_rec["actual_injected"] is True
        assert shadow_rec["mode"] == "shadow" and shadow_rec["skip_reason"] == "shadow"
        assert shadow_rec["would_inject"] is True and shadow_rec["estimated_candidate_tokens"] == 72
        assert shadow_rec["would_use_voice_hint"] == "gentle"
        assert shadow_rec["would_body_summary"] == "sleepy"
        assert shadow_rec["would_relation_summary"] == "warming"
        assert shadow_rec["factors"] == "sleepy,relation_warming"
        assert shadow_rec["actual_injected"] is False and shadow_rec["actual_tokens"] == 0
