from dataclasses import replace
import time

from aiohttp.test_utils import TestClient, TestServer
import pytest

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker


ACCOUNT = "10001"
OTHER = "10002"
CHAT = "group:30001"
SUBJECT = "20002"
API = "/api/long-memory"
AUTH = {"Authorization": "Bearer synthetic-dashboard-token"}


@pytest.fixture
def dashboard(tmp_path):
    config = replace(_cfg(tmp_path), admin_token="synthetic-dashboard-token", stickers_dir=tmp_path / "stickers")
    settings = AccountSettingsStore(config.settings_file)
    transport = FakeTransport()
    store = LongTermMemoryStore(tmp_path / "dashboard.db", max_facts_per_chat=150)
    worker = BridgeWorker(config, settings, FakeLLM(), FakeTTS(config.outbox_dir), transport, long_memory=store)
    return AdminServer(config, settings, transport, worker), store, transport


def add(store, content, *, account=ACCOUNT, **fields):
    return store.add_fact(account, CHAT, content, subject_id=SUBJECT, **fields)


@pytest.mark.asyncio
async def test_memory_list_filters_pagination_counts_and_status(dashboard):
    admin, store, transport = dashboard
    for index in range(52):
        add(store, f"合成咖啡偏好记录 {index}", kind="preference", category="member",
            event_id=f"synthetic-{index}", source_type="rule")
    archived = add(store, "合成历史快照")
    store.archive_fact(ACCOUNT, archived.id, expected_revision=archived.revision)
    add(store, "合成过期临时状态", kind="temporary_state", expires_at=time.time() - 1)
    add(store, "合成咖啡偏好另一账号", account=OTHER, kind="preference", category="member")
    add(store, "组内公共讨论安排", account=OTHER)
    store.recall_facts(ACCOUNT, CHAT, "哈哈", apply_topic_gate=True)
    store.recall_facts(ACCOUNT, CHAT, "咖啡")
    store.record_injection_stats(2, 30, account_id=ACCOUNT)
    store.record_injection_stats(10, 200, account_id=OTHER)

    async with TestClient(TestServer(admin.app)) as client:
        filters = {
            "chat_key": CHAT, "subject_id": SUBJECT, "category": "member", "kind": "preference",
            "status": "active", "search": "咖啡", "since_hours": "24",
        }
        first = await client.get(API, params=filters, headers=AUTH)
        assert first.status == 200
        page = await first.json()
        assert len(page["facts"]) == 50
        assert page["counts"]["active"] == 52
        assert page["account_id"] == ACCOUNT and page["chat_key"] == CHAT
        assert page["telemetry"] == {
            "recall_queries": 2, "recall_skipped": 1, "recall_hits": 6,
            "injected_facts": 2, "estimated_injected_tokens": 30,
        }
        assert "另一账号" not in str(page) and all(fact["subject_id"] == SUBJECT for fact in page["facts"])
        for key in ("revision", "expires_at", "duplicate_of_id", "supersedes_id", "confidence", "speaker_id"):
            assert key in page["facts"][0]
        assert page["facts"][0]["source_type"] == "rule"
        tail = await client.get(API, params={**filters, "cursor": page["next_cursor"]}, headers=AUTH)
        next_page = await tail.json()
        assert len(next_page["facts"]) == 2 and next_page["next_cursor"] is None
        assert not ({fact["id"] for fact in page["facts"]} & {fact["id"] for fact in next_page["facts"]})
        for status in ("archived", "expired"):
            result = await client.get(API, params={"status": status}, headers=AUTH)
            body = await result.json()
            assert len(body["facts"]) == 1 and body["facts"][0]["status"] == status
            assert body["counts"][status] == 1
        result = await client.get(API, params={"since_ts": "1", "until_ts": "200", "limit": "1000"}, headers=AUTH)
        assert (await result.json())["facts"] == []
        for query in (
            "?status=other", "?limit=0", "?since_hours=NaN", "?cursor=-2", "?status=active&status=all",
            "?since_ts=100&until_ts=1", "?chat_key=other", "?account_id=10002",
        ):
            assert (await client.get(API + query, headers=AUTH)).status == 400
        result = await client.get("/api/status", headers=AUTH)
        overview = await result.json()
        assert overview["long_memory_summary"] == overview["long_memory"]
        assert overview["long_memory"]["counts"]["expired"] == 1
        assert overview["long_memory"]["counts"]["active"] == 52
        assert overview["long_memory"]["telemetry"]["estimated_injected_tokens"] == 30
        transport.switch_account(OTHER, "next")
        switched = await client.get(API, headers={**AUTH, "X-Memory-Account": ACCOUNT})
        assert switched.status == 409
        now_other = await client.get(API, headers=AUTH)
        assert (await now_other.json())["telemetry"]["injected_facts"] == 10


def seed_action(store, action):
    if action == "merge-duplicate":
        keeper = add(store, "合成咖啡店营业时间")
        other = add(store, "合成待编辑的记忆")
        return store.update_fact(ACCOUNT, other.id, expected_revision=other.revision, content=keeper.content)
    if action == "resolve-conflict":
        add(store, "我住在杭州", slot="location")
        return add(store, "我住在上海", slot="location")
    if action == "restore":
        return add(store, "合成过期临时记录", kind="temporary_state", expires_at=time.time() - 1)
    return add(store, "合成待操作的记忆")


@pytest.mark.asyncio
@pytest.mark.parametrize(("action", "changes"), [
    ("update", {"content": "更新后的合成记录", "category": "member", "kind": "todo", "expires_at": None,
                "retention": "permanent"}),
    ("pin", {"pinned": True}),
    ("archive", {}),
    ("restore", {"extend_hours": 12}),
    ("resolve-conflict", {}),
    ("merge-duplicate", {}),
    ("delete", {}),
])
async def test_mutation_auth_revision_and_account_scope(dashboard, action, changes):
    admin, store, _ = dashboard
    row = seed_action(store, action)
    other = add(store, "另一账号的私有记录", account=OTHER)
    route = API + "/" + action
    payload = {"id": row.id, "revision": row.revision, **changes}
    async with TestClient(TestServer(admin.app)) as client:
        assert (await client.post(route, json=payload)).status == 401
        assert (await client.post(route, json=payload, headers={**AUTH, "Host": "unapproved.test"})).status == 403
        assert (await client.post(route, json={"id": row.id, **changes}, headers=AUTH)).status == 400
        for invalid in (True, 0, -1, "1.5", 2**63):
            assert (await client.post(route, json={**payload, "revision": invalid}, headers=AUTH)).status == 400
        assert (await client.post(route, json={**payload, "revision": row.revision + 1}, headers=AUTH)).status == 409
        assert (await client.post(route, json={**payload, "id": 10000}, headers=AUTH)).status == 404
        assert (await client.post(route, json={**payload, "id": other.id}, headers=AUTH)).status == 404
        if action == "merge-duplicate":
            page = await client.get(API, params={"status": "duplicate"}, headers=AUTH)
            assert (await page.json())["facts"][0]["merge_available"] is True
        assert (await client.post(route, json=payload, headers=AUTH)).status == 200
        current = store.query_facts(ACCOUNT, fact_id=row.id)["items"]
        if action == "delete":
            assert not current
            return
        assert current[0].revision > row.revision
        if action == "update":
            assert current[0].content == changes["content"] and current[0].kind == "todo"
            assert current[0].retention == "permanent"
        elif action == "pin":
            assert current[0].pinned
        elif action == "archive":
            assert current[0].status == "archived" and current[0].archived_at
        elif action == "restore":
            assert current[0].status == "active" and current[0].expires_at > time.time()
        elif action == "resolve-conflict":
            assert current[0].status == "active" and current[0].supersedes_id
        else:
            assert current[0].status == "superseded" and current[0].duplicate_of_id
            page = await client.get(API, params={"status": "duplicate"}, headers=AUTH)
            assert (await page.json())["facts"][0]["merge_available"] is False


@pytest.mark.asyncio
async def test_add_type_pin_and_large_revision_roundtrip(dashboard, tmp_path):
    admin, store, _ = dashboard
    async with TestClient(TestServer(admin.app)) as client:
        result = await client.post(API + "/add", headers=AUTH, json={
            "chat_key": CHAT, "content": "合成正式待办事项", "kind": "todo", "pinned": True, "retention": "permanent",
        })
        assert result.status == 200
        row = (await result.json())["fact"]
        assert row["subject_id"] == CHAT and row["kind"] == "todo"
        assert row["pinned"] and row["retention"] == "permanent"
        backup = store.backup_database(tmp_path / "dashboard.backup.db")
        store.restore_from_backup(backup)
        page = await client.get(API, headers=AUTH)
        refreshed = (await page.json())["facts"][0]
        assert isinstance(refreshed["revision"], str) and int(refreshed["revision"]) > 2**53
        pin = await client.post(API + "/pin", headers=AUTH, json={
            "id": refreshed["id"], "revision": refreshed["revision"], "pinned": False,
        })
        assert pin.status == 200 and (await pin.json())["fact"]["pinned"] is False
