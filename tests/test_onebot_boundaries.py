from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from types import SimpleNamespace

import aiohttp
import pytest

from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.models import SessionState
from qq_voice_bridge.onebot_client import OneBotUncertainSendError, OneBotWSClient


@pytest.mark.asyncio
@pytest.mark.parametrize("backpressure", [False, True])
async def test_action_cleans_pending_after_outer_cancel_or_send_deadline(backpressure):
    entered = asyncio.Event()

    async def send_json(frame):
        entered.set()
        if backpressure:
            await asyncio.Event().wait()

    config = BridgeConfig(onebot_action_timeout_sec=0.05 if backpressure else 5)
    client = OneBotWSClient(config, None)
    ws = SimpleNamespace(send_json=send_json, closed=False)
    client._ws = ws
    task = asyncio.create_task(client.call_action("send_group_msg", {}))
    await entered.wait()
    future, = client._pending.values()
    if backpressure:
        with pytest.raises(OneBotUncertainSendError):
            await asyncio.wait_for(task, 1)
    else:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not client._pending
    assert future.cancelled()


@pytest.mark.asyncio
async def test_event_limit_drops_excess_but_reader_still_handles_action_receipts(caplog):
    started = []
    release = asyncio.Event()
    drained = asyncio.Event()

    async def on_event(event, _session):
        started.append(event["id"])
        await release.wait()
        if event["id"] == 1:
            drained.set()

    client = OneBotWSClient(BridgeConfig(), on_event, max_event_tasks=2)
    receipt = asyncio.get_running_loop().create_future()
    client._pending["action"] = receipt
    client._state = SessionState(True, True, "10001", "Bot", "conn-1")

    async def frames(payloads):
        for payload in payloads:
            yield SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(payload))

    try:
        await client._read_messages(frames([
            *({"post_type": "message", "id": index} for index in range(5)),
            {"echo": "action", "status": "ok"},
        ]))
        await asyncio.sleep(0)
        assert started == [0, 1]
        assert receipt.result()["status"] == "ok"
        assert any(record.levelname == "WARNING" for record in caplog.records)
        release.set()
        await asyncio.wait_for(drained.wait(), timeout=2)
        await client._read_messages(frames([{"post_type": "notice", "id": 5}]))
        await asyncio.sleep(0)
        assert started == [0, 1, 5]
    finally:
        release.set()
        await client.stop()


@pytest.mark.asyncio
async def test_reader_skips_events_until_session_is_authorized() -> None:
    seen: list[int] = []

    async def on_event(event, _session):
        seen.append(event["id"])

    client = OneBotWSClient(BridgeConfig(), on_event)
    client._state = SessionState(True, False, "10001", "Bot", "conn-1", "logged_in_account_mismatch")

    async def frames(payloads):
        for payload in payloads:
            yield SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(payload))

    await client._read_messages(frames([
        {"post_type": "message", "id": 1},
        {"post_type": "notice", "id": 2},
    ]))
    await asyncio.sleep(0)
    assert seen == []
    assert not client._event_tasks and not client._chat_task_counts

    client._state = replace(client._state, authorized=True)
    await client._read_messages(frames([{"post_type": "message", "id": 3}]))
    await asyncio.sleep(0)
    assert seen == [3]
    await client._cancel_event_tasks()


@pytest.mark.asyncio
async def test_busy_chat_event_drops_are_logged_and_rate_limited(caplog) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def on_event(_event, _session):
        started.set()
        await release.wait()

    client = OneBotWSClient(BridgeConfig(), on_event, max_event_tasks=8)
    client._state = SessionState(True, True, "10001", "Bot", "conn-1")
    message = {
        "post_type": "message", "message_type": "group", "group_id": "88888",
        "user_id": "20002", "message_id": "first",
    }
    try:
        with caplog.at_level(logging.WARNING):
            client._dispatch_event(message)
            await asyncio.wait_for(started.wait(), 2)
            for index in range(client._max_chat_tasks + 3):
                client._dispatch_event({**message, "message_id": f"extra-{index}"})
        drops = [r for r in caplog.records if "Dropping OneBot events for" in r.getMessage()]
        assert len(drops) == 1
        assert client._chat_task_counts[("conn-1", "group:88888")] == client._max_chat_tasks
    finally:
        release.set()
        await client._cancel_event_tasks()
