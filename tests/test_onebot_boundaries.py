from __future__ import annotations

import asyncio
import json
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
