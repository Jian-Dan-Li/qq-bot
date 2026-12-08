from __future__ import annotations

import argparse
import asyncio
import signal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import run


@pytest.mark.parametrize("during_start", [False, True])
async def test_sigterm_stops_application(monkeypatch: pytest.MonkeyPatch, during_start: bool) -> None:
    callbacks = {}
    removed = []
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", callbacks.__setitem__)
    monkeypatch.setattr(loop, "remove_signal_handler", removed.append)
    started = asyncio.Event()

    async def start() -> None:
        started.set()
        if during_start:
            await asyncio.Future()

    config = SimpleNamespace(admin_host="127.0.0.1", admin_port=8080)
    app = SimpleNamespace(config=config, start=start, stop=AsyncMock())
    monkeypatch.setattr(run.BridgeConfig, "from_env", lambda **_: config)
    monkeypatch.setattr(run, "BridgeApplication", lambda *_, **__: app)

    running = asyncio.create_task(run._run(argparse.Namespace(env=None, demo=False)))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert signal.SIGINT in callbacks
        callbacks[signal.SIGTERM]()
        callbacks[signal.SIGTERM]()
        await asyncio.wait_for(running, timeout=2)
    finally:
        if not running.done():
            running.cancel()
            await running

    app.stop.assert_awaited_once()
    assert set(removed) == {signal.SIGINT, signal.SIGTERM}


async def test_cancelled_start_cleans_up_without_loop_signal_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unsupported(*args: object) -> None:
        raise NotImplementedError

    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", unsupported)
    app = SimpleNamespace(start=AsyncMock(side_effect=asyncio.CancelledError), stop=AsyncMock())
    monkeypatch.setattr(run.BridgeConfig, "from_env", lambda **_: object())
    monkeypatch.setattr(run, "BridgeApplication", lambda *_, **__: app)

    await run._run(argparse.Namespace(env=None, demo=False))
    app.stop.assert_awaited_once()
