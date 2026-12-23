from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from conftest import FakeLLM, FakeTransport, _cfg, _task, pcm_wav
from qq_voice_bridge._image_gen import ImageGenClient, ImageGenError
from qq_voice_bridge._media_temp import (
    DEFAULT_TEMP_CLEANUP_INTERVAL_SEC,
    DEFAULT_TEMP_MAX_BYTES,
    DEFAULT_TEMP_ORPHAN_TMP_TTL_SEC,
    DEFAULT_TEMP_TTL_SEC,
    TempMediaManager,
    is_managed_temp_name,
    temp_policy_defaults,
    validate_temp_policy,
)
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.tts_client import GPTSoVITSClient
from qq_voice_bridge.worker import BridgeWorker

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
BASE_TS = 1_700_000_000.0


def _write(path: Path, size: int = 64, *, mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _managed_names(outbox: Path) -> set[str]:
    return {p.name for p in outbox.iterdir() if p.is_file()}


def test_policy_defaults_and_validation_reject_bool_nan_and_out_of_range() -> None:
    defaults = temp_policy_defaults()
    assert defaults == {
        "ttl_sec": DEFAULT_TEMP_TTL_SEC,
        "max_bytes": DEFAULT_TEMP_MAX_BYTES,
        "cleanup_interval_sec": DEFAULT_TEMP_CLEANUP_INTERVAL_SEC,
        "orphan_tmp_ttl_sec": DEFAULT_TEMP_ORPHAN_TMP_TTL_SEC,
    }
    cfg = BridgeConfig(uncertain_file_retention_sec=120)
    from_cfg = temp_policy_defaults(cfg)
    assert from_cfg["ttl_sec"] == 120
    assert from_cfg["max_bytes"] == DEFAULT_TEMP_MAX_BYTES
    assert from_cfg["cleanup_interval_sec"] == DEFAULT_TEMP_CLEANUP_INTERVAL_SEC

    assert validate_temp_policy({"ttl_sec": 60, "max_bytes": 2 * 1024 * 1024}) == {
        "ttl_sec": 60,
        "max_bytes": 2 * 1024 * 1024,
    }
    invalid_patches = [
        {"ttl_sec": True},
        {"max_bytes": False},
        {"cleanup_interval_sec": True},
        {"orphan_tmp_ttl_sec": True},
        {"ttl_sec": 0},
        {"ttl_sec": 604801},
        {"max_bytes": 1048575},
        {"max_bytes": 10737418241},
        {"cleanup_interval_sec": 29},
        {"cleanup_interval_sec": 86401},
        {"orphan_tmp_ttl_sec": 0},
        {"orphan_tmp_ttl_sec": 86401},
        {"ttl_sec": float("nan")},
        {"ttl_sec": float("inf")},
        {"max_bytes": float("-inf")},
        {"ttl_sec": "60"},
        {"unknown": 1},
    ]
    for patch in invalid_patches:
        with pytest.raises(ValueError):
            validate_temp_policy(patch)


def test_managed_name_recognition_only_matches_temp_artifacts() -> None:
    for name in (
        "tts-abc.wav",
        ".tts-abc.wav.tmp",
        "draw-abc.png",
        "draw-abc.jpg",
        "draw-abc.webp",
        ".draw-abc.png.tmp",
    ):
        assert is_managed_temp_name(name)
    for name in (
        "ref_audio.wav",
        "model.ckpt",
        "notes.txt",
        "sticker.png",
        "training.wav",
        "subdir/tts-abc.wav",
        "tts-abc.wav.bak",
        ".hidden.tmp",
    ):
        assert not is_managed_temp_name(name)


def test_active_lease_blocks_ttl_cleanup_and_quota_eviction(tmp_path: Path) -> None:
    outbox = tmp_path / "outbox"
    manager = TempMediaManager(outbox)
    leased = _write(outbox / "tts-leased.wav", 100, mtime=BASE_TS)
    expired = _write(outbox / "tts-expired.wav", 100, mtime=BASE_TS)

    manager.acquire(leased)
    assert manager.is_leased(leased)
    assert manager.snapshot()["active_leases"] == 1

    removed = manager.cleanup(now=BASE_TS + 1000, ttl_sec=100, max_bytes=1)
    assert removed == 1
    assert leased.exists()
    assert not expired.exists()
    snapshot = manager.snapshot()
    assert snapshot["file_count"] == 1
    assert snapshot["cleaned_total"] == 1
    assert snapshot["quota_evicted_total"] == 0

    # Even an aggressive quota cannot evict the still-leased file.
    manager.cleanup(now=BASE_TS + 1000, ttl_sec=100_000, max_bytes=1)
    assert leased.exists()
    assert manager.snapshot()["quota_evicted_total"] == 0

    manager.release(leased)
    manager.cleanup(now=BASE_TS + 1000, ttl_sec=100_000, max_bytes=1)
    assert not leased.exists()
    assert manager.snapshot()["quota_evicted_total"] == 1


def test_lease_context_manager_refcounts_and_releases(tmp_path: Path) -> None:
    outbox = tmp_path / "outbox"
    manager = TempMediaManager(outbox)
    target = _write(outbox / "draw-lease.png", 80, mtime=BASE_TS)

    with manager.lease(target):
        assert manager.snapshot()["active_leases"] == 1
        with manager.lease(target):
            assert manager.snapshot()["active_leases"] == 2
            manager.cleanup(now=BASE_TS + 10_000, ttl_sec=1, max_bytes=1)
            assert target.exists()
        assert manager.snapshot()["active_leases"] == 1
        manager.cleanup(now=BASE_TS + 10_000, ttl_sec=1, max_bytes=1)
        assert target.exists()
    assert manager.snapshot()["active_leases"] == 0
    manager.cleanup(now=BASE_TS + 10_000, ttl_sec=1, max_bytes=1)
    assert not target.exists()


def test_startup_orphan_tmp_recovery_after_simulated_crash(tmp_path: Path) -> None:
    outbox = tmp_path / "outbox"
    manager = TempMediaManager(outbox)
    now = BASE_TS + 100_000
    orphan_tmp_wav = _write(outbox / ".tts-crashed.wav.tmp", 40, mtime=now)
    orphan_tmp_draw = _write(outbox / ".draw-crashed.png.tmp", 40, mtime=now)
    expired_wav = _write(outbox / "tts-old.wav", 40, mtime=BASE_TS)
    expired_draw = _write(outbox / "draw-old.png", 40, mtime=BASE_TS)
    fresh_wav = _write(outbox / "tts-fresh.wav", 40, mtime=now)
    fresh_draw = _write(outbox / "draw-fresh.webp", 40, mtime=now)
    leased_tmp = _write(outbox / ".tts-active.wav.tmp", 40, mtime=now)
    ref_audio = _write(outbox / "ref_audio.wav", 40, mtime=BASE_TS)
    model = _write(outbox / "model.ckpt", 40, mtime=BASE_TS)
    notes = _write(outbox / "notes.txt", 40, mtime=BASE_TS)
    manual = _write(outbox / "manual.wav", 40, mtime=BASE_TS)

    manager.acquire(leased_tmp)
    removed = manager.recover_orphans(now=now)

    assert removed == 4
    for path in (orphan_tmp_wav, orphan_tmp_draw, expired_wav, expired_draw):
        assert not path.exists()
    for path in (fresh_wav, fresh_draw, leased_tmp, ref_audio, model, notes, manual):
        assert path.exists()
    snapshot = manager.snapshot()
    assert snapshot["orphan_cleaned_total"] == 4
    assert snapshot["active_leases"] == 1
    assert snapshot["file_count"] == 3  # fresh_wav, fresh_draw, leased_tmp
    assert _managed_names(outbox) == {
        "tts-fresh.wav",
        "draw-fresh.webp",
        ".tts-active.wav.tmp",
        "ref_audio.wav",
        "model.ckpt",
        "notes.txt",
        "manual.wav",
    }


def test_disk_quota_evicts_oldest_nonleased_and_preserves_nonmanaged(tmp_path: Path) -> None:
    outbox = tmp_path / "outbox"
    manager = TempMediaManager(outbox)
    oldest = _write(outbox / "tts-oldest.wav", 400, mtime=BASE_TS + 1000)
    leased_middle = _write(outbox / "tts-middle.wav", 400, mtime=BASE_TS + 2000)
    newest = _write(outbox / "tts-newest.wav", 400, mtime=BASE_TS + 3000)
    draw_old = _write(outbox / "draw-old.png", 400, mtime=BASE_TS + 1500)
    non_managed = [
        _write(outbox / "ref_audio.wav", 400, mtime=BASE_TS),
        _write(outbox / "model.ckpt", 400, mtime=BASE_TS),
        _write(outbox / "notes.txt", 400, mtime=BASE_TS),
    ]
    manager.acquire(leased_middle)

    removed = manager.cleanup(now=BASE_TS + 10_000, ttl_sec=100_000, max_bytes=800)

    assert removed == 2
    assert not oldest.exists()
    assert not draw_old.exists()
    assert leased_middle.exists()
    assert newest.exists()
    for path in non_managed:
        assert path.exists()
    snapshot = manager.snapshot()
    assert snapshot["quota_evicted_total"] == 2
    assert snapshot["cleaned_total"] == 0
    assert snapshot["total_bytes"] == 800


def test_cleanup_honours_orphan_tmp_ttl_and_hot_settings(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_temp_policy({
        "ttl_sec": 100,
        "max_bytes": 2 * 1024 * 1024,
        "orphan_tmp_ttl_sec": 50,
    })
    manager = TempMediaManager(cfg.outbox_dir, settings=settings, config=cfg)
    now = BASE_TS + 1000
    old_wav = _write(cfg.outbox_dir / "tts-old.wav", 20, mtime=now - 150)
    fresh_wav = _write(cfg.outbox_dir / "tts-fresh.wav", 20, mtime=now - 60)
    old_tmp = _write(cfg.outbox_dir / ".tts-old.wav.tmp", 20, mtime=now - 60)
    fresh_tmp = _write(cfg.outbox_dir / ".draw-fresh.png.tmp", 20, mtime=now - 10)

    assert manager.cleanup(now=now) == 2
    assert not old_wav.exists()
    assert not old_tmp.exists()
    assert fresh_wav.exists()
    assert fresh_tmp.exists()

    # Policy changes are hot-applied without recreating the manager.
    settings.set_temp_policy({"ttl_sec": 30})
    assert manager.policy()["ttl_sec"] == 30
    assert manager.cleanup(now=now) == 1
    assert not fresh_wav.exists()
    assert fresh_tmp.exists()


def test_snapshot_is_path_free_and_has_expected_fields(tmp_path: Path) -> None:
    outbox = tmp_path / "secret-host-dir" / "outbox"
    manager = TempMediaManager(outbox)
    _write(outbox / "tts-one.wav", 12)
    snapshot = manager.snapshot()
    assert set(snapshot) == {
        "file_count",
        "total_bytes",
        "active_leases",
        "max_bytes",
        "ttl_sec",
        "cleaned_total",
        "quota_evicted_total",
        "orphan_cleaned_total",
        "last_cleanup_at",
    }
    assert snapshot["file_count"] == 1
    assert snapshot["total_bytes"] == 12
    assert snapshot["active_leases"] == 0
    assert snapshot["last_cleanup_at"] is None
    serialized = json.dumps(snapshot)
    assert str(outbox) not in serialized
    assert "secret-host-dir" not in serialized


def test_settings_temp_policy_persistence_validation_and_legacy_json(tmp_path: Path) -> None:
    path = tmp_path / "account_modes.json"
    path.write_text('{"account_modes": {"123": "voice"}}', encoding="utf-8")
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=path,
        uncertain_file_retention_sec=3600,
        temp_max_bytes=4 * 1024 * 1024,
        temp_cleanup_interval_sec=120,
    )
    store = AccountSettingsStore(path)
    legacy_policy = store.get_temp_policy(cfg)
    assert legacy_policy == {
        "ttl_sec": 3600,
        "max_bytes": 4 * 1024 * 1024,
        "cleanup_interval_sec": 120,
        "orphan_tmp_ttl_sec": DEFAULT_TEMP_ORPHAN_TMP_TTL_SEC,
    }
    assert store.get_mode("123") == "voice"

    saved = store.set_temp_policy({"ttl_sec": 7200, "max_bytes": 8 * 1024 * 1024})
    assert saved["ttl_sec"] == 7200 and saved["max_bytes"] == 8 * 1024 * 1024
    assert saved["cleanup_interval_sec"] == DEFAULT_TEMP_CLEANUP_INTERVAL_SEC

    reloaded = AccountSettingsStore(path)
    assert reloaded.get_mode("123") == "voice"
    persisted = reloaded.get_temp_policy(cfg)
    assert persisted["ttl_sec"] == 7200
    assert persisted["max_bytes"] == 8 * 1024 * 1024
    assert persisted["cleanup_interval_sec"] == 120

    before = path.read_bytes()
    for invalid in (
        {"ttl_sec": True},
        {"ttl_sec": 0},
        {"ttl_sec": 604801},
        {"ttl_sec": float("nan")},
        {"max_bytes": 1024},
        {"max_bytes": 10737418241},
        {"max_bytes": False},
        {"cleanup_interval_sec": 29},
        {"cleanup_interval_sec": float("inf")},
        {"orphan_tmp_ttl_sec": 0},
        {"orphan_tmp_ttl_sec": 86401},
        {"unknown": 1},
    ):
        with pytest.raises(ValueError):
            reloaded.set_temp_policy(invalid)
        assert path.read_bytes() == before


def test_bridge_config_temp_defaults_and_validation(tmp_path: Path) -> None:
    cfg = BridgeConfig(outbox_dir=tmp_path / "outbox")
    assert cfg.temp_max_bytes == DEFAULT_TEMP_MAX_BYTES
    assert cfg.temp_cleanup_interval_sec == DEFAULT_TEMP_CLEANUP_INTERVAL_SEC
    cfg.validate()

    for bad in (
        {"temp_max_bytes": True},
        {"temp_max_bytes": 1024},
        {"temp_max_bytes": 10737418241},
        {"temp_max_bytes": float("nan")},
        {"temp_cleanup_interval_sec": 29},
        {"temp_cleanup_interval_sec": 86401},
        {"temp_cleanup_interval_sec": True},
        {"temp_cleanup_interval_sec": float("inf")},
    ):
        with pytest.raises(ValueError):
            replace(cfg, **bad).validate()


@pytest.mark.asyncio
async def test_private_chat_voice_is_deleted_immediately_and_never_cached(tmp_path: Path) -> None:
    cfg = replace(
        _cfg(tmp_path),
        tts_ref_audio="ref.wav",
        tts_ref_text="ref text",
        tts_emotion_refs_file=tmp_path / "refs.json",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice", active_account_id="10001")
    manager = TempMediaManager(cfg.outbox_dir, settings=settings, config=cfg)

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=pcm_wav(100))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(
            cfg, http, settings=settings, temp_manager=manager,
        )
        assert client.temp_manager is manager
        transport = FakeTransport()
        worker = BridgeWorker(cfg, settings, FakeLLM(), client, transport)
        await worker.process_one(_task("say", "私聊语音"))

    assert len(transport.sent_voices) == 1
    sent_path = transport.sent_voices[0][2]
    assert not sent_path.exists()
    assert list(cfg.outbox_dir.iterdir()) == []
    snapshot = manager.snapshot()
    assert snapshot["file_count"] == 0
    assert snapshot["active_leases"] == 0
    assert str(cfg.outbox_dir) not in worker.recent_logs()[0]["detail"]
    for cache_file in (cfg.memory_file, cfg.settings_file):
        if cache_file.exists():
            assert sent_path.name not in cache_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_private_chat_uncertain_voice_stays_isolated_then_retention_cleanup(
    tmp_path: Path,
) -> None:
    cfg = replace(
        _cfg(tmp_path),
        tts_ref_audio="ref.wav",
        tts_ref_text="ref text",
        tts_emotion_refs_file=tmp_path / "refs.json",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "voice", active_account_id="10001")
    manager = TempMediaManager(cfg.outbox_dir, settings=settings, config=cfg)

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=pcm_wav(100))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(cfg, http, settings=settings, temp_manager=manager)
        transport = FakeTransport()
        transport.raise_uncertain_on_voice = True
        worker = BridgeWorker(cfg, settings, FakeLLM(), client, transport)
        await worker.process_one(_task("say", "未确认的私聊语音"))

    files = list(cfg.outbox_dir.glob("tts-*.wav"))
    assert len(files) == 1 and files[0].exists()
    assert manager.snapshot()["active_leases"] == 0
    assert worker.recent_logs()[0]["status"] == "send_uncertain"

    # The isolated uncertain file is still subject to retention cleanup.
    removed = manager.cleanup_expired_files(retention_sec=1, now=time.time() + 10)
    assert removed == 1
    assert not files[0].exists()


@pytest.mark.asyncio
async def test_tts_and_image_gen_lease_tmp_during_atomic_write(tmp_path: Path) -> None:
    cfg = replace(
        _cfg(tmp_path),
        tts_ref_audio="ref.wav",
        tts_ref_text="ref text",
        tts_emotion_refs_file=tmp_path / "refs.json",
    )
    manager = TempMediaManager(cfg.outbox_dir, settings=None, config=cfg)
    observed: list[bool] = []
    real_write_bytes = Path.write_bytes

    def spy_write_bytes(self: Path, data: bytes) -> int:
        observed.append(manager.is_leased(self))
        return real_write_bytes(self, data)

    original = Path.write_bytes
    Path.write_bytes = spy_write_bytes  # type: ignore[method-assign]
    try:
        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=pcm_wav(100))

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            client = GPTSoVITSClient(cfg, http, temp_manager=manager)
            wav = await client.synthesize("你好")
        assert wav.exists()
        client.cleanup_file(wav)
        assert manager.snapshot()["active_leases"] == 0

        image_client = ImageGenClient(
            provider="openai",
            api_key="k",
            model="m",
            outbox_dir=cfg.outbox_dir,
            temp_manager=manager,
        )
        image = image_client._persist_image_atomic(PNG_BYTES, ".png")
        assert image.exists()
        image_client.cleanup_file(image)
        assert manager.snapshot()["active_leases"] == 0
    finally:
        Path.write_bytes = original  # type: ignore[method-assign]

    assert observed and all(observed)


def test_image_gen_cleanup_error_is_sanitized_with_temp_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    outbox = tmp_path / "secret-outbox"
    manager = TempMediaManager(outbox)
    client = ImageGenClient(
        provider="openai", api_key="k", model="m", outbox_dir=outbox, temp_manager=manager
    )

    def failing_replace(src, dst):
        raise OSError("replace failed at C:/secret/path")

    monkeypatch.setattr("qq_voice_bridge._image_gen.os.replace", failing_replace)
    with pytest.raises(ImageGenError):
        client._persist_image_atomic(PNG_BYTES, ".png")
    assert manager.snapshot()["active_leases"] == 0
    assert str(outbox) not in caplog.text
