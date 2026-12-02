from __future__ import annotations

from pathlib import Path
import pytest

from qq_voice_bridge.settings import AccountMismatchError, AccountSettingsStore


def test_default_mode_and_persistence_across_restart(tmp_path: Path) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path)

    assert store.get_mode("123456789") == "text"
    mode_a, ver_a = store.set_mode("123456789", "voice", active_account_id="123456789")
    mode_b, ver_b = store.set_mode("987654321", "text", active_account_id="987654321")
    assert (mode_a, ver_a) == ("voice", 1)
    assert (mode_b, ver_b) == ("text", 1)

    # Simulate process restart
    reloaded = AccountSettingsStore(path)
    assert reloaded.get_mode("123456789") == "voice"
    assert reloaded.get_mode("987654321") == "text"
    assert reloaded.get_mode("555555555") == "text"


def test_rejects_invalid_mode_and_account_mismatch(tmp_path: Path) -> None:
    store = AccountSettingsStore(tmp_path / "account_modes.json")

    with pytest.raises(ValueError):
        store.set_mode("123456789", "audio", active_account_id="123456789")

    with pytest.raises(AccountMismatchError):
        store.set_mode("123456789", "voice", active_account_id="987654321")

    assert store.get_mode("123456789") == "text"


def test_atomic_write_failure_preserves_memory_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AccountSettingsStore(tmp_path / "account_modes.json")
    store.set_mode("123456789", "text", active_account_id="123456789")

    def boom(_modes: dict[str, str]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store, "_write_atomic", boom)
    with pytest.raises(OSError):
        store.set_mode("123456789", "voice", active_account_id="123456789")

    assert store.get_mode("123456789") == "text"
    assert store.get_version("123456789") == 1
