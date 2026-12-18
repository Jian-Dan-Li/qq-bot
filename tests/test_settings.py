from __future__ import annotations

import json
from pathlib import Path

import pytest

from qq_voice_bridge import settings
from qq_voice_bridge.config import BridgeConfig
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


def test_group_policy_merges_defaults_and_survives_other_settings_writes(tmp_path: Path) -> None:
    path = tmp_path / "modes.json"
    path.write_text('{"account_modes": {"123": "voice"}}', encoding="utf-8")
    store = AccountSettingsStore(path)
    config = BridgeConfig(group_chime_enabled=True, group_cooldown_sec=17)
    assert store.get_group_policies() == {}
    store.set_group_policy("88", {"muted": True, "chime_prob": 0.3})
    store.set_group_policy("99", {"other_cooldown_sec": 120})
    store.set_persona("updated")
    store = AccountSettingsStore(path)
    assert store.get_mode("123") == "voice"
    snapshot = store.get_group_policies()
    snapshot["88"]["muted"] = False
    effective = store.resolve_group_policy("88", config)
    assert effective.muted and effective.chime_enabled
    assert effective.chime_prob == 0.3 and effective.vip_cooldown_sec == 17
    store.set_group_policy("88", {"keyword_enabled": False})
    assert store.get_group_policies()["88"] == {"keyword_enabled": False}
    store.reset_group_policy("88")
    assert store.resolve_group_policy("88", config).keyword_enabled
    assert AccountSettingsStore(path).get_group_policies() == {"99": {"other_cooldown_sec": 120}}


@pytest.mark.parametrize(("group_id", "overrides"), [
    ("", {}), ("８８", {}), ("88 ", {}), (88, {}), ("88", []),
    ("88", {"extra": True}), ("88", {"muted": 1}),
    ("88", {"chime_min_msgs": True}), ("88", {"chime_min_msgs": 1.0}),
    ("88", {"chime_min_msgs": 0}), ("88", {"chime_prob": False}),
    ("88", {"chime_prob": float("nan")}), ("88", {"chime_prob": 1.1}),
    ("88", {"vip_cooldown_sec": float("inf")}), ("88", {"repeat_cooldown_sec": -1}),
    ("88", {"other_cooldown_sec": 10**400}),
])
def test_group_policy_rejects_invalid_updates(tmp_path: Path, group_id, overrides) -> None:
    store = AccountSettingsStore(tmp_path / "modes.json")
    with pytest.raises(ValueError):
        store.set_group_policy(group_id, overrides)
    assert not store.path.exists()


def test_group_policy_load_salvages_valid_fields(tmp_path: Path, caplog) -> None:
    path = tmp_path / "modes.json"
    path.write_text(json.dumps({"group_policies": {
        "88": {"muted": True, "chime_prob": float("nan"), "extra": 1},
        "99": False, "９９": {"muted": True}, "77": {"chime_min_msgs": True},
    }}), encoding="utf-8")
    assert AccountSettingsStore(path).get_group_policies() == {"88": {"muted": True}}
    assert caplog.text.count("Ignoring invalid group policy") == 5


def test_group_policy_failed_replace_preserves_disk_and_memory(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "modes.json"
    path.write_text("{", encoding="utf-8")
    store = AccountSettingsStore(path)
    assert store.get_group_policies() == {}
    path.write_text('{"group_policies": {"99": {"muted": true}}}', encoding="utf-8")
    store.set_group_policy("88", {"muted": True})
    original = path.read_bytes()

    def fail_replace(source, destination):
        assert json.loads(source.read_bytes())["group_policies"] == {"99": {"muted": True}}
        assert destination == path
        raise OSError("replace failed")

    monkeypatch.setattr(settings.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        store.reset_group_policy("88")
    assert path.read_bytes() == original
    assert store.get_group_policies() == {"88": {"muted": True}, "99": {"muted": True}}
    assert list(tmp_path.iterdir()) == [path]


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



def test_settings_persist_together_and_reload(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "account_modes.json"
    store = AccountSettingsStore(path)
    store.set_mode(" 123 ", "both", occasional_voice_prob=0.375, voice_language=" JA ")
    store.set_persona("  用简短的中文回答。  ")
    store.set_sticker_settings(enabled=False, prob=0.625)

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "account_modes": {"123": "both"},
        "occasional_voice_prob": 0.375,
        "voice_language": "ja",
        "sticker_enabled": False,
        "sticker_prob": 0.625,
        "persona": "用简短的中文回答。",
    }
    reloaded = AccountSettingsStore(path)
    assert reloaded.snapshot() == {"123": "both"}
    assert reloaded.get_occasional_voice_prob() == 0.375
    assert reloaded.get_voice_language() == "ja"
    assert reloaded.get_sticker_enabled() is False
    assert reloaded.get_sticker_prob() == 0.625
    assert reloaded.get_persona() == "用简短的中文回答。"


def test_load_keeps_defaults_for_invalid_optional_fields(tmp_path: Path) -> None:
    path = tmp_path / "account_modes.json"
    path.write_text(
        json.dumps(
            {
                "account_modes": {"123": "voice"},
                "persona": "  ",
                "occasional_voice_prob": 1.1,
                "voice_language": "invalid",
                "sticker_enabled": "false",
                "sticker_prob": -0.1,
            }
        ),
        encoding="utf-8",
    )

    store = AccountSettingsStore(
        path,
        default_persona="Fallback persona",
        default_voice_prob=0.4,
        default_voice_language="ja",
        default_sticker_enabled=True,
        default_sticker_prob=0.6,
    )

    assert store.snapshot() == {"123": "voice"}
    assert store.get_persona() == "Fallback persona"
    assert store.get_occasional_voice_prob() == 0.4
    assert store.get_voice_language() == "ja"
    assert store.get_sticker_enabled() is True
    assert store.get_sticker_prob() == 0.6


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b'{"account_modes": ',
        b"\xff\xfe",
        b"[]",
    ],
    ids=["truncated-json", "invalid-utf8", "non-object-root"],
)
def test_malformed_settings_json_falls_back_to_defaults(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    path = tmp_path / "account_modes.json"
    path.write_bytes(raw_bytes)

    store = AccountSettingsStore(
        path,
        default_persona="Fallback persona",
        default_voice_prob=0.4,
        default_voice_language="ja",
        default_sticker_enabled=False,
        default_sticker_prob=0.6,
    )

    assert store.snapshot() == {}
    assert store.get_mode("123") == "text"
    assert store.get_persona() == "Fallback persona"
    assert store.get_occasional_voice_prob() == 0.4
    assert store.get_voice_language() == "ja"
    assert store.get_sticker_enabled() is False
    assert store.get_sticker_prob() == 0.6
    # Corrupt file is preserved untouched on read until a valid write replaces it.
    assert path.read_bytes() == raw_bytes


def test_load_skips_invalid_account_modes_and_bool_probabilities(tmp_path: Path) -> None:
    path = tmp_path / "account_modes.json"
    path.write_text(
        json.dumps(
            {
                "account_modes": {"123": "voice", "456": "invalid_mode", "": "both"},
                "occasional_voice_prob": True,
                "sticker_prob": False,
            }
        ),
        encoding="utf-8",
    )

    store = AccountSettingsStore(
        path,
        default_voice_prob=0.3,
        default_sticker_prob=0.5,
    )

    assert store.snapshot() == {"123": "voice"}
    assert store.get_mode("456") == "text"
    assert store.get_occasional_voice_prob() == 0.3
    assert store.get_sticker_prob() == 0.5


def test_set_mode_increments_per_account_and_rejects_stale_account(tmp_path: Path) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path)

    assert store.get_mode_and_version(" 123 ") == ("text", 0)
    assert store.set_mode(" 123 ", "voice", active_account_id="123") == ("voice", 1)
    assert store.set_mode("456", "both") == ("both", 1)
    assert store.set_mode("123", "text_mostly", active_account_id=" 123 ") == ("text_mostly", 2)
    saved = path.read_bytes()

    with pytest.raises(AccountMismatchError, match="Active account changed"):
        store.set_mode("123", "text", active_account_id="456", occasional_voice_prob=0.9)

    assert store.get_mode_and_version("123") == ("text_mostly", 2)
    assert store.get_mode_and_version("456") == ("both", 1)
    assert store.get_occasional_voice_prob() == 0.25
    assert path.read_bytes() == saved


def test_set_persona_trims_and_accepts_max_length(tmp_path: Path) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path)
    persona = "猫" * 2000

    assert store.set_persona(f"  {persona}\n") == persona
    assert store.get_persona() == persona
    assert AccountSettingsStore(path).get_persona() == persona


@pytest.mark.parametrize("invalid", [" \n ", "猫" * 2001], ids=["blank", "too-long"])
def test_set_persona_rejects_invalid_values(tmp_path: Path, invalid: str) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path)
    store.set_persona("Existing persona")
    saved = path.read_bytes()

    with pytest.raises(ValueError):
        store.set_persona(invalid)

    assert store.get_persona() == "Existing persona"
    assert path.read_bytes() == saved


@pytest.mark.parametrize("prob", [0, 1])
def test_sticker_probability_accepts_endpoints(tmp_path: Path, prob: int) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path, default_sticker_enabled=False)

    enabled, normalized = store.set_sticker_settings(prob=prob)

    assert enabled is False
    assert type(normalized) is float
    assert normalized == prob
    reloaded = AccountSettingsStore(path)
    assert reloaded.get_sticker_enabled() is False
    assert reloaded.get_sticker_prob() == prob


@pytest.mark.parametrize("prob", [-0.001, 1.001, float("nan")], ids=["below", "above", "nan"])
def test_sticker_probability_rejects_invalid_values(tmp_path: Path, prob: float) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path)
    store.set_sticker_settings(enabled=False, prob=0.5)
    saved = path.read_bytes()

    with pytest.raises(ValueError, match="sticker_prob"):
        store.set_sticker_settings(enabled=True, prob=prob)

    assert store.get_sticker_enabled() is False
    assert store.get_sticker_prob() == 0.5
    assert path.read_bytes() == saved


def test_sticker_settings_round_probability_consistently_and_preserve_omitted_fields(
    tmp_path: Path,
) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path, default_sticker_enabled=False)

    assert store.set_sticker_settings(prob=0.1236) == (False, 0.124)
    assert store.get_sticker_prob() == 0.124
    assert store.set_sticker_settings(enabled=True) == (True, 0.124)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["sticker_enabled"] is True
    assert payload["sticker_prob"] == 0.124
    assert AccountSettingsStore(path).get_sticker_prob() == 0.124


def test_snapshot_is_a_detached_copy(tmp_path: Path) -> None:
    store = AccountSettingsStore(tmp_path / "account_modes.json")
    store.set_mode("123", "voice")
    snapshot = store.snapshot()
    store.set_mode("456", "both")

    assert snapshot == {"123": "voice"}
    snapshot.clear()
    assert store.snapshot() == {"123": "voice", "456": "both"}


def test_atomic_write_replaces_live_file_from_same_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path)
    store.set_mode("123", "text")
    previous = path.read_bytes()
    real_replace = settings.os.replace
    replacements: list[Path] = []

    def inspect_replace(source: Path, destination: Path) -> None:
        assert destination == path
        assert source != destination and source.parent == path.parent
        assert path.read_bytes() == previous
        assert json.loads(source.read_text(encoding="utf-8"))["account_modes"] == {"123": "voice"}
        replacements.append(source)
        real_replace(source, destination)

    monkeypatch.setattr(settings.os, "replace", inspect_replace)
    store.set_mode("123", "voice")

    assert len(replacements) == 1
    assert list(tmp_path.iterdir()) == [path]
    assert AccountSettingsStore(path).get_mode("123") == "voice"


def test_failed_atomic_replace_removes_temp_file_and_preserves_disk_and_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path)
    store.set_mode("123", "text")
    previous = path.read_bytes()

    def fail_replace(source: Path, destination: Path) -> None:
        assert source.is_file()
        assert destination == path
        raise OSError("replace failed")

    monkeypatch.setattr(settings.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        store.set_mode("123", "voice", occasional_voice_prob=0.9, voice_language="ja")

    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == previous
    assert store.get_mode_and_version("123") == ("text", 1)
    assert store.get_occasional_voice_prob() == 0.25
    assert store.get_voice_language() == "same"


def test_retries_unreadable_file_before_write(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    AccountSettingsStore(path).set_mode("1", "voice")
    original = path.read_bytes()

    def denied(*args, **kwargs):
        raise PermissionError("read denied")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", denied)
        store = AccountSettingsStore(path)
        with pytest.raises(OSError):
            store.set_persona("new")
        assert path.read_bytes() == original
    store.set_persona("new")
    assert AccountSettingsStore(path).get_mode("1") == "voice"


def test_rechecks_malformed_settings_before_replacement(tmp_path):
    path = tmp_path / "settings.json"
    path.write_bytes(b"{")
    store = AccountSettingsStore(path)
    path.write_text('{"account_modes": {"123": "voice"}}', encoding="utf-8")
    store.set_persona("updated")
    assert AccountSettingsStore(path).get_mode("123") == "voice"


def test_unhashable_modes_preserve_valid_accounts(tmp_path, caplog):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"account_modes": {"1": [], "2": {}, "3": "voice"}}))
    assert AccountSettingsStore(path).snapshot() == {"3": "voice"}
    assert caplog.text.count("Ignoring invalid reply mode") == 2


@pytest.mark.parametrize("tuning", [
    None, [], {"unknown": 1}, {"top_k": 0}, {"top_k": True}, {"top_k": 1.0},
    {"top_p": False}, {"top_p": 0.049}, {"temperature": float("nan")},
    {"temperature": 2.1}, {"speed_factor": float("inf")}, {"speed_factor": "1.0"},
    {"fragment_interval": 0}, {"repetition_penalty": 3.01}, {"use_aux_refs": 1},
    {"top_p": 10**400}, {"top_k": 101},
])
def test_reject_invalid_tts_tuning(tmp_path: Path, tuning) -> None:
    store = AccountSettingsStore(tmp_path / "settings.json")
    with pytest.raises(ValueError):
        store.set_tts_tuning(tuning)
    assert store.get_tts_tuning() == {}
    assert not store.path.exists()


@pytest.mark.parametrize("persona", ["a" * 2001, "\ud800", 123], ids=["long", "surrogate", "number"])
def test_load_ignores_invalid_persona_and_dangling_presets(tmp_path, persona):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "persona": persona, "tts_tuning": {"top_k": 100},
        "persona_presets": {"ok": "valid", "bad": "\ud800"},
        "group_policies": {
            "1": {"persona_preset": "missing", "muted": True},
            "2": {"persona_preset": "bad"},
            "3": {"persona_preset": "ok", "persona": "custom"},
            "4": {"persona_preset": "ok"},
        },
    }), encoding="utf-8")
    store = AccountSettingsStore(path, default_persona="fallback")
    assert store.get_persona() == "fallback"
    assert store.get_tts_tuning() == {"top_k": 100}
    store.save_persona_preset("missing", "later")
    assert AccountSettingsStore(path).get_group_policies() == {
        "1": {"muted": True}, "3": {"persona": "custom"}, "4": {"persona_preset": "ok"},
    }


def test_tuning_and_presets_persist_atomically(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "modes.json"
    path.write_text('{"account_modes":{"1":"both"}}', encoding="utf-8")
    store = AccountSettingsStore(path)
    assert store.get_tts_tuning() == store.get_persona_presets() == {}
    tuning = {"top_k": 1, "top_p": 0.05, "temperature": 2, "repetition_penalty": 0.5,
              "speed_factor": 2, "fragment_interval": 0.01, "use_aux_refs": False}
    store.set_tts_tuning(tuning)
    for name, text in [("", "x"), ("x" * 33, "x"), ("0", ""), ("0", "x" * 2001)]:
        with pytest.raises(ValueError):
            store.save_persona_preset(name, text)
    for i in range(20):
        store.save_persona_preset(str(i), "original")
    store.save_persona_preset("0", "updated")
    with pytest.raises(ValueError):
        store.save_persona_preset("21", "x")
    store.apply_persona_preset("0")
    store.set_group_policy("88", {"persona_preset": "0", "muted": True})
    store = AccountSettingsStore(path)
    assert store.get_mode("1") == "both"
    assert store.get_tts_tuning() == tuning
    assert store.get_persona() == store.get_persona_presets()["0"] == "updated"

    def fail(payload):
        raise OSError("disk full")

    monkeypatch.setattr(store, "_write_atomic", fail)
    with pytest.raises(OSError):
        store.delete_persona_preset("0")
    with pytest.raises(OSError):
        store.set_tts_tuning({})
    assert store.get_tts_tuning() == tuning
    assert store.get_persona_presets()["0"] == "updated"
    assert store.get_group_policies()["88"]["persona_preset"] == "0"


def test_corrupt_media_tools_preserves_other_settings_and_blocks_writes(tmp_path, caplog):
    path = tmp_path / "settings.json"
    raw = json.dumps({
        "media_tools": {"image_gen_enabled": 1},
        "account_modes": {"123": "voice"},
        "group_policies": {"88": {"muted": True}},
        "persona": "kept persona",
    })
    path.write_text(raw, encoding="utf-8")
    store = AccountSettingsStore(path, default_persona="fallback")
    assert "Invalid media_tools" in caplog.text
    assert store.snapshot() == {"123": "voice"}
    assert store.get_group_policies() == {"88": {"muted": True}}
    assert store.get_persona() == "kept persona"
    config = BridgeConfig()
    assert store.resolve_group_policy("88", config).muted is True
    media = store.get_media_tools(config)
    assert media["image_gen_enabled"] is False
    assert media["bilibili_enabled"] is False
    # Writes stay blocked so the corrupt media block is never overwritten.
    with pytest.raises(OSError):
        store.set_persona("new")
    assert path.read_text(encoding="utf-8") == raw
    # Fixing the file clears write protection on the next load attempt.
    path.write_text(json.dumps({
        "account_modes": {"123": "voice"},
        "group_policies": {"88": {"muted": True}},
        "persona": "kept persona",
    }), encoding="utf-8")
    store.set_persona("new")
    reloaded = AccountSettingsStore(path)
    assert reloaded.get_mode("123") == "voice"
    assert reloaded.get_group_policies() == {"88": {"muted": True}}
    assert reloaded.get_persona() == "new"


@pytest.mark.parametrize("value", [
    10**400, -(10**400), True, False, -1, 86401, float("inf"), float("nan"), "60",
])
def test_media_cooldown_rejects_invalid_without_overflow(tmp_path, value):
    store = AccountSettingsStore(tmp_path / "settings.json")
    with pytest.raises(ValueError):
        store.set_media_tools({"image_gen_user_cooldown_sec": value})
    assert not store.path.exists()


def test_group_policy_bilibili_default_follows_media_tools(tmp_path):
    path = tmp_path / "settings.json"
    config = BridgeConfig(bilibili_enabled=True)
    store = AccountSettingsStore(path)
    assert store.get_group_policy_defaults(config)["bilibili_enabled"] is True
    assert store.resolve_group_policy("88", config).bilibili_enabled is True
    store.set_media_tools({"bilibili_enabled": False})
    assert store.get_group_policy_defaults(config)["bilibili_enabled"] is False
    assert store.resolve_group_policy("88", config).bilibili_enabled is False
    store.set_group_policy("88", {"bilibili_enabled": True})
    assert store.resolve_group_policy("88", config).bilibili_enabled is True
    store.reset_group_policy("88")
    assert store.resolve_group_policy("88", config).bilibili_enabled is False


def test_deeply_nested_settings_blocks_writes_without_crashing(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("[" * 2000 + "]" * 2000, encoding="utf-8")
    store = AccountSettingsStore(path)
    assert store.snapshot() == {}
    with pytest.raises(OSError):
        store.set_persona("new")
