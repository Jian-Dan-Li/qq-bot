from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest
from dotenv import load_dotenv

from qq_voice_bridge import config
from qq_voice_bridge.config import DEFAULT_PERSONA, BridgeConfig


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    for field in fields(BridgeConfig):
        name = field.name.upper()
        # Register even initially absent keys so dotenv writes are undone.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)

    fixture_path = tmp_path / "bridge-settings"
    calls = []

    def load_fixture(*, dotenv_path=None, override):
        calls.append((dotenv_path, override))
        if dotenv_path is None:
            return False
        assert Path(dotenv_path) == fixture_path
        return load_dotenv(dotenv_path=fixture_path, override=override)

    monkeypatch.setattr(config, "load_dotenv", load_fixture)
    return fixture_path, calls


def test_from_env_uses_dataclass_defaults(isolated_environment):
    _, calls = isolated_environment

    assert BridgeConfig.from_env() == BridgeConfig()
    assert calls == [(None, False)]
    assert BridgeConfig().bot_trigger_keywords == frozenset({"小星喵"})
    assert "小星喵" in DEFAULT_PERSONA


@pytest.mark.parametrize("value, expected", [("小雨,星星", {"小雨", "星星"}), ("", set())])
def test_explicit_trigger_replaces_default(monkeypatch, value, expected):
    monkeypatch.setenv("BOT_TRIGGER_KEYWORDS", value)
    assert BridgeConfig.from_env().bot_trigger_keywords == expected


@pytest.mark.parametrize("as_string", [False, True])
def test_explicit_config_file_and_environment_precedence(
    isolated_environment, monkeypatch, as_string
):
    path, calls = isolated_environment
    path.write_text(
        'ONEBOT_TOKEN="fixture#token" # trailing comment\n'
        "ADMIN_PORT=1234\n"
        "MEMORY_MAX_TURNS=3\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ADMIN_PORT", " 4321 ")

    cfg = BridgeConfig.from_env(str(path) if as_string else path)

    assert cfg.onebot_token == "fixture#token"
    assert cfg.admin_port == 4321
    assert cfg.memory_max_turns == 3
    assert calls == [(str(path) if as_string else path, False)]


@pytest.mark.parametrize(
    ("provider", "model", "key_name"),
    [
        (" GeMiNi ", "gemini-2.5-flash", "GEMINI_API_KEY"),
        (" OPENAI ", "gpt-4o-mini", "OPENAI_API_KEY"),
        (" DeepSeek ", "deepseek-chat", "DEEPSEEK_API_KEY"),
    ],
)
def test_provider_defaults_and_active_key(monkeypatch, provider, model, key_name):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    for name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.setenv(name, f" {name}-fixture ")
    cfg = BridgeConfig.from_env()

    assert cfg.llm_provider == provider.strip().lower()
    assert cfg.llm_model == model
    assert cfg.active_llm_api_key() == f"{key_name}-fixture"


def test_env_converts_values_and_accepts_inclusive_limits(monkeypatch, tmp_path):
    path = tmp_path / "memory.json"
    for name, value in {
        "ONEBOT_ACTION_TIMEOUT_SEC": " 1e-1 ",
        "ALLOWED_PRIVATE_QQ": " 001, 2, 001,, ",
        "ALLOWED_GROUP_IDS": " 3, ,3 ",
        "GROUP_VIP_QQ": "2, 4",
        "BOT_TRIGGER_KEYWORDS": " , ",
        "GROUP_CHIME_PROB": "0",
        "STICKER_PROB": "1",
        "MEMORY_MAX_TURNS": "1",
        "MEMORY_TTL_SEC": " 60 ",
        "MEMORY_FILE": f" {path} ",
        "MAX_PENDING_QUEUE": "0",
        "ADMIN_HOST": " ::1 ",
        "ADMIN_PORT": "1",
        "VOICE_LANGUAGE": " JA ",
        "LLM_MODEL": " custom-model ",
        "GEMINI_BASE_URL": " https://gemini.example/// ",
    }.items():
        monkeypatch.setenv(name, value)

    cfg = BridgeConfig.from_env()

    assert type(cfg.onebot_action_timeout_sec) is float
    assert cfg.onebot_action_timeout_sec == 0.1
    assert cfg.allowed_private_qq == frozenset({"001", "2"})
    assert cfg.allowed_group_ids == frozenset({"3"})
    assert cfg.group_vip_qq == frozenset({"2", "4"})
    assert cfg.effective_group_vip_qq() == frozenset({"001", "2", "4"})
    assert cfg.bot_trigger_keywords == frozenset()
    assert (cfg.group_chime_prob, cfg.sticker_prob) == (0.0, 1.0)
    assert type(cfg.memory_ttl_sec) is int
    assert (cfg.memory_max_turns, cfg.memory_ttl_sec, cfg.max_pending_queue) == (1, 60, 0)
    assert cfg.memory_file == path
    assert (cfg.admin_host, cfg.admin_port, cfg.voice_language) == ("::1", 1, "ja")
    assert cfg.llm_model == "custom-model"
    assert cfg.gemini_base_url == "https://gemini.example"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", True),
        (" TrUe ", True),
        ("YES", True),
        ("on", True),
        ("0", False),
        (" FaLsE ", False),
        ("NO", False),
        ("off", False),
        ("unknown", True),
        ("  ", True),
    ],
)
def test_boolean_tokens_and_fallback(monkeypatch, value, expected):
    monkeypatch.setenv("NATURAL_CHAT_ENABLED", value)

    assert BridgeConfig.from_env().natural_chat_enabled is expected


@pytest.mark.parametrize("key,value", [
    ("TTS_TIMEOUT_SEC", "NaN"), ("TTS_TIMEOUT_SEC", "inf"), ("TTS_TIMEOUT_SEC", "0"),
    ("LLM_TIMEOUT_SEC", "-inf"), ("TTS_TOP_K", "101"), ("TTS_SAMPLE_STEPS", "101"),
])
def test_reject_invalid_generation_limits(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        BridgeConfig.from_env()


def test_whitespace_only_values_use_defaults(monkeypatch):
    for name in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "OPENAI_BASE_URL",
        "BOT_PERSONA",
        "VOICE_LANGUAGE",
        "MEMORY_FILE",
        "MEMORY_TTL_SEC",
        "ONEBOT_ACTION_TIMEOUT_SEC",
        "ADMIN_HOST",
    ):
        monkeypatch.setenv(name, " \t ")

    assert BridgeConfig.from_env() == BridgeConfig(bot_persona=DEFAULT_PERSONA)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("MEMORY_MAX_TURNS", "1.5", "invalid literal"),
        ("LLM_TIMEOUT_SEC", "slow", "could not convert string to float"),
        ("MEMORY_TTL_SEC", "59", "Expected integer >= 60"),
        ("MAX_PENDING_QUEUE", "-1", "Expected integer >= 0"),
        ("ADMIN_PORT", "0", "Expected integer >= 1"),
        ("ONEBOT_ACTION_TIMEOUT_SEC", "0.09", "Expected float >= 0.1"),
        ("POKE_BACK_PROB", "-0.01", "Expected float >= 0.0"),
        ("GROUP_CHIME_PROB", "1.01", "Expected float <= 1.0"),
        ("OCCASIONAL_VOICE_PROB", "nan", "Expected finite float"),
        ("LLM_PROVIDER", "unsupported", "LLM_PROVIDER must be"),
        ("ADMIN_HOST", "0.0.0.0", "ADMIN_HOST must bind to loopback"),
        ("VOICE_LANGUAGE", "en", "VOICE_LANGUAGE must be"),
    ],
)
def test_invalid_config_raises_value_error(monkeypatch, name, value, message):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=message):
        BridgeConfig.from_env()


@pytest.mark.parametrize("kwargs", [
    {"tts_top_k": 101}, {"tts_sample_steps": 101}, {"tts_timeout_sec": float("inf")},
    {"tts_timeout_sec": float("nan")}, {"tts_timeout_sec": 0},
])
def test_validate_direct_tts_config(kwargs):
    with pytest.raises(ValueError):
        BridgeConfig(**kwargs).validate()


def test_unsupported_provider_has_no_active_key():
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        BridgeConfig(llm_provider="unsupported").active_llm_api_key()


def test_admin_allowed_hosts_normalizes_entries(monkeypatch):
    monkeypatch.setenv("ADMIN_ALLOWED_HOSTS", " Phone.Example ,phone.example, 192.0.2.1, [2001:DB8::1],::1")
    assert BridgeConfig.from_env().admin_allowed_hosts == {
        "phone.example", "192.0.2.1", "2001:db8::1", "::1",
    }


@pytest.mark.parametrize("entry", [
    "*", "*.example", "admin.example:443", "https://admin.example", "admin.example/path",
    "a\tb", "trailing,", "a,,b", "a" * 64, "end-.test",
    "a b", "foo..test", "-admin.test", "user@admin.test", "999.0.2.1",
    "[::1]:443", "[example]", "fe80::1%eth0",
])
def test_admin_allowed_hosts_rejects_invalid_entries(monkeypatch, entry):
    monkeypatch.setenv("ADMIN_ALLOWED_HOSTS", f"valid.test,{entry}")
    with pytest.raises(ValueError, match="ADMIN_ALLOWED_HOSTS"):
        BridgeConfig.from_env()


@pytest.mark.parametrize("url,token,allowed", [
    ("ws://gateway.example/onebot", "synthetic-token", False),
    ("ws://localhost.example/onebot", "synthetic-token", False),
    ("ws://gateway.example/onebot", "", True),
    ("wss://gateway.example/onebot", "synthetic-token", True),
    ("ws://127.0.0.1:3001", "synthetic-token", True),
    ("ws://localhost:3001", "synthetic-token", True),
    ("ws://[::1]:3001", "synthetic-token", True),
])
def test_onebot_bearer_transport_config(monkeypatch, url, token, allowed):
    monkeypatch.setenv("ONEBOT_WS_URL", url)
    monkeypatch.setenv("ONEBOT_TOKEN", token)
    if allowed:
        assert BridgeConfig.from_env().onebot_ws_url == url
    else:
        with pytest.raises(ValueError, match="wss:// or a loopback") as error:
            BridgeConfig.from_env()
        assert token not in str(error.value)


def test_from_env_validates_agy_model_even_when_disabled(monkeypatch):
    monkeypatch.setenv("AGY_MODEL", "invalid model")
    monkeypatch.setenv("AGY_ENABLED", "false")
    with pytest.raises(ValueError, match="AGY_MODEL"):
        BridgeConfig.from_env()
