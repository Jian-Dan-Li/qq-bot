from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from ipaddress import IPv4Address, IPv6Address
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv

from ._voice_policy import validate_voice_policy, voice_policy_defaults
from ._media_temp import (
    DEFAULT_TEMP_CLEANUP_INTERVAL_SEC,
    DEFAULT_TEMP_MAX_BYTES,
    TEMP_CLEANUP_INTERVAL_MAX,
    TEMP_CLEANUP_INTERVAL_MIN,
    TEMP_MAX_BYTES_MAX,
    TEMP_MAX_BYTES_MIN,
    validate_temp_policy,
)

from ._llm_budget import DEFAULT_RETENTION_DAYS, MAX_RETENTION_DAYS, validate_retention_days
from ._image_gen import (
    MAX_IMAGE_GEN_BYTES,
    VALID_IMAGE_GEN_PROVIDERS,
    VALID_IMAGE_GEN_SCOPES,
    image_gen_base_url_origin,
    validate_image_gen_base_url,
)

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com"

DEFAULT_AGY_MODEL = "gemini-helium-low"

TTS_TOP_K_MAX = 100
TTS_SAMPLE_STEPS_MAX = 100


def validate_onebot_ws_url(url: str, token: str) -> str:
    """Validate the transport and return the endpoint safe to include in logs."""
    try:
        endpoint = urlsplit(url)
        host, port = endpoint.hostname, endpoint.port
    except ValueError:
        raise ValueError("ONEBOT_WS_URL has an invalid host or port.") from None
    if endpoint.scheme not in {"ws", "wss"} or not host:
        raise ValueError("ONEBOT_WS_URL must use ws:// or wss:// and include a host.")
    if (
        endpoint.scheme == "ws"
        and host not in {"127.0.0.1", "localhost", "::1"}
        and (token or endpoint.username is not None)
    ):
        raise ValueError("OneBot credentials require wss:// or a loopback WebSocket tunnel.")
    authority = f"[{host}]" if ":" in host else host
    if port is not None:
        authority += f":{port}"
    return urlunsplit((endpoint.scheme, authority, endpoint.path, "", ""))


def normalize_admin_hostname(host: str) -> str:
    """Return the canonical spelling of a DNS hostname or IP literal."""
    if not host.isascii() or "%" in host:
        raise ValueError("Invalid hostname")
    if host.startswith("[") and host.endswith("]"):
        return str(IPv6Address(host[1:-1]))
    if ":" in host:
        return str(IPv6Address(host))
    if re.fullmatch(r"[0-9.]+", host):
        return str(IPv4Address(host))
    host = host.lower()
    labels = host.removesuffix(".")
    if len(labels) > 253 or not all(
        re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
        for label in labels.split(".")
    ):
        raise ValueError("Invalid hostname")
    return host


def _parse_admin_allowed_hosts(raw: str | None) -> frozenset[str]:
    if not raw or not raw.strip():
        return frozenset()
    try:
        return frozenset(normalize_admin_hostname(item.strip()) for item in raw.split(","))
    except ValueError as exc:
        raise ValueError("ADMIN_ALLOWED_HOSTS requires exact hostnames or IP addresses") from exc


def _parse_id_set(raw: str | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset(item.strip() for item in raw.split(",") if item.strip())


def _parse_csv_tuple(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    seen: list[str] = []
    for item in raw.split(","):
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return tuple(seen)


def _parse_optional_int(
    raw: str | None, *, minimum: int = 1, maximum: int | None = None,
) -> int | None:
    if raw is None or not raw.strip():
        return None
    value = int(raw.strip())
    if value < minimum:
        raise ValueError(f"Expected integer >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"Expected integer <= {maximum}, got {value}")
    return value


def _parse_optional_float(
    raw: str | None,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float | None:
    if raw is None or not raw.strip():
        return None
    value = float(raw.strip())
    if not math.isfinite(value):
        raise ValueError(f"Expected finite float, got {value}")
    if value < minimum:
        raise ValueError(f"Expected float >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"Expected float <= {maximum}, got {value}")
    return value


def validate_memory_backup_policy(keep_count: int, max_age_days: int) -> None:
    if type(keep_count) is not int or not 1 <= keep_count <= 20:
        raise ValueError("keep_count 必须是 1 到 20 的整数。")
    if type(max_age_days) is not int or not 0 <= max_age_days <= 3650:
        raise ValueError("max_age_days 必须是 0 到 3650 的整数。")


def _parse_int(
    raw: str | None, default: int, *, minimum: int = 1, maximum: int | None = None,
) -> int:
    value = _parse_optional_int(raw, minimum=minimum, maximum=maximum)
    return default if value is None else value


def _parse_float(
    raw: str | None,
    default: float,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float:
    value = _parse_optional_float(raw, minimum=minimum, maximum=maximum)
    return default if value is None else value


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    return default


DEFAULT_BOT_NAME = "小星喵"
DEFAULT_PERSONA = (
    f"你叫{DEFAULT_BOT_NAME}，是一个活泼、温柔又有点俏皮的聊天伙伴。"
    "平时像真实朋友一样在 QQ 里自然聊天，口语化、简短接地气，不要像客服或百科全书。"
)


@dataclass(frozen=True)
class BridgeConfig:
    # OneBot 11
    onebot_ws_url: str = "ws://127.0.0.1:3001"
    onebot_token: str = ""
    expected_self_qq: str = ""
    onebot_action_timeout_sec: float = 15.0
    onebot_reconnect_delay_sec: float = 3.0

    # Access allowlists & conversation behavior
    allowed_private_qq: frozenset[str] = field(default_factory=frozenset)
    allowed_group_ids: frozenset[str] = field(default_factory=frozenset)
    group_vip_qq: frozenset[str] = field(default_factory=frozenset)
    ignored_bot_qq: frozenset[str] = field(default_factory=frozenset)
    natural_chat_enabled: bool = True
    group_cooldown_sec: float = 3.0
    group_other_cooldown_sec: float = 25.0
    group_at_crowd_window_sec: float = 45.0
    group_at_min_speakers: int = 2
    group_chime_enabled: bool = True
    group_chime_cooldown_sec: float = 300.0
    group_chime_prob: float = 0.12
    group_chime_min_msgs: int = 5
    bot_trigger_keywords: frozenset[str] = field(default_factory=lambda: frozenset({DEFAULT_BOT_NAME}))
    poke_enabled: bool = True
    poke_cooldown_sec: float = 15.0
    poke_back_prob: float = 0.35
    poke_back_cooldown_sec: float = 60.0
    group_summary_enabled: bool = True
    group_summary_cooldown_sec: float = 43200.0
    group_summary_default_count: int = 100
    group_summary_max_count: int = 300
    group_summary_buffer_size: int = 300
    group_repeat_enabled: bool = True
    group_repeat_min_senders: int = 3
    group_repeat_cooldown_sec: float = 60.0
    group_repeat_max_chars: int = 80

    # LLM & Persona
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"
    llm_fallback_model: str = ""
    gemini_api_key: str = ""
    openai_api_key: str = ""
    deepseek_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com"
    openai_base_url: str = "https://api.openai.com"
    deepseek_base_url: str = "https://api.deepseek.com"
    cf_aig_token: str = ""
    llm_timeout_sec: float = 30.0
    llm_max_context_chars: int = 12000
    llm_max_output_tokens: int = 1024
    max_reply_chars: int = 100
    bot_persona: str = DEFAULT_PERSONA

    # Hybrid voice & natural delivery behavior
    occasional_voice_prob: float = 0.25
    voice_language: str = "same"
    multi_bubble_enabled: bool = False
    multi_bubble_max_parts: int = 3
    multi_bubble_delay_sec: float = 0.65

    # Categorized local sticker/meme replies
    stickers_dir: Path = field(default_factory=lambda: Path("./data/stickers"))
    sticker_enabled: bool = True
    sticker_prob: float = 0.25
    sticker_cooldown_sec: float = 45.0

    # On-demand multimodal vision (Gemini inlineData)
    vision_enabled: bool = True
    vision_max_images: int = 2
    vision_max_bytes: int = 3 * 1024 * 1024

    # Multi-turn conversation memory
    memory_file: Path = field(default_factory=lambda: Path("./data/memory.json"))
    memory_max_turns: int = 10
    memory_ttl_sec: int = 7200

    # Long-term SQLite factual memory (private chats + opted-in core groups)
    long_memory_enabled: bool = True
    long_memory_file: Path = field(default_factory=lambda: Path("./data/long_memory.db"))
    long_memory_max_facts: int = 200
    long_memory_recall_limit: int = 6
    long_memory_group_bridge_enabled: bool = True

    # Antigravity CLI headless persistent agent sessions (hybrid routing for private / core groups)
    agy_enabled: bool = False
    agy_bin_path: str = ""
    agy_model: str = DEFAULT_AGY_MODEL
    agy_effort: str = ""
    agy_sandbox_dir: Path = field(default_factory=lambda: Path("./data/agy-sandbox"))
    agy_private_enabled: bool = True
    agy_fallback_to_cloud: bool = True
    agy_allow_web_search: bool = True
    agy_max_turns_per_session: int = 15
    agy_max_context_chars: int = 24000
    agy_idle_reset_sec: int = 7200
    agy_timeout_sec: float = 60.0
    agy_warm_pool_size: int = 2
    agy_warm_idle_sec: int = 900

    # GPT-SoVITS (/tts: v2ProPlus / v5dev / v5turbo)
    tts_url: str = "http://127.0.0.1:9880/tts"
    tts_ref_audio: str = ""
    tts_ref_text: str = ""
    tts_ref_lang: str = "zh"
    tts_text_lang: str = "zh"
    tts_sample_steps: int = 4
    tts_timeout_sec: float = 60.0
    tts_max_concurrency: int = field(default=2, kw_only=True)
    tts_max_queue: int = field(default=4, kw_only=True)
    tts_fallback_to_text: bool = field(default=True, kw_only=True)
    tts_warmup_enabled: bool = field(default=False, kw_only=True)
    tts_circuit_failure_threshold: int = field(default=3, kw_only=True)
    tts_circuit_cooldown_sec: float = field(default=60.0, kw_only=True)
    tts_emotion_refs_file: Path = field(default_factory=lambda: Path("./data/voice_refs.json"))
    tts_aux_ref_audios: tuple[str, ...] = ()
    tts_top_k: int | None = None
    tts_top_p: float | None = None
    tts_temperature: float | None = None
    tts_repetition_penalty: float | None = None
    tts_speed_factor: float | None = None
    tts_cfg_rate: float | None = None
    tts_fragment_interval: float | None = None

    # Storage & queue
    outbox_dir: Path = field(default_factory=lambda: Path("./data/outbox"))
    settings_file: Path = field(default_factory=lambda: Path("./data/account_modes.json"))
    max_pending_queue: int = 2
    dedup_ttl_sec: int = 3600
    uncertain_file_retention_sec: int = 86400
    temp_max_bytes: int = field(default=DEFAULT_TEMP_MAX_BYTES, kw_only=True)
    temp_cleanup_interval_sec: int = field(
        default=DEFAULT_TEMP_CLEANUP_INTERVAL_SEC, kw_only=True,
    )

    # Local admin server
    admin_host: str = "127.0.0.1"
    admin_port: int = 8787
    admin_token: str = ""
    admin_allowed_hosts: frozenset[str] = field(default_factory=frozenset)

    bilibili_enabled: bool = True
    bilibili_cover_vision_enabled: bool = False
    bilibili_timeout_sec: float = 8.0
    bilibili_cache_ttl_sec: float = 600.0
    bilibili_cooldown_sec: float = 30.0
    image_gen_enabled: bool = False
    image_gen_provider: str = "openai"
    image_gen_api_key: str = ""
    image_gen_base_url: str = ""
    image_gen_model: str = ""
    image_gen_size: str = "1024x1024"
    image_gen_timeout_sec: float = 45.0
    image_gen_max_bytes: int = MAX_IMAGE_GEN_BYTES
    image_gen_scope: str = "group_opt_in"
    image_gen_global_daily_limit: int = 20
    image_gen_group_daily_limit: int = 5
    image_gen_user_cooldown_sec: float = 60.0

    llm_budget_file: Path = field(default_factory=lambda: Path("./data/llm_budget.db"))
    llm_light_model: str = ""
    llm_strong_model: str = ""
    agy_light_model: str = ""
    agy_strong_model: str = ""
    llm_paid_models_allowed: frozenset[str] = frozenset()
    llm_smart_routing_enabled: bool = False
    llm_context_summary_enabled: bool = True
    llm_budget_retention_days: int = DEFAULT_RETENTION_DAYS
    long_memory_max_tokens: int = 256
    long_memory_backup_keep_count: int = field(default=2, kw_only=True)
    long_memory_backup_max_age_days: int = field(default=30, kw_only=True)
    soma_db_file: Path = field(default_factory=lambda: Path("./data/soma.db"), kw_only=True)
    soma_mode: str = field(default="off", kw_only=True)
    scheduler_db_file: Path = field(default=Path("data/scheduler.db"), kw_only=True)
    proactive_state_db_file: Path = field(default=Path("data/proactive_state.db"), kw_only=True)
    backups_dir: Path = field(default=Path("data/backups"), kw_only=True)
    config_history_file: Path = field(default=Path("data/config_history.json"), kw_only=True)
    log_file: Path | None = None
    log_max_bytes: int = 10 * 1024 * 1024
    log_backup_count: int = 5

    def _image_gen_main_base_url(self) -> str:
        if self.image_gen_provider == "gemini":
            return (self.gemini_base_url or "").strip() or DEFAULT_GEMINI_BASE_URL
        return (self.openai_base_url or "").strip() or DEFAULT_OPENAI_BASE_URL

    def _image_gen_base_url_is_trusted(self) -> bool:
        """True when custom IMAGE_GEN_BASE_URL is empty or same-origin with main LLM."""
        custom = self.image_gen_base_url.strip()
        if not custom:
            return True
        custom_origin = image_gen_base_url_origin(custom)
        if custom_origin is None:
            return False
        main_origin = image_gen_base_url_origin(self._image_gen_main_base_url())
        return main_origin is not None and custom_origin == main_origin

    def effective_image_gen_api_key(self) -> str:
        explicit = self.image_gen_api_key.strip()
        if explicit:
            return explicit
        # Never forward the main LLM key to a different origin.
        if not self._image_gen_base_url_is_trusted():
            return ""
        fallback = self.gemini_api_key if self.image_gen_provider == "gemini" else self.openai_api_key
        return fallback.strip()

    def effective_image_gen_base_url(self) -> str:
        fallback = self.gemini_base_url if self.image_gen_provider == "gemini" else self.openai_base_url
        return self.image_gen_base_url.strip() or fallback.strip()

    def effective_group_vip_qq(self) -> frozenset[str]:
        return self.allowed_private_qq | self.group_vip_qq

    def active_llm_api_key(self) -> str:
        provider = self.llm_provider.lower()
        if provider == "gemini":
            return self.gemini_api_key
        if provider == "openai":
            return self.openai_api_key
        if provider == "deepseek":
            return self.deepseek_api_key
        raise ValueError(f"Unsupported LLM_PROVIDER: {self.llm_provider!r}")

    def validate(self) -> None:
        if self.soma_mode not in ("off", "shadow", "active"):
            raise ValueError("Invalid SOMA_MODE")
        validate_memory_backup_policy(
            self.long_memory_backup_keep_count, self.long_memory_backup_max_age_days,
        )
        from .settings import validate_agy_model, validate_llm_model

        validate_retention_days(self.llm_budget_retention_days)
        if not isinstance(self.llm_model, str) or not self.llm_model.strip():
            raise ValueError("LLM_MODEL must not be empty.")
        validate_llm_model(self.llm_model)
        if self.llm_fallback_model:
            validate_llm_model(self.llm_fallback_model)
        if self.log_file is not None and not isinstance(self.log_file, (Path, str)):
            raise ValueError("LOG_FILE must be a filesystem path.")
        if type(self.log_max_bytes) is not int or self.log_max_bytes < 1024:
            raise ValueError("LOG_MAX_BYTES must be an integer >= 1024.")
        if type(self.log_backup_count) is not int or self.log_backup_count < 0:
            raise ValueError("LOG_BACKUP_COUNT must be an integer >= 0.")

        for model in (self.llm_light_model, self.llm_strong_model,
                      self.agy_light_model, self.agy_strong_model, *self.llm_paid_models_allowed):
            if model:
                validate_llm_model(model)

        validate_onebot_ws_url(self.onebot_ws_url, self.onebot_token)
        try:
            validate_agy_model(self.agy_model)
        except ValueError:
            raise ValueError("AGY_MODEL is not a valid model identifier.") from None
        if self.image_gen_provider not in VALID_IMAGE_GEN_PROVIDERS:
            raise ValueError("IMAGE_GEN_PROVIDER must be openai or gemini.")
        if self.image_gen_scope not in VALID_IMAGE_GEN_SCOPES:
            raise ValueError("IMAGE_GEN_SCOPE must be owner_only or group_opt_in.")
        if type(self.image_gen_max_bytes) is not int or not 1 <= self.image_gen_max_bytes <= 16 * 1024 * 1024:
            raise ValueError("IMAGE_GEN_MAX_BYTES must be a positive integer up to 16 MiB.")
        if self.image_gen_base_url.strip():
            validate_image_gen_base_url(self.image_gen_base_url)
        if (
            isinstance(self.image_gen_timeout_sec, bool)
            or not isinstance(self.image_gen_timeout_sec, (int, float))
            or not math.isfinite(self.image_gen_timeout_sec)
            or self.image_gen_timeout_sec <= 0
        ):
            raise ValueError("IMAGE_GEN_TIMEOUT_SEC must be finite and positive.")
        if (
            type(self.image_gen_global_daily_limit) is not int
            or not 0 <= self.image_gen_global_daily_limit <= 500
        ):
            raise ValueError("IMAGE_GEN_GLOBAL_DAILY_LIMIT must be an integer from 0 to 500.")
        if (
            type(self.image_gen_group_daily_limit) is not int
            or not 0 <= self.image_gen_group_daily_limit <= 200
        ):
            raise ValueError("IMAGE_GEN_GROUP_DAILY_LIMIT must be an integer from 0 to 200.")
        if (
            isinstance(self.image_gen_user_cooldown_sec, bool)
            or not isinstance(self.image_gen_user_cooldown_sec, (int, float))
            or not math.isfinite(self.image_gen_user_cooldown_sec)
            or not 0 <= self.image_gen_user_cooldown_sec <= 86400
        ):
            raise ValueError("IMAGE_GEN_USER_COOLDOWN_SEC must be a finite number from 0 to 86400.")
        if type(self.tts_timeout_sec) not in (int, float) or not 0 < self.tts_timeout_sec <= 1e9:
            raise ValueError("TTS_TIMEOUT_SEC must be finite and positive.")
        validate_voice_policy(voice_policy_defaults(self))
        validate_temp_policy({
            "max_bytes": self.temp_max_bytes,
            "cleanup_interval_sec": self.temp_cleanup_interval_sec,
        })
        if type(self.tts_sample_steps) is not int or not 1 <= self.tts_sample_steps <= TTS_SAMPLE_STEPS_MAX:
            raise ValueError(f"TTS_SAMPLE_STEPS must be an integer from 1 to {TTS_SAMPLE_STEPS_MAX}.")
        if self.tts_top_k is not None and (
            type(self.tts_top_k) is not int or not 1 <= self.tts_top_k <= TTS_TOP_K_MAX
        ):
            raise ValueError(f"TTS_TOP_K must be an integer from 1 to {TTS_TOP_K_MAX}.")
        provider = self.llm_provider.lower()
        if provider not in {"gemini", "openai", "deepseek"}:
            raise ValueError(
                f"LLM_PROVIDER must be 'gemini', 'openai', or 'deepseek', got {self.llm_provider!r}"
            )
        if self.admin_host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(
                f"ADMIN_HOST must bind to loopback (127.0.0.1/localhost/::1), got {self.admin_host!r}"
            )
        if not (0.0 <= self.occasional_voice_prob <= 1.0):
            raise ValueError("OCCASIONAL_VOICE_PROB must be between 0.0 and 1.0.")
        if not (0.0 <= self.group_chime_prob <= 1.0):
            raise ValueError("GROUP_CHIME_PROB must be between 0.0 and 1.0.")
        if not (0.0 <= self.poke_back_prob <= 1.0):
            raise ValueError("POKE_BACK_PROB must be between 0.0 and 1.0.")
        if not (0.0 <= self.sticker_prob <= 1.0):
            raise ValueError("STICKER_PROB must be between 0.0 and 1.0.")
        if self.voice_language.lower() not in {"same", "ja"}:
            raise ValueError(
                f"VOICE_LANGUAGE must be 'same' or 'ja', got {self.voice_language!r}"
            )
        if not math.isfinite(self.agy_timeout_sec) or self.agy_timeout_sec <= 0:
            raise ValueError("AGY_TIMEOUT_SEC must be finite and positive.")
        if self.agy_effort and self.agy_effort.lower() not in {"none", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError(
                f"AGY_EFFORT must be one of none/low/medium/high/xhigh/max, got {self.agy_effort!r}"
            )
        if type(self.multi_bubble_max_parts) is not int or not 2 <= self.multi_bubble_max_parts <= 4:
            raise ValueError("MULTI_BUBBLE_MAX_PARTS must be an integer from 2 to 4.")
        if (
            isinstance(self.multi_bubble_delay_sec, bool)
            or not math.isfinite(self.multi_bubble_delay_sec)
            or not 0.0 <= self.multi_bubble_delay_sec <= 3.0
        ):
            raise ValueError("MULTI_BUBBLE_DELAY_SEC must be between 0.0 and 3.0.")
        if type(self.agy_max_turns_per_session) is not int or self.agy_max_turns_per_session < 1:
            raise ValueError("AGY_MAX_TURNS_PER_SESSION must be an integer >= 1.")
        if type(self.agy_max_context_chars) is not int or self.agy_max_context_chars < 2000:
            raise ValueError("AGY_MAX_CONTEXT_CHARS must be an integer >= 2000.")
        if type(self.agy_warm_pool_size) is not int or self.agy_warm_pool_size < 0:
            raise ValueError("AGY_WARM_POOL_SIZE must be an integer >= 0.")
        if type(self.llm_max_context_chars) is not int or self.llm_max_context_chars < 1000:
            raise ValueError("LLM_MAX_CONTEXT_CHARS must be an integer >= 1000.")
        if type(self.llm_max_output_tokens) is not int or not 64 <= self.llm_max_output_tokens <= 8192:
            raise ValueError("LLM_MAX_OUTPUT_TOKENS must be an integer from 64 to 8192.")

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> BridgeConfig:
        if env_file is not None:
            load_dotenv(dotenv_path=env_file, override=False)
        else:
            load_dotenv(override=False)

        provider = (os.getenv("LLM_PROVIDER", "gemini").strip() or "gemini").lower()
        default_models = {
            "gemini": "gemini-2.5-flash",
            "openai": "gpt-4o-mini",
            "deepseek": "deepseek-chat",
        }
        llm_model = os.getenv("LLM_MODEL", "").strip() or default_models.get(
            provider, "gemini-2.5-flash"
        )
        gemini_base = os.getenv("GEMINI_BASE_URL", "").strip() or "https://generativelanguage.googleapis.com"
        openai_base = os.getenv("OPENAI_BASE_URL", "").strip() or "https://api.openai.com"
        deepseek_base = os.getenv("DEEPSEEK_BASE_URL", "").strip() or "https://api.deepseek.com"
        persona = os.getenv("BOT_PERSONA", "").strip() or DEFAULT_PERSONA

        settings_file = Path(os.getenv("SETTINGS_FILE", "").strip() or "./data/account_modes.json")
        cfg = cls(
            onebot_ws_url=os.getenv("ONEBOT_WS_URL", "ws://127.0.0.1:3001").strip(),
            onebot_token=os.getenv("ONEBOT_TOKEN", "").strip(),
            expected_self_qq=os.getenv("EXPECTED_SELF_QQ", "").strip(),
            onebot_action_timeout_sec=_parse_float(os.getenv("ONEBOT_ACTION_TIMEOUT_SEC"), 15.0, minimum=0.1),
            onebot_reconnect_delay_sec=_parse_float(os.getenv("ONEBOT_RECONNECT_DELAY_SEC"), 3.0, minimum=0.1),
            allowed_private_qq=_parse_id_set(os.getenv("ALLOWED_PRIVATE_QQ")),
            allowed_group_ids=_parse_id_set(os.getenv("ALLOWED_GROUP_IDS")),
            group_vip_qq=_parse_id_set(os.getenv("GROUP_VIP_QQ")),
            ignored_bot_qq=_parse_id_set(os.getenv("IGNORED_BOT_QQ")),
            natural_chat_enabled=_parse_bool(os.getenv("NATURAL_CHAT_ENABLED"), True),
            group_cooldown_sec=_parse_float(os.getenv("GROUP_COOLDOWN_SEC"), 3.0, minimum=0.0),
            group_other_cooldown_sec=_parse_float(
                os.getenv("GROUP_OTHER_COOLDOWN_SEC"), 25.0, minimum=0.0
            ),
            group_at_crowd_window_sec=_parse_float(
                os.getenv("GROUP_AT_CROWD_WINDOW_SEC"), 45.0, minimum=0.0
            ),
            group_at_min_speakers=_parse_int(os.getenv("GROUP_AT_MIN_SPEAKERS"), 2, minimum=0),
            group_chime_enabled=_parse_bool(os.getenv("GROUP_CHIME_ENABLED"), True),
            group_chime_cooldown_sec=_parse_float(
                os.getenv("GROUP_CHIME_COOLDOWN_SEC"), 300.0, minimum=0.0
            ),
            group_chime_prob=_parse_float(
                os.getenv("GROUP_CHIME_PROB"), 0.12, minimum=0.0, maximum=1.0
            ),
            group_chime_min_msgs=_parse_int(os.getenv("GROUP_CHIME_MIN_MSGS"), 5, minimum=1),
            bot_trigger_keywords=(
                _parse_id_set(os.getenv("BOT_TRIGGER_KEYWORDS"))
                if os.getenv("BOT_TRIGGER_KEYWORDS") is not None
                else frozenset({DEFAULT_BOT_NAME})
            ),
            poke_enabled=_parse_bool(os.getenv("POKE_ENABLED"), True),
            poke_cooldown_sec=_parse_float(os.getenv("POKE_COOLDOWN_SEC"), 15.0, minimum=0.0),
            poke_back_prob=_parse_float(
                os.getenv("POKE_BACK_PROB"), 0.35, minimum=0.0, maximum=1.0
            ),
            poke_back_cooldown_sec=_parse_float(
                os.getenv("POKE_BACK_COOLDOWN_SEC"), 60.0, minimum=0.0
            ),
            group_summary_enabled=_parse_bool(os.getenv("GROUP_SUMMARY_ENABLED"), True),
            group_summary_cooldown_sec=_parse_float(
                os.getenv("GROUP_SUMMARY_COOLDOWN_SEC"), 43200.0, minimum=0.0
            ),
            group_summary_default_count=_parse_int(
                os.getenv("GROUP_SUMMARY_DEFAULT_COUNT"), 100, minimum=10
            ),
            group_summary_max_count=_parse_int(
                os.getenv("GROUP_SUMMARY_MAX_COUNT"), 300, minimum=20
            ),
            group_summary_buffer_size=_parse_int(
                os.getenv("GROUP_SUMMARY_BUFFER_SIZE"), 300, minimum=50
            ),
            group_repeat_enabled=_parse_bool(os.getenv("GROUP_REPEAT_ENABLED"), True),
            group_repeat_min_senders=_parse_int(
                os.getenv("GROUP_REPEAT_MIN_SENDERS"), 3, minimum=2
            ),
            group_repeat_cooldown_sec=_parse_float(
                os.getenv("GROUP_REPEAT_COOLDOWN_SEC"), 60.0, minimum=0.0
            ),
            group_repeat_max_chars=_parse_int(
                os.getenv("GROUP_REPEAT_MAX_CHARS"), 80, minimum=10
            ),
            scheduler_db_file=Path(os.getenv("SCHEDULER_DB_FILE", "").strip() or "data/scheduler.db"),
            proactive_state_db_file=Path(os.getenv("PROACTIVE_STATE_DB_FILE", "").strip() or "data/proactive_state.db"),
            backups_dir=Path(os.getenv("BACKUPS_DIR", "").strip() or "data/backups"),
            config_history_file=Path(os.getenv("CONFIG_HISTORY_FILE", "").strip() or "data/config_history.json"),
            llm_budget_file=Path(os.getenv("LLM_BUDGET_FILE", "").strip() or "./data/llm_budget.db"),
            llm_budget_retention_days=_parse_int(
                os.getenv("LLM_BUDGET_RETENTION_DAYS"), DEFAULT_RETENTION_DAYS, maximum=MAX_RETENTION_DAYS,
            ),
            llm_light_model=os.getenv("LLM_LIGHT_MODEL", "").strip(),
            llm_strong_model=os.getenv("LLM_STRONG_MODEL", "").strip(),
            agy_light_model=os.getenv("AGY_LIGHT_MODEL", "").strip(),
            agy_strong_model=os.getenv("AGY_STRONG_MODEL", "").strip(),
            llm_paid_models_allowed=frozenset(_parse_csv_tuple(os.getenv("LLM_PAID_MODELS_ALLOWED"))),
            llm_smart_routing_enabled=_parse_bool(os.getenv("LLM_SMART_ROUTING_ENABLED"), False),
            llm_context_summary_enabled=_parse_bool(os.getenv("LLM_CONTEXT_SUMMARY_ENABLED"), True),
            llm_provider=provider,
            llm_model=llm_model,
            llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", "").strip(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
            gemini_base_url=gemini_base.rstrip("/"),
            openai_base_url=openai_base.rstrip("/"),
            deepseek_base_url=deepseek_base.rstrip("/"),
            cf_aig_token=os.getenv("CF_AIG_TOKEN", "").strip(),
            llm_timeout_sec=_parse_float(os.getenv("LLM_TIMEOUT_SEC"), 30.0, minimum=1.0),
            llm_max_context_chars=_parse_int(os.getenv("LLM_MAX_CONTEXT_CHARS"), 12000, minimum=1000),
            llm_max_output_tokens=_parse_int(os.getenv("LLM_MAX_OUTPUT_TOKENS"), 1024, minimum=64, maximum=8192),
            max_reply_chars=_parse_int(os.getenv("MAX_REPLY_CHARS"), 100, minimum=20),
            bot_persona=persona,
            occasional_voice_prob=_parse_float(
                os.getenv("OCCASIONAL_VOICE_PROB"), 0.25, minimum=0.0, maximum=1.0
            ),
            voice_language=(os.getenv("VOICE_LANGUAGE", "same").strip() or "same").lower(),
            multi_bubble_enabled=_parse_bool(os.getenv("MULTI_BUBBLE_ENABLED"), False),
            multi_bubble_max_parts=_parse_int(
                os.getenv("MULTI_BUBBLE_MAX_PARTS"), 3, minimum=2, maximum=4
            ),
            multi_bubble_delay_sec=_parse_float(
                os.getenv("MULTI_BUBBLE_DELAY_SEC"), 0.65, minimum=0.0, maximum=3.0
            ),
            stickers_dir=Path(
                os.getenv("STICKERS_DIR", "./data/stickers").strip() or "./data/stickers"
            ),
            sticker_enabled=_parse_bool(os.getenv("STICKER_ENABLED"), True),
            sticker_prob=_parse_float(
                os.getenv("STICKER_PROB"), 0.25, minimum=0.0, maximum=1.0
            ),
            sticker_cooldown_sec=_parse_float(
                os.getenv("STICKER_COOLDOWN_SEC"), 45.0, minimum=0.0
            ),
            bilibili_enabled=_parse_bool(os.getenv("BILIBILI_ENABLED"), True),
            bilibili_cover_vision_enabled=_parse_bool(os.getenv("BILIBILI_COVER_VISION_ENABLED"), False),
            bilibili_timeout_sec=_parse_float(os.getenv("BILIBILI_TIMEOUT_SEC"), 8.0, minimum=0.001),
            bilibili_cache_ttl_sec=_parse_float(os.getenv("BILIBILI_CACHE_TTL_SEC"), 600.0),
            bilibili_cooldown_sec=_parse_float(os.getenv("BILIBILI_COOLDOWN_SEC"), 30.0),
            image_gen_enabled=_parse_bool(os.getenv("IMAGE_GEN_ENABLED"), False),
            image_gen_provider=os.getenv("IMAGE_GEN_PROVIDER", "").strip().lower() or "openai",
            image_gen_api_key=os.getenv("IMAGE_GEN_API_KEY", "").strip(),
            image_gen_base_url=os.getenv("IMAGE_GEN_BASE_URL", "").strip(),
            image_gen_model=os.getenv("IMAGE_GEN_MODEL", "").strip(),
            image_gen_size=os.getenv("IMAGE_GEN_SIZE", "").strip() or "1024x1024",
            image_gen_timeout_sec=_parse_float(os.getenv("IMAGE_GEN_TIMEOUT_SEC"), 45.0, minimum=0.001),
            image_gen_max_bytes=_parse_int(
                os.getenv("IMAGE_GEN_MAX_BYTES"), MAX_IMAGE_GEN_BYTES, minimum=1, maximum=16 * 1024 * 1024
            ),
            image_gen_scope=os.getenv("IMAGE_GEN_SCOPE", "").strip().lower() or "group_opt_in",
            image_gen_global_daily_limit=_parse_int(os.getenv("IMAGE_GEN_GLOBAL_DAILY_LIMIT"), 20, minimum=0, maximum=500),
            image_gen_group_daily_limit=_parse_int(os.getenv("IMAGE_GEN_GROUP_DAILY_LIMIT"), 5, minimum=0, maximum=200),
            image_gen_user_cooldown_sec=_parse_float(os.getenv("IMAGE_GEN_USER_COOLDOWN_SEC"), 60.0, minimum=0, maximum=86400),
            vision_enabled=_parse_bool(os.getenv("VISION_ENABLED"), True),
            vision_max_images=_parse_int(os.getenv("VISION_MAX_IMAGES"), 2, minimum=1),
            vision_max_bytes=_parse_int(
                os.getenv("VISION_MAX_BYTES"), 3 * 1024 * 1024, minimum=65536
            ),
            memory_file=Path(
                os.getenv("MEMORY_FILE", "./data/memory.json").strip() or "./data/memory.json"
            ),
            memory_max_turns=_parse_int(os.getenv("MEMORY_MAX_TURNS"), 10, minimum=1),
            memory_ttl_sec=_parse_int(os.getenv("MEMORY_TTL_SEC"), 7200, minimum=60),
            long_memory_enabled=_parse_bool(os.getenv("LONG_MEMORY_ENABLED"), True),
            long_memory_file=Path(
                os.getenv("LONG_MEMORY_FILE", "./data/long_memory.db").strip() or "./data/long_memory.db"
            ),
            long_memory_max_facts=_parse_int(os.getenv("LONG_MEMORY_MAX_FACTS"), 200, minimum=20),
            long_memory_recall_limit=_parse_int(os.getenv("LONG_MEMORY_RECALL_LIMIT"), 6, minimum=1, maximum=20),
            long_memory_max_tokens=_parse_int(os.getenv("LONG_MEMORY_MAX_TOKENS"), 256, minimum=0, maximum=2048),
            long_memory_backup_keep_count=_parse_int(
                os.getenv("LONG_MEMORY_BACKUP_KEEP_COUNT"), 2, minimum=1, maximum=20,
            ),
            long_memory_backup_max_age_days=_parse_int(
                os.getenv("LONG_MEMORY_BACKUP_MAX_AGE_DAYS"), 30, minimum=0, maximum=3650,
            ),
            long_memory_group_bridge_enabled=_parse_bool(
                os.getenv("LONG_MEMORY_GROUP_BRIDGE_ENABLED"), True
            ),
            agy_enabled=_parse_bool(os.getenv("AGY_ENABLED"), False),
            agy_bin_path=os.getenv("AGY_BIN_PATH", "").strip(),
            agy_model=os.getenv("AGY_MODEL", DEFAULT_AGY_MODEL).strip() or DEFAULT_AGY_MODEL,
            agy_effort=os.getenv("AGY_EFFORT", "").strip().lower(),
            agy_sandbox_dir=Path(
                os.getenv("AGY_SANDBOX_DIR", "./data/agy-sandbox").strip() or "./data/agy-sandbox"
            ),
            agy_private_enabled=_parse_bool(os.getenv("AGY_PRIVATE_ENABLED"), True),
            agy_fallback_to_cloud=_parse_bool(os.getenv("AGY_FALLBACK_TO_CLOUD"), True),
            agy_allow_web_search=_parse_bool(os.getenv("AGY_ALLOW_WEB_SEARCH"), True),
            agy_max_turns_per_session=_parse_int(os.getenv("AGY_MAX_TURNS_PER_SESSION"), 15, minimum=1),
            agy_max_context_chars=_parse_int(os.getenv("AGY_MAX_CONTEXT_CHARS"), 24000, minimum=2000),
            agy_idle_reset_sec=_parse_int(os.getenv("AGY_IDLE_RESET_SEC"), 7200, minimum=60),
            agy_timeout_sec=_parse_float(os.getenv("AGY_TIMEOUT_SEC"), 60.0, minimum=5.0),
            agy_warm_pool_size=_parse_int(os.getenv("AGY_WARM_POOL_SIZE"), 2, minimum=0, maximum=8),
            agy_warm_idle_sec=_parse_int(os.getenv("AGY_WARM_IDLE_SEC"), 900, minimum=60),
            tts_url=os.getenv("TTS_URL", "http://127.0.0.1:9880/tts").strip(),
            tts_ref_audio=os.getenv("TTS_REF_AUDIO", "").strip(),
            tts_ref_text=os.getenv("TTS_REF_TEXT", "").strip(),
            tts_ref_lang=os.getenv("TTS_REF_LANG", "zh").strip() or "zh",
            tts_text_lang=os.getenv("TTS_TEXT_LANG", "zh").strip() or "zh",
            tts_sample_steps=_parse_int(os.getenv("TTS_SAMPLE_STEPS"), 4, maximum=TTS_SAMPLE_STEPS_MAX),
            tts_timeout_sec=_parse_float(os.getenv("TTS_TIMEOUT_SEC"), 60.0, minimum=1.0),
            tts_max_concurrency=_parse_int(os.getenv("TTS_MAX_CONCURRENCY"), 2, minimum=1, maximum=16),
            tts_max_queue=_parse_int(os.getenv("TTS_MAX_QUEUE"), 4, minimum=0, maximum=64),
            tts_fallback_to_text=_parse_bool(os.getenv("TTS_FALLBACK_TO_TEXT"), True),
            tts_warmup_enabled=_parse_bool(os.getenv("TTS_WARMUP_ENABLED"), False),
            tts_circuit_failure_threshold=_parse_int(
                os.getenv("TTS_CIRCUIT_FAILURE_THRESHOLD"), 3, minimum=1, maximum=100,
            ),
            tts_circuit_cooldown_sec=_parse_float(
                os.getenv("TTS_CIRCUIT_COOLDOWN_SEC"), 60.0, minimum=0.0, maximum=86400.0,
            ),
            tts_emotion_refs_file=Path(
                os.getenv("TTS_EMOTION_REFS_FILE", "./data/voice_refs.json").strip()
                or "./data/voice_refs.json"
            ),
            tts_aux_ref_audios=_parse_csv_tuple(os.getenv("TTS_AUX_REF_AUDIOS")),
            tts_top_k=_parse_optional_int(os.getenv("TTS_TOP_K"), maximum=TTS_TOP_K_MAX),
            tts_top_p=_parse_optional_float(os.getenv("TTS_TOP_P"), minimum=0.05, maximum=1.0),
            tts_temperature=_parse_optional_float(
                os.getenv("TTS_TEMPERATURE"), minimum=0.1, maximum=2.0
            ),
            tts_repetition_penalty=_parse_optional_float(
                os.getenv("TTS_REPETITION_PENALTY"), minimum=0.5, maximum=3.0
            ),
            tts_speed_factor=_parse_optional_float(
                os.getenv("TTS_SPEED_FACTOR"), minimum=0.5, maximum=2.0
            ),
            tts_cfg_rate=_parse_optional_float(
                os.getenv("TTS_CFG_RATE"), minimum=0.0, maximum=5.0
            ),
            tts_fragment_interval=_parse_optional_float(
                os.getenv("TTS_FRAGMENT_INTERVAL"), minimum=0.01, maximum=2.0
            ),
            outbox_dir=Path(os.getenv("OUTBOX_DIR", "./data/outbox").strip() or "./data/outbox"),
            settings_file=settings_file,
            soma_db_file=Path(os.getenv("SOMA_DB_FILE", "").strip() or settings_file.parent / "soma.db"),
            soma_mode=os.getenv("SOMA_MODE", "").strip().lower() or "off",
            max_pending_queue=_parse_int(os.getenv("MAX_PENDING_QUEUE"), 2, minimum=0),
            dedup_ttl_sec=_parse_int(os.getenv("DEDUP_TTL_SEC"), 3600, minimum=10),
            uncertain_file_retention_sec=_parse_int(
                os.getenv("UNCERTAIN_FILE_RETENTION_SEC"), 86400, minimum=60
            ),
            temp_max_bytes=_parse_int(
                os.getenv("TEMP_MAX_BYTES"),
                DEFAULT_TEMP_MAX_BYTES,
                minimum=TEMP_MAX_BYTES_MIN,
                maximum=TEMP_MAX_BYTES_MAX,
            ),
            temp_cleanup_interval_sec=_parse_int(
                os.getenv("TEMP_CLEANUP_INTERVAL_SEC"),
                DEFAULT_TEMP_CLEANUP_INTERVAL_SEC,
                minimum=TEMP_CLEANUP_INTERVAL_MIN,
                maximum=TEMP_CLEANUP_INTERVAL_MAX,
            ),
            admin_host=os.getenv("ADMIN_HOST", "127.0.0.1").strip() or "127.0.0.1",
            admin_port=_parse_int(os.getenv("ADMIN_PORT"), 8787, minimum=1),
            admin_token=os.getenv("ADMIN_TOKEN", "").strip(),
            admin_allowed_hosts=_parse_admin_allowed_hosts(os.getenv("ADMIN_ALLOWED_HOSTS")),
            log_file=(
                Path(raw_log_file)
                if (raw_log_file := os.getenv("LOG_FILE", "").strip())
                else None
            ),
            log_max_bytes=_parse_int(
                os.getenv("LOG_MAX_BYTES"), 10 * 1024 * 1024, minimum=1024,
            ),
            log_backup_count=_parse_int(os.getenv("LOG_BACKUP_COUNT"), 5, minimum=0),
        )
        cfg.validate()
        return cfg
