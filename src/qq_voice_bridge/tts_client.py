from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
import uuid
import wave
from collections import Counter, deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence
from urllib.parse import urlparse

import httpx

from ._media_temp import TempMediaManager
from ._tts_audio import concatenate_pcm_wavs, normalize_pauses
from ._tts_text import clean_tts_text, split_tts_segments
from ._voice_policy import voice_policy_defaults
from .config import TTS_SAMPLE_STEPS_MAX, TTS_TOP_K_MAX, BridgeConfig
from .settings import TTS_RANGES, AccountSettingsStore, validate_tts_tuning

logger = logging.getLogger(__name__)
MAX_WAV_BYTES = 16 * 1024 * 1024
_PROBE_TIMEOUT_SEC = 5.0
_SERVICE_FAILURES = frozenset({"timeout", "connection", "http_error", "invalid_wav", "silent_audio"})
_FAILURE_REASONS = _SERVICE_FAILURES | {"circuit_open", "queue_full", "empty_text"}

# HTTPX logs the full URL (including query tokens) even on error responses.
# Restrict suppression to this task so unrelated clients keep their request logs.
_tts_request = ContextVar("tts_request", default=False)
logging.getLogger("httpx").addFilter(lambda record: not _tts_request.get())


# Task-local so optional providers and the existing reply helpers keep their call signatures.
generation_deadline: ContextVar[float | None] = ContextVar("generation_deadline", default=None)


def remaining_generation_time(limit: float) -> float:
    deadline = generation_deadline.get()
    if deadline is None:
        return limit
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("generation deadline expired")
    return min(limit, remaining)


@dataclass(frozen=True)
class VoiceRefProfile:
    ref_audio: str
    ref_text: str
    ref_lang: str = ""
    sample_steps: int | None = None
    speed_factor: float | None = None
    temperature: float | None = None
    aux_ref_audio_paths: tuple[str, ...] = ()
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float | None = None
    cfg_rate: float | None = None
    fragment_interval: float | None = None


def _valid_int(raw: object, *, maximum: int) -> int | None:
    if type(raw) is int and 1 <= raw <= maximum:
        return raw
    return None


def _valid_float(raw: object, *, minimum: float, maximum: float) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if minimum <= raw <= maximum and math.isfinite(raw):
            return float(raw)
    return None


def _parse_aux_refs(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    result: list[str] = []
    for item in raw:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned and cleaned not in result:
                result.append(cleaned)
    return tuple(result)


EMOTION_LABELS_ZH: dict[str, str] = {
    "normal": "平静日常/普通聊天",
    "intense": "强烈激昂/热血战斗/生气大喊",
    "stern": "威严冷峻/严肃审判/认真警告",
    "surprised": "惊讶慌张/害羞/傲娇炸毛",
    "happy": "开心活泼/轻快元气",
    "soft": "温柔轻声/深情低语/感伤安慰",
}

EMOTION_ALIASES: dict[str, str] = {
    # normal
    "normal": "normal",
    "default": "normal",
    "calm": "normal",
    "neutral": "normal",
    "平静": "normal",
    "正常": "normal",
    "日常": "normal",
    "普通": "normal",
    "默认": "normal",
    # intense
    "intense": "intense",
    "battle": "intense",
    "fierce": "intense",
    "angry": "intense",
    "passion": "intense",
    "shout": "intense",
    "强烈": "intense",
    "激昂": "intense",
    "热血": "intense",
    "愤怒": "intense",
    "生气": "intense",
    "燃": "intense",
    "战斗": "intense",
    "大喊": "intense",
    "激动": "intense",
    # stern
    "stern": "stern",
    "serious": "stern",
    "cold": "stern",
    "judge": "stern",
    "solemn": "stern",
    "威严": "stern",
    "冷峻": "stern",
    "认真": "stern",
    "严肃": "stern",
    "审判": "stern",
    "判决": "stern",
    "庄严": "stern",
    "冷酷": "stern",
    # surprised
    "surprised": "surprised",
    "surprise": "surprised",
    "shock": "surprised",
    "flustered": "surprised",
    "shy": "surprised",
    "tsundere": "surprised",
    "惊讶": "surprised",
    "惊吓": "surprised",
    "慌张": "surprised",
    "害羞": "surprised",
    "傲娇": "surprised",
    "炸毛": "surprised",
    "吃惊": "surprised",
    "吓一跳": "surprised",
    # optional future buckets
    "happy": "happy",
    "cheerful": "happy",
    "开心": "happy",
    "高兴": "happy",
    "元气": "happy",
    "活泼": "happy",
    "soft": "soft",
    "gentle": "soft",
    "whisper": "soft",
    "sad": "soft",
    "emotional": "soft",
    "tender": "soft",
    "温柔": "soft",
    "轻声": "soft",
    "低语": "soft",
    "柔和": "soft",
    "安慰": "soft",
    "深情": "soft",
    "感伤": "soft",
    "悲伤": "soft",
    "难过": "soft",
    "哽咽": "soft",
    "低落": "soft",
}

_SAY_PREFIX_RE = re.compile(
    r"^(?:#([^\s#\[\]【】]{1,16})\s+|[\[【]([^\[\]【】\s]{1,16})[\]】]\s*)(.+)$",
    flags=re.DOTALL,
)
_SURPRISED_RE = re.compile(
    r"(！？|!\?|？！|\?!|诶[！!？?]|哎呀|吓我一跳|吓死|怎么可能|竟然|不会吧|什么鬼|恐魚|えっ|びっくり|うそ)"
)
_STERN_RE = re.compile(
    r"(判决|宣判|审判|真相|肃静|无谓|辩解|决断|制裁|退下|住口|够了|判決|真実|言い訳|許しません)"
)
_INTENSE_RE = re.compile(
    r"(净化|邪恶|斩|必胜|冲啊|杀|觉悟|绝对|可恶|混蛋|气死|受不了|滚开|燃烧|正义|灯火|"
    r"邪悪|斬り|覚悟|許さない|払う|絶対に)"
)
_SOFT_RE = re.compile(
    r"(回来吧|现身吧|别走|想你|对不起|拜托了|求你|无所谓|辛苦了|晚安|没关系|不要哭|"
    r"戻ってきて|ごめん|おやすみ|大丈夫よ|そばにいる)"
)
_INVALID_SMALL_HIRA_RE = re.compile(r"(?<![きしちにひみりぎじびぴてでふゔ])[ゃゅょ]")
_INVALID_SMALL_KATA_RE = re.compile(r"(?<![キシチニヒミリギジビピテデフヴ])[ャュョ]")
_SMALL_TO_BIG_KANA: dict[str, str] = {
    "ゃ": "や",
    "ゅ": "ゆ",
    "ょ": "よ",
    "ャ": "ヤ",
    "ュ": "ユ",
    "ョ": "ヨ",
}


def normalize_voice_emotion(raw: str | None) -> str:
    clean = str(raw or "").strip().lower()
    if not clean:
        return ""
    return EMOTION_ALIASES.get(clean, clean)


def parse_say_emotion_prefix(raw_arg: str) -> tuple[str, str]:
    """Parse optional leading `#情绪` or `[情绪]` / `【情绪】` prefix from `/say` arguments."""
    stripped = raw_arg.strip()
    if not stripped:
        return "", ""
    match = _SAY_PREFIX_RE.match(stripped)
    if not match:
        return "", stripped
    tag = (match.group(1) or match.group(2) or "").strip()
    rest = (match.group(3) or "").strip()
    canonical = EMOTION_ALIASES.get(tag.lower())
    if canonical and rest:
        return canonical, rest
    return "", stripped


def infer_voice_emotion(text: str, available: Sequence[str] | None = None) -> str:
    """Lightweight zero-cost emotion classifier for TTS reference selection."""
    avail_set = {e.strip().lower() for e in (available or ()) if e.strip()}

    def _pick(candidate: str) -> str | None:
        if not avail_set or candidate in avail_set:
            return candidate
        return None

    clean = text.strip()
    if not clean:
        return "normal"

    if _SURPRISED_RE.search(clean):
        hit = _pick("surprised")
        if hit:
            return hit
    if _INTENSE_RE.search(clean):
        hit = _pick("intense")
        if hit:
            return hit
    if _STERN_RE.search(clean):
        hit = _pick("stern")
        if hit:
            return hit
    if _SOFT_RE.search(clean) or (
        ("……" in clean or "..." in clean)
        and clean.count("!") == 0
        and clean.count("！") == 0
        and len(clean) >= 16
    ):
        hit = _pick("soft")
        if hit:
            return hit
    excl_count = clean.count("!") + clean.count("！")
    if excl_count >= 2 or (excl_count >= 1 and len(clean) >= 6):
        hit = _pick("intense")
        if hit:
            return hit
    return "normal"


class TTSError(RuntimeError):
    """Raised when local GPT-SoVITS synthesis or WAV validation fails."""

    def __init__(self, *args: object, reason: str | None = None):
        super().__init__(*args)
        self.reason = reason


class SilentAudioError(TTSError):
    """The synthesis returned silence after exhausting its retry allowance."""

    def __init__(self, *args: object):
        super().__init__(*args, reason="silent_audio")


@dataclass(eq=False)
class _Synthesis:
    deadline: float
    start: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[tuple[bytes, bool]] | None = None
    waiters: int = 0

class TTSClientProtocol(Protocol):
    async def synthesize(
        self,
        text: str,
        *,
        text_lang: str | None = None,
        emotion: str | None = None,
    ) -> Path: ...
    def cleanup_file(self, path: Path) -> None: ...


class PreviewTTSClient(Protocol):
    def available_emotions(self) -> list[str]: ...
    async def synthesize(
        self,
        text: str,
        *,
        text_lang: str | None = None,
        emotion: str | None = None,
        tuning: dict[str, Any] | None = None,
    ) -> Path: ...
    def cleanup_file(self, path: Path) -> None: ...


def tts_tuning_defaults(config: BridgeConfig) -> dict[str, Any]:
    return {
        "top_k": config.tts_top_k,
        **{key: getattr(config, f"tts_{key}") for key in TTS_RANGES},
        "use_aux_refs": True,
    }


def is_valid_wav_bytes(data: bytes) -> bool:
    return len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def fix_invalid_japanese_small_kana(text: str) -> str:
    """Repair stray small ya/yu/yo (ゃゅょ/ャュョ) that cannot attach to the preceding character."""
    fixed = _INVALID_SMALL_HIRA_RE.sub(lambda m: _SMALL_TO_BIG_KANA[m.group(0)], text)
    fixed = _INVALID_SMALL_KATA_RE.sub(lambda m: _SMALL_TO_BIG_KANA[m.group(0)], fixed)
    return fixed


def _clean_tts_text(raw: str, *, text_lang: str | None = None) -> str:
    return fix_invalid_japanese_small_kana(clean_tts_text(raw, text_lang=text_lang))


class GPTSoVITSClient:
    """Client for local GPT-SoVITS api_v2.py /tts endpoint (V5 Turbo defaults)."""

    def __init__(
        self,
        config: BridgeConfig,
        http_client: httpx.AsyncClient | None = None,
        *,
        settings: AccountSettingsStore | None = None,
        clock: Callable[[], float] = time.monotonic,
        temp_manager: TempMediaManager | None = None,
    ) -> None:
        self._settings = settings
        self._config = config
        self._temp_manager = (
            temp_manager
            if temp_manager is not None
            else TempMediaManager(config.outbox_dir, settings=settings, config=config)
        )
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None
        self._persist_tasks: set[asyncio.Task[Path]] = set()
        self._refs_cache_mtime_ns: int | None = None
        self._refs_cache: dict[str, VoiceRefProfile] = {}
        self._clock = clock
        self._closed = False
        self._flights: dict[str, _Synthesis] = {}
        self._jobs: set[_Synthesis] = set()
        self._queue: deque[_Synthesis] = deque()
        self._active = 0
        self._warmup_task: asyncio.Task[bool] | None = None
        self._health_task: asyncio.Task[bool] | None = None
        self._status = "unknown"
        self._consecutive_failures = 0
        self._open_until: float | None = None
        self._probing = False
        self._circuit_epoch = 0
        self._success_count = 0
        self._degraded_count = 0
        self._latency_ms = 0.0
        self._failures: Counter[str] = Counter()

    @property
    def temp_manager(self) -> TempMediaManager:
        return self._temp_manager

    def _load_emotion_refs(self) -> dict[str, VoiceRefProfile]:
        path = self._config.tts_emotion_refs_file
        try:
            if not path or not path.exists():
                self._refs_cache_mtime_ns = None
                self._refs_cache = {}
                return {}
            stat = path.stat()
            if self._refs_cache_mtime_ns == stat.st_mtime_ns:
                return self._refs_cache
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to load TTS emotion refs (%s).", type(exc).__name__)
            return self._refs_cache
        if not isinstance(raw, dict):
            return {}

        parsed: dict[str, VoiceRefProfile] = {}
        for key, item in raw.items():
            if not isinstance(item, dict):
                continue
            emo = normalize_voice_emotion(str(key))
            ref_audio = str(item.get("ref_audio") or "").strip()
            ref_text = str(item.get("ref_text") or "").strip()
            if not emo or not ref_audio or not ref_text:
                continue
            ref_lang = str(item.get("ref_lang") or "").strip()
            sample_steps = _valid_int(item.get("sample_steps"), maximum=TTS_SAMPLE_STEPS_MAX)
            speed_factor = _valid_float(item.get("speed_factor"), minimum=0.5, maximum=2.0)
            temperature = _valid_float(item.get("temperature"), minimum=0.1, maximum=2.0)
            top_k = _valid_int(item.get("top_k"), maximum=TTS_TOP_K_MAX)
            top_p = _valid_float(item.get("top_p"), minimum=0.05, maximum=1.0)
            repetition_penalty = _valid_float(
                item.get("repetition_penalty"), minimum=0.5, maximum=3.0
            )
            cfg_rate = _valid_float(item.get("cfg_rate"), minimum=0.0, maximum=5.0)
            fragment_interval = _valid_float(
                item.get("fragment_interval"), minimum=0.01, maximum=2.0
            )
            aux_refs = _parse_aux_refs(item.get("aux_ref_audio_paths"))
            parsed[emo] = VoiceRefProfile(
                ref_audio=ref_audio,
                ref_text=ref_text,
                ref_lang=ref_lang,
                sample_steps=sample_steps,
                speed_factor=speed_factor,
                temperature=temperature,
                aux_ref_audio_paths=aux_refs,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                cfg_rate=cfg_rate,
                fragment_interval=fragment_interval,
            )
        self._refs_cache_mtime_ns = stat.st_mtime_ns
        self._refs_cache = parsed
        return parsed

    def available_emotions(self) -> list[str]:
        refs = self._load_emotion_refs()
        if not refs:
            return []
        ordered = list(refs.keys())
        if "normal" not in refs and self._config.tts_ref_audio and self._config.tts_ref_text:
            ordered.insert(0, "normal")
        return ordered

    def _resolve_ref_profile(self, emotion: str | None) -> tuple[str, VoiceRefProfile]:
        refs = self._load_emotion_refs()
        canonical = normalize_voice_emotion(emotion) or "normal"
        if canonical in refs:
            return canonical, refs[canonical]
        if "normal" in refs:
            return "normal", refs["normal"]
        if not self._config.tts_ref_audio or not self._config.tts_ref_text:
            raise TTSError("TTS_REF_AUDIO and TTS_REF_TEXT must be configured for voice mode.", reason="connection")
        return "normal", VoiceRefProfile(
            ref_audio=self._config.tts_ref_audio,
            ref_text=self._config.tts_ref_text,
            ref_lang=self._config.tts_ref_lang,
        )

    async def _client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            host = (urlparse(self._config.tts_url).hostname or "").lower()
            try:
                address = ip_address(host)
                is_local = (getattr(address, "ipv4_mapped", None) or address).is_loopback
            except ValueError:
                is_local = host.rstrip(".") == "localhost"
            self._owned_client = httpx.AsyncClient(
                timeout=self._config.tts_timeout_sec,
                trust_env=not is_local,
                limits=httpx.Limits(max_connections=18, max_keepalive_connections=8, keepalive_expiry=30.0),
            )
        return self._owned_client

    async def close(self) -> None:
        self._closed = True
        jobs = [job.task for job in self._jobs if job.task is not None]
        jobs.extend(task for task in (self._warmup_task, self._health_task) if task is not None)
        for task in jobs:
            task.cancel()
        if jobs or self._persist_tasks:
            await asyncio.gather(*jobs, *self._persist_tasks, return_exceptions=True)
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    def _policy(self) -> dict[str, Any]:
        if self._settings is not None:
            return self._settings.get_voice_policy(self._config)
        return voice_policy_defaults(self._config)

    @property
    def service_status(self) -> str:
        return "circuit_open" if self._open_until is not None else self._status

    def metrics_snapshot(self) -> dict[str, Any]:
        """Count completed synthesis requests, including admission failures and shared callers."""
        failure_count = sum(self._failures.values())
        total = self._success_count + failure_count
        cooldown = max(0.0, self._open_until - self._clock()) if self._open_until is not None else 0.0
        return {
            "status": self.service_status,
            "total": total, "success": self._success_count, "failure": failure_count,
            "degraded": self._degraded_count,
            "success_rate": self._success_count / total if total else 0.0,
            "avg_latency_ms": self._latency_ms / total if total else 0.0,
            "in_flight": self._active, "queued": len(self._queue),
            "circuit_state": "open" if cooldown else "half_open" if self._open_until is not None else "closed",
            "remaining_cooldown_sec": cooldown,
            "failure_reasons": dict(self._failures),
        }

    def reset_circuit(self) -> None:
        self._circuit_epoch += 1
        self._open_until = None
        self._probing = False
        self._consecutive_failures = 0
        self._status = "unknown"

    def _circuit_blocked(self) -> bool:
        return self._open_until is not None and (self._probing or self._clock() < self._open_until)

    async def check_health(self) -> bool:
        """Use HEAD on the configured route to check reachability without generating audio."""
        if self._closed or self._circuit_blocked():
            return False
        if self._health_task is None or self._health_task.done():
            self._health_task = asyncio.create_task(self._check_health())
        return await asyncio.shield(self._health_task)

    async def _check_health(self) -> bool:
        token = _tts_request.set(True)
        epoch = self._circuit_epoch
        try:
            timeout = min(_PROBE_TIMEOUT_SEC, self._policy()["timeout_sec"])
            async with asyncio.timeout(timeout):
                client = await self._client()
                async with client.stream("HEAD", self._config.tts_url, timeout=timeout) as response:
                    methods = {method.strip().upper() for method in response.headers.get("Allow", "").split(",")}
                    ready = response.is_success or (response.status_code == 405 and bool({"GET", "POST"} & methods))
        except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, OSError, ValueError):
            ready = False
        finally:
            _tts_request.reset(token)
        if epoch == self._circuit_epoch and self._open_until is None:
            self._status = "ready" if ready and not self._consecutive_failures else "degraded"
        return ready

    async def warmup(self, *, force: bool = True) -> bool:
        """Run one bounded synthesis probe. Startup calls honor the opt-in setting."""
        if self._closed or (not force and not self._policy()["warmup_enabled"]):
            return False
        if self._warmup_task is None or self._warmup_task.done():
            self._warmup_task = asyncio.create_task(self._warmup())
        return await asyncio.shield(self._warmup_task)

    async def _warmup(self) -> bool:
        deadline = time.monotonic() + _PROBE_TIMEOUT_SEC
        current = generation_deadline.get()
        token = generation_deadline.set(min(current, deadline) if current is not None else deadline)
        try:
            lang = self._config.tts_text_lang
            text = "こんにちは。" if lang in {"ja", "all_ja"} else "Hello." if lang == "en" else "你好。"
            await self.synthesize_bytes(text, text_lang=lang)
        except TTSError:
            return False
        finally:
            generation_deadline.reset(token)
        return True

    async def synthesize_bytes(
        self,
        text: str,
        *,
        text_lang: str | None = None,
        emotion: str | None = None,
        tuning: dict[str, Any] | None = None,
        unset: Sequence[str] = (),
    ) -> bytes:
        started = time.monotonic()
        try:
            effective_lang = (text_lang or self._config.tts_text_lang).strip() or "zh"
            clean_text = _clean_tts_text(text, text_lang=effective_lang)
            if not clean_text:
                raise TTSError("TTS input text is empty.", reason="empty_text")
            payload = self._build_payload(clean_text, effective_lang, emotion, tuning, unset)
            audio, retried = await self._submit(payload)
        except TTSError as exc:
            reason = exc.reason if exc.reason in _FAILURE_REASONS else "http_error"
            self._failures[reason] += 1
            self._degraded_count += int(reason != "empty_text")
            self._latency_ms += (time.monotonic() - started) * 1000
            raise
        self._success_count += 1
        self._degraded_count += int(retried)
        self._latency_ms += (time.monotonic() - started) * 1000
        return audio

    def _build_payload(self, clean_text, effective_lang, emotion, tuning, unset) -> dict[str, object]:
        _, profile = self._resolve_ref_profile(emotion)

        prompt_lang = profile.ref_lang or self._config.tts_ref_lang
        payload: dict[str, object] = {
            "text": clean_text,
            "text_lang": effective_lang,
            "ref_audio_path": profile.ref_audio,
            "prompt_text": profile.ref_text,
            "prompt_lang": prompt_lang,
            "text_split_method": "cut5",
            "batch_size": 1,
            "sample_steps": profile.sample_steps or self._config.tts_sample_steps,
            "media_type": "wav",
            "streaming_mode": False,
        }
        params = tts_tuning_defaults(self._config)
        if self._settings is not None:
            saved = self._settings.get_tts_tuning()
            for key in unset:
                saved.pop(key, None)
            params.update(saved)
        for key in ("top_k", *TTS_RANGES):
            value = getattr(profile, key)
            if value is not None:
                params[key] = value
        if tuning is not None:
            params.update(validate_tts_tuning(tuning))
        if params.pop("use_aux_refs"):
            raw_aux_refs = profile.aux_ref_audio_paths or self._config.tts_aux_ref_audios
            aux_refs = [p for p in raw_aux_refs if p and p != profile.ref_audio]
            if aux_refs:
                payload["aux_ref_audio_paths"] = aux_refs
        params["cfg_rate"] = profile.cfg_rate if profile.cfg_rate is not None else self._config.tts_cfg_rate
        payload.update({key: value for key, value in params.items() if value is not None})
        return payload

    async def _submit(self, payload: dict[str, object]) -> tuple[bytes, bool]:
        if self._closed:
            raise TTSError("GPT-SoVITS client is closed.", reason="connection")
        policy = self._policy()
        limit = policy["timeout_sec"]
        started = time.monotonic()
        try:
            wait_until = started + remaining_generation_time(limit)
        except TimeoutError:
            raise TTSError("GPT-SoVITS synthesis timed out", reason="timeout") from None
        key = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        job = self._flights.get(key)
        if job is None or job.task is None or job.task.done() or job.task.cancelling():
            if self._circuit_blocked():
                raise TTSError("GPT-SoVITS circuit is open.", reason="circuit_open")
            self._promote(policy["max_concurrency"])
            if self._active >= policy["max_concurrency"] and len(self._queue) >= policy["max_queue"]:
                raise TTSError("GPT-SoVITS synthesis queue is full.", reason="queue_full")
            job = _Synthesis(started + limit)
            self._flights[key] = job
            self._jobs.add(job)
            self._queue.append(job)
            job.task = asyncio.create_task(self._run_synthesis(job, payload))
            job.task.add_done_callback(lambda done: self._finish_job(key, job, done))
            self._promote(policy["max_concurrency"])
        assert job.task is not None
        job.waiters += 1
        try:
            wait_timeout = max(0.0, wait_until - time.monotonic()) if wait_until < job.deadline else None
            async with asyncio.timeout(wait_timeout):
                return await asyncio.shield(job.task)
        except TimeoutError:
            raise TTSError("GPT-SoVITS synthesis timed out", reason="timeout") from None
        finally:
            job.waiters -= 1
            if not job.waiters and not job.task.done():
                job.task.cancel()

    def _promote(self, maximum: int) -> None:
        while not self._closed and self._queue and self._active < maximum:
            job = self._queue.popleft()
            if job.task is not None and not job.task.cancelling():
                self._active += 1
                job.start.set()

    def _finish_job(self, key, job, done) -> None:
        if not done.cancelled():
            done.exception()
        self._jobs.discard(job)
        if self._flights.get(key) is job:
            del self._flights[key]
        if job.start.is_set():
            self._active -= 1
        elif job in self._queue:
            self._queue.remove(job)
        self._promote(self._policy()["max_concurrency"])

    async def _run_synthesis(self, job: _Synthesis, payload) -> tuple[bytes, bool]:
        epoch = None
        probe = False
        deadline = job.deadline
        token = _tts_request.set(True)
        try:
            async with asyncio.timeout(max(0, deadline - time.monotonic())):
                await job.start.wait()
                if time.monotonic() >= deadline:
                    raise TimeoutError
                if self._circuit_blocked():
                    raise TTSError("GPT-SoVITS circuit is open.", reason="circuit_open")
                epoch = self._circuit_epoch
                probe = self._open_until is not None
                if probe:
                    self._probing = True
                result = await self._synthesize_segments(payload, deadline, retry=not probe)
        except TimeoutError:
            self._report_service_outcome(epoch, "timeout", probe)
            raise TTSError("GPT-SoVITS synthesis timed out", reason="timeout") from None
        except TTSError as exc:
            self._report_service_outcome(epoch, exc.reason, probe)
            raise
        else:
            self._report_service_outcome(epoch, None, probe)
            return result
        finally:
            if probe and epoch == self._circuit_epoch:
                self._probing = False
            _tts_request.reset(token)

    def _report_service_outcome(self, epoch, reason, probe: bool) -> None:
        if epoch != self._circuit_epoch:
            return
        if reason is None:
            self._consecutive_failures = 0
            self._open_until = None
            self._status = "ready"
        elif reason in _SERVICE_FAILURES:
            self._status = "degraded"
            self._consecutive_failures += 1
            policy = self._policy()
            if probe or self._consecutive_failures >= policy["circuit_failure_threshold"]:
                self._open_until = self._clock() + policy["circuit_cooldown_sec"]
                self._circuit_epoch += 1
                self._probing = False

    async def _synthesize_segments(self, payload, deadline, *, retry: bool) -> tuple[bytes, bool]:
        client = await self._client()
        segments = split_tts_segments(str(payload["text"]))
        wavs = []
        size = 0
        retried = False
        for segment in segments:
            while True:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    raise TimeoutError
                try:
                    raw = await self._request_wav(client, {**payload, "text": segment}, timeout)
                except httpx.ConnectError:
                    if retry and not retried:
                        retried = True
                        continue
                    raise TTSError("GPT-SoVITS connection failed", reason="connection") from None
                except httpx.TimeoutException:
                    raise TimeoutError from None
                except (httpx.RequestError, OSError):
                    raise TTSError("GPT-SoVITS connection failed", reason="connection") from None
                except (httpx.HTTPError, httpx.InvalidURL, ValueError):
                    raise TTSError("GPT-SoVITS request failed", reason="http_error") from None
                try:
                    wav = await asyncio.to_thread(normalize_pauses, raw)
                except (wave.Error, EOFError, ValueError, OverflowError):
                    raise TTSError("GPT-SoVITS returned invalid WAV payload.", reason="invalid_wav") from None
                if wav is not None:
                    break
                if not retry or retried:
                    raise SilentAudioError("GPT-SoVITS returned silent audio.")
                retried = True
                logger.warning("TTS silent WAV; retrying synthesis once.")
            size += len(wav)
            if size > MAX_WAV_BYTES:
                raise TTSError("GPT-SoVITS WAV response too large.", reason="invalid_wav")
            wavs.append(wav)
        if len(wavs) == 1:
            return wavs[0], retried
        try:
            return await asyncio.to_thread(concatenate_pcm_wavs, wavs, max_bytes=MAX_WAV_BYTES), retried
        except (wave.Error, EOFError, ValueError, OverflowError):
            raise TTSError("GPT-SoVITS returned incompatible or oversized WAV segments.", reason="invalid_wav") from None

    async def _request_wav(
        self, client: httpx.AsyncClient, payload: dict[str, object], timeout: float
    ) -> bytes:
        async with client.stream(
            "POST", self._config.tts_url,
            headers={"Content-Type": "application/json; charset=utf-8", "Accept-Encoding": "identity"},
            json=payload,
            timeout=timeout,
        ) as resp:
            if resp.status_code != 200:
                raise TTSError(f"GPT-SoVITS HTTP {resp.status_code}", reason="http_error")
            if resp.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise TTSError("Unsupported WAV response encoding.", reason="invalid_wav")
            if int(resp.headers.get("Content-Length", "0")) > MAX_WAV_BYTES:
                raise TTSError("GPT-SoVITS WAV response too large.", reason="invalid_wav")
            audio_bytes = bytearray()
            async for chunk in resp.aiter_bytes():
                if len(audio_bytes) + len(chunk) > MAX_WAV_BYTES:
                    raise TTSError("GPT-SoVITS WAV response too large.", reason="invalid_wav")
                audio_bytes.extend(chunk)
        if not is_valid_wav_bytes(audio_bytes):
            raise TTSError(
                f"GPT-SoVITS returned invalid WAV payload ({len(audio_bytes)} bytes).", reason="invalid_wav",
            )
        return bytes(audio_bytes)

    async def synthesize(
        self,
        text: str,
        *,
        text_lang: str | None = None,
        emotion: str | None = None,
        tuning: dict[str, Any] | None = None,
    ) -> Path:
        audio_bytes = await self.synthesize_bytes(text, text_lang=text_lang, emotion=emotion, tuning=tuning)
        if self._closed:
            raise TTSError("GPT-SoVITS client is closed.", reason="connection")
        persist_task = asyncio.create_task(
            asyncio.to_thread(self._persist_wav_atomic, audio_bytes)
        )
        self._persist_tasks.add(persist_task)
        persist_task.add_done_callback(self._persist_tasks.discard)
        try:
            return await asyncio.shield(persist_task)
        except asyncio.CancelledError:
            def discard_result(completed: asyncio.Task[Path]) -> None:
                if completed.cancelled():
                    return
                if completed.exception() is None:
                    self.cleanup_file(completed.result())

            persist_task.add_done_callback(discard_result)
            raise

    def _persist_wav_atomic(self, audio_bytes: bytes) -> Path:
        tmp_path: Path | None = None
        final_path: Path | None = None
        manager = self._temp_manager
        tmp_leased = False
        final_leased = False
        try:
            outbox = self._config.outbox_dir.resolve()
            outbox.mkdir(parents=True, exist_ok=True)
            final_path = outbox / f"tts-{uuid.uuid4().hex}.wav"
            tmp_path = outbox / f".{final_path.name}.tmp"
            manager.acquire(tmp_path)
            tmp_leased = True
            tmp_path.write_bytes(audio_bytes)
            manager.acquire(final_path)
            final_leased = True
            os.replace(tmp_path, final_path)
        except OSError:
            if tmp_leased and tmp_path is not None:
                manager.release(tmp_path)
                tmp_leased = False
            if final_leased and final_path is not None:
                manager.release(final_path)
                final_leased = False
            if tmp_path is not None:
                try:
                    self.cleanup_file(tmp_path)
                except Exception as exc:
                    logger.warning(
                        "Failed to remove synthesized WAV (%s).", type(exc).__name__
                    )
            raise TTSError("Failed to write synthesized WAV.") from None
        finally:
            if tmp_leased and tmp_path is not None:
                manager.release(tmp_path)
            if final_leased and final_path is not None:
                manager.release(final_path)

        assert final_path is not None
        return final_path

    def cleanup_file(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to remove synthesized WAV (%s).", type(exc).__name__)

    def cleanup_expired_files(self, retention_sec: int | None = None) -> int:
        ttl = (
            retention_sec
            if retention_sec is not None
            else self._temp_manager.policy()["ttl_sec"]
        )
        return self._temp_manager.cleanup_expired_files(ttl)
