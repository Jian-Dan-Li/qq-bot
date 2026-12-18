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
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import chain
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Protocol, Sequence
from urllib.parse import urlparse

import httpx

from ._tts_audio import normalize_pauses
from .config import TTS_SAMPLE_STEPS_MAX, TTS_TOP_K_MAX, BridgeConfig
from .settings import TTS_RANGES, AccountSettingsStore, validate_tts_tuning

logger = logging.getLogger(__name__)
MAX_WAV_BYTES = 16 * 1024 * 1024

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


class SilentAudioError(TTSError):
    """Both synthesis attempts produced silence."""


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


def _clean_tts_text(raw: str) -> str:
    # Strip decorative quotation marks that interfere with GPT-SoVITS cut5 sentence splitting.
    cleaned = re.sub(r'[“”"「」『』]', "", raw)
    # Normalize dash-ellipsis mixtures into clean Japanese ellipsis pause
    cleaned = re.sub(r"[—―\-]{1,2}\.{2,}|[—―]{2,}", "……", cleaned)
    cleaned = fix_invalid_japanese_small_kana(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class GPTSoVITSClient:
    """Client for local GPT-SoVITS api_v2.py /tts endpoint (V5 Turbo defaults)."""

    def __init__(
        self,
        config: BridgeConfig,
        http_client: httpx.AsyncClient | None = None,
        *,
        settings: AccountSettingsStore | None = None,
    ) -> None:
        self._settings = settings
        self._config = config
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None
        self._persist_tasks: set[asyncio.Task[Path]] = set()
        self._refs_cache_mtime_ns: int | None = None
        self._refs_cache: dict[str, VoiceRefProfile] = {}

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
            raise TTSError("TTS_REF_AUDIO and TTS_REF_TEXT must be configured for voice mode.")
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
            )
        return self._owned_client

    async def close(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    async def synthesize_bytes(
        self,
        text: str,
        *,
        text_lang: str | None = None,
        emotion: str | None = None,
        tuning: dict[str, Any] | None = None,
        unset: Sequence[str] = (),
    ) -> bytes:
        clean_text = _clean_tts_text(text)
        if not clean_text:
            raise TTSError("TTS input text is empty.")
        _, profile = self._resolve_ref_profile(emotion)

        effective_lang = (text_lang or self._config.tts_text_lang).strip() or "zh"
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

        token = _tts_request.set(True)
        try:
            client = await self._client()
            timeout = remaining_generation_time(self._config.tts_timeout_sec)
            async with asyncio.timeout(timeout):
                for attempt in (1, 2):
                    raw = await self._request_wav(client, payload, timeout)
                    try:
                        result = await asyncio.to_thread(normalize_pauses, raw)
                    except (wave.Error, EOFError, ValueError, OverflowError):
                        raise TTSError("GPT-SoVITS returned invalid WAV payload.") from None
                    if result is not None:
                        return result
                    logger.warning("TTS silent WAV attempt=%d/2", attempt)
                raise SilentAudioError("GPT-SoVITS returned silence twice.")
        except (TimeoutError, httpx.TimeoutException):
            raise TTSError("GPT-SoVITS synthesis timed out") from None
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, OSError):
            raise TTSError("GPT-SoVITS request failed") from None
        finally:
            _tts_request.reset(token)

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
                raise TTSError(f"GPT-SoVITS HTTP {resp.status_code}")
            if resp.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise TTSError("Unsupported WAV response encoding.")
            if int(resp.headers.get("Content-Length", "0")) > MAX_WAV_BYTES:
                raise TTSError("GPT-SoVITS WAV response too large.")
            audio_bytes = bytearray()
            async for chunk in resp.aiter_bytes():
                if len(audio_bytes) + len(chunk) > MAX_WAV_BYTES:
                    raise TTSError("GPT-SoVITS WAV response too large.")
                audio_bytes.extend(chunk)
        if not is_valid_wav_bytes(audio_bytes):
            raise TTSError(
                f"GPT-SoVITS returned invalid WAV payload ({len(audio_bytes)} bytes)."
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
        try:
            outbox = self._config.outbox_dir.resolve()
            outbox.mkdir(parents=True, exist_ok=True)
            final_path = outbox / f"tts-{uuid.uuid4().hex}.wav"
            tmp_path = outbox / f".{final_path.name}.tmp"
            tmp_path.write_bytes(audio_bytes)
            os.replace(tmp_path, final_path)
        except OSError:
            if tmp_path is not None:
                try:
                    self.cleanup_file(tmp_path)
                except Exception as exc:
                    logger.warning(
                        "Failed to remove synthesized WAV (%s).", type(exc).__name__
                    )
            raise TTSError("Failed to write synthesized WAV.") from None

        return final_path

    def cleanup_file(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to remove synthesized WAV (%s).", type(exc).__name__)

    def cleanup_expired_files(self, retention_sec: int | None = None) -> int:
        ttl = retention_sec if retention_sec is not None else self._config.uncertain_file_retention_sec
        outbox = self._config.outbox_dir
        if not outbox.exists():
            return 0
        now = time.time()
        removed = 0
        patterns = ("tts-*.wav", ".tts-*.wav.tmp", "draw-*.png", "draw-*.jpg", "draw-*.webp", ".draw-*.tmp")
        for item in chain.from_iterable(outbox.glob(pattern) for pattern in patterns):
            try:
                if now - item.stat().st_mtime >= ttl:
                    item.unlink()
                    removed += 1
            except OSError as exc:
                logger.warning("Failed to remove expired outbox file (%s).", type(exc).__name__)
        return removed
