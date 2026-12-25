from __future__ import annotations

import asyncio
import inspect
import sqlite3
import time
from dataclasses import dataclass, replace
from logging import Logger
from typing import TYPE_CHECKING, Awaitable, Callable, Collection, Sequence

from .soma import SomaExpressionPlan, SomaScope
from ._bilibili import is_allowed_cover_url
from ._group_message import OWNER_ONLY_COMMANDS
from ._worker_commands import handle_memory_command, handle_proactive_and_reminder_command
from ._llm_budget import BudgetDeniedError
from ._llm_prompts import _contains_japanese_kana
from .agy_client import AgyError, _persona_hash
from .llm_client import LLMError
from .long_memory import LongTermMemoryStore
from ._llm_context import ContextBuilder
from ._llm_cache import PromptCacheHelper
from ._memory_intelligence import should_recall_memory
from ._persona_engine import classify_dialogue_intent
from .models import CommandTask, ImageAttachment

_SERIOUS_NO_STICKER_INTENTS = frozenset({
    "serious_question",
    "study_tech",
    "farewell",
    "emotional_venting",
})
_DIALOGUE_TO_VOICE_EMOTION: dict[str, tuple[str, ...]] = {
    "caring": ("soft", "normal"),
    "surprised": ("surprised", "normal"),
    "serious": ("stern", "normal"),
    "happy": ("happy", "normal"),
    "curious": ("normal", "surprised"),
    "calm": ("normal",),
}


def _filter_stickers_for_context(
    categories: Sequence[str],
    *,
    intent_name: str,
    is_serious: bool,
    frequency: str,
    mode: str,
    last_category: str = "",
) -> list[str]:
    if frequency == "off":
        return []
    cats = [c for c in categories if c]
    if not cats:
        return []
    if mode != "raw":
        if is_serious or intent_name in _SERIOUS_NO_STICKER_INTENTS:
            return []
        if intent_name == "seeking_comfort":
            return [c for c in cats if c.lower() == "comfort"]
        if last_category and len(cats) > 1:
            filtered = [c for c in cats if c.lower() != last_category.lower()]
            if filtered:
                return filtered
    return cats


def _align_voice_emotion(
    dialogue_emotion: str,
    intent_name: str,
    reply_text: str,
    available: Sequence[str],
    infer_fn: Callable[[str, Sequence[str]], str],
    *, soma_hint: str = "",
) -> str | None:
    if not available:
        return None
    avail_map = {e.strip().lower(): e.strip().lower() for e in available if e and e.strip()}
    if not avail_map:
        return None
    inferred = infer_fn(reply_text, available)
    if inferred and inferred != "normal" and inferred in avail_map:
        return inferred
    if intent_name in {"seeking_comfort", "emotional_venting"} and "soft" in avail_map:
        return "soft"
    for candidate in _DIALOGUE_TO_VOICE_EMOTION.get(dialogue_emotion, ()):
        if candidate in avail_map:
            if candidate == "normal" and soma_hint and soma_hint in available:
                return soma_hint
            return candidate
    if soma_hint and soma_hint in available:
        return soma_hint
    return inferred or next(iter(avail_map.values()))


def _is_aligned_ja_voice(reply_text: str, voice_text: str) -> bool:
    clean_ja = (voice_text or "").strip()
    if len(clean_ja) < 2 or not _contains_japanese_kana(clean_ja):
        return False
    clean_zh = (reply_text or "").strip()
    if len(clean_zh) >= 12:
        if len(clean_ja) < max(3, len(clean_zh) // 6):
            return False
        if len(clean_ja) > max(180, len(clean_zh) * 6):
            return False
    return True

if TYPE_CHECKING:
    from .worker import BridgeWorker


@dataclass(frozen=True)
class _PreparedReply:
    text: str
    voice_text: str
    tts_lang: str | None
    voice_emotion: str | None
    memory_user_text: str
    sticker_categories: list[str]
    chosen_sticker: str | None
    cancelled_reason: str = ""
    persona_hash: str = ""
    used_agy: bool = False
    memory_is_current: Callable[[], bool] | None = None
    memory_derived_reply: bool = False
    preserve_structure: bool = False
    dialogue_intent: str = ""
    dialogue_emotion: str = ""


def _cancelled_reply(reason: str) -> _PreparedReply:
    return _PreparedReply(
        text="",
        voice_text="",
        tts_lang=None,
        voice_emotion=None,
        memory_user_text="",
        sticker_categories=[],
        chosen_sticker=None,
        cancelled_reason=reason,
    )


def _is_group_muted(worker: BridgeWorker, task: CommandTask) -> bool:
    if task.chat_type != "group":
        return False
    if task.command in OWNER_ONLY_COMMANDS and task.sender_id in worker._config.allowed_private_qq:
        return False
    checker = getattr(worker, "_group_muted_for_task", None)
    if callable(checker):
        return bool(checker(task))
    return bool(worker._settings.resolve_group_policy(task.target_id, worker._config).muted)


def _accepts_keyword(fn: Callable[..., object], name: str) -> bool:
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _declares_keyword(fn: Callable[..., object], name: str) -> bool:
    """Return True only when ``fn`` explicitly declares ``name`` (not via **kwargs)."""
    try:
        parameter = inspect.signature(fn).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _scope_kwargs(fn: Callable[..., object], scope_key: str) -> dict[str, object]:
    if scope_key and _declares_keyword(fn, "scope_key"):
        return {"scope_key": scope_key}
    return {}


async def _download_cover_urls(
    download_images: Callable[..., Awaitable[list[ImageAttachment]]],
    urls: Sequence[str],
    *,
    max_images: int,
    max_bytes: int,
    allowed_hosts: Collection[str] | None,
    scope_key: str = "",
) -> list[ImageAttachment]:
    kwargs: dict[str, object] = {
        "max_images": max_images,
        "max_bytes": max_bytes,
        "allowed_hosts": allowed_hosts,
    }
    if _accepts_keyword(download_images, "url_validator"):
        kwargs["url_validator"] = is_allowed_cover_url
    kwargs.update(_scope_kwargs(download_images, scope_key))
    return await download_images(urls, **kwargs)


async def _download_with_cover_protection(
    worker: BridgeWorker,
    image_urls: Sequence[str],
    cover_url: str,
    *,
    download_images: Callable[..., Awaitable[list[ImageAttachment]]],
    scope_key: str = "",
) -> list[ImageAttachment]:
    max_images = worker._config.vision_max_images
    max_bytes = worker._config.vision_max_bytes
    allowed_hosts = worker._vision_allowed_hosts
    normal_urls = tuple(url for url in image_urls if url != cover_url)
    results: list[ImageAttachment] = []
    if normal_urls and max_images > 0:
        if worker._image_downloader is not None:
            downloaded = await worker._image_downloader(normal_urls)
            results.extend(downloaded[:max_images])
        else:
            results.extend(await download_images(
                normal_urls,
                max_images=max_images,
                max_bytes=max_bytes,
                allowed_hosts=allowed_hosts,
                **_scope_kwargs(download_images, scope_key),
            ))
    remaining = max_images - len(results)
    if remaining > 0:
        results.extend(await _download_cover_urls(
            download_images,
            (cover_url,),
            max_images=remaining,
            max_bytes=max_bytes,
            allowed_hosts=allowed_hosts,
            scope_key=scope_key,
        ))
    return results[:max_images]


async def handle_local_chat_command(worker, task, mode, mode_version, start_ts) -> bool:
    if await handle_proactive_and_reminder_command(worker, task, mode, mode_version, start_ts):
        return True
    return await handle_memory_command(worker, task, mode, mode_version, start_ts)


@dataclass
class SomaTurn:
    scope: SomaScope
    event_id: str
    generation: int
    mode: str
    revision: int
    intent: str
    plan: SomaExpressionPlan
    scoreable: bool
    current: Callable[[], bool]
    tokens: int = 0
    confirmed: bool = False
    delivered: bool = False
    fallback: bool = False
    failure: str = ""
    used_soma: bool = False
    policy_mode: str = ""
    rollout_revision: int = 0
    any_core_delivered: bool = False
    any_sticker_delivered: bool = False
    any_uncertain: bool = False
    any_failed: bool = False
    used_fallback_text: bool = False
    cancel_exception: bool = False
    cancelled_midway: bool = False
    llm_failed: bool = False

    def note(self, kind: str, outcome: str) -> None:
        if kind == "sticker":
            if outcome == "ok":
                self.any_sticker_delivered = True
            return
        if outcome == "ok":
            self.any_core_delivered = True
            self.confirmed = True
        elif outcome == "uncertain":
            self.any_uncertain = True
        else:
            self.any_failed = True

    def note_receipt(self, receipt: object, kind: str = "core") -> None:
        data = receipt if isinstance(receipt, dict) else {}
        code = data.get("retcode", 0)
        if type(code) is not int or code != 0 or data.get("status") == "failed":
            outcome = "failed"
        elif not isinstance(receipt, dict) or data.get(
            "status", "ok" if "retcode" in data else ""
        ) != "ok":
            outcome = "uncertain"
        else:
            outcome = "ok"
        self.note(kind, outcome)


def _prepare_soma(worker, task, intent, policy, available, current):
    engine = worker._soma_engine
    config = engine.get_policy()
    if config.mode == "off" or (task.chat_type == "group" and not config.group_state_enabled):
        return None
    revision = engine.policy_revision
    group = task.target_id if task.chat_type == "group" else None
    persona_id, _ = worker._settings.resolve_stable_persona_id(group)
    scope = SomaScope(task.account_id, persona_id, task.chat_key, task.sender_id, task.chat_type)
    effective = engine.effective_mode(scope)
    if effective == "off":
        return None
    event = str(task.message_id or task.request_id)
    enabled = policy.get("emotion_enabled", True)
    generation, category = engine.on_user_input(
        scope, stable_event_id=event, source_memory_id=event, text=task.argument,
        intent=intent, directed_at_bot=not task.is_chime_in, is_quoted=task.is_quote_only,
        has_quote=getattr(task, "has_quote", False),
        is_forwarded=getattr(task, "is_forwarded", False),
        is_bot_text=getattr(task, "is_bot_text", False),
        emotion_enabled=enabled,
    )
    snapshot = engine.snapshot(scope)
    if category and generation != snapshot.reset_generation:
        return None
    if snapshot.health.status != "ok" or revision != engine.policy_revision:
        return None
    if not available and hasattr(worker._tts, "available_emotions"):
        available = worker._tts.available_emotions()
    plan = engine.build_expression(
        snapshot, intent=intent, is_raw_mode=policy.get("mode") == "raw",
        emotion_enabled=enabled, available_voice_emotions=available,
    )
    used_soma = effective == "active" and bool(plan.inject or plan.voice_emotion_hint)
    turn = SomaTurn(scope, event, snapshot.reset_generation, effective, revision, intent, plan,
                    bool(category), current, used_soma=used_soma,
                    policy_mode=config.mode, rollout_revision=engine.rollout_revision)
    return turn


async def prepare_reply(
    worker: BridgeWorker,
    task: CommandTask,
    *,
    send_text: bool,
    send_voice: bool,
    download_images_for_vision: Callable[..., Awaitable[list[ImageAttachment]]],
    infer_voice_emotion: Callable[[str, Sequence[str]], str],
    get_logger: Callable[[], Logger],
) -> _PreparedReply | LLMError | BudgetDeniedError:
    """Prepare reply content before the worker rechecks delivery eligibility."""
    if _is_group_muted(worker, task):
        return _cancelled_reply("group_muted")
    voice_lang = worker._settings.get_voice_language()
    use_ja_voice = send_voice and voice_lang == "ja"
    tts_lang: str | None = "all_ja" if use_ja_voice else None

    is_llm_turn = task.command in {"chat", "ask"}
    memory_user_text = ""
    voice_emotion: str | None = task.voice_emotion or None
    chosen_sticker: str | None = None
    persona = worker._settings.get_persona()
    group_policy = None
    if task.chat_type == "group":
        group_policy = worker._settings.resolve_group_policy(task.target_id, worker._config)
        persona = group_policy.persona or persona
    active_persona_hash = _persona_hash(persona)
    answered_by_agy = False
    memory_is_current = None
    memory_derived_reply = False
    runtime = worker._llm_runtime
    structured = worker._llm_context_for_task(task, persona) if (
        is_llm_turn or (task.command == "say" and use_ja_voice)
    ) else None
    use_long_memory = (
        worker._long_memory is not None
        and (
            (task.chat_type == "private" and worker._config.long_memory_enabled)
            or (task.chat_type == "group" and group_policy is not None and group_policy.long_memory_enabled)
        )
    )
    use_agy = (
        is_llm_turn
        and worker._config.agy_enabled
        and (worker._agy is not None or runtime is not None)
        and (
            (task.chat_type == "private" and worker._config.agy_private_enabled)
            or (task.chat_type == "group" and group_policy is not None and group_policy.llm_route == "agy")
        )
    )
    avail_emotions: list[str] = (
        worker._tts.available_emotions()  # type: ignore[attr-defined]
        if (send_voice and hasattr(worker._tts, "available_emotions"))
        else []
    )
    dialogue_policy = (
        worker._settings.get_dialogue_policy()
        if hasattr(worker._settings, "get_dialogue_policy")
        else {"mode": "natural", "conciseness": "balanced", "sticker_frequency": "normal"}
    )
    dialogue_intent = (
        classify_dialogue_intent(
            task.argument,
            (),
            conciseness=dialogue_policy.get("conciseness", "balanced"),
        )
        if is_llm_turn
        else None
    )
    dialogue_emotion = "calm"
    preserve_structure = False
    last_sticker_cat = getattr(worker, "_sticker_last_category", {}).get(
        (task.account_id, task.chat_key), ""
    )
    raw_stickers: list[str] = (
        worker._stickers.available_categories()
        if (
            is_llm_turn
            and send_text
            and not send_voice
            and worker._can_send_sticker_now(task)
            and worker._stickers is not None
        )
        else []
    )
    avail_stickers: list[str] = (
        _filter_stickers_for_context(
            raw_stickers,
            intent_name=dialogue_intent.intent if dialogue_intent is not None else "casual_chat",
            is_serious=bool(dialogue_intent.is_serious) if dialogue_intent is not None else False,
            frequency=str(dialogue_policy.get("sticker_frequency", "normal")),
            mode=str(dialogue_policy.get("mode", "natural")),
            last_category=last_sticker_cat,
        )
        if raw_stickers
        else []
    )

    if task.command == "ping":
        reply_text = "pong"
        voice_text = "pong"
        tts_lang = None
    elif task.command == "say":
        reply_text = task.argument
        voice_text = task.argument
        if use_ja_voice and (runtime is not None or hasattr(worker._llm, "translate_to_japanese")):
            try:
                with worker._stage("llm"):
                    if runtime is not None:
                        voice_text = await runtime.translate_to_japanese(
                            reply_text, persona=persona, call_ctx=worker._llm_call_context(task, "translate"),
                            context=structured,
                        )
                    else:
                        voice_text = await worker._llm.translate_to_japanese(  # type: ignore[attr-defined]
                            reply_text, persona=persona
                        )
            except (LLMError, BudgetDeniedError) as exc:
                get_logger().warning(
                    "Japanese translation for /say failed (%s); falling back to raw text.", exc
                )
                voice_text = reply_text
                tts_lang = None
        if runtime is not None and tts_lang == "all_ja" and not _contains_japanese_kana(voice_text):
            tts_lang = None
        if send_voice and not voice_emotion and avail_emotions:
            inferred = infer_voice_emotion(reply_text, avail_emotions)
            if inferred == "normal" and voice_text != reply_text:
                inferred = infer_voice_emotion(voice_text, avail_emotions)
            voice_emotion = inferred
    else:
        with worker._stage("memory"):
            if _accepts_keyword(worker._memory.get_history, "persona_hash"):
                history = worker._memory.get_history(
                    task.account_id, task.chat_key, persona_hash=active_persona_hash
                )
            else:
                history = worker._memory.get_history(task.account_id, task.chat_key)
        if task.chat_type == "group":
            suffix = task.sender_id[-4:] if len(task.sender_id) >= 4 else (task.sender_id or "")
            speaker_tag = f"群友#{suffix}" if suffix else "群友"
            memory_user_text = f"[{speaker_tag}]: {task.argument}"
        else:
            memory_user_text = task.argument

        image_urls = task.image_urls
        cover_url = ""
        extra_context = ""
        if task.is_chime_in and task.ambient_context:
            context_block = "\n".join(task.ambient_context)
            llm_prompt = (
                "（下面是群里大家刚聊的几句话，没人专门艾特你，你路过听见了，"
                "顺着话题像熟人一样简短自然地插一句嘴或接个梗，一两句话就行）\n"
                f"{context_block}"
            )
        else:
            prompt_parts: list[str] = []
            if task.ambient_context and len(task.ambient_context) > 1:
                context_block = "\n".join(task.ambient_context[:-1])
                prompt_parts.append(f"（群里刚才的上下文：\n{context_block}\n）")
            if task.quoted_context:
                prompt_parts.append(task.quoted_context)
            media = worker._settings.get_media_tools(worker._config)
            if (
                is_llm_turn and not task.is_chime_in and media["bilibili_enabled"]
                and (group_policy is None or group_policy.bilibili_enabled)
            ):
                with worker._stage("media"):
                    summary = await worker._bilibili.resolve_from_texts(
                        task.argument, task.quoted_context, scope_key=task.chat_key
                    )
                if summary is not None:
                    extra_context = summary.format_context()
                    prompt_parts.append(extra_context)
                    cover_url = summary.cover_url or ""
                    if (
                        media["bilibili_cover_vision_enabled"] and worker._config.vision_enabled
                        and summary.cover_url and summary.cover_url not in image_urls
                        and len(image_urls) < worker._config.vision_max_images
                    ):
                        image_urls = (*image_urls, summary.cover_url)
            prompt_parts.append(memory_user_text)
            llm_prompt = "\n".join(prompt_parts)

        if _is_group_muted(worker, task):
            return _cancelled_reply("group_muted")

        vision_images: list[ImageAttachment] = []
        purpose = "chime" if task.is_chime_in else "ask" if task.command == "ask" else "chat"
        route = "agy" if use_agy else worker._config.llm_provider.lower()
        call_ctx = worker._llm_call_context(task, purpose, provider=route)
        wants_images = bool(image_urls and worker._config.vision_enabled)
        vision_capable = (
            runtime.supports_vision(call_ctx) if runtime is not None and wants_images
            else worker._config.llm_provider.lower() == "gemini" or use_agy
        )
        vision_note = ""
        if (
            image_urls
            and worker._config.vision_enabled
            and vision_capable
        ):
            with worker._stage("media"):
                vision_scope = f"{task.account_id}:{task.chat_key}"
                protected_cover = cover_url if cover_url and cover_url in image_urls else ""
                if protected_cover:
                    vision_images = await _download_with_cover_protection(
                        worker,
                        image_urls,
                        protected_cover,
                        download_images=download_images_for_vision,
                        scope_key=vision_scope,
                    )
                elif worker._image_downloader is not None:
                    vision_images = await worker._image_downloader(image_urls)
                else:
                    vision_images = await download_images_for_vision(
                        image_urls,
                        max_images=worker._config.vision_max_images,
                        max_bytes=worker._config.vision_max_bytes,
                        allowed_hosts=worker._vision_allowed_hosts,
                        **_scope_kwargs(download_images_for_vision, vision_scope),
                    )
            if not vision_images:
                vision_note = (
                    "\n\uff08\u56fe\u7247\u52a0\u8f7d\u5931\u8d25\uff0c\u8bf7\u8bf4\u660e\u6ca1\u770b\u6e05\uff0c\u4e0d\u8981\u7f16\u9020\u56fe\u7247\u5185\u5bb9\u3002\uff09"
                )
                llm_prompt = (
                    f"{llm_prompt}\n"
                    "（提示：对方附带或引用了图片，但图片暂时加载失败或超过体积上限，"
                    "请坦白说明没看清这张图，不要瞎编图片内容。）"
                )

        long_memory_block = ""
        memory_items = ()
        observed_sources = ()
        observed_count = 0
        assert structured is not None
        base_generation_check = structured.generation_is_current
        owner_bridge = (
            task.chat_type == "private" and task.target_id == task.sender_id
            and task.sender_id in worker._config.allowed_private_qq
            and worker._config.long_memory_group_bridge_enabled
        )

        def source_states():
            store = worker._long_memory
            if not owner_bridge or store is None:
                return {}
            result = {}
            for gid in sorted(worker._config.allowed_group_ids):
                policy = worker._settings.resolve_group_policy(gid, worker._config)
                if policy.muted or not policy.long_memory_enabled:
                    continue
                if worker._ban_checker is not None and worker._ban_checker(gid):
                    continue
                key = f"group:{gid}"
                result[key] = (
                    worker._memory.get_clear_generation(task.account_id, key),
                    store.get_clear_generation(task.account_id, key),
                    _persona_hash(policy.persona or worker._settings.get_persona()),
                )
            return result

        try:
            bridge_states = source_states()
        except (sqlite3.Error, OSError):
            return _cancelled_reply("bridge_source_unavailable")
        recent_context = "\n".join(item.content for item in history[-4:] if item.role == "user")
        dialogue_intent = classify_dialogue_intent(
            task.argument,
            history,
            conciseness=dialogue_policy.get("conciseness", "balanced"),
        )
        preserve_structure = (
            dialogue_policy.get("mode", "natural") != "raw" and dialogue_intent.is_serious
        )
        if raw_stickers:
            avail_stickers = _filter_stickers_for_context(
                raw_stickers,
                intent_name=dialogue_intent.intent,
                is_serious=dialogue_intent.is_serious,
                frequency=str(dialogue_policy.get("sticker_frequency", "normal")),
                mode=str(dialogue_policy.get("mode", "natural")),
                last_category=last_sticker_cat,
            )
        if runtime is not None and hasattr(runtime, "dialogue_engine"):
            dialogue_emotion = runtime.dialogue_engine.emotion_store.get(
                task.account_id, task.chat_key
            )
        if use_long_memory and worker._long_memory is not None:
            def recall_sync():
                store = worker._long_memory
                recall_kwargs: dict[str, object] = {
                    "limit": worker._config.long_memory_recall_limit,
                    "subject_id": task.sender_id,
                    "persona_key": active_persona_hash,
                    "recent_context": recent_context,
                    "apply_topic_gate": True,
                }
                if _accepts_keyword(store.recall_facts, "topic_shift"):
                    recall_kwargs["topic_shift"] = dialogue_intent.topic_shift
                recalled = store.recall_facts(
                    task.account_id, task.chat_key, task.argument,
                    **recall_kwargs,
                )
                highlights = ()
                if bridge_states and should_recall_memory(
                    task.argument,
                    recent_context=recent_context,
                    topic_shift=dialogue_intent.topic_shift,
                ):
                    highlights = store.recall_group_highlights_for_owner(
                        task.account_id, task.argument, limit=2,
                        allowed_group_ids=[key[6:] for key in bridge_states],
                        persona_by_group={key: value[2] for key, value in bridge_states.items()},
                        require_topic_match=not any(term in task.argument for term in ("群里", "群聊", "群友", "本群")),
                    )
                items = []
                for fact in (*recalled, *highlights):
                    content = LongTermMemoryStore._sanitize_memory_line(fact.content)
                    if not content:
                        continue
                    source = fact.chat_key if fact.chat_key in bridge_states else ""
                    items.append(dict(
                        content=content, id=fact.id, revision=fact.revision, bridge_source=source,
                        generation=bridge_states.get(source), expires_at=fact.expires_at,
                    ))
                return tuple(items)

            try:
                with worker._stage("memory"):
                    memory_items = await asyncio.to_thread(recall_sync)
            except (sqlite3.Error, OSError) as exc:
                get_logger().warning("Long-memory recall degraded (%s).", type(exc).__name__)

        soma = None

        def current():
            try:
                has_context = soma is not None or runtime is not None or use_agy or bool(history) or bool(memory_items)
                if has_context and base_generation_check is not None and not base_generation_check():
                    return False
                if use_long_memory and not worker._is_long_memory_active(task):
                    return False
                current_persona = worker._settings.get_persona()
                if task.chat_type == "group":
                    policy = worker._settings.resolve_group_policy(task.target_id, worker._config)
                    current_persona = policy.persona or current_persona
                if _persona_hash(current_persona) != active_persona_hash:
                    return False
                if owner_bridge and source_states() != bridge_states:
                    return False
            except (sqlite3.Error, OSError):
                return False
            now = time.time()
            return all(item["expires_at"] is None or item["expires_at"] > now for item in memory_items)

        def observe(built, sent=True):
            nonlocal observed_sources, observed_count
            if soma is not None:
                soma.tokens = built.soma_tokens
            observed_sources = built.bridge_sources
            observed_count = built.memory_count
            if sent and worker._long_memory is not None and built.memory_count:
                worker._long_memory.record_injection_stats(
                    built.memory_count, built.memory_tokens, account_id=task.account_id,
                )

        # AGY retains prior prompts; session identity is bound only to stable persona
        # text hash, chat/account scope, clear generations, and long-memory isolation
        # (never per-turn Soma mood/body or recalled-fact expiry churn).
        memory_session_key = PromptCacheHelper.digest((
            task.account_id, task.chat_key, active_persona_hash,
            task.sender_id if task.chat_type == "group" and use_long_memory else "",
            sorted(bridge_states.items()), use_long_memory,
            structured.clear_generation, structured.long_clear_generation,
        )) if (owner_bridge or use_long_memory or use_agy) else ""
        memory_is_current = current
        structured = replace(
            structured, memory_items=memory_items, memory_token_budget=worker._config.long_memory_max_tokens,
            memory_session_key=memory_session_key, generation_is_current=current,
            injection_observer=observe,
        )
        if _is_group_muted(worker, task):
            return _cancelled_reply("group_muted")

        engine = worker._soma_engine
        if engine is not None and is_llm_turn:
            try:
                if engine.get_policy().mode != "off":
                    soma = await asyncio.to_thread(
                        _prepare_soma, worker, task, dialogue_intent.intent, dialogue_policy,
                        avail_emotions, current,
                    )
                    if soma and engine.policy_revision != soma.revision:
                        soma = None
                    worker._observation.get().soma = soma
                    if soma and soma.used_soma:
                        verdict = await worker._soma_delivery_state_async(task, soma)
                        if verdict == "invalid":
                            return _cancelled_reply("soma_invalidated")
            except Exception:
                get_logger().warning("Soma unavailable for this turn.")
                soma = None

        legacy_built = None
        legacy_soma_guidance = ""
        if runtime is None:
            plan = soma.plan if soma and soma.mode == "active" and soma.plan.inject else None
            if memory_items or plan:
                legacy_context = replace(
                    structured, prompt=llm_prompt, history=tuple(history),
                    soma_guidance=plan.guidance if plan else "",
                    soma_token_budget=plan.token_budget if plan else 0,
                )
                legacy_built = ContextBuilder().build(legacy_context, max_chars=32768, summary_enabled=False)
                long_memory_block = legacy_built.leading_context
                if legacy_built.soma_injected:
                    # Keep per-turn guidance out of the stable AGY persona/session key.
                    legacy_soma_guidance = plan.guidance
            effective_persona = f"{persona}\n\n{long_memory_block}" if long_memory_block else persona

        if runtime is not None:
            assert structured is not None
            if structured.generation_is_current is not None and not structured.generation_is_current():
                return _cancelled_reply("memory_cleared")
            background = task.ambient_context if task.is_chime_in else task.ambient_context[:-1]
            rules = ""
            if task.is_chime_in:
                rules = llm_prompt.split("\n", 1)[0]
                if background and not task.argument:
                    memory_user_text = background[-1]
            context = replace(
                structured, prompt=memory_user_text + vision_note, behavior_rules=rules,
                persona_hash=active_persona_hash, history=tuple(history),
                group_background=tuple(background),
                quotes=tuple(item for item in (task.quoted_context, extra_context) if item),
            )
            if wants_images and not vision_capable:
                call_ctx = replace(call_ctx, required_capabilities=frozenset({"vision"}))
            try:
                with worker._stage("llm"):
                    result = await runtime.generate_conversation(
                        replace(call_ctx, images=tuple(vision_images)), context, bilingual=use_ja_voice,
                        voice_emotions=avail_emotions if len(avail_emotions) > 1 else (),
                        sticker_categories=avail_stickers,
                        **({"soma_plan": soma.plan} if soma and soma.plan.inject else {}),
                    )
            except (LLMError, BudgetDeniedError) as exc:
                return exc if current() else _cancelled_reply("memory_context_changed")
            if structured.generation_is_current is not None and not structured.generation_is_current():
                return _cancelled_reply("memory_cleared")
            if soma and getattr(result, "soma_injected", False):
                soma.tokens = result.soma_tokens
                soma.used_soma = True
            reply_text, voice_text, chosen_sticker = result.text, result.voice_text, result.sticker
            answered_by_agy = result.provider == "agy"
            if runtime is not None and hasattr(runtime, "dialogue_engine"):
                dialogue_emotion = runtime.dialogue_engine.emotion_store.get(
                    task.account_id, task.chat_key
                )
            if tts_lang == "all_ja" and not _is_aligned_ja_voice(reply_text, voice_text):
                voice_text = reply_text
                tts_lang = None
            if result.emotion and (not voice_emotion or not soma or soma.mode != "active"):
                voice_emotion = result.emotion
            elif send_voice and not voice_emotion and avail_emotions:
                voice_emotion = _align_voice_emotion(
                    dialogue_emotion,
                    dialogue_intent.intent if dialogue_intent else "casual_chat",
                    reply_text,
                    avail_emotions,
                    infer_voice_emotion,
                    soma_hint=(soma.plan.voice_emotion_hint if soma and soma.mode == "active"
                               and engine.policy_revision == soma.revision else ""),
                )
        elif use_agy and worker._agy is not None:
            method = worker._agy.generate_bilingual_ja_reply if use_ja_voice else worker._agy.generate_reply_with_sticker
            isolation = {}
            if _accepts_keyword(method, "memory_session_key"):
                isolation["memory_session_key"] = memory_session_key
            if _accepts_keyword(method, "generation_is_current"):
                isolation["generation_is_current"] = current
            if _accepts_keyword(method, "clear_generation"):
                isolation["clear_generation"] = structured.clear_generation
            if _accepts_keyword(method, "long_clear_generation"):
                isolation["long_clear_generation"] = structured.long_clear_generation
            agy_turn_prompt = llm_prompt
            if legacy_soma_guidance:
                if _accepts_keyword(method, "soma_guidance"):
                    isolation["soma_guidance"] = legacy_soma_guidance
                else:
                    agy_turn_prompt = f"{legacy_soma_guidance}\n\n{llm_prompt}"
            try:
                if use_ja_voice:
                    with worker._stage("llm"):
                        bilingual = await worker._agy.generate_bilingual_ja_reply(
                            agy_turn_prompt,
                            account_id=task.account_id,
                            chat_key=task.chat_key,
                            history=history,
                            persona=persona,
                            voice_emotions=avail_emotions if len(avail_emotions) > 1 else None,
                            images=vision_images or None,
                            long_memory_block=long_memory_block, **isolation,
                        )
                    reply_text = bilingual.text
                    voice_text = bilingual.voice_text
                    if tts_lang == "all_ja" and not _is_aligned_ja_voice(reply_text, voice_text):
                        voice_text = reply_text
                        tts_lang = None
                    if bilingual.emotion:
                        voice_emotion = bilingual.emotion
                    elif avail_emotions:
                        voice_emotion = _align_voice_emotion(
                            dialogue_emotion,
                            dialogue_intent.intent if dialogue_intent else "casual_chat",
                            reply_text,
                            avail_emotions,
                            infer_voice_emotion,
                        )
                else:
                    with worker._stage("llm"):
                        reply_text, chosen_sticker = await worker._agy.generate_reply_with_sticker(
                            agy_turn_prompt,
                            account_id=task.account_id,
                            chat_key=task.chat_key,
                            history=history,
                            persona=persona,
                            sticker_categories=avail_stickers or None,
                            images=vision_images or None,
                            long_memory_block=long_memory_block, **isolation,
                        )
                    voice_text = reply_text
                    if send_voice and not voice_emotion and avail_emotions:
                        voice_emotion = infer_voice_emotion(reply_text, avail_emotions)
                answered_by_agy = True
            except AgyError as exc:
                if not worker._config.agy_fallback_to_cloud:
                    get_logger().warning(
                        "Antigravity route failed for %s (%s); cloud fallback is disabled.",
                        task.chat_key,
                        exc,
                    )
                    return LLMError("Antigravity route failed and cloud fallback is disabled.")
                get_logger().warning(
                    "Antigravity route failed for %s (%s); falling back to cloud LLM.",
                    task.chat_key,
                    exc,
                )
                if worker._health_stats is not None:
                    worker._health_stats.record("fallback")

        if not current():
            return _cancelled_reply("memory_context_changed")

        if runtime is None and not answered_by_agy:
            if legacy_soma_guidance:
                llm_prompt = f"{legacy_soma_guidance}\n\n{llm_prompt}"
            cloud_vision_images = (
                vision_images if worker._config.llm_provider.lower() == "gemini" else []
            )
            try:
                if use_ja_voice and hasattr(worker._llm, "generate_bilingual_ja_reply"):
                    bi_kwargs: dict[str, object] = {
                        "history": history,
                        "persona": effective_persona,
                    }
                    if cloud_vision_images:
                        bi_kwargs["images"] = cloud_vision_images
                    if len(avail_emotions) > 1:
                        bi_kwargs["voice_emotions"] = avail_emotions
                    with worker._stage("llm"):
                        bilingual = await worker._llm.generate_bilingual_ja_reply(  # type: ignore[attr-defined]
                            llm_prompt,
                            **bi_kwargs,
                        )
                    reply_text = bilingual.text
                    voice_text = bilingual.voice_text
                    if tts_lang == "all_ja" and not _is_aligned_ja_voice(reply_text, voice_text):
                        voice_text = reply_text
                        tts_lang = None
                    if bilingual.emotion:
                        voice_emotion = bilingual.emotion
                    elif avail_emotions:
                        voice_emotion = _align_voice_emotion(
                            dialogue_emotion,
                            dialogue_intent.intent if dialogue_intent else "casual_chat",
                            reply_text,
                            avail_emotions,
                            infer_voice_emotion,
                        )
                elif (avail_stickers or cloud_vision_images) and hasattr(
                    worker._llm, "generate_reply_with_sticker"
                ):
                    kwargs: dict[str, object] = {
                        "history": history,
                        "persona": effective_persona,
                        "sticker_categories": avail_stickers or None,
                    }
                    if cloud_vision_images:
                        kwargs["images"] = cloud_vision_images
                    with worker._stage("llm"):
                        reply_text, chosen_sticker = await worker._llm.generate_reply_with_sticker(  # type: ignore[attr-defined]
                            llm_prompt,
                            **kwargs,
                        )
                    voice_text = reply_text
                    if send_voice and not voice_emotion and avail_emotions:
                        voice_emotion = infer_voice_emotion(reply_text, avail_emotions)
                else:
                    with worker._stage("llm"):
                        reply_text = await worker._llm.generate_reply(
                            llm_prompt,
                            history=history,
                            persona=effective_persona,
                        )
                    voice_text = reply_text
                    if send_voice and not voice_emotion and avail_emotions:
                        voice_emotion = infer_voice_emotion(reply_text, avail_emotions)
            except (LLMError, BudgetDeniedError) as exc:
                return exc

        if legacy_built is not None:
            observe(legacy_built)
        memory_derived_reply = bool(
            observed_sources or (answered_by_agy and bridge_states)
            or (task.chat_type == "group" and observed_count)
        )
        if soma and soma.used_soma:
            verdict = await worker._soma_delivery_state_async(task, soma)
            if verdict == "invalid":
                return _cancelled_reply("soma_invalidated")

    return _PreparedReply(
        text=reply_text,
        voice_text=voice_text,
        tts_lang=tts_lang,
        voice_emotion=voice_emotion,
        memory_user_text=memory_user_text if is_llm_turn else "",
        sticker_categories=avail_stickers,
        chosen_sticker=chosen_sticker,
        persona_hash=active_persona_hash,
        used_agy=answered_by_agy or (runtime is not None and use_agy),
        memory_is_current=memory_is_current,
        memory_derived_reply=memory_derived_reply,
        preserve_structure=preserve_structure,
        dialogue_intent=dialogue_intent.intent if dialogue_intent is not None else "",
        dialogue_emotion=dialogue_emotion,
    )


def automatic_voice_skip_reason(worker: BridgeWorker, task: CommandTask, reply: _PreparedReply, rule: dict) -> str:
    if len(reply.voice_text.strip()) > rule["max_chars"]:
        return "voice_length"
    return worker._voice_history.skip_reason(
        (task.account_id, task.chat_key), rule, reply.text, now=worker._delivery_clock(),
    )
