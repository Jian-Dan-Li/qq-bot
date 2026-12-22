from __future__ import annotations

import asyncio
import inspect
import sqlite3
from dataclasses import dataclass
from logging import Logger
from typing import TYPE_CHECKING, Awaitable, Callable, Collection, Sequence

from ._bilibili import is_allowed_cover_url
from ._group_message import OWNER_ONLY_COMMANDS
from ._llm_prompts import _contains_japanese_kana
from .agy_client import AgyError, _persona_hash
from .llm_client import LLMError
from .long_memory import LongTermMemoryStore
from .models import CommandTask, ImageAttachment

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


async def _download_cover_urls(
    download_images: Callable[..., Awaitable[list[ImageAttachment]]],
    urls: Sequence[str],
    *,
    max_images: int,
    max_bytes: int,
    allowed_hosts: Collection[str] | None,
) -> list[ImageAttachment]:
    kwargs: dict[str, object] = {
        "max_images": max_images,
        "max_bytes": max_bytes,
        "allowed_hosts": allowed_hosts,
    }
    if _accepts_keyword(download_images, "url_validator"):
        kwargs["url_validator"] = is_allowed_cover_url
    return await download_images(urls, **kwargs)


async def _download_with_cover_protection(
    worker: BridgeWorker,
    image_urls: Sequence[str],
    cover_url: str,
    *,
    download_images: Callable[..., Awaitable[list[ImageAttachment]]],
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
            ))
    remaining = max_images - len(results)
    if remaining > 0:
        results.extend(await _download_cover_urls(
            download_images,
            (cover_url,),
            max_images=remaining,
            max_bytes=max_bytes,
            allowed_hosts=allowed_hosts,
        ))
    return results[:max_images]


async def prepare_reply(
    worker: BridgeWorker,
    task: CommandTask,
    *,
    send_text: bool,
    send_voice: bool,
    download_images_for_vision: Callable[..., Awaitable[list[ImageAttachment]]],
    infer_voice_emotion: Callable[[str, Sequence[str]], str],
    get_logger: Callable[[], Logger],
) -> _PreparedReply | LLMError:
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
        and worker._agy is not None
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
    avail_stickers: list[str] = (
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

    if task.command == "ping":
        reply_text = "pong"
        voice_text = "pong"
        tts_lang = None
    elif task.command == "say":
        reply_text = task.argument
        voice_text = task.argument
        if use_ja_voice and hasattr(worker._llm, "translate_to_japanese"):
            try:
                voice_text = await worker._llm.translate_to_japanese(  # type: ignore[attr-defined]
                    reply_text, persona=persona
                )
            except LLMError as exc:
                get_logger().warning(
                    "Japanese translation for /say failed (%s); falling back to raw text.", exc
                )
                voice_text = reply_text
                tts_lang = None
        if send_voice and not voice_emotion and avail_emotions:
            inferred = infer_voice_emotion(reply_text, avail_emotions)
            if inferred == "normal" and voice_text != reply_text:
                inferred = infer_voice_emotion(voice_text, avail_emotions)
            voice_emotion = inferred
    else:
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
                summary = await worker._bilibili.resolve_from_texts(
                    task.argument, task.quoted_context, scope_key=task.chat_key
                )
                if summary is not None:
                    prompt_parts.append(summary.format_context())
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
        if (
            image_urls
            and worker._config.vision_enabled
            and (worker._config.llm_provider.lower() == "gemini" or use_agy)
        ):
            protected_cover = cover_url if cover_url and cover_url in image_urls else ""
            if protected_cover:
                vision_images = await _download_with_cover_protection(
                    worker,
                    image_urls,
                    protected_cover,
                    download_images=download_images_for_vision,
                )
            elif worker._image_downloader is not None:
                vision_images = await worker._image_downloader(image_urls)
            else:
                vision_images = await download_images_for_vision(
                    image_urls,
                    max_images=worker._config.vision_max_images,
                    max_bytes=worker._config.vision_max_bytes,
                    allowed_hosts=worker._vision_allowed_hosts,
                )
            if not vision_images:
                llm_prompt = (
                    f"{llm_prompt}\n"
                    "（提示：对方附带或引用了图片，但图片暂时加载失败或超过体积上限，"
                    "请坦白说明没看清这张图，不要瞎编图片内容。）"
                )

        long_memory_block = ""
        if use_long_memory and worker._long_memory is not None:
            active_bridge_groups: list[str] = []
            if (
                task.chat_type == "private"
                and worker._config.long_memory_group_bridge_enabled
                and task.sender_id in worker._config.allowed_private_qq
            ):
                active_bridge_groups = [
                    gid
                    for gid in worker._config.allowed_group_ids
                    if (
                        (pol := worker._settings.resolve_group_policy(gid, worker._config))
                        and not pol.muted
                        and pol.long_memory_enabled
                    )
                ]

            def _recall_sync() -> str:
                assert worker._long_memory is not None
                recalled = worker._long_memory.recall_facts(
                    task.account_id,
                    task.chat_key,
                    task.argument,
                    limit=worker._config.long_memory_recall_limit,
                )
                group_highlights = ()
                if active_bridge_groups:
                    group_highlights = tuple(
                        worker._long_memory.recall_group_highlights_for_owner(
                            task.account_id,
                            task.argument,
                            limit=2,
                            allowed_group_ids=active_bridge_groups,
                        )
                    )
                return LongTermMemoryStore.format_memory_block(
                    recalled,
                    group_highlights=group_highlights,
                )

            try:
                long_memory_block = await asyncio.to_thread(_recall_sync)
            except (sqlite3.Error, OSError) as exc:
                get_logger().warning("Long-memory recall degraded (%s).", type(exc).__name__)
                long_memory_block = ""

        effective_persona = (
            f"{persona}\n\n{long_memory_block}" if long_memory_block else persona
        )

        if _is_group_muted(worker, task):
            return _cancelled_reply("group_muted")

        if use_agy and worker._agy is not None:
            try:
                if use_ja_voice:
                    bilingual = await worker._agy.generate_bilingual_ja_reply(
                        llm_prompt,
                        account_id=task.account_id,
                        chat_key=task.chat_key,
                        history=history,
                        persona=persona,
                        voice_emotions=avail_emotions if len(avail_emotions) > 1 else None,
                        images=vision_images or None,
                        long_memory_block=long_memory_block,
                    )
                    reply_text = bilingual.text
                    voice_text = bilingual.voice_text
                    if tts_lang == "all_ja" and voice_text == reply_text and not _contains_japanese_kana(voice_text):
                        tts_lang = None
                    if bilingual.emotion:
                        voice_emotion = bilingual.emotion
                    elif avail_emotions:
                        voice_emotion = infer_voice_emotion(reply_text, avail_emotions)
                else:
                    reply_text, chosen_sticker = await worker._agy.generate_reply_with_sticker(
                        llm_prompt,
                        account_id=task.account_id,
                        chat_key=task.chat_key,
                        history=history,
                        persona=persona,
                        sticker_categories=avail_stickers or None,
                        images=vision_images or None,
                        long_memory_block=long_memory_block,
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

        if not answered_by_agy:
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
                    bilingual = await worker._llm.generate_bilingual_ja_reply(  # type: ignore[attr-defined]
                        llm_prompt,
                        **bi_kwargs,
                    )
                    reply_text = bilingual.text
                    voice_text = bilingual.voice_text
                    if bilingual.emotion:
                        voice_emotion = bilingual.emotion
                    elif avail_emotions:
                        voice_emotion = infer_voice_emotion(reply_text, avail_emotions)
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
                    reply_text, chosen_sticker = await worker._llm.generate_reply_with_sticker(  # type: ignore[attr-defined]
                        llm_prompt,
                        **kwargs,
                    )
                    voice_text = reply_text
                    if send_voice and not voice_emotion and avail_emotions:
                        voice_emotion = infer_voice_emotion(reply_text, avail_emotions)
                else:
                    reply_text = await worker._llm.generate_reply(
                        llm_prompt,
                        history=history,
                        persona=effective_persona,
                    )
                    voice_text = reply_text
                    if send_voice and not voice_emotion and avail_emotions:
                        voice_emotion = infer_voice_emotion(reply_text, avail_emotions)
            except LLMError as exc:
                return exc

    return _PreparedReply(
        text=reply_text,
        voice_text=voice_text,
        tts_lang=tts_lang,
        voice_emotion=voice_emotion,
        memory_user_text=memory_user_text if is_llm_turn else "",
        sticker_categories=avail_stickers,
        chosen_sticker=chosen_sticker,
        persona_hash=active_persona_hash,
        used_agy=answered_by_agy,
    )
