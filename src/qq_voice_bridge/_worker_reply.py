from __future__ import annotations

from dataclasses import dataclass
from logging import Logger
from typing import TYPE_CHECKING, Awaitable, Callable, Sequence

from .llm_client import LLMError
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
    voice_lang = worker._settings.get_voice_language()
    use_ja_voice = send_voice and voice_lang == "ja"
    tts_lang: str | None = "all_ja" if use_ja_voice else None

    is_llm_turn = task.command in {"chat", "ask"}
    memory_user_text = ""
    voice_emotion: str | None = task.voice_emotion or None
    chosen_sticker: str | None = None
    persona = worker._settings.get_persona()
    if task.chat_type == "group":
        policy = worker._settings.resolve_group_policy(task.target_id, worker._config)
        persona = policy.persona or persona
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
        history = worker._memory.get_history(task.account_id, task.chat_key)
        if task.chat_type == "group":
            suffix = task.sender_id[-4:] if len(task.sender_id) >= 4 else (task.sender_id or "")
            speaker_tag = f"群友#{suffix}" if suffix else "群友"
            memory_user_text = f"[{speaker_tag}]: {task.argument}"
        else:
            memory_user_text = task.argument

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
            prompt_parts.append(memory_user_text)
            llm_prompt = "\n".join(prompt_parts)

        vision_images: list[ImageAttachment] = []
        if (
            task.image_urls
            and worker._config.vision_enabled
            and worker._config.llm_provider.lower() == "gemini"
        ):
            if worker._image_downloader is not None:
                vision_images = await worker._image_downloader(task.image_urls)
            else:
                vision_images = await download_images_for_vision(
                    task.image_urls,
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

        try:
            if use_ja_voice and hasattr(worker._llm, "generate_bilingual_ja_reply"):
                bi_kwargs: dict[str, object] = {
                    "history": history,
                    "persona": persona,
                }
                if vision_images:
                    bi_kwargs["images"] = vision_images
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
            elif (avail_stickers or vision_images) and hasattr(
                worker._llm, "generate_reply_with_sticker"
            ):
                kwargs: dict[str, object] = {
                    "history": history,
                    "persona": persona,
                    "sticker_categories": avail_stickers or None,
                }
                if vision_images:
                    kwargs["images"] = vision_images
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
                    persona=persona,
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
    )
