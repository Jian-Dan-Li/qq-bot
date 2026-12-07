from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import deque
from pathlib import Path
from typing import Awaitable, Callable, Sequence

from .config import BridgeConfig
from .llm_client import LLMError, LLMProviderProtocol, download_images_for_vision
from .memory import ConversationMemoryStore
from .models import CommandTask, ImageAttachment, ReplyMode, SessionState, TaskLogEntry
from .onebot_client import OneBotSendError, OneBotTransport, OneBotUncertainSendError
from .settings import AccountSettingsStore
from .stickers import StickerStore
from .tts_client import TTSClientProtocol, TTSError, infer_voice_emotion

logger = logging.getLogger(__name__)

TEXT_BUSY_MESSAGE = "等一下哦，上一条还没回完，稍后再发我～"
TEXT_LLM_ERROR_MESSAGE = "抱歉，刚才走神没连上大脑，稍后再试试吧。"
MEMORY_CLEARED_MESSAGE = "好哒，刚才的聊天记忆已经清空啦，我们重新开始聊吧。"
SUMMARY_EMPTY_MESSAGE = "最近这段时间群里还没有足够的有效文字消息可供总结。"
SUMMARY_ERROR_MESSAGE = "暂时无法生成群聊总结（上游模型繁忙），请稍后再试。"


def _mode_sends_text(mode: ReplyMode) -> bool:
    return mode in {"text", "both", "text_mostly"}


class BridgeWorker:
    """Serial task worker supporting text/voice/both/text_mostly modes and multi-turn memory."""

    def __init__(
        self,
        config: BridgeConfig,
        settings: AccountSettingsStore,
        llm_client: LLMProviderProtocol,
        tts_client: TTSClientProtocol,
        transport: OneBotTransport,
        memory: ConversationMemoryStore | None = None,
        *,
        max_logs: int = 100,
        random_fn: Callable[[], float] | None = None,
        crowd_checker: Callable[[str, str, float], bool] | None = None,
        on_bot_message_sent: Callable[..., None] | None = None,
        sticker_store: StickerStore | None = None,
        image_downloader: Callable[[Sequence[str]], Awaitable[list[ImageAttachment]]] | None = None,
    ) -> None:
        self._config = config
        self._settings = settings
        self._llm = llm_client
        self._tts = tts_client
        self._transport = transport
        self._memory = memory or ConversationMemoryStore(
            config.memory_file,
            max_turns=config.memory_max_turns,
            ttl_sec=config.memory_ttl_sec,
        )
        self._random = random_fn or random.random
        self._crowd_checker = crowd_checker
        self._on_bot_message_sent = on_bot_message_sent
        self._stickers = sticker_store
        self._image_downloader = image_downloader
        self._sticker_last_sent: dict[str, float] = {}

        self._queue: deque[CommandTask] = deque()
        self._queue_event = asyncio.Event()
        self._delivery_lock = asyncio.Lock()
        self._runner_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._in_flight: CommandTask | None = None
        self._logs: deque[TaskLogEntry] = deque(maxlen=max_logs)

    @property
    def pending_count(self) -> int:
        return len(self._queue)

    @property
    def is_busy(self) -> bool:
        return self._in_flight is not None

    @property
    def memory(self) -> ConversationMemoryStore:
        return self._memory

    def recent_logs(self) -> list[dict[str, object]]:
        return [entry.to_dict() for entry in reversed(self._logs)]

    def record_skip(self, account_id: str, chat_key: str, stage: str, detail: str) -> None:
        entry = TaskLogEntry(
            request_id="-",
            account_id=account_id,
            chat_key=chat_key,
            command="群聊跳过",
            mode=self._settings.get_mode(account_id),
            stage=stage,
            status="skipped",
            elapsed_ms=0,
            detail=detail,
        )
        self._logs.append(entry)

    def _record_log(
        self,
        task: CommandTask,
        *,
        mode: str,
        stage: str,
        status: str,
        start_ts: float,
        detail: str = "",
    ) -> None:
        elapsed_ms = int((time.monotonic() - start_ts) * 1000)
        if task.is_chime_in:
            cmd_label = "主动插话"
        elif task.command == "poke":
            cmd_label = "拍一拍"
        elif task.command == "summary":
            cmd_label = "群聊总结"
        elif task.command == "repeat":
            cmd_label = "复读+1"
        elif task.command == "chat":
            cmd_label = "对话"
        else:
            cmd_label = f"/{task.command}"
        entry = TaskLogEntry(
            request_id=task.request_id,
            account_id=task.account_id,
            chat_key=task.chat_key,
            command=cmd_label,
            mode=mode,
            stage=stage,
            status=status,
            elapsed_ms=elapsed_ms,
            detail=detail,
        )
        self._logs.append(entry)
        logger.info(
            "req=%s account=%s chat=%s cmd=%s mode=%s stage=%s status=%s elapsed_ms=%d detail=%s",
            task.request_id,
            task.account_id,
            task.chat_key,
            cmd_label,
            mode,
            stage,
            status,
            elapsed_ms,
            detail,
        )

    async def start(self) -> None:
        if self._runner_task is not None:
            return
        self._stop_event.clear()
        self._runner_task = asyncio.create_task(self._worker_loop(), name="bridge-worker")

    async def stop(self) -> None:
        self._stop_event.set()
        self._queue_event.set()
        if self._runner_task is not None:
            self._runner_task.cancel()
            try:
                await self._runner_task
            except asyncio.CancelledError:
                pass
            self._runner_task = None

    async def on_session_change(self, old_state: SessionState, new_state: SessionState) -> None:
        """Drop pending tasks from previous connections or accounts when switching/disconnecting."""
        if (
            old_state.account_id != new_state.account_id
            or old_state.connection_id != new_state.connection_id
            or not new_state.authorized
        ):
            dropped = self._drop_stale_tasks(new_state)
            if dropped:
                logger.info("Dropped %d stale pending task(s) on session change.", dropped)

    def _drop_stale_tasks(self, current: SessionState) -> int:
        kept: deque[CommandTask] = deque()
        dropped = 0
        now = time.monotonic()
        while self._queue:
            item = self._queue.popleft()
            if (
                current.connected
                and current.authorized
                and current.account_id == item.account_id
                and current.connection_id == item.connection_id
            ):
                kept.append(item)
            else:
                dropped += 1
                self._record_log(
                    item,
                    mode=self._settings.get_mode(item.account_id),
                    stage="queue",
                    status="cancelled",
                    start_ts=now,
                    detail="dropped_on_account_or_connection_change",
                )
        self._queue = kept
        return dropped

    async def enqueue(self, task: CommandTask) -> bool:
        now = time.monotonic()
        mode = self._settings.get_mode(task.account_id)
        is_vip = task.sender_id in self._config.effective_group_vip_qq()
        queue_cap = self._config.max_pending_queue + (2 if is_vip else 0)

        # Capacity: 1 running + max_pending_queue waiting (VIP gets 2 reserved slots).
        if self._in_flight is not None and len(self._queue) >= queue_cap:
            self._record_log(
                task,
                mode=mode,
                stage="queue",
                status="rejected_busy",
                start_ts=now,
                detail=f"pending={len(self._queue)}/{queue_cap}",
            )
            if _mode_sends_text(mode):
                asyncio.create_task(self._send_busy_text_notice(task, now))
            return False

        self._queue.append(task)
        self._queue_event.set()
        return True

    async def _send_busy_text_notice(self, task: CommandTask, start_ts: float) -> None:
        async with self._delivery_lock:
            session = self._transport.session_state
            if (
                not session.connected
                or not session.authorized
                or session.account_id != task.account_id
                or session.connection_id != task.connection_id
            ):
                return
            if not _mode_sends_text(self._settings.get_mode(task.account_id)):
                return
            try:
                await self._transport.send_text(task.chat_type, task.target_id, TEXT_BUSY_MESSAGE)
            except Exception as exc:
                self._record_log(
                    task,
                    mode=self._settings.get_mode(task.account_id),
                    stage="busy_notice",
                    status="failed",
                    start_ts=start_ts,
                    detail=str(exc),
                )

    async def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._queue:
                self._queue_event.clear()
                await self._queue_event.wait()
                continue

            task = self._queue.popleft()
            self._in_flight = task
            try:
                await self.process_one(task)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Unexpected error processing task %s", task.request_id)
                self._record_log(
                    task,
                    mode=self._settings.get_mode(task.account_id),
                    stage="worker",
                    status="failed",
                    start_ts=time.monotonic(),
                    detail=str(exc),
                )
            finally:
                self._in_flight = None

    def _is_task_still_valid(self, task: CommandTask, expected_mode_version: int) -> tuple[bool, str]:
        session = self._transport.session_state
        if not session.connected or not session.authorized:
            return False, "session_disconnected_or_unauthorized"
        if session.account_id != task.account_id:
            return False, "account_switched"
        if session.connection_id != task.connection_id:
            return False, "connection_changed"
        current_version = self._settings.get_version(task.account_id)
        if current_version != expected_mode_version:
            return False, "mode_switched_during_processing"
        return True, ""

    def _should_attach_voice(self, mode: ReplyMode, task: CommandTask) -> tuple[bool, str]:
        if mode == "text":
            return False, "text_only"
        if mode == "voice":
            return True, "voice_only"
        if mode == "both":
            return True, "always_both"
        # text_mostly: text always, voice on /say, explicit natural request, or random probability
        if task.command == "clear":
            return False, "clear_text_only"
        if task.command == "say":
            return True, "say_forced_voice"
        if task.wants_voice:
            return True, "user_requested_voice"
        prob = self._settings.get_occasional_voice_prob()
        if prob <= 0.0:
            return False, "prob_zero"
        roll = self._random()
        if roll < prob:
            return True, f"prob_hit({roll:.2f}<{prob:.2f})"
        return False, f"prob_skip({roll:.2f}>={prob:.2f})"

    async def process_one(self, task: CommandTask) -> None:
        start_ts = time.monotonic()
        mode, mode_version = self._settings.get_mode_and_version(task.account_id)

        valid, reason = self._is_task_still_valid(task, mode_version)
        if not valid:
            self._record_log(
                task,
                mode=mode,
                stage="start",
                status="cancelled",
                start_ts=start_ts,
                detail=reason,
            )
            return

        # 0. Memory clear command
        if task.command == "clear":
            cleared = self._memory.clear_chat(task.account_id, task.chat_key)
            if mode == "voice":
                await self._synthesize_and_deliver_voice(
                    task, MEMORY_CLEARED_MESSAGE, mode, mode_version, start_ts
                )
            else:
                await self._deliver_text(
                    task,
                    MEMORY_CLEARED_MESSAGE,
                    mode,
                    mode_version,
                    start_ts,
                    stage="clear_memory",
                    extra_detail=f"cleared={cleared}",
                )
            return

        # 0b. Poke interaction (local tsundere reply pool, zero LLM/TTS cost + optional poke-back)
        if task.command == "poke":
            extra = "poke_back" if task.poke_back else "text_only"
            text_ok = await self._deliver_text(
                task,
                task.argument,
                mode,
                mode_version,
                start_ts,
                stage="send_text",
                extra_detail=extra,
            )
            if text_ok and task.poke_back and hasattr(self._transport, "send_poke"):
                try:
                    await self._transport.send_poke(  # type: ignore[attr-defined]
                        task.chat_type, task.target_id, task.sender_id
                    )
                    self._record_log(
                        task,
                        mode=mode,
                        stage="poke_back",
                        status="ok",
                        start_ts=start_ts,
                        detail=f"target={task.sender_id}",
                    )
                except (OneBotSendError, OneBotUncertainSendError) as exc:
                    self._record_log(
                        task,
                        mode=mode,
                        stage="poke_back",
                        status="failed",
                        start_ts=start_ts,
                        detail=str(exc),
                    )
            if text_ok:
                await self._maybe_deliver_sticker(
                    task,
                    ("tsundere", "angry"),
                    mode,
                    mode_version,
                    start_ts,
                )
            return

        # 0c. Objective group chat topic summary (pure text, no voice/sticker, no memory write)
        if task.command == "summary":
            if not task.ambient_context:
                await self._deliver_text(
                    task,
                    SUMMARY_EMPTY_MESSAGE,
                    mode,
                    mode_version,
                    start_ts,
                    stage="summary_empty",
                )
                return
            transcript = "\n".join(task.ambient_context)
            try:
                if hasattr(self._llm, "summarize_group_chat"):
                    digest = await self._llm.summarize_group_chat(  # type: ignore[attr-defined]
                        transcript, scope_label=task.argument
                    )
                else:
                    digest = await self._llm.generate_reply(transcript)
            except LLMError as exc:
                self._record_log(
                    task,
                    mode=mode,
                    stage="summary_llm",
                    status="failed",
                    start_ts=start_ts,
                    detail=str(exc),
                )
                await self._deliver_text(
                    task,
                    SUMMARY_ERROR_MESSAGE,
                    mode,
                    mode_version,
                    start_ts,
                    stage="summary_fallback",
                )
                return
            header = f"【群聊省流｜{task.argument}】" if task.argument else "【群聊省流】"
            await self._deliver_text(
                task,
                f"{header}\n{digest}",
                mode,
                mode_version,
                start_ts,
                stage="send_text",
                extra_detail=f"msgs={len(task.ambient_context)}",
            )
            return

        # 0d. Group +1 repeat (zero LLM/TTS/sticker cost, pure text echo, no memory write)
        if task.command == "repeat":
            await self._deliver_text(
                task,
                task.argument,
                mode,
                mode_version,
                start_ts,
                stage="send_text",
                extra_detail="repeat+1",
            )
            return

        # 1. Decide text vs voice plan upfront so bilingual Japanese voice uses 1 single LLM call
        send_text_flag = _mode_sends_text(mode)
        send_voice_flag, voice_reason = self._should_attach_voice(mode, task)
        voice_lang = self._settings.get_voice_language()
        use_ja_voice = send_voice_flag and voice_lang == "ja"
        tts_lang_override: str | None = "all_ja" if use_ja_voice else None

        is_llm_turn = task.command in {"chat", "ask"}
        memory_user_text = ""
        voice_text = ""
        voice_emotion: str | None = task.voice_emotion or None
        chosen_sticker: str | None = None
        persona = self._settings.get_persona()
        avail_emotions: list[str] = (
            self._tts.available_emotions()  # type: ignore[attr-defined]
            if (send_voice_flag and hasattr(self._tts, "available_emotions"))
            else []
        )
        avail_stickers: list[str] = (
            self._stickers.available_categories()
            if (
                is_llm_turn
                and send_text_flag
                and not send_voice_flag
                and self._can_send_sticker_now(task)
                and self._stickers is not None
            )
            else []
        )

        if task.command == "ping":
            reply_text = "pong"
            voice_text = "pong"
            tts_lang_override = None
        elif task.command == "say":
            reply_text = task.argument
            voice_text = task.argument
            if use_ja_voice and hasattr(self._llm, "translate_to_japanese"):
                try:
                    voice_text = await self._llm.translate_to_japanese(  # type: ignore[attr-defined]
                        reply_text, persona=persona
                    )
                except LLMError as exc:
                    logger.warning("Japanese translation for /say failed (%s); falling back to raw text.", exc)
                    voice_text = reply_text
                    tts_lang_override = None
            if send_voice_flag and not voice_emotion and avail_emotions:
                inferred = infer_voice_emotion(reply_text, avail_emotions)
                if inferred == "normal" and voice_text != reply_text:
                    inferred = infer_voice_emotion(voice_text, avail_emotions)
                voice_emotion = inferred
        else:
            history = self._memory.get_history(task.account_id, task.chat_key)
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
                and self._config.vision_enabled
                and self._config.llm_provider.lower() == "gemini"
            ):
                if self._image_downloader is not None:
                    vision_images = await self._image_downloader(task.image_urls)
                else:
                    vision_images = await download_images_for_vision(
                        task.image_urls,
                        max_images=self._config.vision_max_images,
                        max_bytes=self._config.vision_max_bytes,
                    )
                if not vision_images:
                    llm_prompt = (
                        f"{llm_prompt}\n"
                        "（提示：对方附带或引用了图片，但图片暂时加载失败或超过体积上限，"
                        "请坦白说明没看清这张图，不要瞎编图片内容。）"
                    )

            try:
                if use_ja_voice and hasattr(self._llm, "generate_bilingual_ja_reply"):
                    bi_kwargs: dict[str, object] = {
                        "history": history,
                        "persona": persona,
                    }
                    if vision_images:
                        bi_kwargs["images"] = vision_images
                    if len(avail_emotions) > 1:
                        bi_kwargs["voice_emotions"] = avail_emotions
                    bilingual = await self._llm.generate_bilingual_ja_reply(  # type: ignore[attr-defined]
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
                    self._llm, "generate_reply_with_sticker"
                ):
                    kwargs: dict[str, object] = {
                        "history": history,
                        "persona": persona,
                        "sticker_categories": avail_stickers or None,
                    }
                    if vision_images:
                        kwargs["images"] = vision_images
                    reply_text, chosen_sticker = await self._llm.generate_reply_with_sticker(  # type: ignore[attr-defined]
                        llm_prompt,
                        **kwargs,
                    )
                    voice_text = reply_text
                    if send_voice_flag and not voice_emotion and avail_emotions:
                        voice_emotion = infer_voice_emotion(reply_text, avail_emotions)
                else:
                    reply_text = await self._llm.generate_reply(
                        llm_prompt,
                        history=history,
                        persona=persona,
                    )
                    voice_text = reply_text
                    if send_voice_flag and not voice_emotion and avail_emotions:
                        voice_emotion = infer_voice_emotion(reply_text, avail_emotions)
            except LLMError as exc:
                self._record_log(
                    task,
                    mode=mode,
                    stage="llm",
                    status="failed",
                    start_ts=start_ts,
                    detail=str(exc),
                )
                if _mode_sends_text(mode):
                    await self._deliver_text(
                        task,
                        TEXT_LLM_ERROR_MESSAGE,
                        mode,
                        mode_version,
                        start_ts,
                        stage="llm_fallback",
                    )
                return

        # Re-check validity before delivery / TTS
        valid, reason = self._is_task_still_valid(task, mode_version)
        if not valid:
            self._record_log(
                task,
                mode=mode,
                stage="pre_delivery_check",
                status="cancelled",
                start_ts=start_ts,
                detail=reason,
            )
            return

        delivered_any = False

        # 2. Deliver text first when mode includes text (text / both / text_mostly)
        if send_text_flag:
            text_ok = await self._deliver_text(
                task,
                reply_text,
                mode,
                mode_version,
                start_ts,
                stage="send_text",
                extra_detail=f"voice={voice_reason}" if mode == "text_mostly" else "",
            )
            if text_ok:
                delivered_any = True
            elif mode == "text":
                return

        # 3. Deliver voice when required (voice / both / text_mostly hit)
        if send_voice_flag:
            detail_parts = [voice_reason]
            if tts_lang_override in {"ja", "all_ja"}:
                detail_parts.append("lang=ja")
            if voice_emotion:
                detail_parts.append(f"emo={voice_emotion}")
            detail_tag = ",".join(detail_parts)
            voice_ok = await self._synthesize_and_deliver_voice(
                task,
                voice_text,
                mode,
                mode_version,
                start_ts,
                extra_detail=detail_tag,
                text_lang=tts_lang_override,
                emotion=voice_emotion,
            )
            if voice_ok:
                delivered_any = True
        elif delivered_any and avail_stickers:
            target_cats = (
                (chosen_sticker,)
                if chosen_sticker
                else tuple(avail_stickers)
            )
            await self._maybe_deliver_sticker(
                task,
                target_cats,
                mode,
                mode_version,
                start_ts,
            )

        # 4. Commit turn to multi-turn memory once at least one reply succeeded
        if is_llm_turn and delivered_any and memory_user_text:
            self._memory.append_turn(task.account_id, task.chat_key, memory_user_text, reply_text)

    async def _synthesize_and_deliver_voice(
        self,
        task: CommandTask,
        reply_text: str,
        mode: ReplyMode,
        mode_version: int,
        start_ts: float,
        *,
        extra_detail: str = "",
        text_lang: str | None = None,
        emotion: str | None = None,
    ) -> bool:
        valid, reason = self._is_task_still_valid(task, mode_version)
        if not valid:
            self._record_log(
                task,
                mode=mode,
                stage="pre_tts_check",
                status="cancelled",
                start_ts=start_ts,
                detail=reason,
            )
            return False

        try:
            tts_kwargs: dict[str, object] = {}
            if text_lang is not None:
                tts_kwargs["text_lang"] = text_lang
            if emotion:
                tts_kwargs["emotion"] = emotion
            wav_path = await self._tts.synthesize(reply_text, **tts_kwargs)  # type: ignore[arg-type]
        except TTSError as exc:
            self._record_log(
                task,
                mode=mode,
                stage="tts",
                status="failed",
                start_ts=start_ts,
                detail=str(exc),
            )
            return False

        return await self._deliver_voice(
            task, wav_path, mode, mode_version, start_ts, extra_detail=extra_detail
        )

    def _notify_sent_receipt(
        self, receipt: dict[str, object] | None, text: str = ""
    ) -> None:
        if not self._on_bot_message_sent or not isinstance(receipt, dict):
            return
        data = receipt.get("data")
        if isinstance(data, dict) and data.get("message_id") is not None:
            mid = str(data["message_id"])
            try:
                self._on_bot_message_sent(mid, text)
            except TypeError:
                self._on_bot_message_sent(mid)

    async def _deliver_text(
        self,
        task: CommandTask,
        text: str,
        mode: ReplyMode,
        mode_version: int,
        start_ts: float,
        *,
        stage: str,
        extra_detail: str = "",
    ) -> bool:
        at_user_id: str | None = None
        if (
            task.chat_type == "group"
            and not task.is_chime_in
            and task.command not in {"summary", "repeat"}
            and stage == "send_text"
            and self._crowd_checker is not None
            and self._crowd_checker(task.target_id, task.sender_id, task.enqueued_monotonic)
        ):
            at_user_id = task.sender_id

        async with self._delivery_lock:
            valid, reason = self._is_task_still_valid(task, mode_version)
            if not valid:
                self._record_log(
                    task,
                    mode=mode,
                    stage="pre_send_check",
                    status="cancelled",
                    start_ts=start_ts,
                    detail=reason,
                )
                return False
            try:
                if at_user_id is not None:
                    receipt = await self._transport.send_text(
                        task.chat_type, task.target_id, text, at_user_id=at_user_id
                    )
                else:
                    receipt = await self._transport.send_text(
                        task.chat_type, task.target_id, text
                    )
                self._notify_sent_receipt(receipt, text)
            except OneBotUncertainSendError as exc:
                self._record_log(
                    task,
                    mode=mode,
                    stage=stage,
                    status="send_uncertain",
                    start_ts=start_ts,
                    detail=str(exc),
                )
                return False
            except OneBotSendError as exc:
                self._record_log(
                    task,
                    mode=mode,
                    stage=stage,
                    status="failed",
                    start_ts=start_ts,
                    detail=str(exc),
                )
                return False

        at_note = ",@sender" if at_user_id else ""
        detail = f"chars={len(text)}{at_note}" + (f" ({extra_detail})" if extra_detail else "")
        self._record_log(
            task,
            mode=mode,
            stage=stage,
            status="ok",
            start_ts=start_ts,
            detail=detail,
        )
        return True

    def _sticker_cooldown_key_and_sec(self, task: CommandTask) -> tuple[str, float]:
        is_vip = (task.chat_type == "private") or (
            task.sender_id in self._config.effective_group_vip_qq()
        )
        if is_vip:
            cd = min(self._config.sticker_cooldown_sec, self._config.group_cooldown_sec)
            return f"{task.chat_key}:vip", cd
        return f"{task.chat_key}:other", self._config.sticker_cooldown_sec

    def _can_send_sticker_now(self, task: CommandTask) -> bool:
        if self._stickers is None or not self._settings.get_sticker_enabled():
            return False
        if not hasattr(self._transport, "send_image"):
            return False
        if not self._stickers.has_any():
            return False
        cd_key, cd = self._sticker_cooldown_key_and_sec(task)
        if cd > 0:
            last = self._sticker_last_sent.get(cd_key)
            if last is not None and (time.monotonic() - last) < cd:
                return False
        return True

    async def _maybe_deliver_sticker(
        self,
        task: CommandTask,
        categories: tuple[str, ...],
        mode: ReplyMode,
        mode_version: int,
        start_ts: float,
    ) -> bool:
        if not self._can_send_sticker_now(task):
            return False
        prob = self._settings.get_sticker_prob()
        if prob <= 0.0 or self._random() >= prob:
            return False
        assert self._stickers is not None
        picked = self._stickers.pick_from_any(
            categories, task.chat_key, random_fn=self._random
        )
        if picked is None:
            return False
        chosen_cat, image_path = picked

        async with self._delivery_lock:
            valid, reason = self._is_task_still_valid(task, mode_version)
            if not valid:
                return False
            try:
                receipt = await self._transport.send_image(  # type: ignore[attr-defined]
                    task.chat_type, task.target_id, image_path, as_sticker=True
                )
                self._notify_sent_receipt(receipt)
            except (OneBotSendError, OneBotUncertainSendError) as exc:
                self._record_log(
                    task,
                    mode=mode,
                    stage="send_sticker",
                    status="failed",
                    start_ts=start_ts,
                    detail=f"cat={chosen_cat} err={exc}",
                )
                return False

        cd_key, _ = self._sticker_cooldown_key_and_sec(task)
        self._sticker_last_sent[cd_key] = time.monotonic()
        self._record_log(
            task,
            mode=mode,
            stage="send_sticker",
            status="ok",
            start_ts=start_ts,
            detail=f"cat={chosen_cat} file={image_path.name}",
        )
        return True

    async def _deliver_voice(
        self,
        task: CommandTask,
        wav_path: Path,
        mode: ReplyMode,
        mode_version: int,
        start_ts: float,
        *,
        extra_detail: str = "",
    ) -> bool:
        should_cleanup = True
        try:
            async with self._delivery_lock:
                valid, reason = self._is_task_still_valid(task, mode_version)
                if not valid:
                    self._record_log(
                        task,
                        mode=mode,
                        stage="pre_send_check",
                        status="cancelled",
                        start_ts=start_ts,
                        detail=reason,
                    )
                    return False

                try:
                    receipt = await self._transport.send_voice(
                        task.chat_type, task.target_id, wav_path
                    )
                    self._notify_sent_receipt(receipt)
                except OneBotUncertainSendError as exc:
                    should_cleanup = False
                    self._record_log(
                        task,
                        mode=mode,
                        stage="send_voice",
                        status="send_uncertain",
                        start_ts=start_ts,
                        detail=f"{exc}; kept_file={wav_path}",
                    )
                    return False
                except OneBotSendError as exc:
                    self._record_log(
                        task,
                        mode=mode,
                        stage="send_voice",
                        status="failed",
                        start_ts=start_ts,
                        detail=str(exc),
                    )
                    return False

            detail = f"file={wav_path.name}" + (f" ({extra_detail})" if extra_detail else "")
            self._record_log(
                task,
                mode=mode,
                stage="send_voice",
                status="ok",
                start_ts=start_ts,
                detail=detail,
            )
            return True
        finally:
            if should_cleanup:
                self._tts.cleanup_file(wav_path)
