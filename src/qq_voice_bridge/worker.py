from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable, Collection, Protocol, Sequence

from . import _worker_commands, _worker_reply
from ._health_stats import HealthStats
from .config import BridgeConfig
from .llm_client import (
    LLMError,
    LLMProviderProtocol,
    download_images_for_vision,
    sanitize_error_detail,
)
from .memory import ConversationMemoryStore
from .models import ChatType, CommandTask, ImageAttachment, ReplyMode, SessionState, TaskLogEntry
from .onebot_client import OneBotSendError, OneBotTransport, OneBotUncertainSendError
from .settings import AccountSettingsStore
from .stickers import StickerStore
from .tts_client import (
    TTSClientProtocol, generation_deadline, infer_voice_emotion, remaining_generation_time,
)

logger = logging.getLogger(__name__)

TEXT_BUSY_MESSAGE = "等一下哦，上一条还没回完，稍后再发我～"
TEXT_LLM_ERROR_MESSAGE = "抱歉，刚才走神没连上大脑，稍后再试试吧。"
MEMORY_CLEARED_MESSAGE = "好哒，刚才的聊天记忆已经清空啦，我们重新开始聊吧。"
SUMMARY_EMPTY_MESSAGE = "最近这段时间群里还没有足够的有效文字消息可供总结。"
SUMMARY_ERROR_MESSAGE = "暂时无法生成群聊总结（上游模型繁忙），请稍后再试。"
BUSY_NOTICE_COOLDOWN_SEC = 10.0
MAX_BUSY_NOTICES = 4


class DeliveryTimeout(TimeoutError):
    """A OneBot delivery exceeded its action timeout."""


class BotMessageSentCallback(Protocol):
    def __call__(
        self, message_id: str, text: str, *, account_id: str, chat_type: ChatType, target_id: str
    ) -> None: ...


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
        health_stats: HealthStats | None = None,
        max_logs: int = 100,
        random_fn: Callable[[], float] | None = None,
        crowd_checker: Callable[[str, str, float], bool] | None = None,
        on_bot_message_sent: BotMessageSentCallback | None = None,
        sticker_store: StickerStore | None = None,
        image_downloader: Callable[[Sequence[str]], Awaitable[list[ImageAttachment]]] | None = None,
        vision_allowed_hosts: Collection[str] | None = None,
    ) -> None:
        self._health_stats = health_stats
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
        self._vision_allowed_hosts = (
            frozenset(vision_allowed_hosts) if vision_allowed_hosts is not None else None
        )
        self._sticker_last_sent: dict[str, float] = {}

        self._queue: deque[CommandTask] = deque()
        self._queue_event = asyncio.Event()
        self._delivery_lock = asyncio.Lock()
        self._busy_notices: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._busy_notice_last_sent: OrderedDict[tuple[str, str], float] = OrderedDict()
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
            detail=sanitize_error_detail(detail),
        )
        self._logs.append(entry)

    def _record_reply(self, task: CommandTask) -> None:
        if self._health_stats:
            source = task.command if task.command in {"summary", "repeat", "poke"} else task.chat_type
            self._health_stats.record(source)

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
        if self._health_stats:
            if stage == "worker" and status in {"failed", "timeout"}:
                self._health_stats.record("worker_failure", detail)
            elif stage == "delivery" and status == "timeout":
                self._health_stats.record("send_failure", detail)
            elif stage == "send_sticker" and status == "ok":
                self._health_stats.record("sticker")
            elif stage in {
                "send_text", "send_voice", "send_sticker", "clear_memory", "poke_back",
                "summary_empty", "summary_fallback", "llm_fallback", "busy_notice",
            } and status in {"failed", "send_uncertain"}:
                self._health_stats.record("send_failure", detail)
        elapsed_ms = int((time.monotonic() - start_ts) * 1000)
        detail = sanitize_error_detail(detail)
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
        logger.log(
            logging.ERROR if stage == "worker" else logging.INFO,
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
        notices = tuple(self._busy_notices.values())
        for notice in notices:
            notice.cancel()
        if notices:
            await asyncio.gather(*notices, return_exceptions=True)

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
        vip_ids = self._config.effective_group_vip_qq()
        priority = self._queue_priority(task, vip_ids)
        # Preserve the existing VIP reserve for interactive requests.
        queue_cap = self._config.max_pending_queue + (2 if priority == 0 and task.sender_id in vip_ids else 0)

        # Reserve one queue slot for the next running task when the worker is idle.
        idle_slot = int(self._in_flight is None)
        if (
            priority == 0
            and len(self._queue) >= self._config.max_pending_queue + idle_slot
            and self._queue
            and self._queue_priority(self._queue[-1], vip_ids) == 2
        ):
            dropped = self._queue.pop()
            self._record_log(
                dropped,
                mode=self._settings.get_mode(dropped.account_id),
                stage="queue",
                status="cancelled",
                start_ts=now,
                detail="evicted_for_high_priority",
            )
        elif len(self._queue) >= queue_cap + idle_slot:
            self._record_log(
                task,
                mode=mode,
                stage="queue",
                status="rejected_busy",
                start_ts=now,
                detail=f"pending={len(self._queue)}/{queue_cap}",
            )
            if priority != 2 and _mode_sends_text(mode):
                self._schedule_busy_text_notice(task, now)
            return False

        for index, waiting in enumerate(self._queue):
            if self._queue_priority(waiting, vip_ids) > priority:
                self._queue.insert(index, task)
                break
        else:
            self._queue.append(task)
        self._queue_event.set()
        return True

    @staticmethod
    def _queue_priority(task: CommandTask, vip_ids: frozenset[str]) -> int:
        if task.chat_type == "private":
            return 0
        if task.is_chime_in or task.command == "repeat":
            return 2
        return 0 if task.sender_id in vip_ids else 1

    def _schedule_busy_text_notice(self, task: CommandTask, now: float) -> None:
        if self._stop_event.is_set() or len(self._busy_notices) >= MAX_BUSY_NOTICES:
            return
        cutoff = now - BUSY_NOTICE_COOLDOWN_SEC
        while self._busy_notice_last_sent:
            last_sent = next(iter(self._busy_notice_last_sent.values()))
            if last_sent > cutoff:
                break
            self._busy_notice_last_sent.popitem(last=False)
        key = (task.account_id, task.chat_key)
        if key in self._busy_notices or key in self._busy_notice_last_sent:
            return
        notice = asyncio.create_task(self._send_busy_text_notice(task, now))
        self._busy_notices[key] = notice
        notice.add_done_callback(lambda _: self._busy_notices.pop(key, None))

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
                self._busy_notice_last_sent[(task.account_id, task.chat_key)] = time.monotonic()
                async with asyncio.timeout(self._config.onebot_action_timeout_sec):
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
        budget = max(self._config.llm_timeout_sec, self._config.tts_timeout_sec)
        token = generation_deadline.set(start_ts + budget)
        try:
            await self._process_one(task, start_ts, budget)
        except TimeoutError as exc:
            self._record_log(
                task, mode=self._settings.get_mode(task.account_id),
                stage="delivery" if isinstance(exc, DeliveryTimeout) else "worker",
                status="timeout", start_ts=start_ts, detail=str(exc) or "stage deadline expired",
            )
        finally:
            generation_deadline.reset(token)

    async def _process_one(self, task: CommandTask, start_ts: float, budget: float) -> None:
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

        if task.command == "clear":
            await _worker_commands.handle_clear(
                self, task, mode, mode_version, start_ts, message=MEMORY_CLEARED_MESSAGE
            )
            return

        if task.command == "poke":
            await _worker_commands.handle_poke(self, task, mode, mode_version, start_ts)
            return

        if task.command == "summary":
            await _worker_commands.handle_summary(
                self,
                task,
                mode,
                mode_version,
                start_ts,
                empty_message=SUMMARY_EMPTY_MESSAGE,
                error_message=SUMMARY_ERROR_MESSAGE,
            )
            return

        if task.command == "repeat":
            await _worker_commands.handle_repeat(self, task, mode, mode_version, start_ts)
            return

        # Plan delivery first so Japanese voice can use a single bilingual LLM call.
        memory_generation = self._memory.get_clear_generation(task.account_id, task.chat_key)
        send_text = _mode_sends_text(mode)
        send_voice, voice_reason = self._should_attach_voice(mode, task)
        async with asyncio.timeout(remaining_generation_time(budget)):
            reply = await _worker_reply.prepare_reply(
                self,
                task,
                send_text=send_text,
                send_voice=send_voice,
                download_images_for_vision=download_images_for_vision,
                infer_voice_emotion=lambda text, available: infer_voice_emotion(text, available),
                get_logger=lambda: logger,
            )
        if isinstance(reply, LLMError):
            self._record_log(
                task,
                mode=mode,
                stage="llm",
                status="failed",
                start_ts=start_ts,
                detail=str(reply),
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
        if send_text:
            delivery_start = time.monotonic()
            text_ok = await self._deliver_text(
                task,
                reply.text,
                mode,
                mode_version,
                start_ts,
                stage="send_text",
                extra_detail=f"voice={voice_reason}" if mode == "text_mostly" else "",
            )
            deadline = generation_deadline.get()
            if deadline is not None:
                # Text precedes TTS in mixed mode. Charge that wait to delivery only.
                generation_deadline.set(deadline + (time.monotonic() - delivery_start))
            if text_ok:
                delivered_any = True
            elif mode == "text":
                return

        # 3. Deliver voice when required (voice / both / text_mostly hit)
        if send_voice:
            detail_parts = [voice_reason]
            if reply.tts_lang in {"ja", "all_ja"}:
                detail_parts.append("lang=ja")
            if reply.voice_emotion:
                detail_parts.append(f"emo={reply.voice_emotion}")
            detail_tag = ",".join(detail_parts)
            voice_ok = await self._synthesize_and_deliver_voice(
                task,
                reply.voice_text,
                mode,
                mode_version,
                start_ts,
                extra_detail=detail_tag,
                text_lang=reply.tts_lang,
                emotion=reply.voice_emotion,
            )
            if voice_ok and not delivered_any:
                self._record_reply(task)
                delivered_any = True
        elif delivered_any and reply.sticker_categories:
            target_cats = (
                (reply.chosen_sticker,)
                if reply.chosen_sticker
                else tuple(reply.sticker_categories)
            )
            await self._maybe_deliver_sticker(
                task,
                target_cats,
                mode,
                mode_version,
                start_ts,
            )

        # 4. Commit turn to multi-turn memory once at least one reply succeeded
        if delivered_any and reply.memory_user_text:
            self._memory.append_turn(
                task.account_id,
                task.chat_key,
                reply.memory_user_text,
                reply.text,
                expected_generation=memory_generation,
            )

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
            async with asyncio.timeout(remaining_generation_time(self._config.tts_timeout_sec)):
                wav_path = await self._tts.synthesize(reply_text, **tts_kwargs)  # type: ignore[arg-type]
        except Exception as exc:
            # Providers may include the upstream body, credentials or local paths in errors.
            detail = "TTS synthesis timed out" if isinstance(exc, TimeoutError) else "TTS synthesis failed"
            if self._health_stats:
                self._health_stats.record("tts_failure", detail)
            self._record_log(
                task,
                mode=mode,
                stage="tts",
                status="timeout" if isinstance(exc, TimeoutError) else "failed",
                start_ts=start_ts,
                detail=detail,
            )
            return False

        if self._health_stats:
            self._health_stats.record("tts_success")
        return await self._deliver_voice(
            task, wav_path, mode, mode_version, start_ts, extra_detail=extra_detail
        )

    def _notify_sent_receipt(
        self, task: CommandTask, receipt: dict[str, object] | None, text: str = ""
    ) -> None:
        if not self._on_bot_message_sent or not isinstance(receipt, dict):
            return
        data = receipt.get("data")
        if isinstance(data, dict) and data.get("message_id") is not None:
            self._on_bot_message_sent(
                str(data["message_id"]),
                text,
                account_id=task.account_id,
                chat_type=task.chat_type,
                target_id=task.target_id,
            )

    @asynccontextmanager
    async def _delivery_window(self) -> AsyncIterator[None]:
        try:
            async with asyncio.timeout(self._config.onebot_action_timeout_sec), self._delivery_lock:
                yield
        except TimeoutError as exc:
            raise DeliveryTimeout("delivery timed out") from exc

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

        sending = False
        try:
            async with self._delivery_window():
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
                sending = True
                if at_user_id is not None:
                    receipt = await self._transport.send_text(
                        task.chat_type, task.target_id, text, at_user_id=at_user_id
                    )
                else:
                    receipt = await self._transport.send_text(
                        task.chat_type, task.target_id, text
                    )
                self._notify_sent_receipt(task, receipt, text)
        except (OneBotUncertainSendError, OneBotSendError, DeliveryTimeout) as exc:
            if isinstance(exc, DeliveryTimeout) and not sending:
                raise
            self._record_log(
                task,
                mode=mode,
                stage=stage,
                status="failed" if isinstance(exc, OneBotSendError) else "send_uncertain",
                start_ts=start_ts,
                detail=str(exc),
            )
            return False

        self._record_reply(task)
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

        async with self._delivery_window():
            valid, reason = self._is_task_still_valid(task, mode_version)
            if not valid:
                return False
            try:
                receipt = await self._transport.send_image(  # type: ignore[attr-defined]
                    task.chat_type, task.target_id, image_path, as_sticker=True
                )
                self._notify_sent_receipt(task, receipt)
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
        sending = False
        try:
            async with self._delivery_window():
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
                    sending = True
                    receipt = await self._transport.send_voice(
                        task.chat_type, task.target_id, wav_path
                    )
                    self._notify_sent_receipt(task, receipt)
                except OneBotUncertainSendError:
                    should_cleanup = False
                    self._record_log(
                        task,
                        mode=mode,
                        stage="send_voice",
                        status="send_uncertain",
                        start_ts=start_ts,
                        detail=f"kept_file={wav_path.name}; voice receipt uncertain",
                    )
                    return False
                except OneBotSendError:
                    self._record_log(
                        task,
                        mode=mode,
                        stage="send_voice",
                        status="failed",
                        start_ts=start_ts,
                        detail="Voice delivery failed",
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
        except TimeoutError:
            if not sending:
                raise
            should_cleanup = False
            self._record_log(
                task, mode=mode, stage="send_voice", status="send_uncertain",
                start_ts=start_ts, detail=f"kept_file={wav_path.name}; delivery timed out",
            )
            return False
        finally:
            if should_cleanup:
                self._tts.cleanup_file(wav_path)
