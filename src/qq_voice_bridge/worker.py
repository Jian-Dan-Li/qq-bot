from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Awaitable, Callable, Collection, Protocol, Sequence

from . import _worker_commands, _worker_reply
from ._bilibili import BilibiliResolver
from ._group_message import OWNER_ONLY_COMMANDS
from ._image_gen import ImageGenClient, ImageGenQuotaGuard
from ._rich_message import FORWARD_UNAVAILABLE
from .agy_client import AgyCliClient
from ._daily_digest import DailyDigest, DigestTask
from ._worker_delivery import (
    BUSY_NOTICE_COOLDOWN_SEC, MAX_BUSY_NOTICES, TEXT_BUSY_MESSAGE, DeliveryTimeout,
    WorkerDelivery, _mode_sends_text,
)
from ._llm_budget import BudgetDeniedError, BUDGET_LIMIT_MESSAGE
from ._llm_context import ContextInput
from ._llm_router import CallContext
from ._llm_runtime import LLMRuntime
from ._health_stats import HealthStats
from .config import BridgeConfig
from .llm_client import (
    LLMError,
    LLMProviderProtocol,
    download_images_for_vision,
    sanitize_error_detail,
)
from .long_memory import (
    LongTermMemoryStore,
    build_fact_extraction_prompts,
    extract_scoped_rule_facts,
    parse_extracted_scoped_facts,
)
from .memory import ConversationMemoryStore
from .models import ChatType, CommandTask, ImageAttachment, ReplyMode, SessionState, TaskLogEntry
from .onebot_client import OneBotSendError, OneBotTransport, OneBotUncertainSendError
from .settings import AccountSettingsStore
from .stickers import StickerStore
from .tts_client import (
    SilentAudioError, TTSClientProtocol, generation_deadline, infer_voice_emotion, remaining_generation_time,
)

logger = logging.getLogger(__name__)

TEXT_LLM_ERROR_MESSAGE = "抱歉，刚才走神没连上大脑，稍后再试试吧。"
MEMORY_CLEARED_MESSAGE = "好哒，刚才的聊天记忆已经清空啦，我们重新开始聊吧。"
SUMMARY_EMPTY_MESSAGE = "最近这段时间群里还没有足够的有效文字消息可供总结。"
SUMMARY_ERROR_MESSAGE = "暂时无法生成群聊总结（上游模型繁忙），请稍后再试。"


class BotMessageSentCallback(Protocol):
    def __call__(
        self, message_id: str, text: str, *, account_id: str, chat_type: ChatType, target_id: str
    ) -> None: ...


class BridgeWorker(WorkerDelivery):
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
        long_memory: LongTermMemoryStore | None = None,
        agy_client: AgyCliClient | None = None,
        bilibili_resolver: BilibiliResolver | None = None,
        image_gen_client: ImageGenClient | None = None,
        image_gen_quota: ImageGenQuotaGuard | None = None,
        llm_runtime: LLMRuntime | None = None,
    ) -> None:
        self._health_stats = health_stats
        self._config = config
        self._settings = settings
        self._bilibili = bilibili_resolver or BilibiliResolver(
            timeout_sec=config.bilibili_timeout_sec,
            cache_ttl_sec=config.bilibili_cache_ttl_sec,
            scope_cooldown_sec=config.bilibili_cooldown_sec,
        )
        self._image_gen = image_gen_client
        self._discarded_draws: set[asyncio.Task[Path]] = set()
        self._image_gen_quota = image_gen_quota or ImageGenQuotaGuard()
        self._llm = llm_client
        self._llm_runtime = llm_runtime
        self._tts = tts_client
        self._transport = transport
        self.daily_digest = DailyDigest(self)
        self._memory = memory or ConversationMemoryStore(
            config.memory_file,
            max_turns=config.memory_max_turns,
            ttl_sec=config.memory_ttl_sec,
        )
        self._owns_long_memory = long_memory is None
        if long_memory is not None:
            self._long_memory: LongTermMemoryStore | None = long_memory
        else:
            default_lm = Path("./data/long_memory.db")
            lm_path = config.long_memory_file
            if lm_path == default_lm:
                mem_path = getattr(self._memory, "_path", None)
                settings_path = getattr(self._settings, "_path", None)
                if isinstance(mem_path, Path) and mem_path.parent != Path("./data"):
                    lm_path = mem_path.parent / "long_memory.db"
                elif isinstance(settings_path, Path) and settings_path.parent != Path("./data"):
                    lm_path = settings_path.parent / "long_memory.db"
                elif config.memory_file.parent != Path("./data"):
                    lm_path = config.memory_file.parent / "long_memory.db"
            self._long_memory = LongTermMemoryStore(
                lm_path,
                max_facts_per_chat=config.long_memory_max_facts,
            )
        self._agy: AgyCliClient | None = agy_client
        self._extract_counters: dict[tuple[str, str], int] = {}
        self._extract_tasks: set[asyncio.Task[None]] = set()
        self._random = random_fn or random.random
        self._crowd_checker = crowd_checker
        self._ban_checker: Callable[[str], bool] | None = None
        self._on_bot_message_sent = on_bot_message_sent
        self._stickers = sticker_store
        self._image_downloader = image_downloader
        self._vision_allowed_hosts = (
            frozenset(vision_allowed_hosts) if vision_allowed_hosts is not None else None
        )
        self._sticker_last_sent: dict[str, float] = {}
        self._task_enqueue_mem_gen: dict[str, tuple[int, int, int]] = {}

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

    @property
    def long_memory(self) -> LongTermMemoryStore | None:
        return self._long_memory

    async def reset_agy_session(self, account_id: str, chat_key: str) -> bool:
        if self._agy is not None:
            return await self._agy.reset_session(account_id, chat_key)
        if self._long_memory is not None:
            return self._long_memory.clear_agy_session(account_id, chat_key)
        return False

    async def reset_all_agy_sessions(self, account_id: str | None = None) -> int:
        if self._agy is not None:
            return await self._agy.reset_all_sessions(account_id)
        if self._long_memory is not None:
            return self._long_memory.clear_all_agy_sessions(account_id)
        return 0

    def active_agy_model(self) -> str:
        if self._agy is not None and hasattr(self._agy, "active_model"):
            return str(self._agy.active_model())
        return self._settings.get_agy_model(self._config.agy_model)

    def agy_circuit_status(self) -> dict[str, object]:
        if self._agy is not None and hasattr(self._agy, "circuit_status"):
            return self._agy.circuit_status()
        return {"open": False, "remaining_sec": 0, "consecutive_failures": 0, "reason": ""}

    def reset_agy_circuit(self) -> None:
        if self._agy is not None and hasattr(self._agy, "reset_circuit"):
            self._agy.reset_circuit()

    def image_gen_quota_snapshot(self) -> dict[str, Any]:
        media = self._settings.get_media_tools(self._config)
        return self._image_gen_quota.snapshot(
            global_daily_limit=media["image_gen_global_daily_limit"],
            group_daily_limit=media["image_gen_group_daily_limit"],
        )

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
                "digest_send", "summary_empty", "summary_fallback", "llm_fallback", "busy_notice",
                "owner_command",
            } and status in {"failed", "send_uncertain"}:
                self._health_stats.record("send_failure", detail)
        elapsed_ms = int((time.monotonic() - start_ts) * 1000)
        detail = sanitize_error_detail(detail)
        if task.is_chime_in:
            cmd_label = "主动插话"
        elif task.command == "poke":
            cmd_label = "拍一拍"
        elif task.command == "digest":
            cmd_label = "群聊日报"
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
            "-" if isinstance(task, DigestTask) else task.account_id,
            "-" if isinstance(task, DigestTask) else task.chat_key,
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
        if self._discarded_draws:
            draws = tuple(self._discarded_draws)
            done, pending = await asyncio.wait(draws, timeout=2.0)
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for t in done:
                if not t.cancelled():
                    t.exception()
        for item in self._queue:
            self._task_enqueue_mem_gen.pop(item.request_id, None)
            self.daily_digest.dropped(item)
        self._queue = deque(item for item in self._queue if not isinstance(item, DigestTask))
        await self.daily_digest.drain_rollbacks()
        notices = tuple(self._busy_notices.values())
        for notice in notices:
            notice.cancel()
        if notices:
            await asyncio.gather(*notices, return_exceptions=True)
        extract_tasks = tuple(self._extract_tasks)
        for extract_task in extract_tasks:
            extract_task.cancel()
        if extract_tasks:
            await asyncio.gather(*extract_tasks, return_exceptions=True)
        if self._owns_long_memory and self._long_memory is not None:
            self._long_memory.close()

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
                self._task_enqueue_mem_gen.pop(item.request_id, None)
                self.daily_digest.dropped(item)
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
            self._task_enqueue_mem_gen.pop(dropped.request_id, None)
            self.daily_digest.dropped(dropped)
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
        if task.command in {"chat", "ask"}:
            self._task_enqueue_mem_gen[task.request_id] = self._memory.get_clear_generation(
                task.account_id, task.chat_key
            )
            if len(self._task_enqueue_mem_gen) > 256:
                self._task_enqueue_mem_gen.pop(next(iter(self._task_enqueue_mem_gen)), None)
        self._queue_event.set()
        return True

    @staticmethod
    def _queue_priority(task: CommandTask, vip_ids: frozenset[str]) -> int:
        if task.command == "digest":
            return 2
        if task.chat_type == "private":
            return 0
        if task.is_chime_in or task.command == "repeat":
            return 2
        return 0 if task.sender_id in vip_ids else 1

    @staticmethod
    def _delivery_clock() -> float:
        return time.monotonic()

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
                    detail=type(exc).__name__,
                )
            finally:
                self._in_flight = None

    def _group_muted_for_task(self, task: CommandTask) -> bool:
        if task.chat_type != "group":
            return False
        if task.sender_id in self._config.allowed_private_qq and task.command in OWNER_ONLY_COMMANDS:
            return False
        return bool(self._settings.resolve_group_policy(task.target_id, self._config).muted)

    @staticmethod
    def _llm_call_context(task: CommandTask, purpose: str, *, provider: str = "") -> CallContext:
        return CallContext(
            account_id=task.account_id, chat_type=task.chat_type, chat_target=task.target_id,
            sender_id=task.sender_id, purpose=purpose, provider=provider,
            scope_group_id=task.target_id if task.chat_type == "group" else "",
            scope_user_id=task.sender_id,
        )

    def _llm_context_for_task(self, task: CommandTask, persona: str) -> ContextInput:
        _, revision = self._memory.session_snapshot(task.account_id, task.chat_key)
        short_gen = self._memory.get_clear_generation(task.account_id, task.chat_key)
        long_gen = (self._long_memory.get_clear_generation(task.account_id, task.chat_key)
                    if self._long_memory is not None else None)

        def current() -> bool:
            return (short_gen == self._memory.get_clear_generation(task.account_id, task.chat_key)
                    and (self._long_memory is None or long_gen == self._long_memory.get_clear_generation(
                        task.account_id, task.chat_key,
                    )))

        return ContextInput(
            "", persona, account_id=task.account_id, chat_key=task.chat_key, history_revision=revision,
            clear_generation=short_gen, long_clear_generation=long_gen, generation_is_current=current,
        )

    def _is_task_still_valid(self, task: CommandTask, expected_mode_version: int) -> tuple[bool, str]:
        session = self._transport.session_state
        if not session.connected or not session.authorized:
            return False, "session_disconnected_or_unauthorized"
        if session.account_id != task.account_id:
            return False, "account_switched"
        if session.connection_id != task.connection_id:
            return False, "connection_changed"
        if isinstance(task, DigestTask):
            if not self.daily_digest.valid(task):
                return False, "digest_policy_changed"
            if (
                task.chat_type == "group"
                and self._ban_checker is not None
                and self._ban_checker(task.target_id)
            ):
                return False, "group_banned"
        elif self._group_muted_for_task(task):
            return False, "group_muted"
        elif (
            task.chat_type == "group"
            and self._ban_checker is not None
            and self._ban_checker(task.target_id)
        ):
            return False, "group_banned"
        current_version = self._settings.get_version(task.account_id)
        if current_version != expected_mode_version:
            return False, "mode_switched_during_processing"
        return True, ""

    async def process_one(self, task: CommandTask) -> None:
        if isinstance(task, DigestTask):
            await self.daily_digest.process(task)
            return
        start_ts = time.monotonic()
        budget = max(self._config.llm_timeout_sec, self._config.tts_timeout_sec)
        if self._config.agy_enabled and self._agy is not None:
            budget = max(budget, self._config.agy_timeout_sec + self._config.llm_timeout_sec)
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
        enqueue_mem_gen = self._task_enqueue_mem_gen.pop(task.request_id, None)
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

        if (
            enqueue_mem_gen is not None
            and task.command in {"chat", "ask"}
            and enqueue_mem_gen != self._memory.get_clear_generation(task.account_id, task.chat_key)
        ):
            self._record_log(
                task,
                mode=mode,
                stage="start",
                status="cancelled",
                start_ts=start_ts,
                detail="memory_cleared_while_queued",
            )
            return

        if task.command == "draw":
            await _worker_commands.handle_draw(self, task, mode, mode_version, start_ts)
            return

        if task.command == "forward_notice":
            if await self._deliver_text(
                task, FORWARD_UNAVAILABLE, mode, mode_version, start_ts, stage="forward_notice",
            ):
                self._record_reply(task)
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

        if task.command in {"role", "silent", "active", "status", "model"}:
            await _worker_commands.handle_owner_command(self, task, mode, mode_version, start_ts)
            return

        # Plan delivery first so Japanese voice can use a single bilingual LLM call.
        memory_generation = self._memory.get_clear_generation(task.account_id, task.chat_key)
        long_memory_generation = (
            self._long_memory.get_clear_generation(task.account_id, task.chat_key)
            if self._long_memory is not None
            else None
        )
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
        if isinstance(reply, BudgetDeniedError):
            self._record_log(
                task, mode=mode, stage="llm", status="skipped", start_ts=start_ts,
                detail=f"budget_denied:{reply.dimension}",
            )
            if not task.is_chime_in:
                await self._deliver_text(task, BUDGET_LIMIT_MESSAGE, mode, mode_version, start_ts,
                                         stage="llm_budget_denied")
            return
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
        if reply.cancelled_reason:
            self._record_log(
                task,
                mode=mode,
                stage="pre_llm_check",
                status="cancelled",
                start_ts=start_ts,
                detail=reply.cancelled_reason,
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
        delivered_text = ""
        sticker_only_turn = bool(
            send_text and not send_voice and not reply.text and reply.chosen_sticker
        )

        # 2. Deliver text first when mode includes text (text / both / text_mostly)
        if send_text and not sticker_only_turn:
            delivery_start = time.monotonic()
            text_ok, sent_text = await self._deliver_text_bubbles_with_text(
                task,
                reply.text,
                mode,
                mode_version,
                start_ts,
                stage="send_text",
                extra_detail=f"voice={voice_reason}" if mode == "text_mostly" else "",
                allow_split=(not send_voice),
            )
            deadline = generation_deadline.get()
            if deadline is not None:
                # Text precedes TTS in mixed mode. Charge that wait to delivery only.
                generation_deadline.set(deadline + (time.monotonic() - delivery_start))
            if text_ok:
                delivered_any = True
                delivered_text = sent_text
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
            try:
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
            except SilentAudioError:
                if not send_text:
                    delivered_any = await self._deliver_text(
                        task, reply.text, mode, mode_version, start_ts,
                        stage="send_text", extra_detail="silent_tts_fallback",
                    )
        elif sticker_only_turn and reply.chosen_sticker:
            sticker_ok = await self._maybe_deliver_sticker(
                task,
                (reply.chosen_sticker,),
                mode,
                mode_version,
                start_ts,
                force_prob=True,
            )
            if sticker_ok:
                self._record_reply(task)
                delivered_any = True
            else:
                self._record_log(
                    task,
                    mode=mode,
                    stage="send_sticker",
                    status="skipped",
                    start_ts=start_ts,
                    detail=f"sticker_only_unavailable cat={reply.chosen_sticker}",
                )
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
            effective_assistant_text = delivered_text or reply.text
            assistant_memory_text = (
                effective_assistant_text
                if effective_assistant_text
                else f"[表情包:{reply.chosen_sticker}]"
            )
            append_kwargs: dict[str, Any] = {"expected_generation": memory_generation}
            if reply.persona_hash and _worker_reply._accepts_keyword(
                self._memory.append_turn, "persona_hash"
            ):
                append_kwargs["persona_hash"] = reply.persona_hash
            self._memory.append_turn(
                task.account_id,
                task.chat_key,
                reply.memory_user_text,
                assistant_memory_text,
                **append_kwargs,
            )
            await self._maybe_update_long_memory(
                task,
                reply.memory_user_text,
                memory_generation,
                long_memory_generation=long_memory_generation,
                used_agy=reply.used_agy,
            )

    def _is_long_memory_active(self, task: CommandTask) -> bool:
        if self._long_memory is None:
            return False
        if task.chat_type == "private":
            return self._config.long_memory_enabled
        if task.chat_type == "group":
            policy = self._settings.resolve_group_policy(task.target_id, self._config)
            return policy.long_memory_enabled
        return False

    async def _maybe_update_long_memory(
        self,
        task: CommandTask,
        user_text: str,
        memory_generation: tuple[int, int, int],
        *,
        long_memory_generation: tuple[int, int, int] | None = None,
        used_agy: bool = False,
    ) -> None:
        if self._long_memory is None or not self._is_long_memory_active(task):
            return
        if memory_generation != self._memory.get_clear_generation(task.account_id, task.chat_key):
            return
        expected_long_gen = (
            long_memory_generation
            if long_memory_generation is not None
            else self._long_memory.get_clear_generation(task.account_id, task.chat_key)
        )
        # 1. Zero-token rule extraction (scoped: private->owner/fact, group->public/member|slang)
        rule_facts = extract_scoped_rule_facts(
            user_text, chat_type=task.chat_type, speaker_id=task.sender_id
        )
        if rule_facts:
            def _write_rule_facts() -> None:
                assert self._long_memory is not None
                for fact_text, importance, category in rule_facts:
                    self._long_memory.add_fact(
                        task.account_id,
                        task.chat_key,
                        fact_text,
                        speaker_id=task.sender_id,
                        importance=importance,
                        source="auto",
                        category=category,
                        expected_generation=expected_long_gen,
                    )

            try:
                await asyncio.to_thread(_write_rule_facts)
            except Exception as exc:
                logger.warning("Rule long-memory write skipped (%s).", type(exc).__name__)
        # 2. Periodic async LLM extraction every 4 turns (non-blocking, bounded)
        scope = (task.account_id, task.chat_key)
        count = self._extract_counters.get(scope, 0) + 1
        self._extract_counters[scope] = count
        if len(self._extract_counters) > 512:
            self._extract_counters.pop(next(iter(self._extract_counters)), None)
        allow_cloud_extract = self._config.agy_fallback_to_cloud or (
            self._llm_runtime is None and not used_agy
        )
        if (
            allow_cloud_extract
            and count % 4 == 0
            and not self._stop_event.is_set()
            and (self._llm_runtime is not None or hasattr(self._llm, "extract_long_term_facts"))
            and len(self._extract_tasks) < 4
        ):
            history_snapshot = self._memory.get_history(task.account_id, task.chat_key)[-8:]
            bg_task = asyncio.create_task(
                self._extract_facts_background(
                    task.account_id,
                    task.chat_key,
                    task.sender_id,
                    history_snapshot,
                    memory_generation,
                    expected_long_gen,
                    chat_type=task.chat_type,
                    **({"agy_origin": used_agy} if self._llm_runtime is not None else {}),
                ),
                name=f"long-memory-extract:{task.chat_key}",
            )
            self._extract_tasks.add(bg_task)
            bg_task.add_done_callback(self._extract_tasks.discard)

    async def _extract_facts_background(
        self,
        account_id: str,
        chat_key: str,
        speaker_id: str,
        turns: list,
        expected_generation: tuple[int, int, int],
        expected_long_generation: tuple[int, int, int] | None = None,
        *,
        chat_type: str | None = None,
        agy_origin: bool = False,
    ) -> None:
        if self._long_memory is None or self._stop_event.is_set():
            return
        eff_chat_type = chat_type or ("group" if chat_key.startswith("group:") else "private")
        if expected_long_generation is None:
            expected_long_generation = self._long_memory.get_clear_generation(account_id, chat_key)
        try:
            existing_facts = await asyncio.to_thread(
                self._long_memory.list_facts, account_id, chat_key=chat_key, limit=15
            )
        except Exception as exc:
            logger.debug("Background long-memory list skipped (%s).", type(exc).__name__)
            return
        existing = [f.content for f in existing_facts]
        sys_prompt, user_prompt = build_fact_extraction_prompts(
            turns, existing, chat_type=eff_chat_type
        )
        if not sys_prompt or not user_prompt:
            return
        try:
            async with asyncio.timeout(min(self._config.llm_timeout_sec, 15.0)):
                if self._llm_runtime is not None:
                    if not self._config.agy_fallback_to_cloud:
                        return
                    target = chat_key.partition(":")[2]
                    ctx = CallContext(
                        account_id=account_id, chat_type=eff_chat_type, chat_target=target,
                        sender_id=speaker_id, purpose="extract", agy_origin=agy_origin, cloud_only=True,
                    )
                    def current() -> bool:
                        return (self._long_memory is not None
                                and expected_generation == self._memory.get_clear_generation(account_id, chat_key)
                                and expected_long_generation == self._long_memory.get_clear_generation(account_id, chat_key))
                    raw = await self._llm_runtime.extract_long_term_facts(
                        sys_prompt, user_prompt, call_ctx=ctx,
                        context=ContextInput(
                            user_prompt, account_id=account_id, chat_key=chat_key,
                            clear_generation=expected_generation, long_clear_generation=expected_long_generation,
                            generation_is_current=current,
                        ),
                    )
                else:
                    raw = await self._llm.extract_long_term_facts(sys_prompt, user_prompt)  # type: ignore[attr-defined]
        except Exception as exc:
            logger.debug("Background long-memory extraction skipped (%s).", type(exc).__name__)
            return
        if self._stop_event.is_set():
            return
        if expected_generation != self._memory.get_clear_generation(account_id, chat_key):
            return
        extracted = parse_extracted_scoped_facts(raw)
        if not extracted:
            return

        def _commit_extracted() -> None:
            assert self._long_memory is not None
            for fact_text, importance, category in extracted:
                self._long_memory.add_fact(
                    account_id,
                    chat_key,
                    fact_text,
                    speaker_id=speaker_id,
                    importance=importance,
                    source="auto",
                    category=category,
                    expected_generation=expected_long_generation,
                )

        try:
            await asyncio.to_thread(_commit_extracted)
        except Exception as exc:
            logger.debug("Background long-memory commit skipped (%s).", type(exc).__name__)
