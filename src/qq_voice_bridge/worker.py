from __future__ import annotations

import asyncio
import logging
import random
import sqlite3
import time
from collections import OrderedDict, deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import Any, Awaitable, Callable, Collection, Protocol, Sequence

from . import _worker_commands, _worker_reply
from ._runtime_ops import RuntimeOpsMonitor
from ._trace import RequestTracer, classify_error
from ._bilibili import BilibiliResolver
from ._group_understanding import GroupContextTracker
from ._proactive import ProactiveEngine, ProactiveRequest, allows_generation
from ._scheduler import TaskScheduler
from ._tools import InternalToolRegistry
from ._group_message import OWNER_ONLY_COMMANDS
from ._image_gen import ImageGenClient, ImageGenQuotaGuard
from ._rich_message import FORWARD_UNAVAILABLE
from .soma import SomaEngine, SomaDecisionRecord
from .agy_client import AgyCliClient, _persona_hash
from ._daily_digest import DailyDigest, DigestTask
from ._worker_delivery import (
    VoiceSynthesisFailure,
    BUSY_NOTICE_COOLDOWN_SEC, MAX_BUSY_NOTICES, TEXT_BUSY_MESSAGE, DeliveryTimeout,
    WorkerDelivery, _mode_sends_text,
)
from ._llm_budget import BudgetDeniedError, BUDGET_LIMIT_MESSAGE, estimate_tokens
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
    parse_extracted_scoped_facts,
)
from ._memory_intelligence import (
    MemoryAssertion, analyze_utterance, classify_fact_relation, is_explicit_unstructured_assertion, is_memory_command_form,
    normalize_memory_text, reliable_user_text,
)
from .memory import ConversationMemoryStore
from .models import ChatMessage, ChatType, CommandTask, ImageAttachment, ReplyMode, SessionState, TaskLogEntry
from .onebot_client import OneBotSendError, OneBotTransport, OneBotUncertainSendError
from .settings import AccountSettingsStore
from .stickers import StickerStore
from ._voice_policy import VoiceDeliveryHistory
from .tts_client import (
    TTSClientProtocol, generation_deadline, infer_voice_emotion, remaining_generation_time,
)

logger = logging.getLogger(__name__)
_prepared_context: ContextVar[tuple[str, ContextInput] | None] = ContextVar(
    "prepared_context", default=None,
)
_memory_delivery_guard: ContextVar[tuple[str, Callable[[], bool]] | None] = ContextVar(
    "memory_delivery_guard", default=None,
)

TEXT_LLM_ERROR_MESSAGE = "抱歉，刚才走神没连上大脑，稍后再试试吧。"
MEMORY_CLEARED_MESSAGE = "好哒，刚才的聊天记忆已经清空啦，我们重新开始聊吧。"
SUMMARY_EMPTY_MESSAGE = "最近这段时间群里还没有足够的有效文字消息可供总结。"
SUMMARY_ERROR_MESSAGE = "暂时无法生成群聊总结（上游模型繁忙），请稍后再试。"


class BotMessageSentCallback(Protocol):
    def __call__(
        self, message_id: str, text: str, *, account_id: str, chat_type: ChatType, target_id: str
    ) -> None: ...


@dataclass
class _Observation:
    trace: Any
    error: str | None = None
    service: str | None = None
    llm_started: bool = False
    soma: _worker_reply.SomaTurn | None = None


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
        proactive: ProactiveEngine | None = None,
        scheduler: TaskScheduler | None = None,
        tool_registry: InternalToolRegistry | None = None,
        ops_monitor: RuntimeOpsMonitor | None = None,
        tracer: RequestTracer | None = None,
        soma_engine: SomaEngine | None = None,
    ) -> None:
        self._soma_engine = soma_engine
        self._ops_monitor = ops_monitor
        self._tracer = tracer
        self._observation = ContextVar("worker_observation", default=None)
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
        self._proactive = proactive
        self._scheduler = scheduler
        self._tool_registry = tool_registry
        self._group_tracker: GroupContextTracker | None = None
        self._recorded_chimes: deque[str] = deque(maxlen=128)
        self._tts = tts_client
        self._voice_history = VoiceDeliveryHistory()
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
        self._extract_scopes: set[tuple[str, str]] = set()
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
        self._sticker_last_category: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._task_enqueue_mem_gen: dict[str, tuple[int, int, int]] = {}
        self._superseded_requests: set[str] = set()
        self._delivering_requests: set[str] = set()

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
    def ops_monitor(self) -> RuntimeOpsMonitor | None:
        return self._ops_monitor

    @property
    def tracer(self) -> RequestTracer | None:
        return self._tracer

    def _failure(self, service, kind):
        observation = self._observation.get()
        if observation is not None:
            observation.error, observation.service = kind, service
        if self.ops_monitor and service and kind != "user_cancelled":
            self.ops_monitor.record_error(service, kind)

    def _recovered(self, service):
        if self.ops_monitor:
            self.ops_monitor.circuits[service].allow_request()
            self.ops_monitor.mark_service_recovered(service)

    @contextmanager
    def _stage(self, name):
        observation = self._observation.get()
        if name == "llm" and observation is not None:
            observation.llm_started = True
        trace = observation.trace if observation else None
        service = {"llm": "llm", "tts": "tts", "send": "onebot",
                   "media": "storage", "memory": "sqlite"}.get(name)
        try:
            with trace.stage(name) if trace else nullcontext():
                yield
        except BudgetDeniedError:
            self._failure("budget", "budget_denied")
            raise
        except asyncio.CancelledError:
            if observation is not None:
                observation.service = service
            raise
        except Exception as exc:
            kind = "timeout" if getattr(exc, "reason", None) == "timeout" else classify_error(exc)
            self._failure("budget" if kind == "budget_denied" else service, kind)
            raise
        else:
            if service:
                self._recovered(service)
            if name == "llm":
                self._recovered("budget")

    @property
    def proactive(self) -> ProactiveEngine | None:
        return self._proactive

    @property
    def scheduler(self) -> TaskScheduler | None:
        return self._scheduler

    @property
    def tool_registry(self) -> InternalToolRegistry | None:
        return self._tool_registry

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
        if (task.is_chime_in and self.proactive is not None
                and stage in {"send_text", "send_voice", "send_sticker", "llm_fallback"}
                and status in {"failed", "send_uncertain"}):
            self.proactive.record_outcome("unknown" if status == "send_uncertain" else "failed")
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

    def _is_coalescable_chat(self, task: CommandTask) -> bool:
        return (
            task.command == "chat"
            and not task.is_chime_in
            and not task.has_message_context
            and not task.argument.lstrip().startswith("/")
            and not is_memory_command_form(task.argument)
            and not _worker_commands.detect_proactive_opt_out(task.argument)[0]
            and not _worker_commands.detect_proactive_resubscribe(task.argument)[0]
            and _worker_commands.reminder_intent(self._settings, task.argument) is None
            and not task.image_urls
            and not task.quoted_context
            and not task.wants_voice
            and not task.voice_emotion
            and not task.is_quote_only
            and bool(task.argument.strip())
        )

    @staticmethod
    def _same_sender_scope(left: CommandTask, right: CommandTask) -> bool:
        return (
            left.account_id == right.account_id
            and left.trigger_kind == right.trigger_kind
            and left.chat_key == right.chat_key
            and left.sender_id == right.sender_id
            and left.connection_id == right.connection_id
            and 0 <= right.enqueued_monotonic - left.enqueued_monotonic <= 15
        )

    @staticmethod
    def _merge_arguments(first: str, second: str, *, max_chars: int = 1200) -> str:
        left = first.strip()
        right = second.strip()
        if not left:
            return right[:max_chars]
        if not right or right == left:
            return left[:max_chars]
        combined = f"{left}\n{right}"
        return combined[:max_chars]

    async def enqueue(self, task: CommandTask) -> bool:
        generation = None
        if task.command in {"chat", "ask"}:
            generation = await asyncio.to_thread(self._memory.get_clear_generation, task.account_id, task.chat_key)
        if not self._trigger_allowed(task, need_llm=True):
            return False
        supersede = None
        now = time.monotonic()
        if not task.enqueued_monotonic:
            task = replace(task, enqueued_monotonic=now)
        mode = self._settings.get_mode(task.account_id)
        vip_ids = self._config.effective_group_vip_qq()
        priority = self._queue_priority(task, vip_ids)
        base_cap = self._config.max_pending_queue + int(self._in_flight is None)
        if len(self._queue) >= base_cap:
            for idx in range(len(self._queue) - 1, -1, -1):
                waiting = self._queue[idx]
                if waiting.is_chime_in and now - waiting.enqueued_monotonic > 30:
                    self._evict_waiting(idx, now, "expired_chime_in")

        # Coalesce rapid consecutive plain chat messages from the same sender in queue.
        if self._is_coalescable_chat(task):
            for idx in range(len(self._queue) - 1, -1, -1):
                waiting = self._queue[idx]
                if waiting.chat_key != task.chat_key:
                    continue
                if (
                    self._same_sender_scope(waiting, task)
                    and waiting.request_id != task.request_id
                    and self._task_enqueue_mem_gen.get(waiting.request_id) == generation
                    and self._is_coalescable_chat(waiting)
                ):
                    merged = replace(
                        waiting,
                        argument=self._merge_arguments(waiting.argument, task.argument),
                        message_id=task.message_id or waiting.message_id,
                        enqueued_monotonic=task.enqueued_monotonic or waiting.enqueued_monotonic,
                    )
                    self._queue[idx] = merged
                    self._record_log(
                        task,
                        mode=mode,
                        stage="queue",
                        status="coalesced",
                        start_ts=now,
                        detail=f"merged_into={waiting.request_id}",
                    )
                    self._recovered("queue")
                    self._queue_event.set()
                    return True
                break
            else:
                waiting = None

            # If the same sender supplements info while an earlier plain turn is still generating
            # (before delivery has started), supersede the stale generation and carry its text forward.
            in_flight = self._in_flight
            if (
                waiting is None
                and in_flight is not None
                and self._task_enqueue_mem_gen.get(in_flight.request_id) == generation
                and self._is_coalescable_chat(in_flight)
                and self._same_sender_scope(in_flight, task)
                and in_flight.request_id != task.request_id
                and in_flight.request_id not in self._delivering_requests
                and in_flight.request_id not in self._superseded_requests
            ):
                supersede = in_flight.request_id
                task = replace(
                    task,
                    argument=self._merge_arguments(in_flight.argument, task.argument),
                )

        # Preserve the existing VIP reserve for interactive requests.
        queue_cap = base_cap + (2 if priority == 0 and task.sender_id in vip_ids else 0)
        if (priority < 2 and len(self._queue) >= base_cap
                and self._queue and self._queue_priority(self._queue[-1], vip_ids) == 2):
            self._evict_waiting(len(self._queue) - 1, now, "evicted_for_high_priority")
        if len(self._queue) >= queue_cap:
            self._failure("queue", "rate_limited")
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

        self._recovered("queue")
        for index, waiting in enumerate(self._queue):
            if self._queue_priority(waiting, vip_ids) > priority:
                self._queue.insert(index, task)
                break
        else:
            self._queue.append(task)
        if supersede is not None:
            self._superseded_requests.add(supersede)
        if generation is not None:
            self._task_enqueue_mem_gen[task.request_id] = generation
        self._queue_event.set()
        return True

    def _evict_waiting(self, index: int, now: float, reason: str) -> None:
        task = self._queue[index]
        del self._queue[index]
        self._task_enqueue_mem_gen.pop(task.request_id, None)
        self.daily_digest.dropped(task)
        self._record_log(task, mode=self._settings.get_mode(task.account_id), stage="queue",
                         status="cancelled", start_ts=now, detail=reason)

    @staticmethod
    def _queue_priority(task: CommandTask, vip_ids: frozenset[str]) -> int:
        if task.command in OWNER_ONLY_COMMANDS:
            return 0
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
                self._delivering_requests.discard(task.request_id)
                self._superseded_requests.discard(task.request_id)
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
        # prepare_reply uses this synchronous interface. Reuse the request's off-loop snapshot.
        prepared = _prepared_context.get()
        if prepared is not None and prepared[0] == task.request_id:
            return replace(prepared[1], persona=persona)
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

    def _trigger_allowed(self, task: CommandTask, *, need_llm: bool = False) -> bool:
        if self.proactive is None:
            return True
        if task.is_chime_in:
            return allows_generation(self.proactive.evaluate(self._chime_request(task, need_llm=need_llm)))
        if task.trigger_kind == "keyword":
            decision = self.proactive.evaluate(ProactiveRequest(
                kind="keyword", account_id=task.account_id, user_id=task.sender_id, group_id=task.target_id,
            ))
            return decision.allowed or decision.reason == "disabled"
        return True

    def _soma_delivery_state(self, task, turn):
        """Tri-state pre-delivery check: valid / invalid (explicit) / unavailable.

        Storage faults must never stop a normal reply, so only explicit Soma
        invalidations (mode off, persona switch, scoped reset, memory clear)
        return ``invalid``.
        """
        engine = self._soma_engine
        if engine is None or turn is None:
            return "valid"
        try:
            policy = engine.get_policy()
        except Exception:
            return "unavailable"
        policy_mode = turn.policy_mode or turn.mode
        if policy.mode == "off" or policy.mode != policy_mode:
            return "invalid"
        if engine.effective_mode(turn.scope) != turn.mode:
            return "invalid"
        try:
            health = engine.health()
            if health.status != "ok":
                # Storage faults degrade safely instead of blocking normal replies.
                return "unavailable"
            group = task.target_id if task.chat_type == "group" else None
            if self._settings.resolve_stable_persona_id(group)[0] != turn.scope.persona_id:
                return "invalid"
            if engine.generation_token(turn.scope) != turn.generation:
                return "invalid"
        except Exception:
            return "unavailable"
        return "valid"

    async def _soma_delivery_state_async(self, task, turn):
        engine = self._soma_engine
        if engine is None or turn is None:
            return "valid"
        try:
            runner = getattr(engine, "run_async", None)
            if callable(runner):
                return await runner(self._soma_delivery_state, task, turn)
            return await asyncio.to_thread(self._soma_delivery_state, task, turn)
        except Exception:
            return "unavailable"

    async def _delivery_valid(self, task: CommandTask, version: int, *, continuing_chime: bool = False):
        guard = _memory_delivery_guard.get()
        if guard is not None and guard[0] == task.request_id and not await asyncio.to_thread(guard[1]):
            return False, "memory_context_changed"
        observation = self._observation.get()
        turn = observation.soma if observation is not None else None
        if turn is not None and getattr(turn, "used_soma", False) and self._soma_engine is not None:
            verdict = await self._soma_delivery_state_async(task, turn)
            if verdict == "invalid":
                return False, "soma_invalidated"
        return self._is_task_still_valid(task, version, continuing_chime=continuing_chime)

    def _is_task_still_valid(
        self, task: CommandTask, expected_mode_version: int, *, continuing_chime: bool = False,
    ) -> tuple[bool, str]:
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
        if task.is_chime_in and self.proactive is not None:
            decision = self.proactive.reverify_before_send(self._chime_request(
                task, continuing_chime=continuing_chime and task.request_id in self._recorded_chimes,
            ))
            if not decision.allowed:
                return False, decision.reason
        if task.trigger_kind == "keyword" and not self._trigger_allowed(task):
            return False, "keyword_blocked"
        if task.request_id in self._superseded_requests:
            return False, "superseded_by_followup"
        current_version = self._settings.get_version(task.account_id)
        if current_version != expected_mode_version:
            return False, "mode_switched_during_processing"
        return True, ""

    @staticmethod
    def _chime_request(task: CommandTask, *, need_llm: bool = False, continuing_chime: bool = False) -> ProactiveRequest:
        return ProactiveRequest(
            need_llm=need_llm, continuing_chime=continuing_chime,
            estimated_tokens=estimate_tokens(task.argument) if need_llm else 0,
            kind="chime_in", account_id=task.account_id, user_id=task.sender_id or None,
            group_id=task.target_id,
        )

    def _notify_sent_receipt(self, task, receipt, text="", *, kind="core"):
        observation = self._observation.get()
        if observation and observation.soma:
            observation.soma.note_receipt(receipt, kind)
        super()._notify_sent_receipt(task, receipt, text)

    def _soma_current(self, task, turn):
        engine = self._soma_engine
        policy_mode = turn.policy_mode or turn.mode
        if (engine.policy_revision != turn.revision or not turn.current()
                or engine.get_policy().mode != policy_mode
                or engine.effective_mode(turn.scope) != turn.mode):
            return False
        snapshot = engine.snapshot(turn.scope, advance=False)
        group = task.target_id if task.chat_type == "group" else None
        session = self._transport.session_state
        return (snapshot.reset_generation == turn.generation and snapshot.health.status == "ok"
                and session.connected and session.authorized and session.account_id == task.account_id
                and session.connection_id == task.connection_id
                and self._settings.resolve_stable_persona_id(group)[0] == turn.scope.persona_id
                and engine.generation_token(turn.scope) == turn.generation
                and not turn.cancel_exception)

    def _finish_soma(self, task: CommandTask, turn: _worker_reply.SomaTurn) -> None:
        """Commit core delivery at most once under the explicit partial-delivery contract."""
        engine = self._soma_engine
        if engine is None:
            return
        is_active = turn.mode == "active"
        tokens = turn.tokens if is_active else 0
        plan = replace(
            turn.plan, inject=bool(tokens), estimated_tokens=tokens,
            actual_injected=bool(tokens), actual_tokens=tokens,
        )
        if turn.llm_failed:
            status = "cancelled" if turn.cancel_exception else "failed"
            try:
                engine.release_pending_turn(turn.scope, turn.event_id)
            except Exception:
                logger.warning("Soma pending turn release unavailable.")
            engine.record_decision(SomaDecisionRecord(
                engine.clock.now(), *turn.scope.persona_key, task.chat_type, turn.intent,
                plan.primary_emotion, plan.body_summary, plan.relation_summary, plan.expression_tendency,
                plan.voice_emotion_hint, False, 0, status, turn.mode, plan.skip_reason,
                plan.would_inject, plan.would_use_voice_hint, plan.would_expression_tendency,
                plan.would_body_summary, plan.would_relation_summary, plan.estimated_candidate_tokens,
                False, 0,
            ))
            return
        if turn.any_core_delivered and turn.scoreable and not turn.cancel_exception:
            if self._soma_current(task, turn):
                fallback = turn.used_fallback_text or turn.fallback
                partial = turn.any_failed or turn.any_uncertain or turn.cancelled_midway
                status = ("fallback_text" if (fallback and not turn.any_uncertain)
                          else "partial" if partial else "ok")
                # on_delivery_committed deduplicates and logs the decision exactly once.
                engine.on_delivery_committed(
                    turn.scope, stable_event_id=turn.event_id, expected_generation=turn.generation,
                    delivery_status=status, intent=turn.intent, expression_plan=plan,
                )
                return
            status = "cancelled"
        elif turn.cancel_exception or turn.failure == "cancelled":
            status = "cancelled"
        elif turn.any_core_delivered:
            # Core delivered after turn became stale (reset/cleared/policy/rollout change).
            status = "cancelled"
        else:
            # No confirmed core text/voice delivery (sticker-only success never commits core).
            if turn.any_uncertain:
                status = "uncertain"
            elif turn.any_sticker_delivered and not turn.any_failed:
                status = "ok"
            else:
                status = turn.failure if turn.failure in ("failed", "uncertain") else "failed"
        try:
            engine.release_pending_turn(turn.scope, turn.event_id)
        except Exception:
            logger.warning("Soma pending turn release unavailable.")
        engine.record_decision(SomaDecisionRecord(
                engine.clock.now(), *turn.scope.persona_key, task.chat_type, turn.intent,
                plan.primary_emotion, plan.body_summary, plan.relation_summary, plan.expression_tendency,
                plan.voice_emotion_hint, False, 0, status, turn.mode, plan.skip_reason,
                plan.would_inject, plan.would_use_voice_hint, plan.would_expression_tendency,
                plan.would_body_summary, plan.would_relation_summary, plan.estimated_candidate_tokens,
                False, 0,
            ))

    async def process_one(self, task: CommandTask) -> None:
        trace = self.tracer.start(task.request_id, task.chat_type) if self.tracer else None
        observation = _Observation(trace)
        token = self._observation.set(observation)
        try:
            await self._process_request(task)
        except (Exception, asyncio.CancelledError) as exc:
            if observation.soma:
                if isinstance(exc, asyncio.CancelledError):
                    observation.soma.failure = "cancelled"
                    observation.soma.cancel_exception = True
                else:
                    observation.soma.note("core", "failed")
                    if not observation.soma.any_core_delivered:
                        observation.soma.failure = "failed"
            if not observation.error:
                self._failure(observation.service, classify_error(exc))
            raise
        finally:
            self._task_enqueue_mem_gen.pop(task.request_id, None)
            self._observation.reset(token)
            if trace:
                trace.finish(error=observation.error, service=observation.service)
            if observation.soma:
                try:
                    await asyncio.to_thread(self._finish_soma, task, observation.soma)
                except asyncio.CancelledError:
                    observation.soma.failure = "cancelled"
                    raise
                except Exception:
                    logger.warning("Soma delivery bookkeeping unavailable.")

    async def _process_request(self, task: CommandTask) -> None:
        if isinstance(task, DigestTask):
            await self.daily_digest.process(task)
            return
        start_ts = time.monotonic()
        budget = max(self._config.llm_timeout_sec, self._settings.get_voice_policy(self._config)["timeout_sec"])
        if self._config.agy_enabled and self._agy is not None:
            budget = max(budget, self._config.agy_timeout_sec + self._config.llm_timeout_sec)
        token = generation_deadline.set(start_ts + budget)
        context_token = _prepared_context.set(None)
        guard_token = _memory_delivery_guard.set(None)
        try:
            await self._process_one(task, start_ts, budget)
        except TimeoutError as exc:
            observation = self._observation.get()
            if observation.error != "timeout":
                self._failure(observation.service, "timeout")
            self._record_log(
                task, mode=self._settings.get_mode(task.account_id),
                stage="delivery" if isinstance(exc, DeliveryTimeout) else "worker",
                status="timeout", start_ts=start_ts, detail=str(exc) or "stage deadline expired",
            )
        finally:
            _prepared_context.reset(context_token)
            _memory_delivery_guard.reset(guard_token)
            generation_deadline.reset(token)

    async def _process_one(self, task: CommandTask, start_ts: float, budget: float) -> None:
        with self._stage("route"):
            enqueue_mem_gen = self._task_enqueue_mem_gen.get(task.request_id)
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
            and enqueue_mem_gen != await asyncio.to_thread(self._memory.get_clear_generation, task.account_id, task.chat_key)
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

        if await _worker_reply.handle_local_chat_command(self, task, mode, mode_version, start_ts):
            return

        # Plan delivery first so Japanese voice can use a single bilingual LLM call.
        with self._stage("memory"):
            context = await asyncio.to_thread(self._llm_context_for_task, task, "")
            memory_generation = context.clear_generation
            if enqueue_mem_gen is not None and memory_generation != enqueue_mem_gen:
                return
            long_memory_generation = context.long_clear_generation
        if not self._trigger_allowed(task, need_llm=True):
            return
        _prepared_context.set((task.request_id, context))
        send_text = _mode_sends_text(mode)
        send_voice, voice_reason = self._should_attach_voice(mode, task)
        reply = None
        try:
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
        finally:
            if (task.is_chime_in and self.proactive is not None
                    and self._observation.get().llm_started and not isinstance(reply, BudgetDeniedError)):
                request = self._chime_request(task, need_llm=True)
                tokens = request.estimated_tokens + estimate_tokens(getattr(reply, "text", ""))
                self.proactive.record_llm_usage(request, tokens)
        if isinstance(reply, BudgetDeniedError):
            if (obs := self._observation.get()) and obs.soma:
                obs.soma.llm_failed = True
                obs.soma.failure = "failed"
            self._record_log(
                task, mode=mode, stage="llm", status="skipped", start_ts=start_ts,
                detail=f"budget_denied:{reply.dimension}",
            )
            if not task.is_chime_in:
                await self._deliver_text(task, BUDGET_LIMIT_MESSAGE, mode, mode_version, start_ts,
                                         stage="llm_budget_denied")
            return
        if isinstance(reply, LLMError):
            if (obs := self._observation.get()) and obs.soma:
                obs.soma.llm_failed = True
                obs.soma.failure = "failed"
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

        if reply.memory_is_current is not None:
            _memory_delivery_guard.set((task.request_id, reply.memory_is_current))
        # Re-check validity before delivery / TTS
        valid, reason = await self._delivery_valid(task, mode_version)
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

        voice_policy = self._settings.get_voice_policy(self._config)
        automatic_voice = mode == "text_mostly" and task.command != "say" and not task.wants_voice
        if send_voice and automatic_voice and voice_policy["smart_strategy_enabled"]:
            rule = voice_policy["group" if task.chat_type == "group" else "private"]
            if skip := _worker_reply.automatic_voice_skip_reason(self, task, reply, rule):
                send_voice, voice_reason = False, skip

        delivered_any = False
        delivered_text = ""
        voice_ok = False
        sticker_only_turn = bool(
            send_text and not send_voice and not reply.text and reply.chosen_sticker
        )

        # 2. Deliver text first when mode includes text (text / both / text_mostly)
        self._delivering_requests.add(task.request_id)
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
                preserve_structure=reply.preserve_structure,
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
            except VoiceSynthesisFailure as exc:
                if not send_text and voice_policy["fallback_to_text"]:
                    delivered_any = await self._deliver_text(
                        task, reply.text, mode, mode_version, start_ts,
                        stage="send_text", extra_detail=(
                            "silent_tts_fallback" if str(exc) == "silent_audio" else "tts_fallback"
                        ),
                    )
                    if delivered_any and (turn := self._observation.get().soma):
                        turn.used_fallback_text = True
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

        if delivered_any:
            if turn := self._observation.get().soma:
                turn.delivered = True
            self._voice_history.record((task.account_id, task.chat_key), voice=voice_ok, now=self._delivery_clock())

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
            if self._soma_engine is not None and _worker_reply._accepts_keyword(
                self._memory.append_turn, "source_memory_id"
            ):
                append_kwargs["source_memory_id"] = str(task.message_id or task.request_id)
            with self._stage("memory"):
                if not reply.memory_derived_reply:
                    await asyncio.to_thread(
                        self._memory.append_turn,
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
                    persona_key=reply.persona_hash,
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

    def _commit_memory_evidence(
        self, account_id, chat_key, evidence, short_generation, long_generation, *,
        persona_key, event_id, importance=.8, category=None, source_type="rule",
    ):
        store = self._long_memory
        if store is None or self._stop_event.is_set():
            return
        with self._memory.guard_generation(account_id, chat_key, short_generation) as current:
            if not current or self._stop_event.is_set():
                return
            if store.get_clear_generation(account_id, chat_key) != long_generation:
                return
            selected_category = category or "fact"
            session = self._transport.session_state
            if not session.connected or not session.authorized or session.account_id != account_id:
                return
            persona = self._settings.get_persona()
            if chat_key.startswith("group:"):
                policy = self._settings.resolve_group_policy(chat_key[6:], self._config)
                if policy.muted or not policy.long_memory_enabled:
                    return
                persona = policy.persona or persona
                if evidence.subject_id == chat_key:
                    selected_category = {"slang": "slang", "event": "moment"}.get(evidence.slot, "fact")
                else:
                    selected_category = "member"
            if persona_key and _persona_hash(persona) != persona_key:
                return
            store.add_fact(
                account_id, chat_key, evidence.content, source="auto", importance=importance,
                speaker_id=evidence.speaker_id, subject_id=evidence.subject_id, persona_key=persona_key,
                kind=evidence.kind, slot=evidence.slot, polarity=evidence.polarity,
                confidence=evidence.confidence, is_correction=evidence.is_correction,
                event_id=event_id, category=selected_category, expected_generation=long_generation,
                source_type=source_type,
            )

    async def _maybe_update_long_memory(
        self, task: CommandTask, user_text: str, memory_generation: tuple[int, int, int], *,
        long_memory_generation: tuple[int, int, int] | None = None,
        used_agy: bool = False, persona_key: str = "",
    ) -> None:
        store = self._long_memory
        if store is None or not self._is_long_memory_active(task) or task.is_chime_in or task.is_quote_only:
            return
        # The event argument is the sender's own text; quoted and ambient content are separate fields.
        text = task.argument
        if not reliable_user_text(text) or is_memory_command_form(text):
            return
        scope = (task.account_id, task.chat_key)
        if memory_generation != await asyncio.to_thread(self._memory.get_clear_generation, *scope):
            return
        expected_long = long_memory_generation
        if expected_long is None:
            expected_long = await asyncio.to_thread(store.get_clear_generation, *scope)
        event_id = task.message_id or task.request_id
        evidence = analyze_utterance(text, speaker_id=task.sender_id, chat_type=task.chat_key)
        if evidence is None and not is_explicit_unstructured_assertion(text):
            return
        if evidence is not None:
            try:
                await asyncio.to_thread(
                    self._commit_memory_evidence, *scope, evidence, memory_generation, expected_long,
                    persona_key=persona_key, event_id=event_id,
                )
            except Exception as exc:
                logger.warning("Rule long-memory write skipped (%s).", type(exc).__name__)
        count = self._extract_counters.get(scope, 0) + 1
        self._extract_counters[scope] = count
        if len(self._extract_counters) > 512:
            self._extract_counters.pop(next(iter(self._extract_counters)), None)
        allow_cloud = self._config.agy_fallback_to_cloud or (self._llm_runtime is None and not used_agy)
        if (
            allow_cloud and count % 4 == 0 and not self._stop_event.is_set()
            and scope not in self._extract_scopes and len(self._extract_tasks) < 4
            and (self._llm_runtime is not None or hasattr(self._llm, "extract_long_term_facts"))
        ):
            self._extract_scopes.add(scope)
            job = asyncio.create_task(
                self._extract_facts_background(
                    *scope, task.sender_id, [ChatMessage("user", text)], memory_generation,
                    expected_long, chat_type=task.chat_type, agy_origin=used_agy,
                    event_id=event_id, persona_key=persona_key,
                ),
                name=f"long-memory-extract:{task.chat_key}",
            )
            self._extract_tasks.add(job)

            def finish(completed):
                self._extract_tasks.discard(completed)
                self._extract_scopes.discard(scope)
                if not completed.cancelled():
                    completed.exception()

            job.add_done_callback(finish)

    async def _extract_facts_background(
        self, account_id: str, chat_key: str, speaker_id: str, turns: list,
        expected_generation: tuple[int, int, int],
        expected_long_generation: tuple[int, int, int] | None = None, *,
        chat_type: str | None = None, agy_origin: bool = False,
        event_id: str = "", persona_key: str = "",
    ) -> None:
        store = self._long_memory
        if store is None or self._stop_event.is_set():
            return
        eff_chat_type = chat_type or ("group" if chat_key.startswith("group:") else "private")
        # Never attribute other speakers' history or assistant replies to this event.
        user = next((turn for turn in reversed(turns) if turn.role == "user"), None)
        if user is None or not reliable_user_text(user.content) or is_memory_command_form(user.content):
            return
        if expected_long_generation is None:
            expected_long_generation = await asyncio.to_thread(store.get_clear_generation, account_id, chat_key)

        def current() -> bool:
            return (
                not self._stop_event.is_set()
                and expected_generation == self._memory.get_clear_generation(account_id, chat_key)
                and expected_long_generation == store.get_clear_generation(account_id, chat_key)
            )

        if not await asyncio.to_thread(current):
            return
        sys_prompt, user_prompt = build_fact_extraction_prompts([user], [], chat_type=eff_chat_type)
        sys_prompt += "\n只提取这条用户原话明确声明的事实。不得推断、补充或将引用当作自述。"
        try:
            async with asyncio.timeout(min(self._config.llm_timeout_sec, 15.0)):
                if self._llm_runtime is not None:
                    if not self._config.agy_fallback_to_cloud:
                        return
                    ctx = CallContext(
                        account_id=account_id, chat_type=eff_chat_type, chat_target=chat_key.partition(":")[2],
                        sender_id=speaker_id, purpose="extract", agy_origin=agy_origin, cloud_only=True,
                    )
                    raw = await self._llm_runtime.extract_long_term_facts(
                        sys_prompt, user_prompt, call_ctx=ctx,
                        context=ContextInput(
                            user_prompt, account_id=account_id, chat_key=chat_key, persona_hash=persona_key,
                            clear_generation=expected_generation, long_clear_generation=expected_long_generation,
                            generation_is_current=current,
                        ),
                    )
                else:
                    raw = await self._llm.extract_long_term_facts(sys_prompt, user_prompt)
            if not await asyncio.to_thread(current):
                return
            original = analyze_utterance(user.content, speaker_id=speaker_id, chat_type=chat_key)
            for text, importance, category in parse_extracted_scoped_facts(raw):
                proposed = analyze_utterance(text, speaker_id=speaker_id, chat_type=chat_key)
                if original and proposed and classify_fact_relation(original, proposed).endswith("duplicate"):
                    evidence = original
                elif (
                    original is None and is_explicit_unstructured_assertion(user.content)
                    and normalize_memory_text(text) == normalize_memory_text(user.content)
                ):
                    evidence = MemoryAssertion(text, "fact", "", 1, speaker_id, speaker_id, .65)
                else:
                    continue
                await asyncio.to_thread(
                    self._commit_memory_evidence, account_id, chat_key, evidence, expected_generation,
                    expected_long_generation, persona_key=persona_key,
                    event_id=event_id or f"legacy:{user.timestamp}", importance=importance, category=category,
                    source_type="extract",
                )
                break
        except Exception as exc:
            logger.debug("Background long-memory extraction skipped (%s).", type(exc).__name__)
