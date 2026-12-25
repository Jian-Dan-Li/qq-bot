from __future__ import annotations

import asyncio
import inspect
import logging
import secrets
import tempfile
import time
import uuid
import weakref
from collections import deque
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any

from ._backup_manager import BackupManager
from ._config_history import ConfigHistoryStore
from ._runtime_ops import RuntimeOpsMonitor
from ._trace import RequestTracer
from ._proactive import ProactiveStateStore
from ._diagnostics import run_config_self_check
from ._group_understanding import GroupContextTracker
from ._llm_context import ContextInput
from ._llm_router import CallContext
from ._proactive import ProactiveEngine, ProactiveRequest, compose_proactive_text
from ._scheduler import DispatchResult, ScheduledTaskStore, TaskScheduler, TaskScope
from ._tools import InternalToolRegistry
from ._worker_delivery import DeliveryTimeout
from ._health_stats import HealthStats
from ._llm_budget import BudgetDeniedError, BudgetLedger
from ._llm_runtime import LLMRuntime
from ._media_temp import TempMediaManager
from .admin_server import AdminServer
from .agy_client import AgyCliClient
from .config import BridgeConfig
from .handlers import MessageHandler
from .llm_client import CloudLLMClient, LLMError
from .long_memory import LongTermMemoryStore
from .models import ChatType, SessionState, utc_now_iso
from .onebot_client import OneBotSendError, OneBotTransport, OneBotUncertainSendError, OneBotWSClient
from ._image_gen import ImageGenClient, ImageGenQuotaGuard
from .settings import AccountSettingsStore
from .stickers import StickerStore
from .tts_client import GPTSoVITSClient
from .soma import SomaEngine
from .worker import BridgeWorker

logger = logging.getLogger(__name__)


class DemoOneBotTransport:
    """In-memory mock OneBot transport for testing before LLBot is connected."""

    def __init__(self, account_id: str = "100001", nickname: str = "DemoQQ") -> None:
        self._state = SessionState(
            connected=True,
            authorized=True,
            account_id=account_id,
            nickname=nickname,
            connection_id=f"demo-{uuid.uuid4().hex[:8]}",
            reason="demo_mode",
        )
        self._sent: deque[dict[str, Any]] = deque(maxlen=50)

    @property
    def session_state(self) -> SessionState:
        return self._state

    def recent_sent(self) -> list[dict[str, Any]]:
        return list(reversed(self._sent))

    async def start(self) -> None:
        logger.info("Demo transport active as QQ %s (%s)", self._state.account_id, self._state.nickname)

    async def stop(self) -> None:
        return

    async def send_text(
        self,
        chat_type: ChatType,
        target_id: str,
        text: str,
        *,
        at_user_id: str | None = None,
    ) -> dict[str, Any]:
        rendered = f"@{at_user_id} {text}" if (chat_type == "group" and at_user_id) else text
        self._sent.append(
            {
                "timestamp": utc_now_iso(),
                "chat_type": chat_type,
                "target_id": target_id,
                "kind": "text",
                "content": rendered,
            }
        )
        logger.info("[DEMO SEND TEXT] %s:%s -> %s", chat_type, target_id, rendered)
        return {"status": "ok", "retcode": 0, "data": {"message_id": uuid.uuid4().hex[:8]}}

    async def send_voice(
        self, chat_type: ChatType, target_id: str, audio_path: Path
    ) -> dict[str, Any]:
        self._sent.append(
            {
                "timestamp": utc_now_iso(),
                "chat_type": chat_type,
                "target_id": target_id,
                "kind": "record (voice)",
                "content": str(audio_path),
            }
        )
        logger.info("[DEMO SEND VOICE] %s:%s -> %s", chat_type, target_id, audio_path)
        return {"status": "ok", "retcode": 0, "data": {"message_id": uuid.uuid4().hex[:8]}}

    async def send_poke(
        self, chat_type: ChatType, target_id: str, user_id: str
    ) -> dict[str, Any]:
        self._sent.append(
            {
                "timestamp": utc_now_iso(),
                "chat_type": chat_type,
                "target_id": target_id,
                "kind": "poke",
                "content": f"poke->{user_id}",
            }
        )
        logger.info("[DEMO SEND POKE] %s:%s -> user=%s", chat_type, target_id, user_id)
        return {"status": "ok", "retcode": 0, "data": None}

    async def send_image(
        self,
        chat_type: ChatType,
        target_id: str,
        image_path: Path,
        *,
        as_sticker: bool = True,
    ) -> dict[str, Any]:
        self._sent.append(
            {
                "timestamp": utc_now_iso(),
                "chat_type": chat_type,
                "target_id": target_id,
                "kind": "sticker" if as_sticker else "image",
                "content": image_path.name,
            }
        )
        logger.info("[DEMO SEND IMAGE] %s:%s -> %s", chat_type, target_id, image_path)
        return {"status": "ok", "retcode": 0, "data": {"message_id": uuid.uuid4().hex[:8]}}


class _DemoWorkspace:
    def __init__(self) -> None:
        directory = tempfile.TemporaryDirectory(prefix="qq-bridge-demo-")
        self.name = directory.name
        self._resources = ExitStack()
        self._resources.callback(directory.cleanup)
        self._finalizer = weakref.finalize(self, self._resources.close)

    def bind_scheduler_store(self, store: ScheduledTaskStore) -> None:
        self._resources.callback(store.close)

    def cleanup(self) -> None:
        self._finalizer()


class BridgeApplication:
    """Composes settings, OneBot client, handlers, worker, and local admin server."""

    def __init__(
        self, config: BridgeConfig, *, demo_mode: bool = False, demo_token: str | None = None
    ) -> None:
        self._demo_dir: _DemoWorkspace | None = None
        if demo_mode:
            demo_allow = config.allowed_private_qq or frozenset({"200002"})
            token = (demo_token or "").strip()
            if not token or token == config.admin_token.strip():
                token = secrets.token_urlsafe(24)
            self._demo_dir = _DemoWorkspace()
            demo_root = Path(self._demo_dir.name)
            demo_overrides: dict[str, Any] = dict(
                allowed_private_qq=demo_allow,
                admin_token=token,
                outbox_dir=demo_root / "outbox",
                settings_file=demo_root / "account_modes.json",
                memory_file=demo_root / "memory.json",
                long_memory_file=demo_root / "long_memory.db",
                llm_budget_file=Path(":memory:"),
                soma_db_file=demo_root / "soma.db",
                scheduler_db_file=demo_root / "scheduler.db",
                proactive_state_db_file=demo_root / "proactive_state.db",
                backups_dir=demo_root / "backups",
                config_history_file=demo_root / "config_history.json",
                agy_enabled=False,
                agy_sandbox_dir=demo_root / "agy-sandbox",
                stickers_dir=demo_root / "stickers",
                tts_emotion_refs_file=demo_root / "voice_refs.json",
            )
            if config.temp_cleanup_interval_sec == 1800:
                demo_overrides["temp_cleanup_interval_sec"] = 3600
            config = replace(config, **demo_overrides)

        defaults = BridgeConfig()
        for key in ("soma_db_file", "llm_budget_file", "scheduler_db_file", "proactive_state_db_file",
                    "backups_dir", "config_history_file"):
            path = getattr(config, key)
            if path == getattr(defaults, key):
                config = replace(config, **{key: config.settings_file.parent / path.name})
        self._config = config
        self._settings = AccountSettingsStore(
            config.settings_file,
            allowed_private_qq=config.allowed_private_qq,
            default_soma_mode=config.soma_mode,
            default_persona=config.bot_persona,
            default_voice_prob=config.occasional_voice_prob,
            default_voice_language=config.voice_language,
            default_sticker_enabled=config.sticker_enabled,
            default_sticker_prob=config.sticker_prob,
            default_multi_bubble_enabled=config.multi_bubble_enabled,
        )
        # Pass the path so the engine opens SomaStore lazily and guards corrupt files.
        def allowed_scope(scope):
            if scope.chat_type == "group":
                return scope.scope_key.removeprefix("group:") in config.allowed_group_ids
            user = scope.scope_key.removeprefix("private:")
            return user in config.allowed_private_qq and scope.sender_id in ("", user)

        self.soma_engine = SomaEngine(
            config.soma_db_file, policy_provider=self._settings.get_soma_policy,
            rollout_provider=self._settings.get_soma_rollout, access_checker=allowed_scope,
        )
        self._settings.bind_soma_rollout(self.soma_engine.update_rollout)
        if self._demo_dir is not None:
            self._demo_dir._resources.callback(self.soma_engine.stop)
        self._ops_monitor = RuntimeOpsMonitor()
        self._tracer = RequestTracer(timer=time.perf_counter)
        self._config_history = ConfigHistoryStore(config.config_history_file)
        self._backup_manager = BackupManager(
            config.settings_file.parent, backup_dir=config.backups_dir,
            policy=self._settings.get_backup_policy(),
            proactive_tables=("proactive_opt_outs", "proactive_history", "proactive_send_log",
                              "proactive_llm_usage", "proactive_dedup"),
            sources={
                "account_modes.json": config.settings_file, "memory.json": config.memory_file,
                "long_memory.db": config.long_memory_file, "llm_budget.db": config.llm_budget_file,
                "soma.db": config.soma_db_file,
                "scheduler.db": config.scheduler_db_file, "proactive_state.db": config.proactive_state_db_file,
            },
        )
        self._last_backup = None
        self._proactive_state = ProactiveStateStore(config.proactive_state_db_file)
        if self._demo_dir is not None:
            self._demo_dir._resources.callback(self._proactive_state.close)
        self._proactive = ProactiveEngine(
            self._settings.get_proactive_policy(), policy_source=self._settings.get_proactive_policy,
            state_store=self._proactive_state,
        )
        self._scheduler_store = ScheduledTaskStore(config.scheduler_db_file)
        if self._demo_dir is not None:
            self._demo_dir.bind_scheduler_store(self._scheduler_store)
        self._scheduler = TaskScheduler(self._scheduler_store, dispatcher=self._dispatch_scheduled_task)
        self._tool_registry = InternalToolRegistry(
            self._scheduler_store, proactive_status=self._proactive_status,
            proactive_opt_out=self._proactive_opt_out, self_check=self._self_check,
        )
        self._stickers: StickerStore = StickerStore(config.stickers_dir)
        self._health_stats = HealthStats()
        self._llm = CloudLLMClient(config, health_stats=self._health_stats)
        self._long_memory = LongTermMemoryStore(
            config.long_memory_file,
            max_facts_per_chat=config.long_memory_max_facts,
        )
        self._agy: AgyCliClient | None = (
            AgyCliClient(
                config,
                long_memory=self._long_memory,
                health_stats=self._health_stats,
                settings=self._settings,
                scoped_summary_generator=(self._generate_handoff if config.agy_fallback_to_cloud else None),
            )
            if config.agy_enabled
            else None
        )
        self._llm_ledger = BudgetLedger(config.llm_budget_file)
        self._llm_runtime = LLMRuntime(
            config, self._settings, ledger=self._llm_ledger, cloud_llm=self._llm, agy_client=self._agy,
            cloud_factory=lambda cfg: CloudLLMClient(cfg, health_stats=self._health_stats),
        )
        self._temp_media = TempMediaManager(
            config.outbox_dir, settings=self._settings, config=config,
        )
        self._tts: GPTSoVITSClient = GPTSoVITSClient(
            config, settings=self._settings, temp_manager=self._temp_media,
        )
        self._demo_transport: DemoOneBotTransport | None = None
        self._ws_client: OneBotWSClient | None = None

        self._worker: BridgeWorker
        self._handler: MessageHandler

        if demo_mode:
            self._demo_transport = DemoOneBotTransport(
                account_id=config.expected_self_qq or "100001",
                nickname="Demo测试号",
            )
            transport: OneBotTransport = self._demo_transport
        else:
            self._ws_client = OneBotWSClient(
                config=config,
                on_event=self._dispatch_event,
                on_session_change=self._dispatch_session_change,
                on_health_event=self._on_health_event,
            )
            transport = self._ws_client

        self._image_gen = ImageGenClient(
            provider=config.image_gen_provider,
            api_key=config.effective_image_gen_api_key(),
            base_url=config.effective_image_gen_base_url(),
            model=config.image_gen_model,
            size=config.image_gen_size,
            timeout_sec=config.image_gen_timeout_sec,
            max_bytes=config.image_gen_max_bytes,
            outbox_dir=config.outbox_dir,
            temp_manager=self._temp_media,
        )
        self._worker = BridgeWorker(
            soma_engine=self.soma_engine,
            ops_monitor=self._ops_monitor, tracer=self._tracer,
            image_gen_client=self._image_gen,
            image_gen_quota=ImageGenQuotaGuard(
                state_path=config.settings_file.parent / "image_gen_quota.json"
            ),
            config=config,
            settings=self._settings,
            llm_client=self._llm,
            tts_client=self._tts,
            transport=transport,
            health_stats=self._health_stats,
            sticker_store=self._stickers,
            long_memory=self._long_memory,
            agy_client=self._agy,
            llm_runtime=self._llm_runtime,
            proactive=self._proactive,
            scheduler=self._scheduler,
            tool_registry=self._tool_registry,
        )
        self._digest = self._worker.daily_digest
        self._digest.demo_mode = demo_mode
        self._tts_warmup_task: asyncio.Task[bool] | None = None
        self._handler_account_id = transport.session_state.account_id
        self._install_handler()
        self._admin = AdminServer(
            soma_engine=self.soma_engine,
            ops_monitor=self._ops_monitor, tracer=self._tracer,
            backup_manager=self._backup_manager, config_history=self._config_history,
            config=config,
            settings=self._settings,
            transport=transport,
            worker=self._worker,
            llm_runtime=self._llm_runtime,
            tts_client=self._tts,
            temp_media=self._temp_media,
            health_stats=self._health_stats,
            sticker_store=self._stickers,
            proactive=self._proactive,
            scheduler=self._scheduler,
            demo_simulate=self._simulate_demo_message if demo_mode else None,
            demo_messages=self._demo_transport.recent_sent if self._demo_transport else None,
        )

    @property
    def _cleanup_task(self):
        return self._ops_monitor.tasks.task_for("outbox-cleanup")

    @property
    def _digest_task(self):
        return self._ops_monitor.tasks.task_for("daily-digest")

    @property
    def _budget_maintenance_task(self):
        return self._ops_monitor.tasks.task_for("llm-budget-maintenance")

    def _on_health_event(self, service, status, error):
        if error:
            self._ops_monitor.record_error(service, error)
        else:
            if status == "healthy":
                self._ops_monitor.circuits[service].allow_request()
            self._ops_monitor.report_service_state(service, status)

    async def _proactive_status(self, scope: TaskScope) -> bool:
        return self._proactive.evaluate(ProactiveRequest(
            kind="custom_schedule", account_id=scope.account_id, user_id=scope.creator_id,
            explicit_authorization=True,
        )).allowed

    async def _proactive_opt_out(self, scope: TaskScope) -> bool:
        return self._proactive.opt_out_user(scope.account_id, scope.creator_id, source="user")

    async def _self_check(self, scope: TaskScope) -> dict:
        return await asyncio.to_thread(
            run_config_self_check, self._config, self._settings, long_memory=self._long_memory,
            scheduler=self._scheduler, proactive=self._settings.get_proactive_policy(),
            llm_runtime=self._llm_runtime, tts_client=self._tts, temp_media=self._temp_media,
            proactive_state=self._proactive_state, backup_manager=self._backup_manager,
            soma_engine=self.soma_engine,
        )

    async def _dispatch_scheduled_task(self, claim: dict) -> DispatchResult:
        worker = self._worker
        transport = worker._transport
        account, target = claim["account_id"], claim["target_id"]
        chat_type, kind = claim["chat_type"], claim["kind"]
        is_group = chat_type == "group"
        creator = claim["creator_id"]
        connection = transport.session_state.connection_id

        def online() -> bool:
            state = transport.session_state
            return bool(connection and state.connected and state.authorized
                        and state.account_id == account and state.connection_id == connection)

        def muted() -> bool:
            return is_group and (
                self._settings.resolve_group_policy(target, self._config).muted
                or self._handler.is_group_banned(target)
            )

        allowed = target in (self._config.allowed_group_ids if is_group else self._config.allowed_private_qq)
        if is_group and kind != "reminder":
            allowed = False
        if not online():
            return DispatchResult("skipped", "session_offline")
        request = ProactiveRequest(
            kind=kind, account_id=account, user_id=creator if is_group else target,
            group_id=target if is_group else None, session_allowed=allowed,
            explicit_authorization=True, group_muted=muted(),
            dedup_key=f'{claim["task_id"]}:{claim["scheduled_for"]}',
            need_llm=bool(claim["use_llm"]) and kind != "reminder",
        )
        decision = self._proactive.evaluate(request)
        if not decision.allowed:
            return DispatchResult("skipped", decision.reason)

        text = compose_proactive_text(kind, detail=claim["content"])
        if kind == "reminder":
            text = f'{compose_proactive_text(kind)}\n{claim["content"]}'
        llm_used = False
        if request.need_llm and not decision.degrade_to_plain_text:
            def admit(tokens: int) -> bool:
                checked = self._proactive.reverify_before_send(
                    replace(request, estimated_tokens=tokens), session_online=online(), group_muted=muted(),
                )
                return checked.allowed and not checked.degrade_to_plain_text

            def charge(tokens: int) -> None:
                nonlocal llm_used
                llm_used = True
                self._proactive.record_llm_usage(request, tokens)

            ctx = CallContext(
                account_id=account, chat_type=chat_type, chat_target=target, sender_id=target,
                purpose="proactive", proactive_admit=admit, proactive_charge=charge,
            )
            try:
                with worker._stage("llm"):
                    rendered = await self._llm_runtime.invoke(
                        ctx, ContextInput(f'写一条简短、礼貌的日程消息。场景文案：{text}\n日程内容：{claim["content"]}'),
                        timeout_sec=min(10, self._config.llm_timeout_sec),
                    )
                if rendered.strip():
                    text = rendered.strip()[:1000]
            except (LLMError, BudgetDeniedError, TimeoutError):
                self._proactive.record_outcome("degraded")

        sending = False
        try:
            async with worker._delivery_window():
                decision = self._proactive.reverify_before_send(
                    request, session_online=online(), group_muted=muted(),
                )
                if not decision.allowed:
                    return DispatchResult("skipped", decision.reason, llm_used)
                sending = True
                with worker._stage("send"):
                    receipt = await transport.send_text(chat_type, target, text)
                self._proactive.record_proactive_sent(request)
                if is_group:
                    self._handler._group_tracker.record_bot_reply(
                        target, text, self._handler._clock(), bot_id=account,
                    )
                data = receipt.get("data") if isinstance(receipt, dict) else None
                if isinstance(data, dict) and data.get("message_id") is not None:
                    self._handler.record_bot_message_id(
                        str(data["message_id"]), text, account_id=account, chat_type=chat_type, target_id=target,
                    )
        except OneBotUncertainSendError:
            self._proactive.record_outcome("unknown")
            return DispatchResult("unknown", "send_uncertain", llm_used)
        except OneBotSendError:
            self._proactive.record_outcome("failed")
            return DispatchResult("failed", "send_failed", llm_used)
        except DeliveryTimeout:
            self._proactive.record_outcome("unknown" if sending else "failed")
            return DispatchResult("unknown" if sending else "failed", "delivery_timeout", llm_used)
        return DispatchResult("sent", llm_used=llm_used)

    async def _generate_handoff(self, system_prompt: str, user_prompt: str, *, call_ctx):
        return await self._llm_runtime.generate_handoff(system_prompt, user_prompt, call_ctx=call_ctx)

    def _install_handler(self) -> None:
        tracker = GroupContextTracker()
        self._handler = MessageHandler(
            config=self._config,
            settings=self._settings,
            enqueue=self._worker.enqueue,
            proactive=self._proactive,
            group_tracker=tracker,
            on_skip=self._worker.record_skip,
            fetch_message=self._ws_client.get_msg if self._ws_client is not None else None,
            fetch_group_history=(
                self._ws_client.get_group_msg_history if self._ws_client is not None else None
            ),
            fetch_forward_msg=(
                self._ws_client.get_forward_record if self._ws_client is not None else None
            ),
        )
        self._digest.handler = self._handler
        self._worker._group_tracker = tracker
        self._worker._crowd_checker = self._handler.should_at_in_group
        self._worker._ban_checker = self._handler.is_group_banned
        self._worker._on_bot_message_sent = self._handler.record_bot_message_id

    @property
    def config(self) -> BridgeConfig:
        return self._config

    async def _dispatch_event(self, event: dict[str, Any], session: SessionState) -> None:
        await self._handler.handle_event(event, session)

    async def _dispatch_session_change(self, old_state: SessionState, new_state: SessionState) -> None:
        if new_state.authorized and new_state.account_id:
            if self._handler_account_id and self._handler_account_id != new_state.account_id:
                self._install_handler()
            self._handler_account_id = new_state.account_id
        await self._worker.on_session_change(old_state, new_state)

    async def _simulate_demo_message(self, text: str, sender_id: str) -> dict[str, Any]:
        assert self._demo_transport is not None
        session = self._demo_transport.session_state
        effective_sender = sender_id or next(iter(self._config.allowed_private_qq))
        event = {
            "post_type": "message",
            "message_type": "private",
            "self_id": session.account_id,
            "user_id": effective_sender,
            "message_id": f"demo-{uuid.uuid4().hex[:8]}",
            "message": [{"type": "text", "data": {"text": text}}],
        }
        accepted = await self._handler.handle_event(event, session)
        return {"accepted": accepted, "sender_id": effective_sender, "text": text}

    def _temp_cleanup_interval(self) -> float:
        try:
            interval = self._temp_media.policy()["cleanup_interval_sec"]
            if isinstance(interval, (int, float)) and not isinstance(interval, bool):
                return interval
        except Exception:
            pass
        return self._settings.get_temp_policy(self._config)["cleanup_interval_sec"]

    async def _periodic_cleanup_loop(self) -> None:
        while True:
            try:
                removed = self._temp_media.cleanup()
                legacy_removed = self._tts.cleanup_expired_files()
                total_removed = removed + legacy_removed
                if total_removed:
                    logger.info("Cleaned up %d expired uncertain WAV file(s).", total_removed)
            except Exception:
                logger.warning("Error during periodic outbox cleanup.")
            await asyncio.sleep(self._temp_cleanup_interval())

    async def _periodic_budget_maintenance(self) -> None:
        await asyncio.sleep(60)
        while True:
            try:
                await self._llm_runtime.run_budget_maintenance()
            except Exception as exc:
                self._ops_monitor.record_error("budget", "service_error")
                logger.warning("LLM budget maintenance failed (%s).", type(exc).__name__)
            else:
                self._ops_monitor.mark_service_recovered("budget")
            maintenance = asyncio.create_task(asyncio.to_thread(self._maintain_long_memory))
            try:
                await asyncio.shield(maintenance)
            except asyncio.CancelledError:
                # Let the current SQLite transaction settle before application shutdown.
                await asyncio.gather(maintenance, return_exceptions=True)
                raise
            except Exception as exc:
                logger.warning("Long-memory maintenance failed (%s).", type(exc).__name__)
            await asyncio.sleep(6 * 3600)

    def _maintain_long_memory(self) -> None:
        self._long_memory.run_maintenance()
        self._long_memory.prune_backups(**self._settings.get_memory_backup_policy(self._config))

    def _maintain_backups(self) -> None:
        manager = self._backup_manager
        manager.policy = policy = self._settings.get_backup_policy()
        audit = manager.run_wal_maintenance()
        faults = {name: db for name, db in audit["databases"].items()
                  if db["status"] not in ("ok", "missing")}
        if faults:
            self._ops_monitor.record_error("sqlite", "database_error")
            # A Soma database fault must not abort backups of unrelated databases.
            if any(name != "soma.db" for name in faults):
                return
        else:
            self._ops_monitor.mark_service_recovered("sqlite")
        self._proactive_state.prune()
        if not policy["enabled"]:
            return
        now = time.monotonic()
        if self._last_backup is None or now - self._last_backup >= policy["interval_hours"] * 3600:
            # backup_all prunes only after every snapshot has passed inspection.
            results = manager.backup_all()
            if results and all(results.values()):
                self._last_backup = now
                self._ops_monitor.mark_service_recovered("storage")
            else:
                self._ops_monitor.record_error("storage", "io_error")

    async def _periodic_backup_maintenance(self) -> None:
        while True:
            maintenance = asyncio.create_task(asyncio.to_thread(self._maintain_backups))
            try:
                await asyncio.shield(maintenance)
            except asyncio.CancelledError:
                await asyncio.gather(maintenance, return_exceptions=True)
                raise
            except Exception:
                self._ops_monitor.record_error("storage", "io_error")
                raise
            await asyncio.sleep(300)

    async def _soma_tick(self, *, sleep=asyncio.sleep) -> None:
        while True:
            await sleep(60)
            if self.soma_engine.get_policy().mode != "off":
                engine = self.soma_engine
                runner = getattr(engine, "run_async", None)
                if callable(runner):
                    await runner(engine.tick_once)
                else:
                    await asyncio.to_thread(engine.tick_once)

    async def start(self) -> None:
        self._config.outbox_dir.mkdir(parents=True, exist_ok=True)
        try:
            recovered = self._temp_media.recover_orphans()
            if recovered:
                logger.info("Recovered %d orphan temp media file(s).", recovered)
        except Exception as exc:
            logger.warning("Temp media orphan recovery failed (%s).", type(exc).__name__)
        await self._worker.start()
        if self._demo_transport is not None:
            await self._demo_transport.start()
        elif self._ws_client is not None:
            await self._ws_client.start()
        await self._admin.start()
        registry = self._ops_monitor.tasks
        if not self._digest.demo_mode:
            registry.start("scheduler", self._scheduler.run, controllable=True)
            if self._settings.get_voice_policy(self._config)["warmup_enabled"]:
                self._tts_warmup_task = asyncio.create_task(self._tts.warmup(force=False), name="tts-warmup")
            registry.start("daily-digest", self._digest.run, controllable=True)
            registry.start("llm-budget-maintenance", self._periodic_budget_maintenance)
            registry.start("backup-maintenance", self._periodic_backup_maintenance, controllable=True)
        registry.start("soma-tick", self._soma_tick)
        registry.start("outbox-cleanup", self._periodic_cleanup_loop, controllable=True)

    async def stop(self) -> None:
        first_error: Exception | None = None

        async def _stop_step(label: str, action: Any) -> None:
            nonlocal first_error
            try:
                res = action()
                if inspect.isawaitable(res):
                    await res
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.warning("Error during application stop (%s): %s", label, type(exc).__name__)
                if first_error is None:
                    first_error = exc

        try:
            await _stop_step("managed-tasks", self._ops_monitor.tasks.shutdown)
            await _stop_step("scheduler", self._scheduler.stop)
            if self._tts_warmup_task is not None:
                warmup_task, self._tts_warmup_task = self._tts_warmup_task, None
                warmup_task.cancel()
                await _stop_step("tts-warmup", lambda: warmup_task)
            await _stop_step("admin", self._admin.stop)
            if self._ws_client is not None:
                await _stop_step("onebot-ws", self._ws_client.stop)
            if self._demo_transport is not None:
                await _stop_step("demo-transport", self._demo_transport.stop)
            await _stop_step("worker", self._worker.stop)
            self.soma_engine.request_stop()
            import asyncio as _asyncio
            await _stop_step("soma", lambda: _asyncio.to_thread(self.soma_engine.stop))
            await _stop_step("llm-runtime", self._llm_runtime.close)
            if self._agy is not None:
                await _stop_step("agy", self._agy.close)
            await _stop_step("long-memory", self._long_memory.close)
            await _stop_step("llm", self._llm.close)
            await _stop_step("tts", self._tts.close)
        finally:
            await _stop_step("proactive-state", self._proactive_state.close)
            await _stop_step("scheduler-store", self._scheduler_store.close)
            await _stop_step("llm-ledger", self._llm_ledger.close)
            await _stop_step("image-gen", self._image_gen.close)
            if self._demo_dir is not None:
                try:
                    self._demo_dir.cleanup()
                except Exception as exc:
                    logger.warning("Error cleaning demo directory: %s", type(exc).__name__)
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error
