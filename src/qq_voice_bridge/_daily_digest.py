"""Scheduled and manual per-group reports. All network work runs in the worker."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING
from uuid import uuid4

from ._proactive import ProactiveRequest, allows_generation
from ._group_message import DIGEST_BUFFER_SIZE, _collect_group_summary_lines
from ._group_policy import GroupPolicy, is_group_id
from ._llm_budget import BudgetDeniedError, estimate_tokens
from .onebot_client import OneBotUncertainSendError
from ._llm_router import CallContext
from .models import CommandTask, SessionState

if TYPE_CHECKING:
    from .handlers import MessageHandler
    from .worker import BridgeWorker

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class DigestTask(CommandTask):
    group_id: str
    manual: bool
    policy: GroupPolicy
    reserved_day: str | None = None
    previous_day: str | None = None
    generated: bool = False

    @property
    def chat_key(self) -> str:
        # Attribute logs to the source group, never to a private recipient.
        return f"group:{self.group_id}"


class DailyDigest:
    def __init__(self, worker: BridgeWorker) -> None:
        self.worker = worker
        self.config = worker._config
        self.settings = worker._settings
        self.handler: MessageHandler | None = None
        self.demo_mode = False
        self._status: dict[tuple[str, str], dict[str, str]] = {}
        self._claiming: set[tuple[str, str]] = set()
        self._manual_next: dict[tuple[str, str], float] = {}
        self._rollback_tasks: set[asyncio.Task[None]] = set()

    def status(self, account: str | None) -> dict[str, dict[str, str]]:
        return {group: result.copy() for (owner, group), result in self._status.items()
                if owner == account and group in self.config.allowed_group_ids}

    def _record(self, task: DigestTask, status: str, reason: str) -> None:
        self._status[task.account_id, task.group_id] = {
            "date": task.argument, "status": status, "reason": reason,
        }
        if status == "queued":
            return
        if not task.manual and self.worker.proactive is not None and status in ("sent", "failed", "unknown"):
            self.worker.proactive.record_outcome(status)
        if self.worker._health_stats and status != "unknown":
            self.worker._health_stats.record({
                "sent": "digest_success", "skipped": "digest_skipped", "failed": "digest_failure",
            }[status])
        self.worker._record_log(
            task, mode="text", stage="digest", status="ok" if status == "sent" else status,
            start_ts=task.enqueued_monotonic, detail=reason,
        )

    def dropped(self, task: CommandTask) -> None:
        if isinstance(task, DigestTask):
            if task.reserved_day is not None:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    try:
                        self.settings.release_digest_day(
                            task.account_id, task.group_id, task.previous_day, expected=task.reserved_day
                        )
                    except OSError:
                        logger.warning("Daily digest reservation rollback failed.")
                else:
                    rb = loop.create_task(
                        self._release_digest_day(
                            task.account_id, task.group_id, task.previous_day, task.reserved_day
                        )
                    )
                    self._rollback_tasks.add(rb)
                    rb.add_done_callback(self._rollback_tasks.discard)
            self._record(task, "skipped", "任务被移出队列")

    async def drain_rollbacks(self) -> None:
        if self._rollback_tasks:
            await asyncio.gather(*tuple(self._rollback_tasks), return_exceptions=True)

    def _recipient(self, group: str, policy: GroupPolicy) -> str:
        if policy.digest_private_qq and policy.digest_private_qq not in self.config.allowed_private_qq:
            return ""
        if policy.digest_target == "group":
            return "" if policy.muted else group
        allowed = self.config.allowed_private_qq
        qq = policy.digest_private_qq or min(allowed, default="")
        return qq if is_group_id(qq) and qq in allowed else ""

    def delivery_target(self, group: str, policy: GroupPolicy) -> str:
        """Return the effective destination identifier (group / private:<qq>)."""
        if policy.digest_target == "group":
            return "group"
        recipient = self._recipient(group, policy)
        return f"private:{recipient}" if recipient else ""

    def valid(self, task: DigestTask) -> bool:
        # Recheck inside the delivery lock, including changes made during generation.
        policy = self.settings.resolve_group_policy(task.group_id, self.config)
        return (self._online(self.worker._transport.session_state) and task.group_id in self.config.allowed_group_ids
                and policy == task.policy and (task.manual or policy.digest_enabled)
                and self._recipient(task.group_id, policy) == task.target_id
                and self._proactive_allowed(task))

    def _proactive_allowed(self, task: DigestTask) -> bool:
        proactive = self.worker.proactive
        if proactive is None:
            return True
        return allows_generation(proactive.evaluate(self._request(task)))

    @staticmethod
    def _request(task: DigestTask, tokens: int = 0) -> ProactiveRequest:
        return ProactiveRequest(
            need_llm=not task.generated, estimated_tokens=tokens,
            kind="digest", account_id=task.account_id, group_id=task.group_id,
            user_id=task.target_id if task.chat_type == "private" else None,
        )

    def _online(self, session: SessionState) -> bool:
        return bool(
            not self.demo_mode and session.reason != "demo_mode" and session.connected
            and session.authorized and session.account_id and session.connection_id
        )

    async def run(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:
                logger.warning("Daily digest check failed.", exc_info=True)
            await asyncio.sleep(30)

    async def tick(self, now: datetime | None = None) -> None:
        now = now or datetime.now()
        session = self.worker._transport.session_state
        if not self._online(session):
            return
        for group in sorted(self.config.allowed_group_ids):
            policy = self.settings.resolve_group_policy(group, self.config)
            if not policy.digest_enabled:
                continue
            hour, minute = map(int, policy.digest_time.split(":"))
            due = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if due > now:
                due -= timedelta(days=1)
            if 0 <= (now - due).total_seconds() < 600:
                try:
                    await self.trigger(group, scheduled=due, checked_at=now)
                except OSError:
                    logger.warning("Daily digest reservation failed. Delivery skipped.")
                except Exception:
                    logger.warning(
                        "Daily digest trigger failed for group %s.", group, exc_info=True,
                    )

    async def trigger(
        self, group: str, *, scheduled: datetime | None = None, checked_at: datetime | None = None,
        expected_target: str | None = None,
    ) -> tuple[int, str]:
        session = self.worker._transport.session_state
        account = session.account_id
        if not is_group_id(group) or group not in self.config.allowed_group_ids:
            return 400, "请选择白名单中的有效群号。"
        if not self._online(session) or not account or not session.connection_id:
            return 409, "需要已授权的在线账号，演示模式不可发送。"
        manual = scheduled is None
        key = account, group
        now = time.monotonic()
        policy = self.settings.resolve_group_policy(group, self.config)
        recipient = self._recipient(group, policy)
        if expected_target is not None and self.delivery_target(group, policy) != expected_target:
            return 409, "该群日报投递目标已变更，请刷新后重新确认。"
        if (key in self._claiming or self._status.get(key, {}).get("status") == "queued"
                or manual and now < self._manual_next.get(key, 0)):
            return 429, "日报正在处理或距上次试发不足 30 秒。"

        checked_at = checked_at or datetime.now()
        day = (scheduled or checked_at).date().isoformat()
        task = DigestTask(
            request_id=uuid4().hex, account_id=account, connection_id=session.connection_id,
            chat_type=policy.digest_target, target_id=recipient, sender_id="", message_id="",
            command="digest", argument=day, enqueued_monotonic=now,
            group_id=group, manual=manual, policy=policy,
        )
        if not recipient:
            reason = "本群已静音" if policy.muted and policy.digest_target == "group" else "没有可用的白名单接收人"
            self._record(task, "skipped", reason)
            return 409, reason
        if not self._proactive_allowed(task):
            self._record(task, "skipped", "主动消息已暂停或目标已拒收")
            return 409, "主动消息已暂停或目标已拒收。"
        reserved_day: str | None = None
        previous_day: str | None = None
        if not manual:
            if not policy.digest_enabled:
                return 409, "定时日报已关闭。"
            previous_day = self.settings.digest_day(account, group)
            self._claiming.add(key)
            try:
                claimed = await asyncio.to_thread(
                    self.settings.claim_digest_day, account, group, day,
                    trigger_day=checked_at.date().isoformat(),
                )
            finally:
                self._claiming.discard(key)
            if not claimed:
                return 409, "今日已触发。"
            reserved_day = checked_at.date().isoformat()
            task = DigestTask(
                request_id=task.request_id, account_id=task.account_id, connection_id=task.connection_id,
                chat_type=task.chat_type, target_id=task.target_id, sender_id=task.sender_id,
                message_id=task.message_id, command=task.command, argument=task.argument,
                enqueued_monotonic=task.enqueued_monotonic,
                group_id=task.group_id, manual=task.manual, policy=task.policy,
                reserved_day=reserved_day, previous_day=previous_day,
            )
            if not self.worker._is_task_still_valid(task, self.settings.get_version(account))[0]:
                await self._release_digest_day(account, group, previous_day, reserved_day)
                self._record(task, "skipped", "会话或分群设置已变更")
                return 409, "会话或分群设置已变更"
        if not await self.worker.enqueue(task):
            if reserved_day is not None:
                await self._release_digest_day(account, group, previous_day, reserved_day)
            self._record(task, "skipped", "队列已满")
            return 429, "队列已满，请稍后再试。"
        if manual:
            self._manual_next[key] = now + 30
        self._record(task, "queued", "等待生成")
        return 200, "queued"

    async def _release_digest_day(
        self, account: str, group: str, previous: str | None, expected: str,
    ) -> None:
        """Return the reservation after a failed enqueue so the window can retry."""
        try:
            await asyncio.to_thread(
                self.settings.release_digest_day, account, group, previous, expected=expected,
            )
        except OSError:
            logger.warning("Daily digest reservation rollback failed.")

    async def process(self, task: DigestTask) -> None:
        try:
            status, reason = await self._generate(task)
        except asyncio.CancelledError:
            self._record(task, "skipped", "服务停止")
            raise
        except OneBotUncertainSendError:
            status, reason = "unknown", "投递结果未确认"
        except BudgetDeniedError as exc:
            status, reason = "skipped", f"budget_denied:{exc.dimension}.{exc.metric}"
        except TimeoutError:
            status, reason = "failed", "日报处理超时"
        except Exception:
            status, reason = "failed", "获取记录或生成日报失败"
        self._record(task, status, reason)

    async def _generate(self, task: DigestTask) -> tuple[str, str]:
        worker = self.worker
        version = self.settings.get_version(task.account_id)
        if not worker._is_task_still_valid(task, version)[0] or self.handler is None:
            return "skipped", "会话或分群设置已变更"
        async with asyncio.timeout(self.config.llm_timeout_sec):
            lines = await _collect_group_summary_lines(
                self.handler, task.group_id, task.account_id,
                count=max(DIGEST_BUFFER_SIZE, self.config.group_summary_buffer_size),
                window_sec=86400, digest_epoch=self.handler._wall_clock(),
            )
            count = len(lines)
            if count < task.policy.digest_min_msgs:
                return "skipped", f"有效消息 {count} 条，未达到 {task.policy.digest_min_msgs} 条"
            if not worker._is_task_still_valid(task, version)[0]:
                return "skipped", "会话或分群设置已变更"
            scope = f"{task.argument} · 近 24 小时 · {count} 条"
            # Keep adjacent context in small blocks across the whole available day.
            blocks, size = 50, 10
            if count > blocks * size:
                starts = [i * (count - size) // (blocks - 1) for i in range(blocks)]
                lines = [line for start in starts for line in lines[start:start + size]]
                scope += f"（抽取 {len(lines)} 条）"
            transcript = "\n".join(lines)
            request = self._request(task, estimate_tokens(transcript))
            if worker.proactive is not None and not allows_generation(worker.proactive.evaluate(request)):
                return "skipped", "主动消息策略或预算限制"
            if worker._llm_runtime is not None:
                context = await asyncio.to_thread(
                    worker._llm_context_for_task, task, task.policy.persona or self.settings.get_persona(),
                )
                ctx = CallContext(
                    account_id=task.account_id, chat_type="group", chat_target=task.group_id,
                    purpose="digest", scope_group_id=task.group_id, scope_user_id="",
                )
                generation = worker._llm_runtime.summarize_group_chat(
                    transcript, scope_label=scope, purpose="digest", call_ctx=ctx, context=context,
                )
            else:
                generation = worker._llm.summarize_group_chat(transcript, scope_label=scope)
            text = ""
            try:
                with worker._stage("llm"):
                    text = await generation
            except BudgetDeniedError:
                # The provider was never called.
                request = None
                raise
            finally:
                if worker.proactive is not None and request is not None:
                    worker.proactive.record_llm_usage(request, request.estimated_tokens + estimate_tokens(text))
        if not text.strip():
            return "failed", "日报内容为空"
        sent = await worker._deliver_text(
            replace(task, generated=True), f"【群聊日报｜群 {task.group_id} · {scope}】\n{text.strip()}",
            "text", version, task.enqueued_monotonic, stage="digest_send",
        )
        if not sent:
            return "failed", "投递取消或未确认"
        destination = "已私聊" if task.chat_type == "private" else "已发到本群"
        return "sent", f"{destination} · {count} 条"
