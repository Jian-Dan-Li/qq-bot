from __future__ import annotations

import asyncio
import logging
import re
import sqlite3
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from ._proactive import detect_proactive_opt_out, detect_proactive_resubscribe
from ._scheduler import resolve_timezone
from ._tools import ToolCallContext, parse_reminder_command
from ._image_gen import MAX_IMAGE_GEN_PROMPT_CHARS, ImageGenRefundableError
from ._llm_budget import BUDGET_LIMIT_MESSAGE, BudgetDeniedError
from ._memory_intelligence import (
    analyze_utterance, classify_fact_relation, contains_sensitive_text, is_memory_command_form,
    memory_value, normalize_memory_text, parse_memory_command,
)
from .agy_client import _persona_hash
from .llm_client import LLMError
from .long_memory import FactRevisionConflictError, LongTermMemoryStore
from .models import CommandTask, ReplyMode
from .onebot_client import OneBotSendError, OneBotUncertainSendError
from .settings import validate_agy_model
from ._worker_delivery import VoiceSynthesisFailure

if TYPE_CHECKING:
    from .worker import BridgeWorker

logger = logging.getLogger(__name__)
_CTRL_WS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def reminder_intent(settings, text: str) -> dict | None:
    if "提醒" not in text:
        return None
    tz = settings.get_proactive_policy()["timezone"]
    return parse_reminder_command(text, now=datetime.now(timezone.utc), tz=tz)


async def handle_proactive_and_reminder_command(worker, task, mode, mode_version, start_ts) -> bool:
    if task.command not in {"chat", "ask"} or task.is_chime_in or task.is_quote_only or not task.sender_id:
        return False
    refusal, scene = detect_proactive_opt_out(task.argument)
    resume, restored = detect_proactive_resubscribe(task.argument)
    if worker.proactive is not None and (refusal or resume):
        saved = task.proactive_saved
        if refusal:
            if saved is None:
                saved = worker.proactive.opt_out_user(task.account_id, task.sender_id, scene, source="user")
            message = ("好的，已按你的要求停止这类主动消息。" if saved else
                       "退订保存失败，已暂时拦截主动消息，请稍后重试。")
        else:
            if saved is None:
                saved = worker.proactive.resubscribe_user(task.account_id, task.sender_id, restored)
            message = ("已恢复接收这类主动消息，仍受管理员设置和频率限制。" if saved else
                       "重新订阅保存失败，请稍后重试。")
        if not saved:
            worker._failure("sqlite", "service_error")
    else:
        intent = reminder_intent(worker._settings, task.argument)
        if intent is None:
            return False
        action = intent.pop("action")
        if action == "clarification_needed":
            message = intent["message"]
        elif worker.tool_registry is None:
            return False
        else:
            context = ToolCallContext(
                account_id=task.account_id, chat_type=task.chat_type, target_id=task.target_id,
                creator_id=task.sender_id, is_owner=task.sender_id in worker._config.allowed_private_qq,
                scoped_reminders=True,
            )
            intent.pop("next_run_at", None)
            result = await worker.tool_registry.call(f"reminder.{action}", intent, context=context)
            if not result.ok:
                message = "暂时无法完成这项提醒操作，请核对提醒时间或编号。"
            elif action == "list":
                if not result.data:
                    message = "你在当前会话还没有提醒。"
                else:
                    lines = [_describe_reminder(item) for item in result.data[:8]]
                    message = "你的提醒\n" + "\n".join(lines)
                    if len(result.data) > 8:
                        message += "\n这里只显示最近 8 条。"
            elif "clarification" in result.data:
                message = result.data["clarification"]
            else:
                label = {"create": "已设置", "update": "已修改", "pause": "已暂停",
                         "resume": "已恢复", "cancel": "已取消"}[action]
                message = f"{label}提醒。\n{_describe_reminder(result.data)}"
    await worker._deliver_text(task, message, mode, mode_version, start_ts, stage="reminder_command")
    return True


def _describe_reminder(task: dict) -> str:
    status = {"active": "", "paused": "（已暂停）", "completed": "（已结束）",
              "cancelled": "（已取消）"}[task["status"]]
    due = task["next_run_at"]
    time_label = (datetime.fromtimestamp(due, resolve_timezone(task["timezone"])).strftime(" %m-%d %H:%M")
                  if due is not None else "")
    return f'{task["content"][:80]}{status}{time_label} #{task["task_id"]}'


async def handle_memory_command(worker, task, mode, mode_version, start_ts) -> bool:
    if task.command not in {"chat", "ask"} or task.is_chime_in or task.is_quote_only or not task.sender_id:
        return False
    intent = parse_memory_command(task.argument)
    sensitive = contains_sensitive_text(task.argument) and is_memory_command_form(task.argument)
    if intent is None and not sensitive:
        return False
    if task.chat_type == "private":
        permitted = task.sender_id == task.target_id and task.sender_id in worker._config.allowed_private_qq
        persona = worker._settings.get_persona()
    else:
        policy = worker._settings.resolve_group_policy(task.target_id, worker._config)
        permitted = task.target_id in worker._config.allowed_group_ids and not policy.muted
        persona = policy.persona or worker._settings.get_persona()
    store = worker.long_memory
    if not permitted or store is None or not worker._is_long_memory_active(task):
        message = "当前会话未开放这项记忆操作。"
    elif sensitive:
        message = "这条内容可能包含隐私信息，就不替你保存啦。"
    else:
        try:
            message = await asyncio.to_thread(
                _apply_memory_intent,
                store, task, intent, _persona_hash(persona),
                invalidate=lambda fact, event_ids: _invalidate_fact_soma(worker, task, fact.chat_key or task.chat_key, event_ids),
            )
        except FactRevisionConflictError:
            message = "记忆刚有变化，请重新指定要操作的编号。"
        except (OSError, ValueError, sqlite3.Error):
            message = "暂时无法完成这项记忆操作。"
    if await worker._deliver_text(task, message, mode, mode_version, start_ts, stage="memory_command"):
        worker._record_reply(task)
    return True


def _fact_evidence_ids(store, account_id, fact):
    ids = []
    getter = getattr(store, "evidence_event_ids", None)
    if callable(getter):
        ids.extend(getter(account_id, fact.id))
    if fact.evidence_event_id:
        ids.append(fact.evidence_event_id)
    # Never substitute integer fact.id as a OneBot event id.
    return list(dict.fromkeys(value for value in ids if value))


def _invalidate_fact_soma(worker, task, chat_key, event_ids):
    """Invalidate all OneBot evidence event ids for a deleted/corrected fact.

    Never substitutes the integer fact.id and never widens to a scope clear.
    """
    return _invalidate_soma(
        worker, task, chat_key=chat_key, memory_ids=tuple(event_ids), scope_clear=False,
    )


def _invalidate_soma(worker, task, memory_id="", *, chat_key=None, memory_ids=(), scope_clear=None):
    """Invalidate Soma evidence for a memory mutation, including while Soma is off.

    Returns True only when the invalidation was applied. A queued/degraded
    invalidation is recorded explicitly instead of being treated as success.
    """
    engine = worker._soma_engine
    if engine is None:
        return True
    scope = task.chat_key if chat_key is None else chat_key
    clear = (not memory_id and not memory_ids) if scope_clear is None else scope_clear
    try:
        checker = getattr(engine, "invalidate_memory_events_status", None)
        if callable(checker):
            result = checker(
                task.account_id, chat_key=scope, memory_id=memory_id,
                memory_ids=memory_ids, scope_clear=clear,
            )
            if not result.get("ok"):
                logger.warning("Soma event invalidation queued or degraded (%s).", result.get("code", ""))
            return bool(result.get("ok"))
        engine.invalidate_memory_events(
            task.account_id, chat_key=scope, memory_id=memory_id,
            memory_ids=memory_ids, scope_clear=clear,
        )
        return True
    except Exception:
        logger.warning("Soma event invalidation unavailable.")
        return False


def _apply_memory_intent(store, task, intent, persona, *, invalidate=None):
    account, chat, speaker = task.account_id, task.chat_key, task.sender_id
    category = "member" if task.chat_type == "group" else "fact"
    generation = store.get_clear_generation(account, chat)
    assertion = analyze_utterance(intent.content, speaker_id=speaker, chat_type=chat)
    if intent.action == "remember":
        permanent = intent.permanent and (assertion is None or assertion.kind != "temporary_state")
        lifetime = {"expires_at": None} if permanent else {}
        fact = store.add_fact(
            account, chat, intent.content, source="manual", speaker_id=speaker, subject_id=speaker,
            persona_key=persona, category=category, kind=assertion.kind if assertion else "fact",
            slot=assertion.slot if assertion else "", polarity=assertion.polarity if assertion else 1,
            retention="permanent" if permanent else "normal",
            event_id=task.message_id or task.request_id, expected_generation=generation,
            source_type="command",
            **lifetime,
        )
        if fact and fact.status == "conflict":
            return "这条和已有记忆有冲突，暂时不会在聊天里引用。"
        return "记住啦。" if fact else "这条内容没有保存，请试试说明具体要记住什么。"

    target = intent.target_query
    explicit = re.fullmatch(r"#?(\d{1,18})", target)
    fact_id = int(explicit[1]) if explicit else None
    replacement = intent.content
    if intent.action == "correct" and (by_id := re.fullmatch(r"#(\d{1,18})\s*(?:改成|为|[:：])\s*(.+)", replacement)):
        fact_id = int(by_id[1])
        replacement = by_id[2]
        assertion = analyze_utterance(replacement, speaker_id=speaker, chat_type=chat)
    slot = intent.slot or (assertion.slot if intent.action == "correct" and assertion else "")
    filters = dict(chat_key=chat, subject_id=speaker, fact_id=fact_id)
    if fact_id is None and intent.action == "forget":
        named_slot = parse_memory_command(f"把我的{target}改成占位")
        if named_slot is not None:
            slot = named_slot.slot
        else:
            filters["search"] = target
    if fact_id is None and intent.action == "correct" and not slot:
        return "请用明确的称呼、偏好或记忆编号指定要更正的条目。"

    candidates = []
    related = []
    cursor = None
    while True:
        page = store.query_facts(account, cursor=cursor, **filters)
        for fact in page["items"]:
            if fact.persona_key not in ("", persona) or fact.status not in {"active", "conflict"}:
                continue
            if fact_id is None and slot and fact.slot != slot:
                if {fact.slot, slot} != {"food_like", "food_dislike"}:
                    continue
            if assertion and fact_id is None and slot in {"food_like", "food_dislike", "hobby"}:
                if classify_fact_relation(fact, assertion) != "distinct":
                    related.append(fact)
            candidates.append(fact)
        cursor = page["next_cursor"]
        if cursor is None or (len(candidates) >= 4 and not assertion):
            break
    if related:
        candidates = related
    if not candidates:
        return "没有找到你在这个会话里可以操作的对应记忆。"
    if len(candidates) != 1:
        labels = [f"#{fact.id} {LongTermMemoryStore._sanitize_memory_line(fact.content, max_len=24)}" for fact in candidates[:4]]
        return "找到多条可能的记忆，请用编号指定其中一条：" + "；".join(labels)
    fact = candidates[0]
    if intent.action == "forget":
        if fact_id is None and not slot and normalize_memory_text(target) not in {
            normalize_memory_text(fact.content), memory_value(fact.content, fact.slot),
        }:
            return f"找到一条可能的记忆，请用「忘记 #{fact.id}」确认。"
        event_ids = _fact_evidence_ids(store, account, fact)
        removed = store.delete_fact(account, fact.id, expected_revision=fact.revision)
        if removed and invalidate:
            invalidate(fact, event_ids)
        return "已经忘掉这条记忆啦。" if removed else "这条记忆已找不到了。"
    if assertion and assertion.kind == "temporary_state" and fact.kind != "temporary_state":
        return "这次描述的是临时状态，原来的长期记忆保留。"
    if (fact.pinned or fact.source == "manual") and re.match(r"^其实我(?:不再|不是)", task.argument.strip()):
        return f"这条记忆已固定或手动确认，请用「更正 #{fact.id} 改成…」确认。"
    if intent.slot:
        replacement = f"把我的{target}改成{replacement}"
    normalized = normalize_memory_text(replacement)
    event_ids = _fact_evidence_ids(store, account, fact)
    result = store.add_fact(
        account, chat, normalized, source="manual", speaker_id=speaker, subject_id=speaker,
        persona_key=fact.persona_key, category=fact.category, kind=assertion.kind if assertion else fact.kind,
        slot=slot or fact.slot, polarity=assertion.polarity if assertion else 1,
        retention=fact.retention, pinned=fact.pinned, expires_at=fact.expires_at,
        event_id=task.message_id or task.request_id, expected_generation=generation,
        is_correction=True, replaces_fact=(fact.id, fact.revision), source_type="command",
    )
    if result and invalidate:
        invalidate(fact, event_ids)
    return "已经更正这条记忆啦。" if result else "没有保存这次更正，请检查所填内容。"


async def handle_draw(
    worker: BridgeWorker,
    task: CommandTask,
    mode: ReplyMode,
    mode_version: int,
    start_ts: float,
) -> None:
    async def notice(text: str) -> None:
        await worker._deliver_text(task, text, mode, mode_version, start_ts, stage="draw_notice")

    config = worker._config
    owner = task.sender_id in config.allowed_private_qq

    def permitted(scope: str) -> bool:
        if task.chat_type != "group":
            return owner
        policy = worker._settings.resolve_group_policy(task.target_id, config)
        return not policy.muted and (owner or (scope == "group_opt_in" and policy.image_gen_enabled))

    media = worker._settings.get_media_tools(config)
    if not media["image_gen_enabled"]:
        return await notice("生图功能尚未开启。")
    if not permitted(media["image_gen_scope"]):
        return await notice("本群暂未向普通群友开放生图。")
    prompt = task.argument.strip()
    if not prompt:
        return await notice("用法：/draw 小猫 或 /画图 小猫")
    if len(prompt) > MAX_IMAGE_GEN_PROMPT_CHARS:
        return await notice(f"请将生图提示词缩短至 {MAX_IMAGE_GEN_PROMPT_CHARS} 字以内。")
    client = worker._image_gen
    if not media["image_gen_configured"] or client is None:
        return await notice("生图服务尚未配置完整，请联系管理员。")
    if worker._discarded_draws:
        return await notice("上一次生图正在结束，请稍后再试。")
    lease, reason = worker._image_gen_quota.acquire(
        chat_type=task.chat_type, target_id=task.target_id, sender_id=task.sender_id,
        is_owner=owner, global_daily_limit=media["image_gen_global_daily_limit"],
        group_daily_limit=media["image_gen_group_daily_limit"],
        user_cooldown_sec=media["image_gen_user_cooldown_sec"],
    )
    if lease is None:
        return await notice(reason)

    image_path = None
    keep_quota = True
    deferred_release = False
    succeeded = False
    cleanup_image = True
    stage = "draw"
    try:
        # Cancellation cannot stop a disk write already running in asyncio.to_thread.
        # Keep its result available for cleanup even if the caller stops waiting.
        generation = asyncio.create_task(client.generate_to_file(prompt))
        try:
            with worker._stage("media"):
                image_path = await asyncio.shield(generation)
        except asyncio.CancelledError:
            def discard_result(completed: asyncio.Task) -> None:
                worker._discarded_draws.discard(completed)
                error = None if completed.cancelled() else completed.exception()
                worker._image_gen_quota.release(
                    lease, success=not isinstance(error, ImageGenRefundableError),
                )
                if not completed.cancelled() and error is None:
                    client.cleanup_file(completed.result())

            deferred_release = True
            worker._discarded_draws.add(generation)
            generation.add_done_callback(discard_result)
            raise
        stage = "send_image"
        async with worker._delivery_window():
            valid, reason = worker._is_task_still_valid(task, mode_version)
            current = worker._settings.get_media_tools(config)
            if not valid or not current["image_gen_enabled"] or not permitted(current["image_gen_scope"]):
                worker._record_log(task, mode=mode, stage=stage, status="cancelled",
                                   start_ts=start_ts, detail=reason or "生图权限已变更")
                return
            try:
                manager = (getattr(client, "temp_manager", None) or getattr(client, "_temp_manager", None)
                           or getattr(worker, "temp_manager", None) or getattr(worker, "_temp_media", None)
                           or worker._temp_manager())
                lease_image = getattr(manager, "lease", None)
                with (lease_image(image_path) if lease_image else nullcontext()), worker._stage("send"):
                    receipt = await worker._transport.send_image(
                        task.chat_type, task.target_id, image_path, as_sticker=False
                    )
            except OneBotUncertainSendError:
                # QQ may still be reading file://; keep the file for TTL cleanup.
                cleanup_image = False
                raise
            except asyncio.CancelledError:
                cleanup_image = False
                raise
            succeeded = True
            worker._notify_sent_receipt(task, receipt)
    except ImageGenRefundableError:
        keep_quota = stage != "draw"
        worker._record_log(task, mode=mode, stage=stage, status="failed", start_ts=start_ts)
    except Exception:
        # Never forward upstream exception messages, URLs or local paths.
        worker._record_log(task, mode=mode, stage=stage, status="failed", start_ts=start_ts)
    finally:
        if not deferred_release:
            worker._image_gen_quota.release(lease, success=keep_quota)
        if image_path is not None and cleanup_image:
            client.cleanup_file(image_path)

    if succeeded:
        worker._record_log(task, mode=mode, stage=stage, status="ok", start_ts=start_ts)
        worker._record_reply(task)
    else:
        await notice("生图失败，请稍后再试。" if image_path is None else "图片发送未确认，请稍后再试。")


async def handle_clear(
    worker: BridgeWorker,
    task: CommandTask,
    mode: ReplyMode,
    mode_version: int,
    start_ts: float,
    *,
    message: str,
) -> None:
    cleared = worker._memory.clear_chat(task.account_id, task.chat_key)
    await asyncio.to_thread(_invalidate_soma, worker, task, "", scope_clear=True)
    await worker.reset_agy_session(task.account_id, task.chat_key)
    if mode == "voice":
        try:
            if await worker._synthesize_and_deliver_voice(
                task, message, mode, mode_version, start_ts
            ):
                worker._record_reply(task)
            return
        except VoiceSynthesisFailure:
            if not worker._settings.get_voice_policy(worker._config)["fallback_to_text"]:
                return
    await worker._deliver_text(
        task,
        message,
        mode,
        mode_version,
        start_ts,
        stage="clear_memory",
        extra_detail=f"cleared={cleared}",
    )


async def handle_poke(
    worker: BridgeWorker,
    task: CommandTask,
    mode: ReplyMode,
    mode_version: int,
    start_ts: float,
) -> None:
    extra = "poke_back" if task.poke_back else "text_only"
    text_ok = await worker._deliver_text(
        task,
        task.argument,
        mode,
        mode_version,
        start_ts,
        stage="send_text",
        extra_detail=extra,
    )
    if text_ok and task.poke_back and hasattr(worker._transport, "send_poke"):
        async with worker._delivery_lock:
            valid, reason = worker._is_task_still_valid(task, mode_version)
            if not valid:
                worker._record_log(
                    task,
                    mode=mode,
                    stage="poke_back",
                    status="cancelled",
                    start_ts=start_ts,
                    detail=reason,
                )
                return
            try:
                with worker._stage("send"):
                    await worker._transport.send_poke(  # type: ignore[attr-defined]
                        task.chat_type, task.target_id, task.sender_id
                    )
                status, detail = "ok", f"target={task.sender_id}"
            except OneBotUncertainSendError as exc:
                status, detail = "send_uncertain", str(exc)
            except OneBotSendError as exc:
                status, detail = "failed", str(exc)
            worker._record_log(
                task,
                mode=mode,
                stage="poke_back",
                status=status,
                start_ts=start_ts,
                detail=detail,
            )
    if text_ok:
        await worker._maybe_deliver_sticker(
            task,
            ("tsundere", "angry"),
            mode,
            mode_version,
            start_ts,
        )


async def handle_summary(
    worker: BridgeWorker,
    task: CommandTask,
    mode: ReplyMode,
    mode_version: int,
    start_ts: float,
    *,
    empty_message: str,
    error_message: str,
) -> None:
    if not task.ambient_context:
        await worker._deliver_text(
            task,
            empty_message,
            mode,
            mode_version,
            start_ts,
            stage="summary_empty",
        )
        return
    transcript = "\n".join(task.ambient_context)
    try:
        with worker._stage("llm"):
            if worker._llm_runtime is not None:
                policy = worker._settings.resolve_group_policy(task.target_id, worker._config)
                context = await asyncio.to_thread(
                    worker._llm_context_for_task, task, policy.persona or worker._settings.get_persona(),
                )
                digest = await worker._llm_runtime.summarize_group_chat(
                    transcript, scope_label=task.argument,
                    call_ctx=worker._llm_call_context(task, "summary"), context=context,
                )
            elif hasattr(worker._llm, "summarize_group_chat"):
                digest = await worker._llm.summarize_group_chat(  # type: ignore[attr-defined]
                    transcript, scope_label=task.argument
                )
            else:
                digest = await worker._llm.generate_reply(transcript)
    except (LLMError, BudgetDeniedError) as exc:
        worker._record_log(
            task,
            mode=mode,
            stage="summary_llm",
            status="failed",
            start_ts=start_ts,
            detail=str(exc),
        )
        await worker._deliver_text(
            task,
            BUDGET_LIMIT_MESSAGE if isinstance(exc, BudgetDeniedError) else error_message,
            mode,
            mode_version,
            start_ts,
            stage="summary_fallback",
        )
        return
    header = f"【群聊省流｜{task.argument}】" if task.argument else "【群聊省流】"
    await worker._deliver_text(
        task,
        f"{header}\n{digest}",
        mode,
        mode_version,
        start_ts,
        stage="send_text",
        extra_detail=f"msgs={len(task.ambient_context)}",
    )


async def handle_repeat(
    worker: BridgeWorker,
    task: CommandTask,
    mode: ReplyMode,
    mode_version: int,
    start_ts: float,
) -> None:
    await worker._deliver_text(
        task,
        task.argument,
        mode,
        mode_version,
        start_ts,
        stage="send_text",
        extra_detail="repeat+1",
    )


async def handle_owner_command(
    worker: BridgeWorker,
    task: CommandTask,
    mode: ReplyMode,
    mode_version: int,
    start_ts: float,
) -> None:
    """Handle zero-cost owner quick commands (/role, /silent, /active, /status, /model)."""
    if task.sender_id not in worker._config.allowed_private_qq:
        return

    cmd = task.command
    arg = task.argument.strip()
    safe_arg_preview = _CTRL_WS_RE.sub(" ", arg).strip()[:32]
    reply = ""

    try:
        if cmd == "silent":
            if task.chat_type != "group":
                reply = "/silent 仅用于群聊。"
            else:
                await asyncio.to_thread(
                    worker._settings.patch_group_policy,
                    task.target_id,
                    {"muted": True},
                    allowed_private_qq=worker._config.allowed_private_qq,
                )
                reply = "已开启本群静默模式（发 /active 可恢复）。"
        elif cmd == "active":
            if task.chat_type != "group":
                reply = "/active 仅用于群聊。"
            else:
                await asyncio.to_thread(
                    worker._settings.patch_group_policy,
                    task.target_id,
                    {"muted": False},
                    allowed_private_qq=worker._config.allowed_private_qq,
                )
                reply = "已恢复本群活跃模式。"
        elif cmd == "role":
            presets = worker._settings.get_persona_presets()
            if not arg or arg.lower() == "list":
                names = list(presets.keys())
                if not names:
                    reply = "当前暂无已保存的人设预设，可在管理台保存后使用 /role 预设名 切换。"
                else:
                    scope_hint = ""
                    if task.chat_type == "group":
                        gp = worker._settings.get_group_policies().get(task.target_id, {})
                        if gp.get("persona_preset"):
                            scope_hint = f"\n当前群人设：{gp['persona_preset']}"
                        elif gp.get("persona"):
                            scope_hint = "\n当前群人设：自定义专属人设"
                        else:
                            scope_hint = "\n当前群人设：跟随全局"
                    reply = f"可用人设预设：{' / '.join(names)}{scope_hint}\n用法：/role 预设名 或 /role off"
            elif arg.lower() in {"off", "default"} or arg == "默认":
                if task.chat_type == "group":
                    await asyncio.to_thread(
                        worker._settings.patch_group_policy,
                        task.target_id,
                        {},
                        unset=("persona", "persona_preset"),
                        allowed_private_qq=worker._config.allowed_private_qq,
                    )
                    reply = "已恢复本群跟随全局人设。"
                else:
                    await asyncio.to_thread(worker._settings.set_persona, worker._config.bot_persona)
                    reply = "已恢复默认全局人设。"
            elif arg not in presets:
                avail = " / ".join(presets.keys()) if presets else "（暂无预设）"
                reply = f"未找到人设预设「{safe_arg_preview}」。可用：{avail}"
            else:
                if task.chat_type == "group":
                    await asyncio.to_thread(
                        worker._settings.patch_group_policy,
                        task.target_id,
                        {"persona_preset": arg},
                        unset=("persona",),
                        allowed_private_qq=worker._config.allowed_private_qq,
                    )
                    reply = f"已为本群切换人设：{arg}"
                else:
                    await asyncio.to_thread(worker._settings.apply_persona_preset, arg)
                    reply = f"已切换全局人设：{arg}"
        elif cmd == "model":
            if not worker._config.agy_enabled:
                reply = f"当前未启用 Antigravity (AGY)，云端模型：{worker._config.llm_model}"
            elif not arg:
                active = worker.active_agy_model()
                override = worker._settings.get_agy_model_override()
                circuit = worker.agy_circuit_status()
                c_text = f"熔断退避中（剩 {circuit['remaining_sec']}s）" if circuit.get("open") else "正常"
                src = "热覆盖" if override else "默认配置"
                reply = (
                    f"当前 AGY 模型：{active}（{src}）\n"
                    f"熔断状态：{c_text}\n"
                    "切换用法：/model gemini-helium-low 或 /model default"
                )
            elif arg.lower() in {"default", "reset"} or arg == "默认":
                await asyncio.to_thread(worker._settings.set_agy_model, "")
                worker.reset_agy_circuit()
                reply = f"已恢复默认 AGY 模型：{worker._config.agy_model}"
            else:
                cleaned = validate_agy_model(arg)
                await asyncio.to_thread(worker._settings.set_agy_model, cleaned)
                worker.reset_agy_circuit()
                reply = f"已热切换 AGY 模型：{cleaned}（下轮对话生效）。"
        elif cmd == "status":
            mode_labels = {
                "text": "仅文字",
                "text_mostly": "文字为主",
                "both": "文字+语音",
                "voice": "仅语音",
            }
            lines = [
                f"模式：{mode_labels.get(mode, mode)}",
                f"云端模型：{worker._config.llm_model}",
            ]
            if worker._config.agy_enabled:
                active_agy = worker.active_agy_model()
                circuit = worker.agy_circuit_status()
                c_state = (
                    f"熔断退避中({circuit['remaining_sec']}s)"
                    if circuit.get("open")
                    else "正常"
                )
                lines.append(f"AGY：{active_agy}（{c_state}）")
            lines.append(f"队列：{worker.pending_count}/{worker._config.max_pending_queue}")
            if task.chat_type == "group":
                gp = worker._settings.resolve_group_policy(task.target_id, worker._config)
                raw_gp = worker._settings.get_group_policies().get(task.target_id, {})
                role_label = (
                    raw_gp["persona_preset"]
                    if raw_gp.get("persona_preset")
                    else ("专属人设" if raw_gp.get("persona") else "跟随全局")
                )
                lines.append(f"本群：{'静默' if gp.muted else '活跃'} · 人设：{role_label}")
            reply = "\n".join(lines)
    except ValueError as exc:
        reply = str(exc)
    except OSError:
        logger.warning("Owner command /%s failed due to unreadable/unwritable settings file.", cmd)
        reply = "配置文件暂时不可写，请稍后重试或检查管理台状态。"

    if reply:
        await worker._deliver_text(
            task,
            reply,
            mode,
            mode_version,
            start_ts,
            stage="owner_command",
            extra_detail=f"cmd=/{cmd}",
        )
