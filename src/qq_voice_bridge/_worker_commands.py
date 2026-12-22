from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING

from ._image_gen import MAX_IMAGE_GEN_PROMPT_CHARS, ImageGenRefundableError
from ._llm_budget import BUDGET_LIMIT_MESSAGE, BudgetDeniedError
from .llm_client import LLMError
from .models import CommandTask, ReplyMode
from .onebot_client import OneBotSendError, OneBotUncertainSendError
from .settings import validate_agy_model
from .tts_client import SilentAudioError

if TYPE_CHECKING:
    from .worker import BridgeWorker

logger = logging.getLogger(__name__)
_CTRL_WS_RE = re.compile(r"[\x00-\x1f\x7f]+")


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
    await worker.reset_agy_session(task.account_id, task.chat_key)
    if mode == "voice":
        try:
            if await worker._synthesize_and_deliver_voice(
                task, message, mode, mode_version, start_ts
            ):
                worker._record_reply(task)
            return
        except SilentAudioError:
            pass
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
        if worker._llm_runtime is not None:
            policy = worker._settings.resolve_group_policy(task.target_id, worker._config)
            context = worker._llm_context_for_task(task, policy.persona or worker._settings.get_persona())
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
