from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING

from .llm_client import LLMError
from .models import CommandTask, ReplyMode
from .onebot_client import OneBotSendError, OneBotUncertainSendError
from .settings import validate_agy_model
from .tts_client import SilentAudioError

if TYPE_CHECKING:
    from .worker import BridgeWorker

logger = logging.getLogger(__name__)
_CTRL_WS_RE = re.compile(r"[\x00-\x1f\x7f]+")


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
        if hasattr(worker._llm, "summarize_group_chat"):
            digest = await worker._llm.summarize_group_chat(  # type: ignore[attr-defined]
                transcript, scope_label=task.argument
            )
        else:
            digest = await worker._llm.generate_reply(transcript)
    except LLMError as exc:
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
            error_message,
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
                    "切换用法：/model gemini-4-hydrogen-medium 或 /model default"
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
