from __future__ import annotations

from typing import TYPE_CHECKING

from .llm_client import LLMError
from .models import CommandTask, ReplyMode
from .onebot_client import OneBotSendError, OneBotUncertainSendError
from .tts_client import SilentAudioError

if TYPE_CHECKING:
    from .worker import BridgeWorker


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
