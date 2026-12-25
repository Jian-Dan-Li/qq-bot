from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from ._llm_prompts import split_natural_bubbles
from .models import CommandTask, ReplyMode
from .onebot_client import OneBotSendError, OneBotUncertainSendError
from .tts_client import GPTSoVITSClient, TTSError, remaining_generation_time

TEXT_BUSY_MESSAGE = "等一下哦，上一条还没回完，稍后再发我～"
BUSY_NOTICE_COOLDOWN_SEC = 10.0
MAX_BUSY_NOTICES = 4


class DeliveryTimeout(TimeoutError):
    """A OneBot delivery exceeded its action timeout."""


class VoiceSynthesisFailure(RuntimeError):
    """The reply can fall back to text because no voice delivery was attempted."""


def _mode_sends_text(mode: ReplyMode) -> bool:
    return mode in {"text", "both", "text_mostly"}


class WorkerDelivery:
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
            if (task.chat_type == "group"
                    and self._settings.resolve_group_policy(task.target_id, self._config).muted):
                return
            if not self._trigger_allowed(task):
                return
            if not _mode_sends_text(self._settings.get_mode(task.account_id)):
                return
            try:
                self._busy_notice_last_sent[(task.account_id, task.chat_key)] = self._delivery_clock()
                with self._stage("send"):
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

    def _should_attach_voice(self, mode: ReplyMode, task: CommandTask) -> tuple[bool, str]:
        if task.command == "say" and self._settings.get_voice_policy(self._config)["smart_strategy_enabled"]:
            return True, "say_forced_voice"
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

    def _soma_outcome(self, kind: str, outcome: str | None, *,
                      tts_failure: bool = False, cancelled: bool = False) -> None:
        context = getattr(self, "_observation", None)
        obs = context.get() if context is not None else None
        turn = getattr(obs, "soma", None) if obs is not None else None
        if turn is None:
            return
        if tts_failure:
            turn.fallback = True
        if cancelled:
            turn.cancelled_midway = True
        if outcome is not None:
            turn.note(kind, outcome)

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
        valid, reason = await self._delivery_valid(task, mode_version)
        if not valid:
            self._soma_outcome("core", None, cancelled=True)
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
            policy = self._settings.get_voice_policy(self._config)
            with self._stage("tts"):
                async with asyncio.timeout(remaining_generation_time(policy["timeout_sec"])):
                    wav_path = await self._tts.synthesize(reply_text, **tts_kwargs)  # type: ignore[arg-type]
        except Exception as exc:
            # Providers may include the upstream body, credentials or local paths in errors.
            reason = exc.reason if isinstance(exc, TTSError) else None
            timed_out = isinstance(exc, TimeoutError) or reason == "timeout"
            detail = "TTS synthesis timed out" if timed_out else {
                "silent_audio": "TTS silent after retry",
                "circuit_open": "TTS circuit open",
                "queue_full": "TTS queue full",
                "invalid_wav": "TTS invalid WAV",
                "connection": "TTS connection failed",
                "http_error": "TTS HTTP request failed",
                "empty_text": "TTS input empty",
            }.get(reason, "TTS synthesis failed")
            self._soma_outcome("core", None, tts_failure=True)
            if self._health_stats:
                self._health_stats.record("tts_failure", detail)
            self._record_log(
                task,
                mode=mode,
                stage="tts",
                status="timeout" if timed_out else "failed",
                start_ts=start_ts,
                detail=detail,
            )
            if reason is not None or (
                isinstance(self._tts, GPTSoVITSClient) and (timed_out or isinstance(exc, TTSError))
            ):
                raise VoiceSynthesisFailure(reason or ("timeout" if timed_out else "synthesis_failed")) from None
            return False

        if self._health_stats:
            self._health_stats.record("tts_success")
        return await self._deliver_voice(
            task, wav_path, mode, mode_version, start_ts, extra_detail=extra_detail
        )

    def _notify_sent_receipt(
        self, task: CommandTask, receipt: dict[str, object] | None, text: str = "",
        *, kind: str = "core",
    ) -> None:
        first_chime = task.is_chime_in and task.request_id not in self._recorded_chimes
        if first_chime:
            self._recorded_chimes.append(task.request_id)
            if self.proactive is not None:
                self.proactive.record_proactive_sent(self._chime_request(task))
        if task.chat_type == "group" and self._group_tracker is not None:
            self._group_tracker.record_bot_reply(
                task.target_id, text, self._delivery_clock(), is_chime_in=first_chime,
                target_sender_id=task.sender_id, bot_id=task.account_id,
            )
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
            self._failure("onebot", "timeout")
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
                valid, reason = await self._delivery_valid(task, mode_version)
                if not valid:
                    self._soma_outcome("core", None, cancelled=True)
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
                with self._stage("send"):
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
            self._soma_outcome("core", "failed" if isinstance(exc, OneBotSendError) else "uncertain")
            self._record_log(
                task,
                mode=mode,
                stage=stage,
                status="failed" if isinstance(exc, OneBotSendError) else "send_uncertain",
                start_ts=start_ts,
                detail="日报投递失败" if task.command == "digest" else str(exc),
            )
            if task.command == "digest" and not isinstance(exc, OneBotSendError):
                raise OneBotUncertainSendError("Digest receipt uncertain") from exc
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

    async def _deliver_text_bubbles(
        self,
        task: CommandTask,
        text: str,
        mode: ReplyMode,
        mode_version: int,
        start_ts: float,
        *,
        stage: str,
        extra_detail: str = "",
        allow_split: bool = False,
        preserve_structure: bool = False,
    ) -> bool:
        ok, _ = await self._deliver_text_bubbles_with_text(
            task,
            text,
            mode,
            mode_version,
            start_ts,
            stage=stage,
            extra_detail=extra_detail,
            allow_split=allow_split,
            preserve_structure=preserve_structure,
        )
        return ok

    async def _deliver_text_bubbles_with_text(
        self,
        task: CommandTask,
        text: str,
        mode: ReplyMode,
        mode_version: int,
        start_ts: float,
        *,
        stage: str,
        extra_detail: str = "",
        allow_split: bool = False,
        preserve_structure: bool = False,
    ) -> tuple[bool, str]:
        dialogue_policy = (
            self._settings.get_dialogue_policy()
            if hasattr(self._settings, "get_dialogue_policy")
            else {"mode": "natural", "multi_bubble_preference": "auto"}
        )
        bubble_pref = (
            str(dialogue_policy.get("multi_bubble_preference", "auto"))
            if dialogue_policy.get("mode", "natural") != "raw"
            else "auto"
        )
        if (
            not allow_split
            or stage != "send_text"
            or task.command not in {"chat", "ask"}
            or not self._settings.get_multi_bubble_enabled()
            or bubble_pref == "single"
            or preserve_structure
        ):
            ok = await self._deliver_text(
                task,
                text,
                mode,
                mode_version,
                start_ts,
                stage=stage,
                extra_detail=extra_detail,
            )
            return ok, (text if ok else "")

        bubbles = split_natural_bubbles(
            text,
            max_parts=self._config.multi_bubble_max_parts,
            preference=bubble_pref,
            preserve_structure=preserve_structure,
        )
        if len(bubbles) <= 1:
            ok = await self._deliver_text(
                task,
                text,
                mode,
                mode_version,
                start_ts,
                stage=stage,
                extra_detail=extra_detail,
            )
            return ok, (text if ok else "")

        at_user_id: str | None = None
        if (
            task.chat_type == "group"
            and not task.is_chime_in
            and self._crowd_checker is not None
            and self._crowd_checker(task.target_id, task.sender_id, task.enqueued_monotonic)
        ):
            at_user_id = task.sender_id

        sent_bubbles: list[str] = []
        total_chars = 0
        delay_sec = min(2.0, max(0.0, float(self._config.multi_bubble_delay_sec)))
        for idx, bubble in enumerate(bubbles):
            if idx > 0 and delay_sec > 0.0:
                await asyncio.sleep(delay_sec)
            sending = False
            try:
                async with self._delivery_window():
                    valid, reason = await self._delivery_valid(
                        task, mode_version, continuing_chime=idx > 0 and task.is_chime_in,
                    )
                    if not valid:
                        self._soma_outcome("core", None, cancelled=True)
                        self._record_log(
                            task,
                            mode=mode,
                            stage="pre_send_check",
                            status="cancelled",
                            start_ts=start_ts,
                            detail=f"{reason}; sent_bubbles={len(sent_bubbles)}/{len(bubbles)}",
                        )
                        break
                    sending = True
                    with self._stage("send"):
                        if idx == 0 and at_user_id is not None:
                            receipt = await self._transport.send_text(
                                task.chat_type, task.target_id, bubble, at_user_id=at_user_id
                            )
                        else:
                            receipt = await self._transport.send_text(
                                task.chat_type, task.target_id, bubble
                            )
                    self._notify_sent_receipt(task, receipt, bubble)
                    sent_bubbles.append(bubble)
                    total_chars += len(bubble)
            except (OneBotUncertainSendError, OneBotSendError, DeliveryTimeout) as exc:
                if isinstance(exc, DeliveryTimeout) and not sending:
                    if sent_bubbles:
                        self._record_reply(task)
                    raise
                self._soma_outcome("core", "failed" if isinstance(exc, OneBotSendError) else "uncertain")
                self._record_log(
                    task,
                    mode=mode,
                    stage=stage,
                    status="failed" if isinstance(exc, OneBotSendError) else "send_uncertain",
                    start_ts=start_ts,
                    detail=f"bubble={idx + 1}/{len(bubbles)} {exc}",
                )
                break

        if not sent_bubbles:
            return False, ""
        self._record_reply(task)
        at_note = ",@sender" if at_user_id else ""
        bubble_note = f",bubbles={len(sent_bubbles)}/{len(bubbles)}"
        detail = f"chars={total_chars}{bubble_note}{at_note}" + (f" ({extra_detail})" if extra_detail else "")
        self._record_log(
            task,
            mode=mode,
            stage=stage,
            status="ok",
            start_ts=start_ts,
            detail=detail,
        )
        return True, " ".join(sent_bubbles)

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
            if last is not None and (self._delivery_clock() - last) < cd:
                return False
        return True

    async def _maybe_deliver_sticker(
        self,
        task: CommandTask,
        categories: tuple[str, ...],
        mode: ReplyMode,
        mode_version: int,
        start_ts: float,
        *,
        force_prob: bool = False,
    ) -> bool:
        if not self._can_send_sticker_now(task):
            return False
        dialogue_policy = (
            self._settings.get_dialogue_policy()
            if hasattr(self._settings, "get_dialogue_policy")
            else {"sticker_frequency": "normal"}
        )
        freq = str(dialogue_policy.get("sticker_frequency", "normal"))
        if freq == "off" and not force_prob:
            return False
        if not force_prob:
            scale = {"low": 0.5, "normal": 1.0, "high": 1.5}.get(freq, 1.0)
            prob = min(1.0, max(0.0, self._settings.get_sticker_prob() * scale))
            if prob <= 0.0 or self._random() >= prob:
                return False
        assert self._stickers is not None
        scope = (task.account_id, task.chat_key)
        last_cat_map = getattr(self, "_sticker_last_category", None)
        last_cat = last_cat_map.get(scope, "") if isinstance(last_cat_map, dict) else ""
        effective_categories = tuple(categories)
        if last_cat and len(effective_categories) > 1:
            non_repeat = tuple(c for c in effective_categories if c.lower() != last_cat.lower())
            if non_repeat:
                effective_categories = non_repeat
        with self._stage("media"):
            picked = self._stickers.pick_from_any(
                effective_categories, task.chat_key, random_fn=self._random
            )
        if picked is None:
            return False
        chosen_cat, image_path = picked

        async with self._delivery_window():
            valid, reason = await self._delivery_valid(task, mode_version)
            if not valid:
                return False
            try:
                with self._stage("send"):
                    receipt = await self._transport.send_image(  # type: ignore[attr-defined]
                        task.chat_type, task.target_id, image_path, as_sticker=True
                    )
                self._notify_sent_receipt(task, receipt, kind="sticker")
            except (OneBotSendError, OneBotUncertainSendError) as exc:
                self._soma_outcome("sticker", "failed" if isinstance(exc, OneBotSendError) else "uncertain")
                self._record_log(
                    task,
                    mode=mode,
                    stage="send_sticker",
                    status="failed",
                    start_ts=start_ts,
                    detail=f"cat={chosen_cat} err={exc}",
                )
                return False

        self._soma_outcome("sticker", "ok")
        cd_key, _ = self._sticker_cooldown_key_and_sec(task)
        self._sticker_last_sent[cd_key] = self._delivery_clock()
        if len(self._sticker_last_sent) > 512:
            self._sticker_last_sent.pop(next(iter(self._sticker_last_sent)), None)
        if isinstance(last_cat_map, dict):
            last_cat_map[scope] = chosen_cat
            if hasattr(last_cat_map, "move_to_end"):
                last_cat_map.move_to_end(scope)
            while len(last_cat_map) > 512:
                last_cat_map.pop(next(iter(last_cat_map)), None)
        runtime = getattr(self, "_llm_runtime", None)
        if runtime is not None and hasattr(runtime, "dialogue_engine"):
            runtime.dialogue_engine.record_reply(
                task.account_id,
                task.chat_key,
                "",
                sticker_category=chosen_cat,
            )
        self._record_log(
            task,
            mode=mode,
            stage="send_sticker",
            status="ok",
            start_ts=start_ts,
            detail=f"cat={chosen_cat} file={image_path.name}",
        )
        return True

    def _temp_manager(self):
        for owner in (self._tts, self):
            for attr in ("temp_manager", "_temp_manager", "_temp_media"):
                manager = getattr(owner, attr, None)
                if manager is not None and callable(getattr(manager, "acquire", None)) and callable(
                    getattr(manager, "release", None)
                ):
                    return manager
        return None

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
        manager = self._temp_manager()
        leased = False
        if manager is not None:
            try:
                with self._stage("media"):
                    manager.acquire(wav_path)
                leased = True
            except Exception:
                leased = False
        should_cleanup = True
        sending = False
        try:
            async with self._delivery_window():
                valid, reason = await self._delivery_valid(task, mode_version)
                if not valid:
                    self._soma_outcome("core", None, cancelled=True)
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
                    with self._stage("send"):
                        receipt = await self._transport.send_voice(
                            task.chat_type, task.target_id, wav_path
                        )
                    self._notify_sent_receipt(task, receipt)
                except asyncio.CancelledError:
                    should_cleanup = False
                    raise
                except OneBotUncertainSendError:
                    should_cleanup = False
                    self._soma_outcome("core", "uncertain")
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
                    self._soma_outcome("core", "failed")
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
            self._soma_outcome("core", "uncertain")
            should_cleanup = False
            self._record_log(
                task, mode=mode, stage="send_voice", status="send_uncertain",
                start_ts=start_ts, detail=f"kept_file={wav_path.name}; delivery timed out",
            )
            return False
        finally:
            if leased and manager is not None:
                try:
                    manager.release(wav_path)
                except Exception:
                    pass
            if should_cleanup:
                self._tts.cleanup_file(wav_path)
