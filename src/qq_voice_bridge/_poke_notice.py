"""OneBot poke notifications and reply selection."""
from __future__ import annotations

import logging
import math
import uuid
from typing import TYPE_CHECKING, Any, Callable

from .models import ChatType, CommandTask, SessionState

if TYPE_CHECKING:
    from .handlers import MessageHandler

logger = logging.getLogger(f"{__package__}.handlers")

DEFAULT_GROUP_BAN_SEC = 12 * 3600.0
MAX_GROUP_BAN_SEC = 30 * 86400.0


POKE_REPLIES: tuple[str, ...] = (
    "啧，戳我干嘛，毛都要被你搓乱啦！",
    "哼，手痒了是不是？没事别乱拍本喵！",
    "诶呀！吓我一跳，有话直说别动手动脚的。",
    "干嘛干嘛，拍我一下可是要交小鱼干的。",
    "哈？突然戳我一下，是想找我聊天又不好意思开口吧？",
    "喂，再拍脑袋要变笨了，你负责吗！",
    "嗯哼？本喵现在很忙的，拍一下只给三秒钟说正事。",
    "别戳啦，痒死了，行吧行吧，找我啥事？",
    "啧，我就知道你闲得没事干又来撩猫。",
    "拍我干啥呀，难道今天想夸我两句？",
    "好啦好啦，知道你在呢，别一直戳头像了！",
    "哼，看在你这么积极找我的份上，勉强理你一下。",
    "哎呀干嘛啦，刚趴下打个盹就被你拍醒了。",
    "别拍了别拍了，再拍我可要反手挠你了哦。",
    "喂，戳这么一下是暗号吗？本喵可听不懂哦。",
    "怎么啦，突然拍我，是不是遇到啥好玩的事了？",
    "哼，也就你能随便拍我了，换别人早炸毛了。",
    "干嘛呀，拍一下就能召唤出猫猫吗，好吧确实可以。",
)


POKE_SPAM_WARNINGS: tuple[str, ...] = (
    "别戳了别戳了，再戳真咬你啦！",
    "喂！手怎么这么欠呀，歇会儿行不行！",
    "哼，连着拍我干嘛，本喵宣布暂时不理你了！",
    "够了啊，头像都要被你拍扁了！",
)


def _pick_poke_reply(handler: MessageHandler, chat_key: str, pool: tuple[str, ...]) -> str:
    if len(pool) == 1:
        return pool[0]
    last = handler._poke_last_reply.get(chat_key)
    candidates = [line for line in pool if line != last] or list(pool)
    idx = int(handler._random() * len(candidates)) % len(candidates)
    chosen = candidates[idx]
    handler._poke_last_reply[chat_key] = chosen
    return chosen


def _parse_ban_duration_sec(raw: Any) -> float:
    if isinstance(raw, bool) or raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        try:
            val = float(raw.strip())
        except ValueError:
            return 0.0
    else:
        return 0.0
    if not math.isfinite(val) or val <= 0:
        return 0.0
    return min(val, MAX_GROUP_BAN_SEC)


def _handle_group_ban_notice(
    handler: MessageHandler,
    event: dict[str, Any],
    session: SessionState,
) -> bool:
    account_id = str(session.account_id or "").strip()
    if not account_id or not session.connection_id:
        return False
    event_self_id = str(event.get("self_id", account_id)).strip()
    if event_self_id and event_self_id != account_id:
        return False

    group_id = str(event.get("group_id") or "").strip()
    if not group_id or group_id not in handler._config.allowed_group_ids:
        return False

    raw_user = event.get("user_id")
    target_user_id = str(raw_user).strip() if raw_user is not None else ""
    if target_user_id not in {account_id, "0"}:
        return False

    scope = "all" if target_user_id == "0" else "self"
    sub_type = str(event.get("sub_type", "")).strip().lower()
    duration_sec = _parse_ban_duration_sec(event.get("duration"))
    is_lift = sub_type == "lift_ban" or (sub_type != "ban" and duration_sec <= 0)

    if is_lift:
        handler._group_ban_until.pop((group_id, scope), None)
        logger.info("Group ban lifted: group=%s scope=%s", group_id, scope)
        return True

    effective_sec = duration_sec if duration_sec > 0 else DEFAULT_GROUP_BAN_SEC
    handler._group_ban_until[(group_id, scope)] = handler._clock() + effective_sec
    handler._group_repeat_state.pop(group_id, None)
    logger.info(
        "Group ban backoff enabled: group=%s scope=%s duration=%.0fs",
        group_id,
        scope,
        effective_sec,
    )
    return True


async def _handle_notice_event(
    handler: MessageHandler,
    event: dict[str, Any],
    session: SessionState,
    *,
    get_reply_pool: Callable[[bool], tuple[str, ...]],
) -> bool:
    notice_type = str(event.get("notice_type", "")).strip().lower()
    if notice_type == "group_ban":
        return _handle_group_ban_notice(handler, event, session)
    if notice_type != "notify":
        return False
    if str(event.get("sub_type", "")).strip().lower() != "poke":
        return False

    account_id = str(session.account_id or "").strip()
    if not account_id or not session.connection_id:
        return False
    event_self_id = str(event.get("self_id", account_id)).strip()
    if event_self_id and event_self_id != account_id:
        return False

    raw_target = event.get("target_id")
    poked_target = str(raw_target).strip() if raw_target is not None else ""
    if poked_target != account_id:
        return False

    raw_sender = event.get("user_id")
    sender_id = str(raw_sender).strip() if raw_sender is not None else ""
    if not sender_id or sender_id == account_id or sender_id in handler._config.ignored_bot_qq:
        return False

    raw_group = event.get("group_id")
    group_id = str(raw_group).strip() if raw_group is not None else ""
    chat_type: ChatType
    vip_cooldown = handler._config.group_cooldown_sec
    if group_id:
        chat_type = "group"
        target_id = group_id
        if group_id not in handler._config.allowed_group_ids:
            return False
        policy = handler._resolve_group_policy(group_id)
        if policy.muted:
            handler._record_group_muted(account_id, group_id, sender_id)
            return False
        ban_remaining = handler.group_ban_remaining_sec(group_id)
        if ban_remaining > 0:
            handler._record_group_banned(account_id, group_id, sender_id, ban_remaining)
            return False
        if not policy.poke_enabled:
            return False
        vip_cooldown = policy.vip_cooldown_sec
    else:
        chat_type = "private"
        target_id = sender_id
        if not handler._config.poke_enabled or sender_id not in handler._config.allowed_private_qq:
            return False

    now = handler._clock()
    chat_key = f"{chat_type}:{target_id}"
    is_vip = (chat_type == "private") or (sender_id in handler._config.effective_group_vip_qq())
    if chat_type == "group":
        handler._record_group_speaker(target_id, sender_id, now)

    cooldown = (
        min(handler._config.poke_cooldown_sec, vip_cooldown)
        if is_vip
        else handler._config.poke_cooldown_sec
    )
    cooldown_key = f"{chat_key}:vip" if is_vip else f"{chat_key}:other"
    last_poke = handler._poke_last_trigger.get(cooldown_key)
    is_spam_warning = False

    if cooldown > 0 and last_poke is not None and (now - last_poke) < cooldown:
        remaining = cooldown - (now - last_poke)
        same_user = handler._poke_last_sender.get(cooldown_key) == sender_id
        already_warned = handler._poke_warned_in_cooldown.get(cooldown_key, False)
        if same_user and not already_warned:
            is_spam_warning = True
        else:
            detail = f"sender={sender_id} vip={is_vip} remaining={remaining:.1f}s"
            logger.info("Poke skipped by cooldown: chat=%s %s", chat_key, detail)
            if handler._on_skip is not None:
                handler._on_skip(account_id, chat_key, "poke_cooldown", detail)
            return False
    if is_spam_warning:
        reply_text = handler._pick_poke_reply(chat_key, get_reply_pool(True))
        should_poke_back = False
    else:
        reply_text = handler._pick_poke_reply(chat_key, get_reply_pool(False))
        pb_cd = handler._config.poke_back_cooldown_sec
        last_pb = handler._poke_back_last_trigger.get(chat_key)
        can_poke_back = pb_cd <= 0 or last_pb is None or (now - last_pb) >= pb_cd
        should_poke_back = (
            handler._config.poke_back_prob > 0
            and can_poke_back
            and (handler._random() < handler._config.poke_back_prob)
        )
    task = CommandTask(
        request_id=uuid.uuid4().hex[:10],
        account_id=account_id,
        connection_id=session.connection_id,
        chat_type=chat_type,
        target_id=target_id,
        sender_id=sender_id,
        message_id="",
        command="poke",
        argument=reply_text,
        poke_back=should_poke_back,
        enqueued_monotonic=now,
    )
    if not await handler._enqueue(task):
        return False
    if not is_spam_warning:
        handler._poke_last_trigger[cooldown_key] = now
        handler._poke_last_sender[cooldown_key] = sender_id
    handler._poke_warned_in_cooldown[cooldown_key] = is_spam_warning
    if len(handler._poke_last_trigger) > 512:
        oldest_key = next(iter(handler._poke_last_trigger))
        handler._poke_last_trigger.pop(oldest_key, None)
        handler._poke_last_sender.pop(oldest_key, None)
        handler._poke_warned_in_cooldown.pop(oldest_key, None)
    if should_poke_back:
        handler._poke_back_last_trigger[chat_key] = now
        if len(handler._poke_back_last_trigger) > 512:
            handler._poke_back_last_trigger.pop(next(iter(handler._poke_back_last_trigger)), None)
    if len(handler._poke_last_reply) > 512:
        handler._poke_last_reply.pop(next(iter(handler._poke_last_reply)), None)
    if chat_type == "group":
        handler._group_msgs_since_reply[target_id] = 0
        handler._group_last_chime[target_id] = now
    return True
