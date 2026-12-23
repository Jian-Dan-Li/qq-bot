"""Local reminder commands and an allowlisted internal tool boundary."""
from __future__ import annotations

import asyncio
import inspect
import math
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta

from ._scheduler import (
    DEFAULT_TIMEZONE, ScheduledTaskStore, TaskScope, _local_timestamp, _next_run,
    resolve_timezone, task_to_public_dict,
)

_NUM = r"(?:[0-9]{1,9}|[零一二两三四五六七八九十]{1,4})"
_DAYS = {"今天": 0, "明天": 1, "后天": 2}
_WEEKDAYS = "一二三四五六日"
_DIGITS = {digit: i for i, digit in enumerate("零一二三四五六七八九")}
_DIGITS["两"] = 2
_TIME = re.compile(rf"\s*(?P<period>凌晨|早上|上午|中午|下午|傍晚|晚上)?\s*"
                   rf"(?P<hour>{_NUM})(?:(?:[:：](?P<colon>[0-9]{{2}}))|"
                   rf"(?:点|时)(?:(?P<minute>{_NUM})分?|(?P<half>半))?)\s*")
_DURATION = re.compile(rf"(?P<every>每隔)?(?P<num>{_NUM})\s*(?P<unit>分钟|小时|秒|天)(?P<after>后)?")
_DATE = re.compile(r"(?:(?P<year>[0-9]{4})年)?(?P<month>[0-9]{1,2})月(?P<day>[0-9]{1,2})日")
_TIME_PREFIX = re.compile(r"^(?:今天|明天|后天|每天|每周|每隔|凌晨|早上|上午|中午|下午|傍晚|晚上|"
                          rf"{_NUM}(?:年|月|点|时|[:：]|小时|分钟|秒|天))")
_TIME_CHARS = frozenset("0123456789零一二两三四五六七八九十日天今晚明后每周隔凌晨早上中下午傍年月点小时分钟秒半：: \t")
_OTHER_RECIPIENT = re.compile(r"^我(?:们|和|跟|与|的|妈|爸|哥|姐|弟|妹|爷爷|奶奶|孩子|同学|朋友)")


def _chinese_number(text: str) -> int:
    if text.isascii():
        return int(text)
    if text in _DIGITS:
        return _DIGITS[text]
    tens, separator, units = text.partition("十")
    if separator and (not tens or tens in _DIGITS) and (not units or units in _DIGITS):
        return _DIGITS.get(tens, 1) * 10 + _DIGITS.get(units, 0)
    raise ValueError("Invalid number")


def _wall_time(text: str) -> tuple[int, int]:
    match = _TIME.fullmatch(text)
    if match is None:
        raise ValueError("请提供具体时刻，例如下午三点或 15:00。")
    period = match["period"]
    hour = _chinese_number(match["hour"])
    minute = 30 if match["half"] else _chinese_number(match["minute"] or match["colon"] or "0")
    if minute > 59 or hour > 23:
        raise ValueError("请确认有效的小时和分钟。")
    if period:
        if not 1 <= hour <= 12:
            raise ValueError("请确认时段与小时，或直接使用 24 小时制。")
        if period == "中午" and hour not in (11, 12, 1):
            raise ValueError("请用 24 小时制确认中午的具体时刻。")
        if period in ("下午", "傍晚", "晚上") or period == "中午" and hour == 1:
            hour = hour % 12 + 12
        elif period != "中午":
            hour %= 12
    elif match["colon"] is None and 1 <= hour <= 12:
        raise ValueError("请确认是上午还是下午，或使用 24 小时制。")
    return hour, minute


def _when(text: str, now: datetime, tz: str) -> dict:
    zone = resolve_timezone(tz)
    local = now.replace(tzinfo=zone) if now.utcoffset() is None else now.astimezone(zone)
    epoch = local.timestamp()
    duration = _DURATION.fullmatch(text)
    if duration and bool(duration["every"]) != bool(duration["after"]):
        units = {"秒": 1, "分钟": 60, "小时": 3600, "天": 86400}
        seconds = _chinese_number(duration["num"]) * units[duration["unit"]]
        if not 1 <= seconds <= 10**9:
            raise ValueError("请确认有效的提醒间隔。")
        schedule_type = "interval" if duration["every"] else "once"
        spec = {"seconds": seconds, "start_at": epoch + seconds} if duration["every"] else {"run_at": epoch + seconds}
    else:
        spec = {}
        calendar = _DATE.match(text)
        weekly = re.match(r"每周([一二三四五六日天])", text)
        if calendar:
            schedule_type = "date"
            tail = text[calendar.end():]
        elif weekly:
            schedule_type = "weekly"
            spec["weekday"] = _WEEKDAYS.index(weekly[1].replace("天", "日"))
            tail = text[weekly.end():]
        elif text.startswith("每天"):
            schedule_type, tail = "daily", text[2:]
        elif text[:2] in _DAYS:
            schedule_type, tail = "once", text[2:]
        else:
            # Validate a bare clock expression, then ask which date it belongs to.
            _wall_time(text)
            raise ValueError("请确认提醒日期，例如今天、明天或每周几。")

        hour, minute = _wall_time(tail)
        spec.update(hour=hour, minute=minute)
        if calendar:
            month, day = int(calendar["month"]), int(calendar["day"])
            try:
                date(2000, month, day)
            except ValueError:
                raise ValueError("请提供有效的日历日期。") from None
            year = int(calendar["year"]) if calendar["year"] else local.year
            # The next valid occurrence can be eight years away across a skipped leap century.
            for candidate_year in range(year, min(10000, year + (1 if calendar["year"] else 9))):
                try:
                    spec["date"] = date(candidate_year, month, day).isoformat()
                except ValueError:
                    continue
                if _next_run("date", spec, zone, epoch) is not None:
                    break
            else:
                raise ValueError("请确认有效且尚未到来的提醒日期。")
        elif schedule_type == "once":
            day = local.date() + timedelta(days=_DAYS[text[:2]])
            spec = {"run_at": _local_timestamp(datetime(day.year, day.month, day.day, hour, minute), zone)}

    next_run = _next_run(schedule_type, spec, zone, epoch)
    if next_run is None:
        raise ValueError("这个时刻已经过去了，请重新确认提醒时间。")
    return {"schedule_type": schedule_type, "schedule_spec": spec, "timezone": tz, "next_run_at": next_run}


def _clarify(message: str) -> dict:
    return {"action": "clarification_needed", "message": message}


def _selector(text: str) -> dict:
    text = text.strip()
    if len(text) > 1000:
        raise ValueError("请提供较短的提醒编号或事项。")
    if re.fullmatch(r"#[A-Za-z0-9_-]{1,128}", text):
        return {"task_id": text[1:]}
    if text == "刚才":
        return {"latest": True}
    if text in _DAYS:
        return {"relative_day": text}
    if text and text not in {"我", "我的", "所有", "全部", "这个", "那个"} and not text.startswith("#"):
        return {"content": text}
    raise ValueError("请告诉我要操作的提醒编号或事项。")


def parse_reminder_command(text: str, *, now: datetime, tz: str = DEFAULT_TIMEZONE) -> dict | None:
    """Return a local command intent. Selectors must be resolved in the current session.

    A time-only update carries a wall time and leaves the existing date or recurrence intact.
    """
    if not isinstance(text, str) or len(text) > 2048:
        return None
    text = text.strip().rstrip("。！？?!").strip()
    if text in {"看看我有哪些提醒", "我的提醒列表", "查一下提醒"}:
        return {"action": "list"}
    try:
        edit = re.fullmatch(r"把(.*?)的提醒\s*改到\s*(.*)", text)
        if edit:
            selector = _selector(edit[1])
            if _TIME.fullmatch(edit[2]):
                hour, minute = _wall_time(edit[2])
                return {"action": "update", "selector": selector, "wall_time": {"hour": hour, "minute": minute}}
            return {"action": "update", "selector": selector, **_when(edit[2], now, tz)}
        by_id = re.fullmatch(r"(取消|删除|暂停|恢复)提醒\s*(#[A-Za-z0-9_-]+)?", text)
        by_content = re.fullmatch(r"(取消|删除|暂停|恢复)(.*?)的提醒", text)
        operation = by_id or by_content
        if operation:
            action = {"取消": "cancel", "删除": "cancel", "暂停": "pause", "恢复": "resume"}[operation[1]]
            return {"action": action, "selector": _selector(operation[2] or "")}

        prefix, marker, body = text.partition("提醒")
        if not marker or prefix and (not _TIME_PREFIX.match(prefix) or not set(prefix) <= _TIME_CHARS):
            return None
        # An initial literal 提醒 or a time phrase plus explicit 提醒我 is required.
        prefix = prefix.strip()
        if not body.startswith("我") or _OTHER_RECIPIENT.match(body):
            return _clarify("请确认提醒对象。目前可以为自己设置提醒，请使用“提醒我…”。")
        content = body[1:].strip(" \t，,：:")
        if not content:
            return _clarify("请告诉我要提醒你的具体事项。")
        if len(content) > 1000:
            return _clarify("请将提醒事项缩短到 1000 字以内。")
        return {"action": "create", "content": content, **_when(prefix, now, tz)}
    except (OverflowError, OSError):
        return _clarify("请提供有效的提醒日期和时刻。")
    except ValueError as exc:
        return _clarify(str(exc))


@dataclass(frozen=True, kw_only=True)
class ToolCallContext(TaskScope):
    """One trusted context per conversational turn, shared across that turn's tool calls."""

    scoped_reminders: bool = False
    _calls: int = field(init=False, default=0, repr=False, compare=False)


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    data: object = None
    error: str = ""


@dataclass(frozen=True)
class _Field:
    kind: type
    maximum: int
    required: bool = False

    def valid(self, value: object) -> bool:
        if type(value) is not self.kind:
            return False
        if self.kind is str:
            return (len(value) <= self.maximum and "\0" not in value and
                    all(not "\ud800" <= char <= "\udfff" for char in value))
        if self.kind is int:
            return 0 <= value <= self.maximum
        if self.kind is dict:
            return len(value) <= self.maximum and all(
                type(key) is str and len(key) <= 24 and (
                    type(item) is str and len(item) <= 128 or
                    type(item) in (int, float) and -10**12 < item < 10**12
                ) for key, item in value.items()
            )
        return self.kind is bool


@dataclass(frozen=True)
class _Tool:
    handler: Callable[[ToolCallContext, dict], Awaitable[object]]
    schema: dict[str, _Field]
    require_owner: bool
    allow_group: bool
    allow_private: bool
    timeout_sec: float


class _SelectorField(_Field):
    def valid(self, value: object) -> bool:
        if type(value) is not dict:
            return False
        if value.keys() == {"latest"}:
            return value["latest"] is True
        if value.keys() == {"relative_day"}:
            day = value["relative_day"]
            return isinstance(day, str) and day in _DAYS
        if value.keys() == {"content"}:
            return _Field(str, 1000).valid(value["content"]) and bool(value["content"])
        return value.keys() == {"task_id"} and _Field(str, 128).valid(value["task_id"])


_REMINDER_SELECTOR = {"task_id": _Field(str, 128), "selector": _SelectorField(dict, 1)}
_CREATE_SCHEMA = {
    "content": _Field(str, 1000, True), "schedule_type": _Field(str, 16, True),
    "schedule_spec": _Field(dict, 3, True), "timezone": _Field(str, 128), "title": _Field(str, 120),
    "missed_policy": _Field(str, 16), "max_catchup_sec": _Field(int, 2**31 - 1),
}
_SCHEMAS = {
    "reminder.create": _CREATE_SCHEMA,
    "reminder.list": {"limit": _Field(int, 100), "offset": _Field(int, 2**31 - 1)},
    "reminder.update": {**_REMINDER_SELECTOR, "wall_time": _Field(dict, 2), **{
        name: _Field(rule.kind, rule.maximum) for name, rule in _CREATE_SCHEMA.items()
    }},
    "reminder.pause": _REMINDER_SELECTOR, "reminder.resume": _REMINDER_SELECTOR,
    "reminder.cancel": _REMINDER_SELECTOR, "proactive.status": {}, "proactive.opt_out": {},
    "config.self_check": {},
}


class InternalToolRegistry:
    """Only trusted application code can register handlers for the fixed tool names.

    Handlers are cooperative async functions. User arguments contain neither executable
    code nor identity fields. Proactive callbacks must persist state for the supplied scope.
    """

    def __init__(self, store: ScheduledTaskStore, *, max_calls_per_turn: int = 3, timeout_sec: float = 5,
                 proactive_status: Callable[[TaskScope], Awaitable[bool]] | None = None,
                 proactive_opt_out: Callable[[TaskScope], Awaitable[bool]] | None = None,
                 self_check: Callable[[TaskScope], Awaitable[dict]] | None = None):
        if type(max_calls_per_turn) is not int or not 1 <= max_calls_per_turn <= 100:
            raise ValueError("Invalid tool call limit")
        self._max_calls = max_calls_per_turn
        self._store = store
        self._tools: dict[str, _Tool] = {}
        self._proactive_status = proactive_status
        self._proactive_opt_out = proactive_opt_out
        self._self_check_callback = self_check
        for name in _SCHEMAS:
            if name.startswith("reminder."):
                operation = name.split(".")[1]

                async def reminder(context: ToolCallContext, arguments: dict, *, operation=operation):
                    return self._reminder(operation, context, arguments)

                self.register(name, reminder, timeout_sec=timeout_sec)
        self.register("proactive.status", self._status, timeout_sec=timeout_sec)
        self.register("proactive.opt_out", self._opt_out, allow_group=False, timeout_sec=timeout_sec)
        self.register("config.self_check", self._self_check, require_owner=True, allow_group=False,
                      timeout_sec=timeout_sec)

    def register(self, name: str, handler: Callable[[ToolCallContext, dict], Awaitable[object]], *,
                 require_owner: bool = False, allow_group: bool = True,
                 allow_private: bool = True, timeout_sec: float = 5) -> None:
        if name not in _SCHEMAS or name in self._tools or not inspect.iscoroutinefunction(handler):
            raise ValueError("Tool registration rejected")
        if (type(timeout_sec) not in (int, float) or not math.isfinite(timeout_sec) or
                not 0 < timeout_sec <= 60 or
                any(type(flag) is not bool for flag in (require_owner, allow_group, allow_private))):
            raise ValueError("Invalid tool policy")
        self._tools[name] = _Tool(handler, _SCHEMAS[name], require_owner, allow_group, allow_private, timeout_sec)

    async def call(self, name: str, arguments: dict, *, context: ToolCallContext) -> ToolResult:
        if context._calls >= self._max_calls:
            return ToolResult(False, error="call_limit")
        object.__setattr__(context, "_calls", context._calls + 1)
        tool = self._tools.get(name) if isinstance(name, str) else None
        if tool is None:
            return ToolResult(False, error="unknown_tool")
        if (tool.require_owner and not context.is_owner or context.chat_type == "group" and not tool.allow_group or
                context.chat_type == "private" and not tool.allow_private):
            return ToolResult(False, error="forbidden")
        if (type(arguments) is not dict or len(arguments) > len(tool.schema) or
                any(key not in tool.schema or not tool.schema[key].valid(value) for key, value in arguments.items()) or
                any(rule.required and key not in arguments for key, rule in tool.schema.items())):
            return ToolResult(False, error="invalid_arguments")
        validated = {key: value.copy() if isinstance(value, dict) else value for key, value in arguments.items()}
        try:
            async with asyncio.timeout(tool.timeout_sec):
                value = await tool.handler(context, validated)
        except TimeoutError:
            return ToolResult(False, error="timeout")
        except PermissionError:
            return ToolResult(False, error="forbidden")
        except ValueError:
            return ToolResult(False, error="invalid_arguments_or_state")
        except Exception:
            return ToolResult(False, error="tool_failed")
        return ToolResult(True, data=value)

    def _reminder(self, action: str, context: ToolCallContext, arguments: dict) -> object:
        if context.scoped_reminders:
            context = replace(context, is_owner=False, is_admin=False)
        if action == "list":
            return [self._reminder_result(task) for task in
                    self._store.list_tasks(scope=context, kind="reminder", **arguments)]
        if action == "create":
            task = self._store.create_task(scope=context, **arguments)
            return self._reminder_result(task)

        selector = arguments.pop("selector", None)
        task_id = arguments.pop("task_id", None)
        if (selector is None) == (task_id is None):
            raise ValueError("Exactly one reminder selector is required")
        task = self._select_reminder(context, selector or {"task_id": task_id})
        if task is None:
            if task_id is not None or "task_id" in (selector or {}):
                raise PermissionError("Reminder unavailable")
            return {"clarification": "没有找到这条提醒，请核对事项或编号。"}
        if "clarification" in task:
            return task
        if "wall_time" in arguments:
            wall_time = arguments.pop("wall_time")
            if arguments.keys() & {"schedule_spec", "schedule_type", "timezone"}:
                raise ValueError("Conflicting reminder times")
            arguments["schedule_spec"] = self._replace_wall_time(task, wall_time)
        operations = {"update": self._store.update_task, "pause": self._store.pause_task,
                      "resume": self._store.resume_task, "cancel": self._store.cancel_task}
        return self._reminder_result(operations[action](task["task_id"], scope=context, **arguments))

    def _select_reminder(self, scope: TaskScope, selector: dict) -> dict | None:
        if "task_id" in selector:
            task = self._store.get_task(selector["task_id"], scope=scope)
            return task if task and task["kind"] == "reminder" else None
        content = selector.get("content")
        relative_day = selector.get("relative_day")
        latest = selector.get("latest") is True
        now = self._store.now() if relative_day is not None else None
        matches = []
        for offset in range(0, 2**31, 100):
            page = self._store.list_tasks(scope=scope, kind="reminder", offset=offset)
            for task in page:
                if task["status"] not in {"active", "paused"}:
                    continue
                if latest:
                    return task
                if relative_day is not None:
                    if task["next_run_at"] is None:
                        continue
                    zone = resolve_timezone(task["timezone"])
                    target = datetime.fromtimestamp(now, zone).date() + timedelta(days=_DAYS[relative_day])
                    if datetime.fromtimestamp(task["next_run_at"], zone).date() != target:
                        continue
                elif content not in (task["content"], task["title"]):
                    continue
                matches.append(task)
                if len(matches) > 1:
                    return {"clarification": "找到了多条符合条件的提醒，请用提醒编号指定一条。"}
            if len(page) < 100:
                break
        return matches[0] if matches else None

    @staticmethod
    def _replace_wall_time(task: dict, wall_time: dict) -> dict:
        if (wall_time.keys() != {"hour", "minute"}
                or type(wall_time["hour"]) is not int or not 0 <= wall_time["hour"] <= 23
                or type(wall_time["minute"]) is not int or not 0 <= wall_time["minute"] <= 59):
            raise ValueError("Invalid reminder time")
        kind = task["schedule_type"]
        spec = task_to_public_dict(task)["schedule_spec"]
        if kind == "once":
            zone = resolve_timezone(task["timezone"])
            local = datetime.fromtimestamp(spec["run_at"], zone)
            return {"run_at": _local_timestamp(local.replace(second=0, microsecond=0, **wall_time), zone)}
        if kind == "interval":
            raise ValueError("Interval reminders require a new schedule")
        return {**spec, **wall_time}

    @staticmethod
    def _reminder_result(task: dict) -> dict:
        result = task_to_public_dict(task, mask_sensitive=False)
        for key in ("last_error", "account_id", "target_id", "creator_id"):
            result.pop(key, None)
        return result

    async def _status(self, context: ToolCallContext, arguments: dict) -> dict:
        if self._proactive_status is None:
            return {"available": False}
        enabled = await self._proactive_status(context)
        if type(enabled) is not bool:
            raise RuntimeError("Invalid proactive status")
        return {"available": True, "enabled": enabled}

    async def _opt_out(self, context: ToolCallContext, arguments: dict) -> dict:
        if self._proactive_opt_out is None:
            return {"available": False}
        if await self._proactive_opt_out(context) is not True:
            raise RuntimeError("Proactive opt-out did not complete")
        return {"available": True, "enabled": False}

    async def _self_check(self, context: ToolCallContext, arguments: dict) -> dict:
        if self._self_check_callback is not None:
            return await self._self_check_callback(context)
        self._store.next_wake_at()
        return {"scheduler_store": "ready", "proactive_status": self._proactive_status is not None,
                "proactive_opt_out": self._proactive_opt_out is not None}
