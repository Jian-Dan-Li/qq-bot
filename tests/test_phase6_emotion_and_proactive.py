from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from qq_voice_bridge._persona_engine import (
    DialogueDecision,
    ExpressionHistoryStore,
    classify_dialogue_intent,
)
from qq_voice_bridge._proactive import (
    ProactiveEngine,
    ProactiveRequest,
    compose_proactive_text,
    detect_proactive_opt_out,
    merge_proactive_policy,
    proactive_policy_defaults,
    validate_proactive_policy,
)


@pytest.mark.parametrize("message", [
    "最近啥都不想干，连饭都懒得吃",
    "又被临时加了一堆活，感觉快顶不住了",
    "一整天都没缓过来，有点撑不住",
    "今天发呆了一整天，心里空落落的",
    "每天都提不起劲",
    "这两天什么都不想做",
    "这阵子连吃饭都懒得动筷，真的没胃口",
    "我今天实在撑不住了",
    "这几天感觉越来越扛不住",
    "我有点喘不过气，事情一件接一件",
    "最近一直打不起精神",
    "到现在还缓不过来",
    "连开电脑都提不起劲",
    "我感觉已经快熬不下去了",
    "每天下班后都不想说话",
    "这段时间什么事都不想干",
    "我的状态这几天一直没能缓过来",
    "我其实很失落",
    "今天心里空落落的",
    "我好委屈，明明已经尽力了",
    "我真的很伤心",
    "最近动不动就想哭，脑子里又一直在想那些事",
    "好焦虑，事情压得我喘不过气",
    "被催了一天，有点顶不住",
    "这阵子忙得喘不过气",
    "最近连最喜欢的游戏都懒得动了，干啥也提不起劲",
    "心里堵得慌，回家就想哭",
    "我感觉心里很难受",
    "好难过，忙起来也提不起劲",
    "这两天又被催交作业，感觉我快撑不住了",
    "累得不想说话，坐着也还是想哭",
    "到现在没胃口，白天也一直没缓过来",
    "我有点绷不住了，感觉已经快顶不住",
    "今天憋了一天，回家忍不住想哭",
    "我原以为能扛过去，现在觉得有点扛不住",
    "我连消息都不想点开，感觉什么都不想做",
    "这几天越睡越累，一直提不起精神",
    "我什么都不想做，连出门都懒得去",
    "最近每天忙到很晚，回家还是没能缓过来",
    "被说了几句，心里难受，想哭又哭不出来",
    "我每天都好疲惫，一直打不起精神",
    "这阵子饭点到了也没胃口",
])
def test_venting_with_corroborating_evidence(message):
    assert classify_dialogue_intent(message).intent == "emotional_venting"


@pytest.mark.parametrize("message", [
    "气死我了",
    "有点烦",
    "今天有点累",
    "最近有点累",
    "我有点累",
    "刚刚发了会儿呆",
    "发呆而已",
    "我倒也没怎么出门",
    "好累啊，歇会儿就好",
    "有点没精神",
    "这两天事情比较多",
    "我先坐一会儿",
    "困死了但还想看剧",
    "别的事改天再聊",
    "我没觉得难过",
    "其实我并不委屈",
    "并没有很失落",
    "我没有想哭",
    "他说他快崩溃了",
    "他说他快崩溃了，最近都提不起劲",
    "据说室友都快撑不住了，这周连饭都懒得吃",
    "同事说最近连饭都懒得吃",
    "我妈说她上班累得喘不过气",
    "她说：这阵子都不想说话",
    "「这几天提不起精神」是书里的一句台词",
    "这句台词是：“我最近都提不起劲”",
    "“快撑不住了”出自一个广告",
    "我同学现在有点撑不住",
    "她看起来很难过",
    "我朋友最近都提不起劲",
    "同事最近很疲惫",
    "他每天提不起精神",
    "任务有点烦，但我已经解决了",
    "这东西摆着挺压地方",
    "这场比赛差点没稳住",
    "有点尴尬",
    "我准备去阳台透个气",
    "我手上有点忙",
    "心里有数",
    "晚饭吃什么随便",
    "我把桌上的东西挪开了",
    "这剧情看起来挺沉重",
    "我看这会儿适合出门",
    "刚提了一袋米，有点累",
])
def test_low_confidence_stays_casual(message):
    assert classify_dialogue_intent(message).intent == "casual_chat"


@pytest.mark.parametrize(("message", "expected"), [
    ("笑死今天累成狗哈哈", "teasing_joke"),
    ("气死我了狗头", "teasing_joke"),
    ("我真的要崩溃了哈哈哈，这什么搞笑挑战", "teasing_joke"),
    ("每天都提不起劲，才怪，我刚打完三场球", "casual_chat"),
    ("我也太难过了吧，开个玩笑", "teasing_joke"),
    ("你这几天都没胃口吗？", "serious_question"),
    ("为什么有人总提不起劲？", "serious_question"),
    ("有没有人知道该怎么办，压力太大？", "serious_question"),
    ("你心里难受吗", "serious_question"),
    ("可以解释一下提不起精神是什么意思吗？", "serious_question"),
])
def test_jokes_and_standalone_questions_do_not_become_venting(message, expected):
    assert classify_dialogue_intent(message).intent == expected


@pytest.mark.parametrize(("first", "second"), [
    ("嗯。", "嗯嗯！"), ("好呀", "  好， "), ("确实呢", "确实。"),
    ("对呀", "对啊"), ("行吧", "行。"), ("还是先去阳台吹吹风再下来呢", "还是先去阳台吹吹风再下来呢！"),
    ("ｏｋ。", "OK!"), ("「收到」", "收　到"), ("正是这样", "正是这样……"),
])
def test_short_reply_normalization(first, second):
    store = ExpressionHistoryStore()
    store.record("a", "c", first)
    store.record("a", "c", second)
    flags = store.flags("a", "c", "继续聊聊")
    assert "short_reply" in flags
    decision = DialogueDecision("natural", classify_dialogue_intent("随便聊聊"), "calm", "auto", "normal", flags)
    assert "简短接话时换个说法" in decision.guidance()
    assert "short_reply" not in store.flags("a", "c", "继续聊聊", serious=True)
    assert not store.flags("a", "other", "继续聊聊")


def test_short_reply_nonconsecutive_repeat_and_serious_exclusion():
    store = ExpressionHistoryStore()
    for reply in ("嗯嗯", "你刚提到的那家店在附近吗", "嗯", "它周末几点开门", "嗯呀"):
        store.record("a", "c", reply)
    assert "short_reply" in store.flags("a", "c", "继续聊聊")
    for reply in ("嗯", "嗯。", "嗯嗯"):
        store.record("a", "technical", reply, serious=True)
    for reply in ("这件事我还想多考虑一段时间再跟你说呢",) * 3:
        store.record("a", "long", reply)
    for chat in ("technical", "long"):
        assert "short_reply" not in store.flags("a", chat, "继续聊聊")


class _Clock:
    def __init__(self, hour=4, minute=0):
        self.now = datetime(2026, 1, 2, hour, minute, tzinfo=timezone.utc)

    def __call__(self):
        return self.now

    def advance(self, **delta):
        self.now += timedelta(**delta)


@pytest.fixture
def greeting():
    return ProactiveRequest("morning_greeting", "account-100000", "user-200000")


@pytest.fixture
def enabled(greeting):
    return {
        "enabled": True,
        "allow_users": [greeting.user_id],
        "subscriptions": {greeting.user_id: [greeting.kind]},
    }


@pytest.mark.parametrize("kind", ["chime_in", "digest", "keyword", "poke"])
@pytest.mark.parametrize("policy", [None, proactive_policy_defaults()])
def test_legacy_default_and_emergency_global_pause(kind, policy, greeting):
    engine = ProactiveEngine(policy, clock=_Clock(16))
    legacy = replace(greeting, kind=kind, group_id="group")
    assert engine.evaluate(legacy).allowed
    assert engine.evaluate(greeting).reason == "disabled"
    engine.update_policy({"paused": True, "account_overrides": {legacy.account_id: {"paused": False}}})
    assert engine.evaluate(legacy).reason == "paused"
    assert engine.evaluate(replace(greeting, kind="reminder", emergency=True, skip_quiet_hours=True)).reason == "paused"


def test_legacy_blacklist_quiet_and_frequency_activation(greeting):
    legacy = replace(greeting, kind="keyword", group_id="g")
    clock = _Clock(16)
    engine = ProactiveEngine({"quiet_hours_enabled": True, "hourly_limit": 1}, clock=clock)
    assert engine.evaluate(legacy).reason == "quiet_hours"
    engine.update_policy({"quiet_hours_enabled": False})
    assert engine.evaluate(legacy).allowed
    engine.record_proactive_sent(legacy)
    assert engine.evaluate(legacy).reason == "hourly_limit"
    engine.update_policy({"deny_groups": ["g"]})
    assert engine.evaluate(legacy).reason == "denied"


def test_default_valued_quiet_hours_can_be_activated_after_loading_full_policy(greeting):
    legacy = replace(greeting, kind="keyword", group_id="g")
    engine = ProactiveEngine(merge_proactive_policy(patch={"allow_users": ["other"]}), clock=_Clock(16))
    assert engine.evaluate(legacy).allowed
    engine.update_policy({"quiet_hours_enabled": True})
    assert engine.evaluate(legacy).reason == "quiet_hours"


def test_subscriptions_allowlist_and_explicit_permission(greeting, enabled):
    engine = ProactiveEngine({"enabled": True}, clock=_Clock())
    assert engine.evaluate(replace(greeting, explicit_authorization=True)).reason == "not_allowlisted"
    engine.update_policy({"allow_users": enabled["allow_users"]})
    assert engine.evaluate(greeting).reason == "not_subscribed"
    assert engine.evaluate(replace(greeting, explicit_authorization=True)).allowed
    engine.update_policy({"subscriptions": enabled["subscriptions"]})
    assert engine.evaluate(greeting).allowed
    assert engine.evaluate(replace(greeting, group_id="g")).reason == "session_not_allowed"
    engine.update_policy({"subscriptions": {greeting.user_id: []}})
    assert engine.evaluate(greeting).reason == "not_subscribed"


def test_scoped_covering_and_blacklists(greeting):
    clock = _Clock(16)
    group = replace(greeting, kind="digest", group_id="g")
    policy = {
        "enabled": True,
        "quiet_hours_enabled": False,
        "account_overrides": {group.account_id: {"quiet_hours_enabled": True, "timezone": "Asia/Shanghai"}},
        "group_overrides": {"g": {"quiet_hours_enabled": False}},
        "user_overrides": {group.user_id: {"quiet_hours_enabled": True}},
    }
    engine = ProactiveEngine(policy, clock=clock)
    assert engine.evaluate(group).reason == "quiet_hours"
    assert engine.evaluate(replace(group, user_id="other")).allowed
    assert engine.evaluate(replace(group, user_id="other", group_id="other")).reason == "quiet_hours"
    engine.update_policy({"user_overrides": {group.user_id: {"timezone": "UTC"}}})
    assert engine.evaluate(group).allowed
    engine.update_policy({
        "account_overrides": {group.account_id: {"deny_users": [group.user_id]}},
        "user_overrides": {group.user_id: {"deny_users": [], "allow_users": [group.user_id]}},
    })
    assert engine.evaluate(group).reason == "denied"


@pytest.mark.parametrize(("patch",), [
    ({"enabled": 1},), ({"paused": "true"},), ({"quiet_start": "8:00"},), ({"quiet_end": "24:00"},),
    ({"timezone": "Mars/Unknown"},), ({"timezone": "UTC+24:00"},), ({"timezone": "../UTC"},),
    ({"min_interval_sec": True},), ({"hourly_limit": float("nan")},), ({"daily_limit": float("inf")},),
    ({"account_overrides": {"a": {"proactive_daily_token_limit": False}}},),
    ({"group_overrides": {"g": {"min_interval_sec": float("inf")}}},),
    ({"user_overrides": {"u": {"daily_limit": -1}}},),
    ({"subscriptions": {"u": ["digest"]}},), ({"deny_users": [True]},),
])
def test_policy_rejects_malformed_values(patch):
    with pytest.raises(ValueError):
        validate_proactive_policy(patch)


def test_policy_merge_detaches_and_preserves_sibling_fields():
    patch = {"allow_users": [123], "account_overrides": {"a": {"hourly_limit": 1}}}
    merged = merge_proactive_policy(patch, {"account_overrides": {"a": {"daily_limit": 3}}})
    merged["allow_users"].append("u")
    assert patch["allow_users"] == [123]
    assert merged["account_overrides"] == {"a": {"hourly_limit": 1, "daily_limit": 3}}
    clean = proactive_policy_defaults()
    assert clean["allow_users"] == [] and clean["account_overrides"] == {}
    assert clean["enabled"] is False and clean["paused"] is False


def test_fixed_offsets_iana_and_quiet_hours_boundaries(greeting, enabled):
    clock = _Clock(14, 59)
    engine = ProactiveEngine(enabled, clock=clock)
    assert engine.evaluate(greeting).allowed
    clock.advance(minutes=1)
    assert engine.evaluate(greeting).reason == "quiet_hours"
    clock.advance(hours=8, minutes=59)
    assert engine.evaluate(greeting).reason == "quiet_hours"
    clock.advance(minutes=1)
    assert engine.evaluate(greeting).allowed
    engine.update_policy({"timezone": "UTC-05:00"})
    clock.now = datetime(2026, 1, 2, 18, tzinfo=timezone.utc)
    engine.update_policy({"quiet_start": "13:00", "quiet_end": "14:30"})
    assert engine.evaluate(greeting).reason == "quiet_hours"
    clock.advance(minutes=90)
    assert engine.evaluate(greeting).allowed
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    try:
        ZoneInfo("America/New_York")
    except ZoneInfoNotFoundError:
        with pytest.raises(ValueError):
            validate_proactive_policy({"timezone": "America/New_York"})
    else:
        engine.update_policy({"timezone": "America/New_York"})
        clock.now = datetime(2026, 7, 2, 17, tzinfo=timezone.utc)
        assert engine.evaluate(greeting).reason == "quiet_hours"  # summer daylight offset


def test_explicit_reminder_quiet_emergency_and_denial(greeting):
    reminder = replace(greeting, kind="reminder", explicit_authorization=True)
    clock = _Clock(4)
    engine = ProactiveEngine(clock=clock)
    assert engine.evaluate(reminder).allowed
    assert engine.evaluate(replace(reminder, session_allowed=False)).reason == "session_not_allowed"
    clock.advance(hours=12)
    assert engine.evaluate(replace(reminder, emergency=True)).reason == "quiet_hours"
    urgent = replace(reminder, emergency=True, skip_quiet_hours=True)
    assert engine.evaluate(urgent).allowed
    assert engine.evaluate(replace(urgent, opt_out=True)).reason == "opt_out"
    engine.update_policy({"deny_users": [reminder.user_id]})
    assert engine.evaluate(urgent).reason == "denied"


def test_hour_day_interval_and_local_midnight(greeting, enabled):
    clock = _Clock(14)
    engine = ProactiveEngine({**enabled, "quiet_hours_enabled": False, "daily_limit": 2}, clock=clock)
    engine.record_proactive_sent(greeting)
    assert engine.evaluate(greeting).reason == "min_interval"
    clock.advance(minutes=30)
    assert engine.evaluate(greeting).allowed
    engine.record_proactive_sent(greeting)
    assert engine.evaluate(greeting).reason == "hourly_limit"
    clock.advance(minutes=30)
    assert engine.evaluate(greeting).reason == "daily_limit"
    assert engine.evaluate(replace(greeting, account_id="other")).allowed
    clock.advance(hours=1)
    engine.record_user_activity(greeting.account_id, greeting.user_id)
    assert engine.evaluate(greeting).allowed


def test_unreplied_cooldown_and_real_user_reply(greeting, enabled):
    clock = _Clock()
    engine = ProactiveEngine({
        **enabled, "hourly_limit": 20, "daily_limit": 20, "min_interval_sec": 0,
    }, clock=clock)
    engine.record_proactive_sent(greeting)
    assert engine.evaluate(greeting).allowed
    engine.record_proactive_sent(greeting)
    assert engine.evaluate(greeting).reason == "unreplied_cooldown"
    engine.record_user_activity(greeting.account_id, greeting.user_id, is_real_message=False)
    assert engine.evaluate(greeting).reason == "unreplied_cooldown"
    clock.advance(hours=6)
    assert engine.evaluate(replace(greeting, session_online=False)).reason == "session_offline"
    assert engine.evaluate(greeting).allowed
    engine.record_proactive_sent(greeting)
    assert engine.evaluate(greeting).reason == "unreplied_cooldown"
    engine.record_user_activity(greeting.account_id, greeting.user_id, "我回来啦")
    assert engine.evaluate(greeting).allowed


@pytest.mark.parametrize(("text", "expected"), [
    ("别再主动发消息了", (True, "all")),
    ("不要打扰我", (True, "all")),
    ("暂停早安问候", (True, "morning_greeting")),
    ("关闭主动提醒", (True, "reminder")),
    ("麻烦先暂停晚安问候", (True, "night_greeting")),
    ("请退订学习计划", (True, "study_plan")),
    ("他说不要打扰我", (False, "")),
    ("我没有说过别再主动发消息了", (False, "")),
    ("别忘了给我发提醒", (False, "")),
])
def test_opt_out_language(text, expected):
    assert detect_proactive_opt_out(text) == expected


def test_opt_out_and_send_time_reverification(greeting, enabled):
    clock = _Clock(14, 59)
    engine = ProactiveEngine(enabled, clock=clock)
    assert engine.evaluate(greeting).allowed
    assert engine.reverify_before_send(greeting, session_online=False).reason == "session_offline"
    group = replace(greeting, kind="digest", group_id="g")
    assert engine.reverify_before_send(group, group_muted=True).reason == "group_muted"
    clock.advance(minutes=1)
    assert engine.reverify_before_send(greeting).reason == "quiet_hours"
    clock.advance(hours=9)
    engine.record_user_activity(greeting.account_id, greeting.user_id, "暂停早安问候")
    assert engine.reverify_before_send(greeting).reason == "opt_out"
    assert engine.evaluate(replace(greeting, kind="reminder")).allowed
    engine.record_user_activity(greeting.account_id, greeting.user_id, "不要打扰我")
    assert engine.evaluate(replace(greeting, kind="reminder")).reason == "opt_out"
    assert engine.evaluate(replace(greeting, account_id="another")).allowed
    engine.update_policy({"deny_users": [greeting.user_id]})
    assert engine.reverify_before_send(greeting).reason == "denied"
    engine.update_policy({"paused": True})
    assert engine.reverify_before_send(greeting).reason == "paused"


def test_dedup_is_bounded_lru_ttl_and_records_success_only(greeting, enabled):
    clock = _Clock()
    engine = ProactiveEngine({
        **enabled, "hourly_limit": 20, "min_interval_sec": 0, "max_unreplied_streak": 20,
    }, clock=clock, dedup_capacity=2, dedup_ttl_sec=10)
    a, b, c = [replace(greeting, dedup_key=key) for key in "abc"]
    assert engine.evaluate(a).allowed and engine.reverify_before_send(a).allowed
    for request in (a, b):
        engine.record_proactive_sent(request)
    assert engine.evaluate(a).reason == "duplicate"
    assert engine.evaluate(replace(a, account_id="other")).allowed
    engine.record_proactive_sent(c)
    assert engine.evaluate(b).allowed
    assert engine.evaluate(a).reason == "duplicate"
    clock.advance(seconds=10)
    assert engine.evaluate(a).allowed


def test_llm_limits_degrade_and_plain_reminders_use_no_budget(greeting, enabled):
    clock = _Clock()
    engine = ProactiveEngine({
        **enabled, "quiet_hours_enabled": False, "proactive_daily_call_limit": 2, "proactive_daily_token_limit": 10,
    }, clock=clock)
    generated = replace(greeting, need_llm=True, estimated_tokens=5)
    assert not engine.evaluate(generated).degrade_to_plain_text
    engine.record_llm_usage(generated, 6)
    decision = engine.evaluate(generated)
    assert decision.allowed and decision.degrade_to_plain_text
    assert not engine.evaluate(replace(generated, estimated_tokens=4)).degrade_to_plain_text
    engine.record_llm_usage(generated, 0)
    assert engine.evaluate(replace(generated, estimated_tokens=0)).degrade_to_plain_text
    assert not engine.evaluate(replace(greeting, kind="reminder")).degrade_to_plain_text
    assert not engine.evaluate(replace(generated, account_id="other")).degrade_to_plain_text
    clock.advance(hours=12)
    assert not engine.evaluate(generated).degrade_to_plain_text


def test_observability_is_bounded_detached_and_redacted(greeting, enabled):
    engine = ProactiveEngine(enabled, clock=_Clock(), decision_capacity=2)
    greeting = replace(greeting, dedup_key="private reminder text")
    for _ in range(4):
        engine.evaluate(greeting)
    decisions = engine.recent_decisions()
    assert len(decisions) == 2
    assert decisions[0]["target"] == decisions[1]["target"]
    serialized = repr(decisions) + repr(engine.stats_snapshot())
    for secret in (greeting.account_id, greeting.user_id, greeting.dedup_key):
        assert secret not in serialized
    decisions[0]["reason"] = "modified"
    assert engine.recent_decisions()[0]["reason"] == "allowed"
    assert engine.stats_snapshot() == {"allowed": 4}


@pytest.mark.parametrize("kind", [
    "morning_greeting", "night_greeting", "follow_up", "important_date", "study_plan", "custom_schedule", "reminder",
])
def test_plain_text_rotates_without_pressure_or_sensitive_inferences(kind):
    recent = []
    for _ in range(6):
        recent.append(compose_proactive_text(kind, recent_texts=tuple(recent)))
    assert len(set(recent[:3])) == 3
    assert all(left != right for left, right in zip(recent, recent[1:]))
    assert not any(word in "".join(recent) for word in (
        "怎么不回", "必须", "为了我", "我一直在等", "失望", "生病", "抑郁", "知道你住",
    ))
    assert " 图书馆还书" in compose_proactive_text("reminder", detail="  图书馆还书\n")
