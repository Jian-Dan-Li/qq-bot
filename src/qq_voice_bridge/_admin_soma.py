from __future__ import annotations

import asyncio
import re
from dataclasses import asdict

from aiohttp import web

from ._admin_ops import _error, _expected
from ._config_history import ConfigRevisionConflictError
from .settings import AccountMismatchError
from .soma.heart import relation_stage
from .soma.models import EMOTIONS, SomaScope
from .soma.policy import MODES, validate_soma_policy_patch, validate_soma_rollout
from .soma.store import SomaRevisionConflictError, SomaStorageError

_PERSONA = re.compile(r"[a-zA-Z0-9_-]+(?::[a-zA-Z0-9_-]+)*", re.ASCII)
_TARGET = re.compile(r"(?:private:[a-zA-Z0-9_-]+|group:[a-zA-Z0-9_-]+:user:[a-zA-Z0-9_-]+)", re.ASCII)
_NUMERIC_ID = re.compile(r"[0-9]{1,32}", re.ASCII)
_BODY = "energy sleepiness fatigue sleep_debt hunger thirst stress comfort social_energy".split()
_MIND = "valence arousal stability curiosity security social_need expression_need".split()
_RELATION = ("target_key chat_type target_label familiarity trust closeness comfort hurt tension "
             "last_interaction interaction_count scored_count revision").split()
_DECISION = (
    "timestamp chat_type intent primary_emotion body_impact relation_impact expression_tendency "
    "voice_hint injected estimated_tokens delivery_result mode skip_reason would_inject "
    "would_use_voice_hint would_expression_tendency would_body_summary would_relation_summary "
    "estimated_candidate_tokens actual_injected actual_tokens factors"
).split()
_ROLLOUT_FIELDS = frozenset({
    "scope_mode", "fallback_mode", "active_private_users", "active_personas", "active_groups",
    "confirm_reset_corrupt",
})
_GLOBAL_POLICY_NOTE = "以下为全局策略，对所有角色生效；当前角色的今日作息请见状态总览"


def _identifier(value, pattern):
    if not isinstance(value, str) or len(value) > 256 or not pattern.fullmatch(value):
        raise ValueError
    return value


def _query_int(query, name, default, maximum, *, cap=False):
    value = query.get(name, str(default))
    if not re.fullmatch(r"[0-9]{1,10}", value) or int(value) < 1:
        raise ValueError
    if int(value) > maximum and not cap:
        raise ValueError
    return min(int(value), maximum)


def _chat_type(value):
    if value not in ("", "private", "group"):
        raise ValueError
    return value


def _level(value, low=0, high=100):
    ratio = (value - low) / (high - low)
    return "偏低" if ratio < .34 else "偏高" if ratio >= .67 else "适中"


def _status_payload(view, personas, persona_label, updated_at, **extra):
    body = asdict(view.body)
    body["levels"] = {key: _level(body[key], high=24 if key == "sleep_debt" else 100) for key in _BODY}
    mind = asdict(view.mind)
    if mind["secondary_emotion"] not in EMOTIONS:
        mind["secondary_emotion"] = ""
    mind["levels"] = {key: _level(mind[key], low=-100 if key == "valence" else 0) for key in _MIND}
    mind["intensity_label"] = _level(mind["intensity"], high=1)
    physical = "正在休息" if view.body.asleep else f"精力{body['levels']['energy']}，困倦感{body['levels']['sleepiness']}"
    plan = asdict(view.rhythm_plan)
    plan.pop("seed")
    return dict(
        account_id=view.scope.account_id, persona_id=view.scope.persona_id, persona_label=persona_label,
        personas=personas, mode=view.mode, health=asdict(view.health), now_ts=view.now_ts,
        timezone=view.timezone, updated_at=updated_at,
        revision=view.revision, reset_generation=view.reset_generation, current_activity=view.current_activity,
        next_transition_at=view.next_transition_at, next_activity=view.next_activity,
        summary=f"{physical}，心境以{view.mind.primary_emotion}为主。",
        body=body, mind=mind, rhythm_plan=plan,
        timeline=[dict(timestamp=event.timestamp, activity=event.activity, event_type=event.event_type)
                  for event in view.recent_timeline], **extra,
    )


class SomaHandlers:
    def _register_soma(self, app):
        for name in ("status", "relations", "policy", "rollout", "diagnostics"):
            app.router.add_get("/api/soma/" + name, self._handle_soma)
        for name in ("mode", "policy", "rollout", "relations/reset", "rhythm/regenerate", "state/reset"):
            app.router.add_post("/api/soma/" + name, self._handle_soma)

    async def _handle_soma(self, request):
        if (error := self._check_auth(request)) is not None:
            return error
        session = self._transport.session_state
        account = self._active_account()
        if not account or request.headers.get("X-Soma-Account", account) != account:
            return _error("活跃账号已切换或未授权，请刷新。", 409)
        if self._soma_engine is None:
            return _error("角色状态服务暂不可用。", 503)

        def check_account():
            current = self._transport.session_state
            if (not current.connected or not current.authorized or current.account_id != account
                    or current.connection_id != session.connection_id):
                raise AccountMismatchError

        def dispatch():
            check_account()
            payload = (self._write_soma(route, account, body, check_account) if body is not None
                       else self._read_soma(route, account, request.query))
            check_account()
            return payload

        route = request.path.removeprefix("/api/soma/")
        try:
            body = await self._read_json_object(request, max_bytes=4096) if request.method == "POST" else None
            return web.json_response(await asyncio.to_thread(dispatch))
        except AccountMismatchError:
            return _error("活跃账号已切换，请刷新。", 409)
        except (SomaRevisionConflictError, ConfigRevisionConflictError):
            return _error("版本已变化，请刷新后重试。", 409)
        except (ValueError, OverflowError) as exc:
            detail = str(exc)
            if "timezone" in detail.lower():
                return _error("该时区在当前主机不可用，请改用 Asia/Shanghai、UTC 或固定偏移（如 +08:00），或在部署主机安装系统时区数据。")
            if "全局灰度配置结构异常" in detail:
                return _error("全局灰度配置结构异常，无法仅修改单个账号；请先确认后重置整体灰度配置。")
            return _error("角色状态参数无效，或操作尚未确认。")
        except (OSError, SomaStorageError):
            return _error("角色状态存储暂不可用。", 503)

    def _soma_persona(self, values, *, required=False):
        if "persona_id" in values or required:
            return _identifier(values.get("persona_id"), _PERSONA)
        return self._settings.resolve_stable_persona_id()[0]

    def _soma_rollout_payload(self, account):
        raw_rollout = self._settings.get_soma_rollout()
        scoped = raw_rollout.get("accounts", {}).get(account, {})
        damaged = bool(raw_rollout.get("_global_invalid")) or str(account) in (raw_rollout.get("_invalid_accounts") or ())
        cfg = {
            "scope_mode": scoped.get("scope_mode", "scoped" if damaged else "global"),
            "fallback_mode": scoped.get("fallback_mode", "shadow" if damaged else "off"),
            "active_private_users": list(scoped.get("active_private_users", ())),
            "active_personas": list(scoped.get("active_personas", ())),
            "active_groups": list(scoped.get("active_groups", ())),
        }
        allowed_private = sorted({str(v) for v in (self._config.allowed_private_qq or ())
                                  if isinstance(v, str) and _NUMERIC_ID.fullmatch(v)}, key=int)
        allowed_groups = sorted({str(v) for v in (self._config.allowed_group_ids or ())
                                 if isinstance(v, str) and _NUMERIC_ID.fullmatch(v)}, key=int)
        return dict(cfg, allowed_private_qq=allowed_private, allowed_group_ids=allowed_groups)

    def _read_soma(self, route, account, query):
        engine = self._soma_engine
        if route == "policy":
            return self._settings.soma_policy_snapshot(self._config_history)
        if route == "rollout":
            scope_info = engine.effective_scope_info(account)
            return dict(rollout=self._soma_rollout_payload(account),
                        effective_scope_summary=scope_info["summary"],
                        scope_info=scope_info,
                        rollout_invalid=scope_info["rollout_invalid"],
                        rollout_error_reason=scope_info["rollout_error_reason"],
                        has_active_targets=scope_info["has_active_targets"],
                        revision=self._config_history.current_revision())
        persona = self._soma_persona(query)
        scope = dict(account_id=account, persona_id=persona)
        if route == "status":
            view, persisted, updated_at = engine.admin_status(SomaScope(account, persona))
            labels = {row["persona_id"]: row["label"] for row in self._settings.list_stable_personas()}
            for key in persisted:
                if len(key) <= 256 and _PERSONA.fullmatch(key):
                    labels.setdefault(key, "历史角色")
            labels.setdefault(persona, "历史角色")
            health = asdict(view.health)
            policy_mode = engine.get_policy().mode
            scope_info = engine.effective_scope_info(account, persona)
            effective_mode = scope_info["current_persona_mode"]
            if health["corrupt_detected"] or not health["db_ok"] or health["status"] in ("degraded", "corrupt"):
                inactive_reason = "存储降级"
            elif policy_mode == "off":
                inactive_reason = "全局已关闭"
            elif scope_info["rollout_invalid"]:
                inactive_reason = "灰度配置异常，已安全降级为影子模式"
            elif effective_mode == "shadow":
                inactive_reason = "仅影子运行"
            elif effective_mode == "per_session":
                inactive_reason = ""
            elif effective_mode != "active":
                inactive_reason = "当前角色未纳入灰度"
            elif not engine.get_policy().inject_enabled:
                inactive_reason = "状态注入已关闭"
            else:
                inactive_reason = ""
            return _status_payload(
                view, [dict(persona_id=key, label=value) for key, value in labels.items()],
                labels[persona], updated_at,
                effective_scope_summary=scope_info["summary"],
                scope_info=scope_info,
                rollout_invalid=scope_info["rollout_invalid"],
                rollout_error_reason=scope_info["rollout_error_reason"],
                has_active_targets=scope_info["has_active_targets"],
                effective_mode=effective_mode, rollout=self._soma_rollout_payload(account),
                rollout_revision=self._config_history.current_revision(),
                global_policy_scope_note=_GLOBAL_POLICY_NOTE,
                last_advanced_at=view.body.updated_at if updated_at else 0,
                inactive_reason=inactive_reason,
            )
        if route == "diagnostics":
            limit = _query_int(query, "limit", 30, 100)
            decisions = engine.get_recent_decisions(account, persona_id=persona, limit=limit)
            return dict(**scope, health=asdict(engine.admin_health(account)), token_measurement="estimated",
                        decisions=[{key: getattr(record, key) for key in _DECISION} for record in decisions])
        chat_type = _chat_type(query.get("chat_type", ""))
        search = query.get("search", "").strip()
        if len(search) > 128:
            raise ValueError
        page = _query_int(query, "page", 1, 10**9)
        page_size = _query_int(query, "page_size", 20, 50, cap=True)
        total, items, revision = engine.admin_relation_page(
            account, persona, chat_type=chat_type, search=search, page=page, page_size=page_size,
        )
        relation_items = []
        for item in items:
            row = {key: getattr(item, key) for key in _RELATION}
            code, label, desc = relation_stage(item)
            row.update(stage_code=code, stage_label=label, stage_desc=desc)
            relation_items.append(row)
        return dict(**scope, total=total, page=page, page_size=page_size, revision=revision,
                    decayed_at=engine.clock.now(), health=asdict(engine.admin_health(account)),
                    items=relation_items)

    def _write_soma(self, route, account, body, check_account):
        expected = _expected(body)
        if route in ("mode", "policy"):
            return self._write_soma_policy(route, body, expected, check_account)
        if route == "rollout":
            return self._write_soma_rollout(account, body, expected, check_account)
        persona = self._soma_persona(body, required=True)
        values = {"persona_id", "confirm"}
        if route == "relations/reset":
            values |= {"target_key", "chat_type"}
        if body.get("confirm") is not True or body.keys() - values:
            raise ValueError
        check_account()
        engine = self._soma_engine
        if route == "relations/reset":
            chat_type = _chat_type(body.get("chat_type", ""))
            if "target_key" in body:
                target = _identifier(body["target_key"], _TARGET)
                if chat_type and not target.startswith(chat_type + ":"):
                    raise ValueError
                count = engine.reset_relation(account, persona, target, expected_revision=expected)
            else:
                count = engine.clear_relations(account, persona, chat_type=chat_type or None,
                                               expected_revision=expected, scope_revision=True)
            if not engine.admin_health().db_ok:
                raise SomaStorageError
            return dict(cleared=count)
        change = engine.reset_persona_state if route == "state/reset" else engine.regenerate_today_rhythm
        state = change(account, persona, expected_revision=expected)
        if state is None:
            raise SomaStorageError
        return dict(revision=state.revision, reset_generation=state.reset_generation)

    def _write_soma_policy(self, route, body, expected, check_account):
        settings = self._settings
        if route == "mode":
            if body.keys() != {"mode"} or body["mode"] not in MODES:
                raise ValueError
            patch = {"mode": body["mode"]}
        elif body.keys() == {"policy"}:
            patch = validate_soma_policy_patch(body["policy"])
        elif body.keys() == {"reset_defaults", "confirm"} and all(value is True for value in body.values()):
            patch = None
        else:
            raise ValueError

        def save():
            check_account()
            policy = settings.reset_soma_policy() if patch is None else settings.set_soma_policy(patch)
            return policy, self._config_history.current_revision() + 1

        policy, revision = settings.versioned_change(
            self._config_history, "soma_policy", expected, save, protected=self._protected,
        )
        return (dict(mode=policy["mode"], revision=revision) if route == "mode"
                else dict(policy=policy, revision=revision))

    def _write_soma_rollout(self, account, body, expected, check_account):
        if not body or body.keys() - _ROLLOUT_FIELDS:
            raise ValueError
        allow_global_reset = body.get("confirm_reset_corrupt", False)
        if type(allow_global_reset) is not bool:
            raise ValueError
        patch = {k: v for k, v in body.items() if k != "confirm_reset_corrupt"}
        if not patch:
            raise ValueError
        settings = self._settings
        accounts = dict(settings.get_soma_rollout().get("accounts", {}))
        current = accounts.get(account, {})
        candidate = {
            "scope_mode": current.get("scope_mode", "global"),
            "fallback_mode": current.get("fallback_mode", "off"),
            "active_private_users": list(current.get("active_private_users", ())),
            "active_personas": list(current.get("active_personas", ())),
            "active_groups": list(current.get("active_groups", ())),
        }
        candidate.update(patch)
        for key in ("scope_mode", "fallback_mode"):
            if type(candidate[key]) is not str:
                raise ValueError
        for key, allowed in (
            ("active_private_users", {str(v) for v in (self._config.allowed_private_qq or ())}),
            ("active_groups", {str(v) for v in (self._config.allowed_group_ids or ())}),
            ("active_personas", None),
        ):
            values = candidate[key]
            if not isinstance(values, list) or any(type(v) is not str for v in values):
                raise ValueError
            if allowed is not None and not set(values) <= allowed:
                raise ValueError
        validate_soma_rollout({"accounts": {account: candidate}}, strict=True)

        def save():
            check_account()
            settings.update_soma_rollout_account(
                account, candidate, allow_global_reset=allow_global_reset,
            )
            return self._config_history.current_revision() + 1

        revision = settings.versioned_change(
            self._config_history, "soma_rollout", expected, save, protected=self._protected,
        )
        scope_info = self._soma_engine.effective_scope_info(account)
        return dict(rollout=self._soma_rollout_payload(account),
                    effective_scope_summary=scope_info["summary"],
                    scope_info=scope_info,
                    rollout_invalid=scope_info["rollout_invalid"],
                    rollout_error_reason=scope_info["rollout_error_reason"],
                    has_active_targets=scope_info["has_active_targets"],
                    revision=revision)
