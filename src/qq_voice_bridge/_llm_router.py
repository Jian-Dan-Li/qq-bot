from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from .config import BridgeConfig
from .models import ImageAttachment


@dataclass(frozen=True)
class ModelProfile:
    id: str
    provider: str
    model: str
    tier: Literal["low", "standard", "high"]
    cost_class: Literal["free", "subscription", "paid", "unknown"]
    capabilities: frozenset[str]
    context_limit: int
    is_configured_default: bool = False


@dataclass(frozen=True)
class CallContext:
    account_id: str = ""
    chat_type: str = ""
    chat_target: str = ""
    sender_id: str = ""
    purpose: str = "chat"
    prompt: str = ""
    context_chars: int = 0
    images: tuple[ImageAttachment, ...] = ()
    required_capabilities: frozenset[str] = field(default_factory=frozenset)
    provider: str = ""
    stateless: bool = False
    scope_group_id: str | None = None
    scope_user_id: str | None = None
    agy_origin: bool = False
    cloud_only: bool = False


class ModelRouter:
    def __init__(self, config: BridgeConfig, settings=None):
        self.config = config
        self.settings = settings
        self.blocked_candidates: dict[str, str] = {}

    def _entries(self, include_agy: bool, include_cloud: bool, original: str):
        config = self.config
        cloud = config.llm_provider.lower()
        if include_agy:
            agy_model = self.settings.get_agy_model(config.agy_model) if self.settings else config.agy_model
            yield "agy", agy_model, "standard", original == "agy"
            yield "agy", config.agy_light_model, "low", False
            yield "agy", config.agy_strong_model, "high", False
        if include_cloud:
            yield cloud, config.llm_model, "standard", original == cloud
            yield cloud, config.llm_light_model, "low", False
            yield cloud, config.llm_strong_model, "high", False
            yield cloud, config.llm_fallback_model, "low", False

    def _cost_class(self, provider, profile_id, policy):
        declared = policy.get("model_cost_classes", {}).get(profile_id)
        if declared in {"paid", "unknown"}:
            return declared
        return "subscription" if provider == "agy" else "unknown"

    def candidate_inventory(self, policy):
        cloud = self.config.llm_provider.lower()
        configured = self.config.llm_paid_models_allowed
        approved = configured | frozenset(policy.get("authorized_paid_models", ()))
        seen = set()
        inventory = []
        for provider, model, tier, _ in self._entries(self.config.agy_enabled, True, cloud):
            profile_id = f"{provider}:{model}"
            if not model or profile_id in seen:
                continue
            seen.add(profile_id)
            default = tier == "standard"
            cost = self._cost_class(provider, profile_id, policy)
            explicit = bool({profile_id, model} & approved)
            inventory.append(dict(
                id=profile_id, provider=provider, model=model, tier=tier, cost_class=cost,
                is_configured_default=default, authorized=default or cost in {"free", "subscription"} or explicit,
                explicitly_authorized=explicit, authorization_locked=bool({profile_id, model} & configured),
            ))
        return inventory

    def select_candidates(self, call_ctx: CallContext, policy=None) -> list[ModelProfile]:
        config = self.config
        if policy is None:
            policy = self.settings.get_llm_policy() if self.settings is not None else {}
        self.blocked_candidates = {}
        purpose = call_ctx.purpose
        cloud = config.llm_provider.lower()
        agy_is_default = config.agy_enabled and (call_ctx.agy_origin or (
            config.agy_private_enabled and call_ctx.chat_type == "private"
            and purpose in {"chat", "ask"}
        ))
        original = "agy" if agy_is_default else cloud
        primary = original
        if call_ctx.provider == "agy" and config.agy_enabled:
            primary = original = "agy"
        elif call_ctx.provider == cloud:
            primary = cloud
        if call_ctx.cloud_only:
            if not config.agy_fallback_to_cloud and (
                call_ctx.agy_origin or purpose in {"extract", "handoff"}
            ):
                return []
            primary = cloud
        entries = self._entries(
            primary == "agy", primary == cloud or config.agy_fallback_to_cloud, original,
        )

        smart = policy.get("smart_routing_enabled", config.llm_smart_routing_enabled)
        required = call_ctx.required_capabilities | ({"vision"} if call_ctx.images else set())
        allowed = config.llm_paid_models_allowed | frozenset(policy.get("authorized_paid_models", ()))
        profiles = []
        seen = set()
        for provider, model, tier, default in entries:
            if not model or (provider, model) in seen:
                continue
            seen.add((provider, model))
            if not smart and tier == "high":
                continue
            profile_id = f"{provider}:{model}"
            capabilities = frozenset({"bilingual", "text"} | (
                {"vision"} if provider in {"gemini", "agy"} else set()
            ))
            if not required <= capabilities:
                continue
            # Local metadata can tighten authorization. External pricing is unverified, so
            # marking a cloud model free in hot settings cannot bypass the allowlist.
            cost = self._cost_class(provider, profile_id, policy)
            if cost in {"paid", "unknown"} and not default and not ({model, profile_id} & allowed):
                self.blocked_candidates[profile_id] = "authorization_required"
                continue
            context_limit = config.agy_max_context_chars if provider == "agy" else config.llm_max_context_chars
            profiles.append(ModelProfile(profile_id, provider, model, tier, cost, capabilities,
                                         context_limit, default))
        if not smart:
            return profiles
        tier = self._target_tier(call_ctx, config.llm_max_context_chars)
        order = {
            "low": ("low", "standard", "high"),
            "standard": ("standard", "low", "high"),
            "high": ("high", "standard", "low"),
        }[tier]
        # Keep alternate providers behind the preferred provider.
        profiles.sort(key=lambda profile: (profile.provider != primary, order.index(profile.tier)))
        return profiles

    @staticmethod
    def _target_tier(ctx: CallContext, context_limit: int) -> str:
        if (len(ctx.images) > 1 or ctx.context_chars > context_limit * 0.85
                or re.search(r"分析|推理|证明|多步|代码|debug|reasoning|step.by.step",
                             ctx.prompt, re.I) or len(ctx.prompt) > 800):
            return "high"
        if ctx.purpose in {"chime", "extract", "translate"} or (
            ctx.purpose == "chat" and len(ctx.prompt) < 80 and not ctx.images
        ):
            return "low"
        return "standard"
