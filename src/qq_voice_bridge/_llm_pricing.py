"""Optional local estimates from operator-supplied rates per million tokens."""

import math
import re

BILLING_MODES = ("free", "subscription", "pay_as_you_go", "unknown")
_RATES = ("input_per_1m", "output_per_1m", "cached_input_per_1m")


def cost_estimation_defaults():
    return {"enabled": False, "currency": "USD", "models": {}}


def _rate(value):
    if type(value) not in (int, float) or value < 0:
        raise ValueError("Invalid model rate")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError("Invalid model rate") from None
    if not math.isfinite(number):
        raise ValueError("Invalid model rate")
    return number


def validate_cost_estimation(policy):
    result = cost_estimation_defaults()
    if not isinstance(policy, dict) or policy.keys() - result.keys():
        raise ValueError("Invalid cost estimation policy")
    enabled = policy.get("enabled", False)
    currency = policy.get("currency", "USD")
    models = policy.get("models", {})
    if type(enabled) is not bool or not isinstance(currency, str) or not re.fullmatch("[A-Z]{3}", currency):
        raise ValueError("Invalid cost estimation settings")
    if not isinstance(models, dict) or len(models) > 100:
        raise ValueError("Invalid model table")
    result.update(enabled=enabled, currency=currency)
    for key, entry in models.items():
        if (not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@+/-]{0,199}", key)
                or ".." in key or "//" in key or key.endswith(("/", ":"))
                or key in {"constructor", "prototype"}):
            raise ValueError("Invalid model key")
        if not isinstance(entry, dict) or entry.keys() - {"billing_mode", *_RATES}:
            raise ValueError("Invalid model pricing")
        mode = entry.get("billing_mode")
        if mode not in BILLING_MODES:
            raise ValueError("Invalid billing mode")
        normalized = {"billing_mode": mode}
        for field in _RATES:
            value = entry.get(field)
            normalized[field] = None if value is None and mode != "pay_as_you_go" else _rate(value)
        result["models"][key] = normalized
    return result


def estimate_model_cost(model, *, input_tokens, output_tokens, cached_input_tokens=0,
                        policy=None, has_estimated_usage=False):
    policy = policy or {}
    enabled = policy.get("enabled") is True
    result = dict(enabled=enabled, status="unknown" if enabled else "disabled",
                  estimated_cost=None, billing_mode="unknown", currency=policy.get("currency", "USD"),
                  is_estimate=True, disclaimer="仅本地参考估算，非真实账单" if enabled else "参考估算（未启用）")
    if not enabled:
        return result
    models = policy.get("models", {})
    # Ledger IDs use provider:model. Also support provider/model and bare names.
    entry = models.get(model)
    if entry is None:
        suffix = re.sub(r"^[^:/]+[:/]", "", model)
        entry = models.get(suffix)
        if entry is None and suffix == model:
            matches = [value for key, value in models.items() if key.endswith(("/" + model, ":" + model))]
            if len(matches) == 1:
                entry = matches[0]
    if not isinstance(entry, dict) or entry.get("billing_mode") not in BILLING_MODES:
        return result
    mode = entry["billing_mode"]
    result.update(billing_mode=mode, status=mode)
    if mode == "free":
        result["estimated_cost"] = 0.0
    elif mode == "pay_as_you_go":
        result["status"] = "unknown"
        if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens, cached_input_tokens)):
            return result
        counts = (max(0, input_tokens - cached_input_tokens), output_tokens, cached_input_tokens)
        try:
            cost = sum(n * _rate(entry.get(field)) / 1_000_000
                       for n, field in zip(counts, _RATES) if n)
        except (ValueError, OverflowError):
            return result
        if math.isfinite(cost):
            result.update(status="partial_estimate" if has_estimated_usage else "estimated",
                          estimated_cost=round(float(cost), 12))
    return result
