from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from qq_voice_bridge._health_stats import HealthStats


def test_window_and_capacity():
    now = 5
    stats = HealthStats(window_sec=10, max_records=3, clock=lambda: now)
    stats.record("private")
    stats.record("llm_failure", "timeout")
    now += 1
    stats.record("group")
    stats.record("summary")
    assert stats.snapshot()["sources"] == dict(private=0, group=1, summary=1, repeat=0, poke=0)
    now = 15
    snapshot = stats.snapshot()
    assert snapshot["replies"] == 2
    assert snapshot["errors"] == 0
    assert snapshot["recent_errors"] == []
    now += 1
    assert stats.snapshot()["replies"] == 0


@pytest.mark.parametrize("detail", [
    "sk-123456789abcdefgh",
    "Bearer aSecretValue",
    'token="secret words" key=secret',
    "Authorization: Basic secret",
    "X-Custom: secret\n聊天正文",
])
def test_only_fixed_error_categories_leave_stats(detail):
    stats = HealthStats()
    for _ in range(11):
        stats.record("llm_failure", detail)
    stats.record("tts_failure", "timeout " + detail)
    snapshot = stats.snapshot()
    assert snapshot["errors"] == 12
    errors = snapshot["recent_errors"]
    assert len(errors) == 10
    assert errors[0]["message"] == "请求超时"
    assert errors[0]["stage"] == "TTS"
    assert all(entry["message"] == "操作失败" for entry in errors[1:])
    assert detail not in json.dumps(snapshot, ensure_ascii=False)
    errors[0]["message"] = "changed"
    assert stats.snapshot()["recent_errors"][0]["message"] == "请求超时"


def test_concurrent_recording():
    stats = HealthStats()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(stats.record, ["private", "poke", "repeat", "sticker"] * 500))
    assert stats.snapshot()["replies"] == 1500
    assert stats.snapshot()["sticker"] == 500
