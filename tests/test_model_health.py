"""Unit tests for the patcher's model-health layer (canary + skip)."""

from patcher_core.health import ModelHealth, classify_agent_status, classify_error


def test_classify_error_recognizes_provider_failure_classes():
    assert classify_error("API Error: 500 internal server error") == "endpoint_down"
    assert classify_error("cannot connect to host your-litellm:4000") == "endpoint_down"
    assert classify_error("HTTP 429 rate limit exceeded") == "rate_limited"
    assert classify_error("request blocked by our usage policy") == "refusal"
    assert classify_error("No tool output found for tool call call_123") == "protocol_error"
    assert classify_error("just a normal log line") == ""
    assert classify_error("") == ""


def test_classify_agent_status_produced_beats_everything():
    assert classify_agent_status({"produced": True, "timed_out": True}, had_usage=False) == "produced"


def test_classify_agent_status_silent_hang_is_endpoint_down():
    # Timed out, not cancelled, emitted no tokens -> the model never responded.
    status = {"produced": False, "timed_out": True, "cancelled": False, "stderr_tail": ""}
    assert classify_agent_status(status, had_usage=False) == "endpoint_down"


def test_classify_agent_status_slow_but_answering_stays_healthy():
    # Timed out but produced tokens -> it was working, just slow; do not cool it.
    status = {"produced": False, "timed_out": True, "cancelled": False, "stderr_tail": ""}
    assert classify_agent_status(status, had_usage=True) == "no_patch"


def test_classify_agent_status_cancellation_is_not_a_model_fault():
    status = {"produced": False, "timed_out": True, "cancelled": True, "stderr_tail": ""}
    assert classify_agent_status(status, had_usage=False) == "no_patch"


def test_classify_agent_status_error_text_wins_over_timeout():
    status = {"produced": False, "timed_out": True, "cancelled": False,
              "stderr_tail": "litellm 503 service unavailable"}
    assert classify_agent_status(status, had_usage=False) == "endpoint_down"


def test_classify_agent_status_reads_protocol_failure_from_stdout():
    status = {
        "produced": False,
        "timed_out": False,
        "cancelled": False,
        "stderr_tail": "",
        "stdout_tail": "API Error: No tool output found for tool call call_123",
    }
    assert classify_agent_status(status, had_usage=True) == "protocol_error"


def test_unknown_model_is_assumed_healthy():
    health = ModelHealth()
    assert health.is_healthy("never-seen") is True


def test_cooling_marks_unhealthy_then_recovers_after_cooldown():
    clock = {"t": 1000.0}
    health = ModelHealth(clock=lambda: clock["t"], failure_cooldown=300)
    health.record("glm-5.3", "endpoint_down")
    assert health.is_healthy("glm-5.3") is False
    clock["t"] = 1000.0 + 300 + 1
    assert health.is_healthy("glm-5.3") is True  # cooldowns are never permanent


def test_success_clears_a_prior_strike():
    health = ModelHealth()
    health.record("glm-5.3", "endpoint_down")
    assert not health.is_healthy("glm-5.3")
    health.record("glm-5.3", "produced")
    assert health.is_healthy("glm-5.3")


def test_healthy_models_filters_and_soonest_retry_picks_earliest():
    clock = {"t": 0.0}
    health = ModelHealth(clock=lambda: clock["t"], failure_cooldown=100, rate_limit_cooldown=10)
    models = ["deepseek", "glm-5.3", "glm-5.1"]
    health.record("glm-5.3", "endpoint_down")   # retry_at = 100
    health.record("glm-5.1", "rate_limited")    # retry_at = 10 (recovers first)
    assert health.healthy_models(models) == ["deepseek"]
    # If deepseek is also cooled, the earliest-recovering model is chosen.
    health.record("deepseek", "endpoint_down")
    assert health.soonest_retry(models) == "glm-5.1"


def test_record_ignores_empty_model():
    health = ModelHealth()
    health.record(None, "endpoint_down")  # must not raise
    health.record("", "endpoint_down")
    assert health.is_healthy("anything")
