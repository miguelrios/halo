"""Which failed runs are the host's (no signal) and which are the workflow's (graded). Result dicts follow the
bridge's run() shape: error.code adapter_error / effect_failed / limit_exceeded, error.name for host-side errors."""

import pytest

from halo_env.backends import _infra_failure, _output_of


def _call(method, exception, message="boom"):
    return {"kind": "call", "method": method, "ok": False, "exception": exception, "error": f"{exception}: {message}"}


def _adapter_error(adapter, exception, message="boom"):
    return {
        "ok": False,
        "error": {"name": "HostAdapterError", "code": "adapter_error", "adapter": adapter, "label": "n1",
                  "exception": exception, "message": f"{exception}: {message}"},
        "trace": [_call(adapter, exception, message)],
    }


@pytest.mark.parametrize("exception", ["ChatError", "URLError", "ConnectionResetError", "TimeoutError"])
@pytest.mark.parametrize("adapter", ["runNode", "runJudge"])
def test_transport_failure_in_a_model_adapter_is_infra(adapter, exception):
    result = _adapter_error(adapter, exception)
    assert _infra_failure(result)
    assert _output_of(result) == ("infra_error", None)


def test_host_crash_is_infra():
    result = {"ok": False, "error": {"name": "HostCrashed", "message": "node exited"}, "trace": []}
    assert _output_of(result) == ("infra_error", None)


def test_unparseable_judge_answer_is_the_workflows_failure():
    result = _adapter_error("runJudge", "ValueError", "reply matches none of the answers")
    assert _infra_failure(result) is None
    assert _output_of(result)[0] != "infra_error"


@pytest.mark.parametrize(
    "error",
    [
        {"name": "HostAdapterError", "code": "effect_failed", "adapter": "runEffect", "exception": "ToolError"},
        {"name": "HostAdapterError", "code": "effect_failed", "adapter": "runEffect", "exception": "ConnectionError"},
        {"name": "LimitExceeded", "code": "limit_exceeded"},
        {"name": "WorkflowError", "code": "output_invalid"},
        {"name": "TimeoutError", "message": "run took longer than 30 s; the host was restarted"},
        {"name": "escalated", "message": "needs review"},
    ],
)
def test_workflow_side_failures_are_graded(error):
    result = {"ok": False, "error": error, "trace": []}
    assert _infra_failure(result) is None
    assert _output_of(result)[0] != "infra_error"


def test_a_graded_code_wins_over_an_earlier_retried_transport_error_in_the_trace():
    result = {
        "ok": False,
        "error": {"name": "WorkflowError", "code": "output_invalid"},
        "trace": [_call("runNode", "ChatError")],
    }
    assert _infra_failure(result) is None


def test_bridge_without_codes_falls_back_to_the_trace():
    result = {"ok": False, "error": {"rpc_code": -32000, "message": "adapter failed"}, "trace": [_call("runNode", "ChatError")]}
    assert _infra_failure(result)
    result["trace"] = [_call("runJudge", "ValueError")]
    assert _infra_failure(result) is None


def test_completed_run_is_never_infra_even_after_a_retried_call():
    result = {"ok": True, "output": {"x": 1}, "trace": [_call("runNode", "ChatError")]}
    assert _output_of(result) == ("complete", {"x": 1})
