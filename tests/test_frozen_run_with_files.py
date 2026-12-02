"""A frozen agent called the way the web app's API example calls it (2026-12-02).

A customer's video agent runs 15-25 minutes: run_instruction_and_wait required a key the
example did not pass, gave up after 300 seconds, and said the run's id only at the end.
The wait helpers now make a key for their single request when the caller has none, wait
up to an hour, and hand the started run to ``on_start``. Offline HTTP fixtures only.
"""

import asyncio
import inspect
import json
import re
import time
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx

from flymyai.agents import (
    AgentClient,
    AsyncAgentClient,
    ExecutionStatus,
    RunDetail,
)
from flymyai.agents._resources import (
    Agents,
    AsyncAgents,
    AsyncCompilations,
    AsyncDeployments,
    AsyncRuns,
    Compilations,
    Deployments,
    Runs,
)
from tests.test_agent_client import (
    _async_client,
    _log_payload,
    _make_response,
    _run_payload,
    _sync_client,
)

ORIGIN = "https://sdk-runs.invalid"
API_KEY = "synthetic-caller-key"
RUN_ID = "won-gsfr-mxp"
APP_URL = "https://app.flymy.ai/projects/app:den-ti/promo-video"
DEPLOYMENT_ID = "6d3181eb-3176-44e2-84dd-548a828d0dbd"
RUN_INSTRUCTION = ORIGIN + "/api/v1/agents/compilations/7/run-instruction/"
DEPLOYMENT_RUN = ORIGIN + f"/api/v1/agents/deployments/{DEPLOYMENT_ID}/run/"
EXECUTION = ORIGIN + f"/api/v1/agents/executions/{RUN_ID}/"
UPLOAD = ORIGIN + "/api/v1/agents/agent-file-chat-upload/"
GENERATED_KEY = re.compile(r"[0-9a-f]{32}\Z")
WAIT_HELPERS = [
    Compilations.run_instruction_and_wait,
    AsyncCompilations.run_instruction_and_wait,
    Deployments.run_and_wait,
    AsyncDeployments.run_and_wait,
]


def started(**changes):
    return _run_payload(status="pending", app_url=APP_URL, **changes)


@pytest.fixture(autouse=True)
def http():
    with respx.mock(assert_all_mocked=True, assert_all_called=False) as router:
        yield router


def run_with(mode, method, *args, **kwargs):
    """Call one wait helper on a real client of ``mode`` over the respx router."""
    cls = AgentClient if mode == "sync" else AsyncAgentClient
    client = cls(api_key=API_KEY, base_url=ORIGIN)
    resource, name = method.split(".")
    try:
        result = getattr(getattr(client, resource), name)(*args, **kwargs)
        return asyncio.run(result) if inspect.isawaitable(result) else result
    finally:
        client.close() if mode == "sync" else asyncio.run(client.close())


# -- signatures ---------------------------------------------------------------


@pytest.mark.parametrize("helper", WAIT_HELPERS)
def test_wait_helpers_take_an_optional_key_an_hour_and_on_start(helper):
    params = inspect.signature(helper).parameters
    for name, default in (
        ("idempotency_key", None),
        ("timeout", 3600),
        ("on_start", None),
    ):
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert params[name].default == default, name


@pytest.mark.parametrize(
    "method",
    [Runs.wait, Runs.stream_events, AsyncRuns.wait, AsyncRuns.stream_events],
)
def test_runs_wait_and_stream_events_default_to_an_hour(method):
    assert inspect.signature(method).parameters["timeout"].default == 3600


@pytest.mark.parametrize(
    "method",
    [
        Agents.run,
        AsyncAgents.run,
        Compilations.run_instruction,
        AsyncCompilations.run_instruction,
        Compilations.run_live,
        AsyncCompilations.run_live,
        Deployments.run,
        AsyncDeployments.run,
    ],
)
def test_calls_that_return_at_once_still_require_the_callers_key(method):
    param = inspect.signature(method).parameters["idempotency_key"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is inspect.Parameter.empty


def test_run_live_without_a_key_fails_before_http():
    client = MagicMock()
    with pytest.raises(TypeError, match="idempotency_key"):
        cast(Any, Compilations(client).run_live)("agent-id")
    with pytest.raises(TypeError, match="idempotency_key"):
        cast(Any, AsyncCompilations(client).run_live)("agent-id")
    client._request.assert_not_called()


# -- run_instruction_and_wait as the web app's example calls it ---------------


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_run_instruction_and_wait_without_a_key_runs_once_per_call(mode, http):
    route = http.post(RUN_INSTRUCTION).mock(
        return_value=httpx.Response(200, json=started())
    )
    http.get(EXECUTION).mock(
        return_value=httpx.Response(
            200, json=_run_payload(status="completed", agent_result={"video": "v.mp4"})
        )
    )
    first = run_with(
        mode,
        "compilations.run_instruction_and_wait",
        7,
        variables={"video_url": "https://files.example.test/clip.mp4"},
        poll_interval=0,
    )
    run_with(mode, "compilations.run_instruction_and_wait", 7, poll_interval=0)

    assert first.status == ExecutionStatus.COMPLETED
    assert first.output == {"video": "v.mp4"}
    keys = [call.request.headers["Idempotency-Key"] for call in route.calls]
    assert len(keys) == 2 and keys[0] != keys[1]
    assert all(GENERATED_KEY.match(key) for key in keys)
    assert json.loads(route.calls[0].request.content) == {
        "variables": {"video_url": "https://files.example.test/clip.mp4"}
    }


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_callers_key_is_sent_unchanged(mode, http):
    route = http.post(RUN_INSTRUCTION).mock(
        return_value=httpx.Response(200, json=started())
    )
    http.get(EXECUTION).mock(
        return_value=httpx.Response(200, json=_run_payload(status="completed"))
    )
    for _ in range(2):  # a retry of the whole call keeps the caller's key
        run_with(
            mode,
            "compilations.run_instruction_and_wait",
            7,
            idempotency_key="promo-clip-2026-12-02",
            poll_interval=0,
        )
    assert [c.request.headers["Idempotency-Key"] for c in route.calls] == [
        "promo-clip-2026-12-02",
        "promo-clip-2026-12-02",
    ]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_an_invalid_key_still_fails_before_http(mode, http):
    with pytest.raises(ValueError, match="idempotency_key"):
        run_with(mode, "compilations.run_instruction_and_wait", 7, idempotency_key=" k")
    assert len(http.calls) == 0


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_on_start_gets_the_started_run_before_the_wait(mode, http):
    seen = []
    http.post(RUN_INSTRUCTION).mock(return_value=httpx.Response(200, json=started()))

    def poll(request):
        seen.append("poll")
        return httpx.Response(200, json=_run_payload(status="completed"))

    http.get(EXECUTION).mock(side_effect=poll)

    result = run_with(
        mode,
        "compilations.run_instruction_and_wait",
        7,
        on_start=lambda run: seen.append(run),
        poll_interval=0,
    )
    run = seen[0]
    assert isinstance(run, RunDetail)
    assert (run.id, run.app_url, run.status) == (
        RUN_ID,
        APP_URL,
        ExecutionStatus.PENDING,
    )
    assert seen[1:] == ["poll"]
    # a later read has no app_url: it is in the answer that started the run
    assert result.app_url is None


def test_async_on_start_may_be_a_coroutine_function(http):
    seen = []
    http.post(RUN_INSTRUCTION).mock(return_value=httpx.Response(200, json=started()))

    def poll(request):
        seen.append("poll")
        return httpx.Response(200, json=_run_payload(status="completed"))

    http.get(EXECUTION).mock(side_effect=poll)

    async def on_start(run):
        await asyncio.sleep(0)
        seen.append(("started", run.id, run.app_url))

    run_with(
        "async",
        "compilations.run_instruction_and_wait",
        7,
        on_start=on_start,
        poll_interval=0,
    )
    assert seen == [("started", RUN_ID, APP_URL), "poll"]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_an_error_in_on_start_ends_the_call_before_the_wait(mode, http):
    http.post(RUN_INSTRUCTION).mock(return_value=httpx.Response(200, json=started()))
    poll = http.get(EXECUTION).mock(
        return_value=httpx.Response(200, json=_run_payload(status="completed"))
    )

    def on_start(run):
        raise RuntimeError("cannot save " + run.id)

    with pytest.raises(RuntimeError, match=RUN_ID):
        run_with(mode, "compilations.run_instruction_and_wait", 7, on_start=on_start)
    assert poll.call_count == 0


# -- deployments.run_and_wait -------------------------------------------------


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_deployment_run_and_wait_makes_a_key_and_calls_on_start(mode, http):
    route = http.post(DEPLOYMENT_RUN).mock(
        return_value=httpx.Response(200, json=_run_payload(status="pending"))
    )
    http.get(EXECUTION).mock(
        return_value=httpx.Response(200, json=_run_payload(status="completed"))
    )
    seen = []
    result = run_with(
        mode,
        "deployments.run_and_wait",
        DEPLOYMENT_ID,
        external_user_id="customer-42",
        on_start=seen.append,
        poll_interval=0,
    )
    assert result.status == ExecutionStatus.COMPLETED
    assert [run.id for run in seen] == [RUN_ID]
    assert seen[0].app_url is None  # a deployment run has no owner page
    request = route.calls[0].request
    assert GENERATED_KEY.match(request.headers["Idempotency-Key"])
    assert json.loads(request.content) == {"external_user_id": "customer-42"}


def test_deployment_run_and_wait_sends_the_callers_key(http):
    route = http.post(DEPLOYMENT_RUN).mock(
        return_value=httpx.Response(200, json=_run_payload(status="pending"))
    )
    http.get(EXECUTION).mock(
        return_value=httpx.Response(200, json=_run_payload(status="completed"))
    )
    run_with(
        "sync",
        "deployments.run_and_wait",
        DEPLOYMENT_ID,
        external_user_id="customer-42",
        idempotency_key="customer-42-q3",
        poll_interval=0,
    )
    assert route.calls[0].request.headers["Idempotency-Key"] == "customer-42-q3"


# -- a run longer than the old 300 seconds ------------------------------------


def test_wait_outlasts_five_minutes_by_default():
    mock_http = MagicMock()
    mock_http.request.side_effect = [
        _make_response(_run_payload(status="running")),
        _make_response(_run_payload(status="running")),
        _make_response(_run_payload(status="completed", agent_result={"ok": 1})),
    ]
    client = _sync_client(mock_http)
    # deadline at 0; 20 and 25 minutes into the run it is still running
    with patch("time.sleep"), patch("time.monotonic", side_effect=[0, 1200, 1500]):
        result = client.runs.wait(RUN_ID)
    assert result.output == {"ok": 1}


def test_wait_still_raises_after_its_hour():
    mock_http = MagicMock()
    mock_http.request.return_value = _make_response(_run_payload(status="running"))
    client = _sync_client(mock_http)
    with patch("time.sleep"), patch("time.monotonic", side_effect=[0, 3600]):
        with pytest.raises(TimeoutError, match=f"Run {RUN_ID} did not complete"):
            client.runs.wait(RUN_ID)


def test_stream_events_outlasts_five_minutes_by_default():
    logs = [_log_payload(id=i, label=f"Step {i}") for i in (1, 2, 3)]
    mock_http = MagicMock()
    mock_http.request.side_effect = [
        _make_response(_run_payload(status="running", logs=logs[:1])),
        _make_response(_run_payload(status="running", logs=logs[:2])),
        _make_response(_run_payload(status="completed", logs=logs)),
    ]
    client = _sync_client(mock_http)
    with patch("time.sleep"), patch("time.monotonic", side_effect=[0, 400, 1300]):
        events = list(client.runs.stream_events(RUN_ID))
    assert [(event.id, event.label) for event in events] == [
        (1, "Step 1"),
        (2, "Step 2"),
        (3, "Step 3"),
    ]


def test_stream_events_ends_quietly_after_its_timeout():
    mock_http = MagicMock()
    mock_http.request.return_value = _make_response(
        _run_payload(status="running", logs=[_log_payload(id=1)])
    )
    client = _sync_client(mock_http)
    with patch("time.sleep"), patch("time.monotonic", side_effect=[0, 3600]):
        events = list(client.runs.stream_events(RUN_ID))
    assert [event.id for event in events] == [1]


@pytest.mark.asyncio
async def test_async_wait_and_stream_events_outlast_five_minutes():
    mock_http = AsyncMock()
    mock_http.request.side_effect = [
        _make_response(_run_payload(status="running")),
        _make_response(_run_payload(status="completed")),
        _make_response(_run_payload(status="running", logs=[_log_payload(id=1)])),
        _make_response(
            _run_payload(
                status="completed", logs=[_log_payload(id=1), _log_payload(id=2)]
            )
        ),
    ]
    client = _async_client(mock_http)
    with patch("asyncio.sleep", new_callable=AsyncMock), patch(
        "time.monotonic", side_effect=[0, 900, 0, 900]
    ):
        result = await client.runs.wait(RUN_ID)
        events = [event async for event in client.runs.stream_events(RUN_ID)]
    assert result.status == ExecutionStatus.COMPLETED
    assert [event.id for event in events] == [1, 2]


# -- answer fields --------------------------------------------------------------


def test_app_url_and_step_labels_are_read_and_default_when_absent():
    with_url = RunDetail(**started(logs=[_log_payload(label="Search web")]))
    assert with_url.app_url == APP_URL
    assert with_url.logs[0].label == "Search web"
    plain = RunDetail(**_run_payload(logs=[_log_payload()]))
    assert plain.app_url is None
    assert plain.logs[0].label == ""


def test_run_instruction_returns_the_app_url():
    mock_http = MagicMock()
    mock_http.request.return_value = _make_response(started())
    run = _sync_client(mock_http).compilations.run_instruction(
        7, idempotency_key="promo-clip-2026-12-02"
    )
    assert (run.id, run.app_url) == (RUN_ID, APP_URL)


# -- the README section, run as written ---------------------------------------


def readme_example() -> str:
    readme = Path(__file__).resolve().parents[1] / "README.md"
    section = readme.read_text(encoding="utf-8").split(
        "### Run a frozen agent with your own files", 1
    )[1]
    return section.split("```python\n", 1)[1].split("```", 1)[0]


def test_the_readme_example_runs_as_written(http, tmp_path, monkeypatch, capsys):
    clip_link = "https://agent-files.example.test/agent-files/7/a/clip.mp4"
    logo_link = "https://agent-files.example.test/agent-files/7/b/logo.png"
    monkeypatch.chdir(tmp_path)
    (tmp_path / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setenv("FLYMYAI_API_KEY", API_KEY)
    monkeypatch.setenv("FLYMYAI_AGENTS_BASE_URL", ORIGIN)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    def stored(request):
        part = request.content.split(b'filename="')[1].split(b'"')[0].decode()
        link = clip_link if part == "clip.mp4" else logo_link
        return httpx.Response(
            201,
            json={"id": 1, "external_id": "e", "public_url": link},
        )

    uploads = http.post(UPLOAD).mock(side_effect=stored)
    start = http.post(ORIGIN + "/api/v1/agents/compilations/1234/run-instruction/")
    start.mock(return_value=httpx.Response(200, json=started()))
    steps = [
        _log_payload(id=1, label="Read inputs", created_at="2026-12-02T10:00:01Z"),
        _log_payload(id=2, label="Generate video", created_at="2026-12-02T10:14:30Z"),
    ]
    done = _run_payload(
        status="completed", logs=steps, agent_result={"video_url": "https://v/1.mp4"}
    )
    http.get(EXECUTION).mock(
        side_effect=[
            httpx.Response(200, json=_run_payload(status="running", logs=steps[:1])),
            httpx.Response(200, json=done),
            httpx.Response(200, json=done),
        ]
    )

    exec(compile(readme_example(), "README.md", "exec"), {})

    assert uploads.call_count == 2
    request = start.calls[0].request
    assert request.headers["Idempotency-Key"] == "promo-clip-2026-12-02"
    assert json.loads(request.content) == {
        "variables": {"video_url": clip_link, "logo_url": logo_link}
    }
    assert capsys.readouterr().out.splitlines() == [
        f"Run {RUN_ID} - {APP_URL}",
        "10:00:01 Read inputs",
        "10:14:30 Generate video",
        "completed None",
        "{'video_url': 'https://v/1.mp4'}",
    ]
