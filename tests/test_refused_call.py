"""A refused prediction is caught by both names: the error of a prediction and the group."""

import asyncio
import pickle

import httpx
import pytest
import respx

import flymyai
from flymyai import FlyMyAIExceptionGroup, FlyMyAIPredictException
from flymyai.utils.utils import aretryable_callback, retryable_callback

# as the gateway answers a wrong key
REFUSED = httpx.Response(
    403,
    headers={"content-type": "text/event-stream", "x-should-retry": "false"},
    content=b'data: {"detail":"Forbidden","status_code":403}\n\n',
)
CALL = dict(apikey="fly-test", model="flymyai/some-model", payload={"prompt": "hi"})


@respx.mock
def test_run_raises_a_predict_exception_with_the_last_answer():
    route = respx.post(url__regex=r".*/some-model/predict$").mock(return_value=REFUSED)
    with pytest.raises(FlyMyAIPredictException) as caught:
        flymyai.run(**CALL)
    assert route.called
    error = caught.value
    assert isinstance(error, FlyMyAIExceptionGroup)
    assert error.response.status_code == 403
    assert error.response is error.errors[-1].response
    assert "403" in str(error) and str(error) == error.msg == error.message


@respx.mock
def test_async_run_raises_it_too():
    respx.post(url__regex=r".*/some-model/predict$").mock(return_value=REFUSED)
    with pytest.raises(FlyMyAIPredictException) as caught:
        asyncio.run(flymyai.async_run(**CALL))
    assert isinstance(caught.value, FlyMyAIExceptionGroup)
    assert caught.value.response.status_code == 403


def test_a_group_from_the_call_itself_is_not_wrapped_again():
    group = FlyMyAIExceptionGroup([ValueError("bad answer")])
    assert group.response is None and group.requires_retry is False

    def call():
        raise group

    async def acall():
        raise group

    classes = (3, FlyMyAIPredictException, FlyMyAIExceptionGroup)
    with pytest.raises(FlyMyAIExceptionGroup) as caught:
        retryable_callback(call, *classes)
    assert caught.value is group
    with pytest.raises(FlyMyAIExceptionGroup) as caught:
        asyncio.run(aretryable_callback(acall, *classes))
    assert caught.value is group


def test_a_group_survives_a_worker_process():
    group = FlyMyAIExceptionGroup([ValueError("one"), ValueError("two")])
    copy = pickle.loads(pickle.dumps(group))
    assert str(copy) == str(group) == "FlyMyAI exception history: one;two"
    assert [str(error) for error in copy.errors] == ["one", "two"]
