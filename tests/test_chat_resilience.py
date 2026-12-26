"""All requests here use an in-memory HTTP transport. No external service is contacted."""

import asyncio
import json
from email.utils import formatdate

import httpx
import pytest

from verigen_rl.data import generators
from verigen_rl.data._ledger import journal, settings
from verigen_rl.data.generators import Generation, OpenAICompatibleGenerator

OPTIONS = {"generator_id": "deepseek-reasoner", "revision": "r1", "base_url": "https://api.deepseek.com/v1"}
ANSWER = {"choices": [{"message": {"content": "completed"}}], "usage": {"prompt_tokens": 11, "completion_tokens": 29}}


@pytest.fixture
def sleeps(monkeypatch):
    times = []

    async def record(delay):
        times.append(delay)

    monkeypatch.setattr(asyncio, "sleep", record)
    return times


def run(handler, **options):
    async def send():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = OpenAICompatibleGenerator(**OPTIONS, client=client, **options)
            return await model.generate("public question", seed=6)

    return asyncio.run(send())


@pytest.mark.parametrize("transient", [429, 500, 502, 503, 504, httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError])
def test_retry_budget_and_same_payload(transient, sleeps):
    bodies = []

    def mock(request):
        bodies.append(request.content)
        if len(bodies) == 6:
            return httpx.Response(200, json=ANSWER)
        if type(transient) is int:
            return httpx.Response(transient)
        raise transient("transport trouble")

    assert run(mock) == Generation("completed", 11, 29)
    assert len(bodies) == 6 and len(set(bodies)) == 1 and len(sleeps) == 5
    assert all(0.25 * 2**i <= t <= 0.5 * 2**i for i, t in enumerate(sleeps))


@pytest.mark.parametrize("hint", ["9", "9.5", "date", "bad"])
def test_retry_after_delay(hint, sleeps, monkeypatch):
    monkeypatch.setattr(generators.time, "time", lambda: 1_700_000_000)
    header = formatdate(1_700_000_009, usegmt=True) if hint == "date" else hint

    def mock(_):
        if not sleeps:
            return httpx.Response(429, headers={"Retry-After": header})
        return httpx.Response(200, json=ANSWER)

    assert run(mock).text == "completed"
    assert len(sleeps) == 1
    if hint == "bad":
        assert 0.25 <= sleeps[0] <= 0.5
    else:
        assert sleeps == [9.5 if hint == "9.5" else 9]


def test_long_server_hold_stops_instead_of_retrying_early(sleeps):
    with pytest.raises(RuntimeError, match="Retry-After"):
        run(lambda _: httpx.Response(503, headers={"Retry-After": "121"}))
    assert sleeps == []


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422, 307, 429, 504, None])
def test_permanent_and_exhausted_errors_are_safe(status, sleeps):
    def error(_):
        if status is None:
            raise httpx.PoolTimeout("sensitive diagnostic")
        return httpx.Response(status, text="sensitive diagnostic")

    with pytest.raises(RuntimeError) as failure:
        run(error)
    assert len(sleeps) == (5 if status in (429, 504, None) else 0)
    assert "sensitive" not in str(failure.value)


@pytest.mark.parametrize("send", [None, True, False])
def test_reasoner_records_temperature_separately_from_wire(send):
    captured = []

    async def send_request():
        def handler(request):
            captured.append(json.loads(request.content))
            return httpx.Response(200, json=ANSWER)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            chat = OpenAICompatibleGenerator(**OPTIONS, client=client, send_temperature=send, max_new_tokens=4096, temperature=0.45)
            assert settings(chat)["send_temperature"] is (send is not False)
            assert settings(chat)["temperature"] == 0.45
            await chat.generate("question", seed=11)

    asyncio.run(send_request())
    (body,) = captured
    assert ("temperature" in body) == (send is not False)
    assert body["max_tokens"] == 4096 and "seed" not in body


@pytest.mark.parametrize("value", ["", "  ", None])
def test_reasoning_tokens_never_replace_final_content(value, sleeps):
    choice = {"message": {"reasoning_content": "private", "content": value}, "finish_reason": "length"}
    with pytest.raises(ValueError, match="truncation.*max_new_tokens"):
        run(lambda _: httpx.Response(200, json=ANSWER | {"choices": [choice]}))
    assert not sleeps


@pytest.mark.parametrize("stage", ["teacher", "pool"])
def test_training_journal_blocks_direct_openai_clients(stage, tmp_path):
    async def send():
        transport = httpx.MockTransport(lambda _: pytest.fail("forbidden request"))
        async with httpx.AsyncClient(transport=transport) as client:
            model = OpenAICompatibleGenerator(**(OPTIONS | {"base_url": "https://sub.api.openai.com./v1"}), client=client)
            with journal(tmp_path, stage, {"mode": "synthetic_smoke"}) as log, pytest.raises(ValueError, match="non-distillation"):
                await log.call("id", model, "public question", 0)

    asyncio.run(send())
