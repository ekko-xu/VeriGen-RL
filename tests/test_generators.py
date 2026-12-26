"""Exercise the offline chat transport and local model configuration boundary."""

import asyncio
import json

import httpx
import pytest

from verigen_rl.data.generators import Generation, OpenAICompatibleGenerator, TransformersGenerator

META = {"generator_id": "example", "revision": "rev-1"}
CHAT = {"choices": [{"message": {"content": "    return value\n"}}]}
USAGE = {"usage": {"prompt_tokens": 8, "completion_tokens": 4}}


@pytest.mark.parametrize(
    "url,field,seed_supported",
    [
        ("https://api.openai.com/v1", "max_completion_tokens", True),
        ("https://api.deepseek.com/", "max_tokens", False),
        ("http://127.0.0.1:8000/v1/", "max_tokens", True),
    ],
)
def test_chat_profiles(url: str, field: str, seed_supported: bool) -> None:
    async def check() -> None:
        def serve(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert str(request.url) == url.rstrip("/") + "/chat/completions"
            assert request.headers["authorization"] == "Bearer fixture-secret"
            payload = json.loads(request.content)
            expected = {
                "model": "model-x",
                "messages": [{"role": "user", "content": "test input"}],
                "temperature": 0.25,
                field: 17,
            }
            if seed_supported:
                expected["seed"] = 21
            assert payload == expected
            return httpx.Response(200, json=CHAT | USAGE)

        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            chat = OpenAICompatibleGenerator(
                **META,
                model="model-x",
                base_url=url,
                api_key="fixture-secret",
                temperature=0.25,
                max_new_tokens=17,
                client=client,
            )
            assert "fixture-secret" not in repr(chat)
            assert await chat.generate("test input", seed=21) == Generation(
                "    return value\n", 8, 4
            )
            assert not client.is_closed

    asyncio.run(check())


@pytest.mark.parametrize(
    "body",
    [
        CHAT,
        USAGE,
        CHAT | {"usage": {"prompt_tokens": 8}},
        CHAT | {"usage": {"prompt_tokens": 8, "completion_tokens": True}},
        {"choices": []} | USAGE,
        {"choices": CHAT["choices"] * 2} | USAGE,
        {"choices": [{"message": {"content": None}}]} | USAGE,
    ],
)
def test_chat_malformed_responses_are_not_solutions(body: dict) -> None:
    async def check() -> None:
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
        async with httpx.AsyncClient(transport=transport) as client:
            chat = OpenAICompatibleGenerator(
                **META, client=client, base_url="http://localhost:8000/v1"
            )
            with pytest.raises(ValueError, match="invalid chat response"):
                await chat.generate("test", seed=1)

    asyncio.run(check())


@pytest.mark.parametrize("status", [307, 401, 429, 500])
def test_error_never_includes_response_or_credential(status: int) -> None:
    async def check() -> None:
        def serve(request: httpx.Request) -> httpx.Response:
            assert request.url.host == "mock.invalid"
            return httpx.Response(
                status, text="sensitive payload", headers={"Location": "https://other.invalid"}
            )

        transport = httpx.MockTransport(serve)
        async with httpx.AsyncClient(transport=transport, follow_redirects=True) as client:
            chat = OpenAICompatibleGenerator(
                **META, client=client, base_url="https://mock.invalid", api_key="fixture-secret"
            )
            with pytest.raises(RuntimeError) as exc:
                await chat.generate("test", seed=1)
            assert str(exc.value) == f"chat endpoint returned HTTP {status}"

    asyncio.run(check())


@pytest.mark.parametrize(
    "url",
    [
        "https://secret@example.invalid/v1",
        "https://other.invalid/v1?token=unsafe",
        "http://remote.invalid/v1",
        "file:///v1",
        "",
    ],
)
def test_no_credential_bearing_urls_or_insecure_remote(url: str) -> None:
    with pytest.raises(ValueError):
        OpenAICompatibleGenerator(**META, base_url=url)


@pytest.mark.parametrize(
    "args",
    [
        ("", 1, 2),
        (" ", 0, 0),
        ("result", -1, 2),
        ("result", 0, -1),
        ("result", 1.5, 2),
        ("result", 1, None),
        ("result", True, 2),
    ],
)
def test_generation_must_have_text_and_real_counts(args: tuple) -> None:
    with pytest.raises(ValueError):
        Generation(*args)


@pytest.mark.parametrize(
    "change",
    [
        {"model": object()},
        {"tokenizer": object()},
        {"temperature": float("nan")},
        {"device": "mps"},
        {"max_new_tokens": 0},
        {"revision": "non immutable"},
    ],
)
def test_local_config_is_checked_before_loading(change: dict) -> None:
    with pytest.raises(ValueError):
        TransformersGenerator(**(META | change), model_path="/no-checkpoint")


def test_local_request_validation_is_lazy_and_cpu_by_default() -> None:
    model = TransformersGenerator(**META, model_path="/no-checkpoint")
    assert model.device == "cpu" and model.model is model.tokenizer is None
    with pytest.raises(ValueError, match="seed"):
        asyncio.run(model.generate("test", seed=2**32))
    with pytest.raises(ValueError, match="empty prompt"):
        asyncio.run(model.generate(" ", seed=1))
    assert model.model is model.tokenizer is None
