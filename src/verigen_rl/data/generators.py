"""One asynchronous generation interface for chat endpoints and local causal LMs."""

import asyncio
import math
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Literal, Protocol

import httpx


@dataclass(frozen=True)
class Generation:
    """One exact response and its measured usage, without inferred token counts."""

    text: str
    prompt_tokens: int
    completion_tokens: int

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("empty generation")
        if any(type(n) is not int or n < 0 for n in (self.prompt_tokens, self.completion_tokens)):
            raise ValueError("invalid token counts")


class Generator(Protocol):
    """The caller supplies a seed per request and owns concurrency and persistence."""

    generator_id: str
    revision: str
    temperature: float

    async def generate(self, prompt: str, *, seed: int) -> Generation: ...


@dataclass(kw_only=True)
class _Settings:
    generator_id: str
    revision: str
    temperature: float = 0.7
    max_new_tokens: int = 512

    def __post_init__(self) -> None:
        for name in (self.generator_id, self.revision):
            if not isinstance(name, str) or not name or any(c.isspace() for c in name):
                raise ValueError("expected a non-empty generator ID and revision without spaces")
        if type(self.temperature) not in (int, float) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be in [0, 2]")
        if type(self.max_new_tokens) is not int or self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")


def _messages(prompt: str, seed: int) -> list[dict[str, str]]:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("expected an unsigned 32-bit seed")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("empty prompt")
    return [{"role": "user", "content": prompt}]


@dataclass(kw_only=True)
class OpenAICompatibleGenerator(_Settings):
    """Chat Completions for OpenAI, DeepSeek and local vLLM.

    Pass an externally managed AsyncClient for connection pooling. The base URL
    includes any API version prefix. Remote seed support is provider-dependent.
    """

    base_url: str
    model: str | None = None
    api_key: str | None = field(default=None, repr=False)
    client: httpx.AsyncClient | None = field(default=None, repr=False)
    timeout: float = 90.0
    send_seed: bool | None = None
    token_field: Literal["max_tokens", "max_completion_tokens"] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        url = httpx.URL(self.base_url)
        local = url.host in {"127.0.0.1", "localhost", "::1"}
        if not url.host or not (url.scheme == "https" or (local and url.scheme == "http")):
            raise ValueError("use an HTTPS endpoint or a loopback HTTP server")
        if url.userinfo or url.query or url.fragment:
            raise ValueError("pass credentials separately from the endpoint")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("invalid HTTP timeout")
        if self.token_field is None:
            self.token_field = (
                "max_completion_tokens" if url.host == "api.openai.com" else "max_tokens"
            )
        if self.token_field not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("unsupported token budget field")
        if self.send_seed is None:
            self.send_seed = url.host != "api.deepseek.com"

    async def generate(self, prompt: str, *, seed: int) -> Generation:
        """Fail on transport or accounting errors instead of manufacturing a label."""
        payload = {
            "model": self.model or self.generator_id,
            "messages": _messages(prompt, seed),
            "temperature": self.temperature,
            self.token_field: self.max_new_tokens,
        }
        if self.send_seed:
            payload["seed"] = seed
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        client = self.client or httpx.AsyncClient(trust_env=False)
        try:
            response = await client.post(
                self.base_url.rstrip("/") + "/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.timeout,
                follow_redirects=False,
            )
        finally:
            if self.client is None:
                await client.aclose()
        if not response.is_success:
            raise RuntimeError(f"chat endpoint returned HTTP {response.status_code}")
        try:
            data = response.json()
            (choice,) = data["choices"]
            usage = data["usage"]
            return Generation(
                choice["message"]["content"], usage["prompt_tokens"], usage["completion_tokens"]
            )
        except (ValueError, KeyError, TypeError):
            raise ValueError("invalid chat response or missing token usage") from None


# Torch's sampling RNG is process-wide. Serialize local calls across instances,
# including work that may still be finishing after its async caller was cancelled.
_TORCH_LOCK = Lock()


@dataclass(kw_only=True)
class TransformersGenerator(_Settings):
    """Load local files on first use or use an injected tokenizer and causal LM."""

    model_path: str | None = None
    tokenizer: Any = field(default=None, repr=False)
    model: Any = field(default=None, repr=False)
    device: Literal["cpu", "cuda"] = "cpu"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.device not in ("cpu", "cuda"):
            raise ValueError("expected cpu or cuda")
        if (self.model is None) != (self.tokenizer is None):
            raise ValueError("provide both tokenizer and model")
        if self.model is None and not self.model_path:
            raise ValueError("a local model path or loaded model/tokenizer pair is required")

    async def generate(self, prompt: str, *, seed: int) -> Generation:
        """Keep local decoding off the event loop and never download a checkpoint."""
        messages = _messages(prompt, seed)
        return await asyncio.to_thread(self._decode, messages, seed)

    def _decode(self, messages: list[dict[str, str]], seed: int) -> Generation:
        import torch

        devices = [torch.cuda.current_device()] if self.device == "cuda" else []
        with _TORCH_LOCK, torch.random.fork_rng(devices=devices), torch.inference_mode():
            if self.model is None:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                opts = {
                    "revision": self.revision,
                    "local_files_only": True,
                    "trust_remote_code": False,
                }
                tokenizer = AutoTokenizer.from_pretrained(self.model_path, **opts)
                model = AutoModelForCausalLM.from_pretrained(self.model_path, dtype="auto", **opts)
                self.model, self.tokenizer = model.to(self.device).eval(), tokenizer
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            if self.tokenizer.chat_template:
                inputs = self.tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
                )
            else:
                inputs = self.tokenizer(
                    messages[0]["content"], return_tensors="pt", return_token_type_ids=False
                )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            prompt_tokens = inputs["input_ids"].shape[-1]
            kwargs = {"temperature": self.temperature} if self.temperature else {}
            generated = self.model.generate(
                **inputs,
                **kwargs,
                do_sample=bool(self.temperature),
                max_new_tokens=self.max_new_tokens,
                return_dict_in_generate=False,
            )
            tail = generated[0, prompt_tokens:]
            text = self.tokenizer.decode(tail, skip_special_tokens=True)
            return Generation(text, prompt_tokens, tail.numel())
