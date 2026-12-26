"""Offline YAML validation and CLI client setup. Never serialize resolved credentials."""

import os
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import yaml

from verigen_rl.data import OpenAICompatibleGenerator
from verigen_rl.data._ledger import settings
from verigen_rl.data.dataset_builder import _TRAIN
from verigen_rl.data.generators import check_training_host

SYNTHETIC = re.compile("fixture|synthetic|smoke|tiny|mock|dummy|random", re.IGNORECASE)
LOOPBACK = {"127.0.0.1", "::1"}
_FIELDS = {"generators", "teacher", "held_out", "ood", "samples", "dev_limits", "distill_limit", "concurrency"}


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError("duplicate provider setting")
        return result


def load_yaml(path: Path) -> dict:
    """Reject malformed or ambiguous input without echoing a YAML line on failure."""
    try:
        cfg = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
    except (yaml.YAMLError, ValueError, TypeError, OverflowError):
        raise ValueError("invalid or duplicate provider YAML") from None
    if not isinstance(cfg, dict) or cfg.keys() - _FIELDS:
        raise ValueError("unexpected provider configuration fields")
    concurrency(cfg)
    return cfg


def concurrency(cfg: dict) -> int:
    n = cfg.get("concurrency", 4)
    if type(n) is not int or not 1 <= n <= 32:
        raise ValueError("concurrency must be an integer in [1, 32]")
    return n


def provider(spec: dict, *, ood: bool = False, allow_remote_ood: bool = False, resolve: bool = True) -> OpenAICompatibleGenerator:
    """Default to training policy, including for direct callers of the pipeline factory."""
    if not isinstance(spec, dict) or "api_key" in spec or "client" in spec:
        raise ValueError("credentials must use key_env, never inline values or clients")
    options = spec.copy()
    key = options.pop("key_env", None)
    if key is not None and (not isinstance(key, str) or not re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", key)):
        raise ValueError("invalid key_env name")
    try:
        url = httpx.URL(options["base_url"])
    except (httpx.InvalidURL, KeyError, TypeError, ValueError):
        raise ValueError("invalid provider base_url") from None
    if not ood:
        check_training_host(url.host)
    elif url.host not in LOOPBACK:
        if not allow_remote_ood:
            raise ValueError("OOD sampling requires a literal loopback endpoint unless --allow-remote-ood is set")
        if url.scheme != "https" or not key:
            raise ValueError("remote OOD requires HTTPS and key_env")
    try:
        model = OpenAICompatibleGenerator(**options)
    except (TypeError, OverflowError, httpx.InvalidURL):
        raise ValueError("invalid provider fields") from None
    if model.model is not None and (not isinstance(model.model, str) or not re.fullmatch(r"\S+", model.model)):
        raise ValueError("invalid provider model")
    if any(SYNTHETIC.search(s) for s in (model.generator_id, model.model or "", model.revision)):
        raise ValueError("synthetic provider forbidden")
    if resolve and key:
        model.api_key = os.getenv(key)
        if not model.api_key or not re.fullmatch(r"[!-~]+", model.api_key):
            raise ValueError("missing or malformed provider credential in environment")
    return model


def reserved(pool: dict, teacher: dict) -> tuple[set[str], set[str]]:
    """Compare both registry IDs and API names, including aliases of the teacher."""
    seen = set()
    if not pool["models"]:
        raise ValueError("missing sampling providers")
    for model in [*pool["models"], teacher["teacher"]]:
        ids = {model["generator_id"], model.get("api_model") or model["generator_id"]}
        if model["backend"] not in {"OpenAICompatibleGenerator", "TransformersGenerator"} or any(
            SYNTHETIC.search(k) for k in (*ids, model["revision"], model.get("model_path") or "")
        ):
            raise ValueError("synthetic upstream provider")
        seen.update(k.casefold() for k in ids)
    held = set(pool["held_out"])
    if not held or any(not k or k.casefold() in seen or SYNTHETIC.search(k) for k in held):
        raise ValueError("reserve a generator distinct from training and teacher")
    return held, seen


def check_ood(model: OpenAICompatibleGenerator, held: set[str], used: set[str]) -> None:
    if model.generator_id not in held or {model.generator_id.casefold(), (model.model or model.generator_id).casefold()} & used:
        raise ValueError("unexpected OOD provider or training alias")


def validate(cfg: dict, *, require_ood: bool = False) -> None:
    """Check every role before either development stage, without creating a client."""
    concurrency(cfg)
    generators, held = cfg.get("generators"), cfg.get("held_out")
    if not isinstance(generators, list) or not generators or "teacher" not in cfg:
        raise ValueError("expected generators and teacher")
    if not isinstance(held, list) or not all(isinstance(k, str) and re.fullmatch(r"\S+", k) for k in held):
        raise ValueError("expected held_out list")
    if len(set(map(str.casefold, held))) != len(held):
        raise ValueError("duplicate held_out ID")
    limits = cfg.get("dev_limits")
    if limits is not None and (not isinstance(limits, dict) or limits.keys() - _TRAIN):
        raise ValueError("invalid dev_limits")
    numbers = [cfg.get("samples", 5), *(limits or {}).values()]
    if cfg.get("distill_limit") is not None:
        numbers.append(cfg["distill_limit"])
    if any(type(n) is not int or n < 1 for n in numbers):
        raise ValueError("expected positive integer budgets")
    models = [settings(provider(g, resolve=False)) for g in generators]
    if len({m["generator_id"].casefold() for m in models}) != len(models):
        raise ValueError("duplicate generator ID")
    teacher = settings(provider(cfg["teacher"], resolve=False))
    held, used = reserved({"models": models, "held_out": held}, {"teacher": teacher})
    if require_ood or "ood" in cfg:
        check_ood(provider(cfg.get("ood"), ood=True, allow_remote_ood=True, resolve=False), held, used)


def check_providers(path: Path) -> dict[str, bool]:
    """Return only configured variable names and presence flags, including on missing keys."""
    cfg = load_yaml(path)
    validate(cfg, require_ood=True)
    specs = [*cfg["generators"], cfg["teacher"], cfg["ood"]]
    return {key: bool(os.getenv(key, "").strip()) for spec in specs if (key := spec.get("key_env"))}


@asynccontextmanager
async def pooled(models: list, n: int) -> AsyncIterator[None]:
    """One connection pool per stage. Leave caller-injected transports and fixtures untouched."""
    pending = [m for m in models if isinstance(m, OpenAICompatibleGenerator) and m.client is None]
    if not pending:
        yield
        return
    limits = httpx.Limits(max_connections=n, max_keepalive_connections=n)
    async with httpx.AsyncClient(trust_env=False, limits=limits) as client:
        for model in pending:
            model.client = client
        try:
            yield
        finally:
            for model in pending:
                model.client = None
