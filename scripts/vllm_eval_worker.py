"""Offline vLLM child and native Judge client. Only token IDs cross the scoring pipe.

The child can use a different Python minor version, torch wheel and transformers.
Prompt construction, full-token decoding (including the stop token), XML parsing,
checkpoint validation and scoring stay in the primary interpreter.
"""

import gc
import json
import os
import subprocess
import sys
import traceback
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

_LIMIT = 20_000_000_000
_CHUNK = 512
_ENV = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1"}
_FLAGS = {
    "dtype": "bfloat16",
    "max_model_len": 2048,
    "gpu_memory_utilization": 0.62,
    "enable_prefix_caching": True,
    "max_lora_rank": 32,
    "max_num_seqs": 128,
    "generation_config": "vllm",
}
_GREEDY = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": -1,
    "max_tokens": 512,
    "ignore_eos": True,
    "min_tokens": 0,
    "skip_special_tokens": False,
    "spaces_between_special_tokens": False,
}


def _generate(llm, params, adapter, prompts: list, solve: bool) -> list:
    """Validate row alignment before returning complete output tokens, not truncated output text."""
    if not 1 <= len(prompts) <= _CHUNK or type(solve) is not bool:
        raise ValueError("invalid request")
    results = llm.generate(
        [{"prompt_token_ids": ids} for ids in prompts],
        params["revision" if solve else "judge"],
        lora_request=None if solve else adapter,
        use_tqdm=False,
    )
    replies = []
    for ids, result in zip(prompts, results, strict=True):
        if list(result.prompt_token_ids) != ids or len(result.outputs) != 1 or not result.finished:
            raise ValueError("unmatched completion")
        reply = result.outputs[0]
        if reply.finish_reason not in {"stop", "length"}:
            raise ValueError("interrupted completion")
        replies.append(list(reply.token_ids))
    return replies


def _worker() -> int:
    from shared_window import protect_worker

    protect_worker()
    # Keep all engine logs (which can include model paths or user inputs) out of the JSON protocol.
    pipe = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    stage, torch = "imports", None
    try:
        import torch
        import vllm
        from vllm.lora.request import LoRARequest

        stage = "device"
        if torch.cuda.device_count() != 1 or any(os.getenv(k) != v for k, v in _ENV.items()):
            raise RuntimeError("invalid isolated worker")
        props = torch.cuda.get_device_properties(0)
        uuid = os.getenv("VERIGEN_SHARED_UUID")
        if uuid and str(props.uuid).removeprefix("GPU-").lower() != uuid.removeprefix("GPU-").lower():
            raise RuntimeError("different worker device")
        torch.cuda.set_per_process_memory_fraction(min(1.0, 18_900_000_000 / props.total_memory))
        stage = "configuration"
        spec = json.loads(sys.stdin.readline())
        runtime = spec["runtime"]
        if vllm.__version__ != runtime["version"]:
            raise ValueError("unexpected vLLM version")
        for mode in ("judge", "revision"):
            kwargs = runtime["sampling"][mode]
            stop_ids = kwargs.get("stop_token_ids")
            if (
                kwargs.get("ignore_eos") is not True
                or kwargs.get("min_tokens") != 0
                or not isinstance(stop_ids, list)
                or len(stop_ids) != 1
                or type(stop_ids[0]) is not int
                or stop_ids[0] < 0
            ):
                raise ValueError("expected single-EOS stop_token_ids with ignore_eos")
        params = {key: vllm.SamplingParams(**kwargs) for key, kwargs in runtime["sampling"].items()}
        stage = "engine"
        llm = vllm.LLM(model=spec["model"], **runtime["flags"])
        stage = "adapter"
        adapter = LoRARequest("default", 1, spec["adapter"]) if spec["adapter"] else None
        if adapter:
            llm.llm_engine.add_lora(adapter)
            if 1 not in llm.llm_engine.list_loras():
                raise RuntimeError("adapter not registered")
        stage = "ready"
        rows = []
        while True:
            peak = torch.cuda.max_memory_reserved()
            if peak >= _LIMIT:
                raise MemoryError("worker peak exceeded")
            print(json.dumps({"rows": rows, "peak_reserved": peak, "stage": stage}), file=pipe, flush=True)
            line = sys.stdin.readline()
            if not line:
                break
            stage = "generate"
            rows = _generate(llm, params, adapter, **json.loads(line))
        return 0
    except Exception as exc:
        peak = torch.cuda.max_memory_reserved() if torch is not None and torch.cuda.is_initialized() else 0
        frames = traceback.extract_tb(exc.__traceback__)
        graph = any("capture" in f.name.lower() for f in frames) or "cudagraph" in str(exc).lower().replace(" ", "")
        failure = {"error": type(exc).__name__, "stage": stage, "peak_reserved": peak, "graph": graph}
        print(json.dumps(failure), file=pipe, flush=True)
        raise
    finally:
        pipe.close()


if __name__ == "__main__":
    sys.exit(_worker())
else:
    import torch

    from verigen_rl.eval.judge import Judge
    from verigen_rl.schemas.records import read_manifest
    from verigen_rl.training.codec import STOP


def _environment() -> dict:
    # Do not inherit the caller's project imports or API credentials.
    names = {"PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_DEVICE_ORDER"}
    names.update({"CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TOKENIZERS_PARALLELISM", "XDG_CACHE_HOME"})
    return {k: v for k, v in os.environ.items() if k in names or k.startswith("VERIGEN_SHARED_")} | _ENV


def _python3(python: Path) -> str:
    supplied = Path(python).absolute()
    sibling = supplied.with_name("python3")
    if not (sibling.is_file() and supplied.is_file() and sibling.samefile(supplied)):
        raise ValueError("expected the same python3 executable in the vLLM environment")
    return str(sibling)


def _eos_token_id(model_path: Path | None) -> int | None:
    if model_path is None or not (Path(model_path) / "tokenizer_config.json").is_file():
        return None
    from transformers import AutoTokenizer

    eos = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False).eos_token_id
    if type(eos) is not int or eos < 0:
        raise ValueError("missing tokenizer eos_token_id")
    return eos


def backend_config(
    python: Path, eager: bool = False, model_path: Path | None = None, eos_token_id: int | None = None
) -> dict:
    """Collect identity before allowing checkpoint replay, without initializing CUDA."""
    version = subprocess.check_output(
        [_python3(python), "-Bu", "-c", "import importlib.metadata as m; print(m.version('vllm'))"],
        env=_environment(),
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=15,
    ).strip()
    eos = eos_token_id if eos_token_id is not None else _eos_token_id(model_path)
    if eos is not None and (type(eos) is not int or eos < 0):
        raise ValueError("invalid eos_token_id")
    greedy = _GREEDY | ({"stop_token_ids": [eos]} if eos is not None else {})
    return {
        "backend": "vllm",
        "version": version,
        "environment": _ENV.copy(),
        "flags": _FLAGS | {"enforce_eager": eager},
        "enable_lora_by_arm": [False, None, True, True, True],
        "sampling": {"judge": greedy | {"stop": [STOP], "include_stop_str_in_output": True}, "revision": greedy | {"stop": None}},
        "chunk_size": _CHUNK,
    }


class WorkerUnavailable(RuntimeError):
    """An engine startup error without a budget violation, before any inference was committed."""


class GraphRetry(WorkerUnavailable):
    """Graph capture failed or the probe lacks the required memory headroom."""


class VLLMJudge(Judge):
    """Reuse native prompt and output handling while replacing only the generation call."""

    def __init__(
        self,
        train: Path,
        *,
        model_path: Path,
        python: Path,
        scratch: Path,
        on_peak: Callable[[int], None] | None = None,
        eager: bool = False,
        external_peak: Callable[[], int] | None = None,
        verified: Judge | None = None,
        allow_fallback: bool = False,
    ):
        self.train, self.base, self.scratch = train, model_path.resolve(), scratch
        self.python, self.verified, self.on_peak = python, verified, on_peak
        self.allow_fallback, self.external_peak = allow_fallback, external_peak
        self.runtime = backend_config(python, eager, model_path=self.base)
        self.peak_reserved = 0
        self.stack = ExitStack()
        self.pid = None

    def __enter__(self) -> Judge:
        try:
            self._admit()
        except WorkerUnavailable as exc:
            self.stack.close()
            if not self.allow_fallback:
                raise
            # Probe-only alternate path. Never change the backend of an already sealed chunk.
            native = Judge(self.train, model_path=self.base, merge=True)
            native.runtime = {
                "backend": "hf",
                "adapter": "merged" if native.cfg.arm >= 2 else None,
                "failed_worker": self.runtime,
                "reason": str(exc),
            }
            return native
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self.stack.close()

    def _admit(self) -> None:
        try:
            self._start()
            peak = max(self.peak_reserved, self.external_peak() if self.external_peak else 0)
            if peak >= _LIMIT:
                raise MemoryError("process peak exceeded 20 GB")
            if peak >= 19_500_000_000 and not self.runtime["flags"]["enforce_eager"]:
                raise GraphRetry(f"capture peak {peak} bytes")
        except GraphRetry as exc:
            if not self.allow_fallback or self.runtime["flags"]["enforce_eager"]:
                raise
            self.stack.close()
            self.runtime["graph_attempt"] = {"peak_reserved": self.peak_reserved, "reason": str(exc)}
            self.runtime["flags"]["enforce_eager"] = True
            print("Retrying vLLM probe without graphs", str(exc), flush=True)
            self._start()

    def _start(self) -> None:
        native = self.verified or Judge(self.train, model_path=self.base)
        self.cfg, self.run, self.codec = native.cfg, native.run, native.codec
        if type(self.codec.eos) is not int or self.codec.eos < 0:
            raise ValueError("missing codec eos_token_id")
        for mode in ("judge", "revision"):
            cfg_s = self.runtime["sampling"][mode]
            if cfg_s.get("ignore_eos") is not True or cfg_s.get("stop_token_ids") != [self.codec.eos]:
                raise ValueError("vLLM sampling stop_token_ids must match codec.eos")
        self.tokens = dict.fromkeys(native.tokens, 0)
        cfg = self.cfg
        if (
            self.run.mode != "benchmark"
            or self.run != read_manifest(self.train / "run_manifest.json")
            or cfg.arm == 1
            or cfg.tiny
            or (cfg.device, cfg.dtype, cfg.max_seq_len, cfg.max_new_tokens) != ("cuda", "bfloat16", 2048, 512)
            or Path(cfg.model_path).resolve() != self.base
            or cfg.rank > 32
            or native._pristine
        ):
            raise ValueError("expected a verified frozen generative CUDA export")
        self.vocab_size = native.model.config.vocab_size
        folder = self.stack.enter_context(TemporaryDirectory(dir=self.scratch))
        adapter = None
        if cfg.arm >= 2:
            if native.model.active_adapter != "default":
                raise ValueError("expected restored default adapter")
            adapter = str(Path(folder).resolve())
            native.model.save_pretrained(adapter, selected_adapters=["default"], save_embedding_layers=False)
        self.runtime["flags"]["enable_lora"] = bool(adapter)
        self.runtime.update(adapter="default" if adapter else None, peak_reserved=0)
        native.model.cpu()
        del native
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if torch.cuda.memory_allocated() > 32 << 20:
            raise RuntimeError("live tensors before vLLM handoff")
        self.child = subprocess.Popen(
            [_python3(self.python), "-Bu", str(Path(__file__).resolve())],
            env=_environment(),
            cwd=folder,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.pid = self.child.pid
        self.stack.callback(self._close)
        self._request({"model": str(self.base), "adapter": adapter, "runtime": self.runtime}, "ready")

    def _close(self) -> None:
        """Close the input to end the loop and reap even a wedged worker before allowing the next arm."""
        child = self.child
        try:
            child.stdin.close()
            child.stdout.close()
            child.wait(timeout=15)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
        if child.returncode and not self._reported_failure:
            raise RuntimeError("unclean vLLM shutdown")

    def _request(self, payload: dict, stage: str) -> list:
        self._reported_failure = False
        self.child.stdin.write(json.dumps(payload) + "\n")
        self.child.stdin.flush()
        raw = self.child.stdout.readline()
        if not raw:
            raise RuntimeError("worker exited without peak telemetry")
        response = json.loads(raw)
        peak = response["peak_reserved"]
        if type(peak) is not int or peak < 0:
            raise ValueError("invalid worker peak")
        self._reported_failure = "error" in response
        self.runtime["peak_reserved"] = self.peak_reserved = max(self.peak_reserved, peak)
        if self.on_peak:
            self.on_peak(self.peak_reserved)
        if peak >= _LIMIT:
            raise MemoryError("worker exceeded 20 GB")
        if "error" in response:
            failure = f"vLLM {response['stage']} failed ({response['error']})"
            print(failure, "peak_reserved", peak, flush=True)
            if stage == "ready" and response["stage"] in {"engine", "adapter"}:
                if response.get("graph") and peak and response["stage"] == "engine":
                    raise GraphRetry(failure)
                if response["error"] not in {"OutOfMemoryError", "MemoryError"}:
                    raise WorkerUnavailable(failure)
            raise RuntimeError(failure)
        if peak == 0 or response["stage"] != stage or len(response["rows"]) != len(payload.get("prompts", [])):
            raise ValueError("invalid worker reply or missing peak")
        return response["rows"]

    def _generate(self, group: list, offset: int, solve: bool) -> list:
        answers = []
        for start in range(0, len(group), _CHUNK):
            prompts = [ids for _, ids, _ in group[start : start + _CHUNK]]
            for ids in self._request({"prompts": prompts, "solve": solve}, "generate"):
                if (
                    not isinstance(ids, list)
                    or not 1 <= len(ids) <= self.cfg.max_new_tokens
                    or any(type(i) is not int or not 0 <= i < self.vocab_size for i in ids)
                    or self.codec.eos in ids[:-1]
                ):
                    raise ValueError("invalid generated tokens")
                text = self.codec.decode(ids[:-1] if ids[-1] == self.codec.eos else ids)
                answers.append((text, len(ids)))
        return answers
