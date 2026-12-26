"""Sequential single-GPU rollout. The worker runs in a separate vLLM environment."""

import gc
import json
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


@contextmanager
def _offload(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> Iterator[None]:
    """Park model and Adam moments on host, keeping step counters on their original devices."""
    device = next(model.parameters()).device
    parked = []
    try:
        model.cpu()
        for state in optimizer.state.values():
            for key in state:
                if torch.is_tensor(state[key]) and state[key].is_cuda:
                    parked.append((state, key))
                    state[key] = state[key].cpu()
        params = set(model.parameters())
        if any(p not in params for g in optimizer.param_groups for p in g["params"]):
            raise RuntimeError("optimizer lost its model parameters")
        if any(t.device.type != "cpu" for t in (*params, *model.buffers())):
            raise RuntimeError("incomplete model offload")
        if device.type == "cuda":
            gc.collect()
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            if torch.cuda.memory_allocated(device) > 32 << 20:
                raise RuntimeError("live training tensors remain on GPU")
        yield
    finally:
        model.to(device)
        for state, key in parked:
            state[key] = state[key].to(device)


def _worker() -> None:
    """Read public prompt IDs and return completion IDs without re-tokenization."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    path, ids, n, length, context, rank, seed = json.loads(Path("input.json").read_bytes())
    limits = {"max_model_len": context, "max_num_seqs": n, "gpu_memory_utilization": 0.8}
    policy = {"enable_lora": True, "max_lora_rank": max(8, rank), "generation_config": "vllm"}
    llm = LLM(model=path, dtype="bfloat16", enforce_eager=True, **limits, **policy)
    full = {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "repetition_penalty": 1.0}
    stop = {"stop": ["</confidence>"], "include_stop_str_in_output": True}
    params = SamplingParams(n=n, seed=seed, max_tokens=length, **full, **stop)
    lora = LoRARequest("policy", 1, str(Path.cwd()))
    result = llm.generate([{"prompt_token_ids": ids}], params, lora_request=lora, use_tqdm=False)
    Path("tokens.json").write_text(json.dumps([list(o.token_ids) for o in result[0].outputs]))


def sample_vllm(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    prompt: list[int],
    *,
    python: str,
    model_path: str,
    group_size: int,
    max_tokens: int,
    max_seq_len: int,
    rank: int,
    seed: int,
) -> list[list[int]]:
    """Run an offline worker to completion before restoring training tensors."""
    path = Path(model_path).resolve()
    if not path.is_dir() or not Path(python).is_file() or model.active_adapter != "default":
        raise ValueError("expected local weights, vLLM interpreter and active default adapter")
    if not prompt or not all(type(i) is int and 0 <= i < model.config.vocab_size for i in prompt):
        raise ValueError("invalid prompt IDs")
    if group_size < 2 or max_tokens < 1 or len(prompt) + max_tokens > max_seq_len or rank < 1:
        raise ValueError("invalid group size, length or LoRA rank")
    if not next(model.parameters()).is_cuda or torch.cuda.device_count() != 1:
        raise ValueError("vllm_colocated requires exactly one visible CUDA device")
    data = [str(path), prompt, group_size, max_tokens, max_seq_len, rank, seed]
    cmd = [str(Path(python).absolute()), "-I", str(Path(__file__).resolve())]
    env = dict(
        os.environ, HF_HUB_OFFLINE="1", VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_NO_USAGE_STATS="1"
    )
    with TemporaryDirectory() as folder, _offload(model, optimizer):
        model.save_pretrained(folder, selected_adapters=["default"], save_embedding_layers=False)
        Path(folder, "input.json").write_text(json.dumps(data))
        subprocess.run(cmd, cwd=folder, env=env, check=True, timeout=900)
        rows = json.loads(Path(folder, "tokens.json").read_bytes())
        if len(rows) != group_size or not all(
            isinstance(row, list)
            and 0 < len(row) <= max_tokens
            and all(type(i) is int and 0 <= i < model.config.vocab_size for i in row)
            for row in rows
        ):
            raise ValueError("invalid vLLM response")
        return rows


if __name__ == "__main__":
    _worker()
