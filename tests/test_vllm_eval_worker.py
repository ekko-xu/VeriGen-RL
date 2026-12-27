"""Protocol tests only. These use a CPU token pipe and never imply a live inference result."""

import importlib
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from verigen_rl.data._ledger import encoded
from verigen_rl.data.sft_distill import _INSTRUCTIONS
from verigen_rl.training.codec import ROOT, TooLong

ROOT_PATH = Path(__file__).parents[1]
REPLY = "<critique>Check the arithmetic here.</critique><verdict>PASS</verdict><confidence>0.9</confidence"


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT_PATH / "scripts"))
    return importlib.import_module("vllm_eval_worker")


class ProtocolCodec:
    """Only for exercising the wire format and fixed, shared prompt boundaries."""

    eos = 1
    grammar = ()
    limit = 2048

    @staticmethod
    def encode(text):
        return list(text.encode())

    def prompt(self, text, *, root, reserve):
        ids = self.encode(text + (ROOT if root else ""))
        if len(ids) + reserve > self.limit:
            raise TooLong
        return ids

    def decode(self, ids):
        mapping = {2: REPLY, 3: REPLY[REPLY.index("<verdict>") :], 4: "revised", 1472: "></", 20: "> extra"}
        return "".join(mapping[i] for i in ids)


@pytest.fixture
def client(worker, monkeypatch, tmp_path):
    peaks = []
    with monkeypatch.context() as patch:
        patch.setattr(worker.subprocess, "check_output", lambda *a, **kw: "stub\n")
        judge = worker.VLLMJudge(tmp_path, model_path=tmp_path, python=Path(sys.executable), scratch=tmp_path, on_peak=peaks.append)
    judge.cfg = SimpleNamespace(max_new_tokens=512, arm=2, device="cpu")
    judge.codec, judge.vocab_size = ProtocolCodec(), 2048
    judge.tokens = {"completion_tokens": 0, "prompt_tokens": 0}
    return judge, peaks


def test_config_version_flags_and_offline_environment(worker, client, monkeypatch):
    runtime = client[0].runtime
    assert runtime["version"] == "stub" and runtime["backend"] == "vllm"
    assert runtime["flags"] == {
        "dtype": "bfloat16",
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.62,
        "enable_prefix_caching": True,
        "max_lora_rank": 32,
        "max_num_seqs": 128,
        "generation_config": "vllm",
        "enforce_eager": False,
    }
    assert runtime["enable_lora_by_arm"] == [False, None, True, True, True]
    assert runtime["sampling"]["judge"] == {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "max_tokens": 512,
        "ignore_eos": True,
        "min_tokens": 0,
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "stop": ["</confidence>"],
        "include_stop_str_in_output": True,
    }
    rev = runtime["sampling"]["revision"]
    assert rev["stop"] is None
    assert rev["ignore_eos"] is True and rev["min_tokens"] == 0
    assert rev["skip_special_tokens"] is False and rev["spaces_between_special_tokens"] is False
    monkeypatch.setenv("VERIGEN_SHARED_OWNER", "123")
    monkeypatch.setenv("HF_TOKEN", "test-placeholder")
    assert "HF_TOKEN" not in worker._environment()
    assert worker._environment()["VERIGEN_SHARED_OWNER"] == "123"
    assert worker._environment()["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert worker._environment()["HF_HUB_OFFLINE"] == worker._environment()["VLLM_NO_USAGE_STATS"] == "1"


def test_backend_config_resolves_single_eos_from_local_tokenizer(worker, monkeypatch, tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    snap = tmp_path / "snap"
    snap.mkdir()
    raw = Tokenizer(models.WordLevel({"<pad>": 0, "<eos>": 1, "<unk>": 2}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    tok.save_pretrained(snap)
    (snap / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, 2]}))
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *a, **kw: "0.17.1\n")
    cfg = worker.backend_config(Path(sys.executable), model_path=snap)
    assert cfg["flags"]["gpu_memory_utilization"] == 0.62
    for mode in ("judge", "revision"):
        s = cfg["sampling"][mode]
        assert s["ignore_eos"] is True and s["min_tokens"] == 0 and s["stop_token_ids"] == [1]


def test_token_pipe_real_subprocess_chunking_and_xml(client):
    judge, peaks = client
    program = """
import json,sys
assert json.loads(sys.stdin.readline())["test"]
print(json.dumps({"rows":[], "stage":"ready", "peak_reserved":10}), flush=True)
for i, line in enumerate(sys.stdin, 1):
    req = json.loads(line)
    ids = req['prompts']
    assert len(ids) == [512,1,1,1][i-1]
    assert req['solve'] == (i==4)
    answer = [[2,1472],[2,20],[3,1472],[4,1]][i-1]
    print(json.dumps({"rows":[answer]*len(ids), "stage":"generate", "peak_reserved":10+i}),flush=True)
"""
    judge.child = subprocess.Popen([sys.executable, "-Iu", "-c", program], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert judge._request({"test": True}, "ready") == []
        rows = judge.batch([("q", "a", None)] * 513 + [("x", "x" * 2048, None)])
        assert len(rows) == 514 and all(r["p"] == 0.9 for r in rows[:512])
        assert rows[0]["raw"] == ROOT + REPLY + "></verification>"
        assert rows[512]["raw"].endswith("> extra") and rows[512]["p"] is None
        assert rows[-1]["error"] == "overlength"
        (forced,) = judge.batch([("q", "a", "Please inspect the denominator.")])
        assert forced["p"] == 0.9 and forced["critique"] == "Please inspect the denominator."
        (revised,) = judge.solve_batch([("q", "a", "adjust")])
        assert revised["revision"] == "revised" and revised["completion_tokens"] == 2
        assert judge.tokens["completion_tokens"] == 515 * 2
        assert peaks == [10, 11, 12, 13, 14] and judge.runtime["peak_reserved"] == 14
    finally:
        judge._close()
    assert judge.child.returncode == 0


def test_prompt_ids_include_exact_forced_boundary(client):
    judge, _ = client
    seen = []

    def request(payload, stage):
        seen.append(payload)
        return [[3, 1472]]

    judge._request = request
    judge.batch([("q", "a", "A & B")])
    text = _INSTRUCTIONS + encoded({"problem": "q", "solution": "a"}) + ROOT + "<critique>A &amp; B</critique>"
    assert seen == [{"prompts": [judge.codec.encode(text)], "solve": False}]


def test_worker_forwards_policy_and_unadapted_revision(worker):
    calls = []

    def generate(prompts, params, **kwargs):
        calls.append((prompts, params, kwargs))
        reply = SimpleNamespace(token_ids=[2, 1472], finish_reason="stop")
        return [SimpleNamespace(prompt_token_ids=x["prompt_token_ids"], outputs=[reply], finished=True) for x in prompts]

    llm = SimpleNamespace(generate=generate)
    params = {"judge": "verify", "revision": "solve"}
    for solve in (False, True):
        assert worker._generate(llm, params, "default", [[2]], solve) == [[2, 1472]]
    assert calls == [
        ([{"prompt_token_ids": [2]}], "verify", {"lora_request": "default", "use_tqdm": False}),
        ([{"prompt_token_ids": [2]}], "solve", {"lora_request": None, "use_tqdm": False}),
    ]


@pytest.mark.parametrize("malformed", [[], [[True]], [[-1]], [[2048]], [[1, 2]], [[2] * 513]])
def test_bad_worker_tokens_and_missing_rows_fail_closed(client, malformed):
    judge, _ = client
    wire = {"peak_reserved": 100, "stage": "generate", "rows": malformed}
    judge.child = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(json.dumps(wire)))
    with pytest.raises(ValueError):
        judge.batch([("q", "a", None)])
    assert judge.tokens == {"completion_tokens": 0, "prompt_tokens": 0}


@pytest.mark.parametrize("peak", [20_000_000_000, 20_000_000_001])
def test_peak_limit_before_startup_fallback(client, peak):
    judge, peaks = client
    wire = {"peak_reserved": peak, "stage": "engine", "error": "ValueError"}
    judge.child = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(json.dumps(wire)))
    with pytest.raises(MemoryError):
        judge._request({}, "ready")
    assert peaks == [peak]
