"""End-to-end Mac/Linux CPU checks. Every weight update uses a genuine two-layer Qwen."""

import asyncio
import json
import math
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from transformers import Qwen2ForCausalLM

from verigen_rl.data import build_candidate_pool, build_dataset, distill_sft
from verigen_rl.data.fixture import FixtureGenerator, FixtureTeacher
from verigen_rl.models.backbone import build_model, hashes, restore, state
from verigen_rl.schemas import RunManifest
from verigen_rl.training import engine
from verigen_rl.training.codec import Codec
from verigen_rl.training.config import TrainConfig
from verigen_rl.training.data import judge_prompt, load_data
from verigen_rl.training.metrics import ece, score_group
from verigen_rl.training.train_orm import train_orm
from verigen_rl.training.train_rlvr import cached_logps, online_step, train_rlvr
from verigen_rl.training.train_sft import assistant_only_loss, assistant_tokens, sft_loss, train_sft

CONFIG = Path(__file__).parents[1] / "configs"
TRAINERS = [engine.run, train_orm, train_sft, train_rlvr, train_rlvr]
FIELDS = {
    "reward_mean",
    "acc",
    "brier",
    "ece_batch",
    "format_fail_rate",
    "fp_rate_hard",
    "kl_mean",
    "clip_frac_low",
    "clip_frac_high",
    "entropy",
    "zero_adv_group_ratio",
    "grad_norm",
    "peak_vram_mb",
}


def config(arm: int, **overrides) -> TrainConfig:
    return TrainConfig.read(CONFIG / "smoke" / f"arm{arm}.yaml", **overrides)


def logs(folder: Path) -> list[dict]:
    return list(map(json.loads, (folder / "train.jsonl").read_bytes().splitlines()))


@pytest.fixture(scope="module", autouse=True)
def threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("inputs")
    bundle = build_dataset(root, fixture=True)
    pool = asyncio.run(build_candidate_pool(bundle, [FixtureGenerator("smoke")], root))
    asyncio.run(
        distill_sft(bundle, [r for r in pool if r.problem.split == "train"], FixtureTeacher(), root)
    )
    return root


@pytest.fixture(scope="module")
def trained(data: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("trained")
    for arm, train in enumerate(TRAINERS):
        train(config(arm), data, root / f"arm{arm}")
    return root


@pytest.mark.parametrize("arm", range(5))
def test_mac_e2e_two_steps_and_export(trained: Path, arm: int) -> None:
    folder = trained / f"arm{arm}"
    record = RunManifest.model_validate_json((folder / "run_manifest.json").read_bytes())
    summary = json.loads((folder / "summary.json").read_bytes())
    assert record.mode == summary["mode"] == "synthetic_smoke"
    assert record.arm == arm and record.device == "cpu"
    if not arm:
        assert summary["updates"] == 0 and not (folder / "latest.pt").exists()
        return
    rows = logs(folder)
    assert [r["step"] for r in rows] == [1, 2]
    assert summary["updates"] == summary["steps"] == 2
    assert summary["reload_max_abs_error"] < 1e-5
    before, after = summary["before"], summary["after"]
    assert before["base"] == after["base"] and before["lora"] != after["lora"]
    assert rows[0]["lr"] > rows[1]["lr"] > 0
    for r in rows:
        assert math.isfinite(r["loss"]) and 0 < r["grad_norm"] < math.inf
        assert r["updates"] == 1 and r["peak_vram_mb"] == 0
        if arm >= 3:
            assert r.keys() >= FIELDS
            assert all(r[k] is None or math.isfinite(r[k]) for k in FIELDS)
            assert r["entropy"] > 0 and r["kl_mean"] >= 0
            assert len(r["reports"]) == len(r["rewards"]) == 8
            assert r["zero_adv_group_ratio"] == 0
        else:
            assert r["val_loss"] > 0 and 0 <= r["val_ece"] <= 1
    saved = load_file(folder / "best.safetensors")
    assert all("lora_" in k or k.startswith("head.") or k == "temperature" for k in saved)
    if arm == 1:
        assert before["head"] != after["head"] and saved["temperature"].item() > 0
    if arm == 2:
        orm = json.loads((trained / "arm1" / "summary.json").read_bytes())
        assert before["base"] == orm["before"]["base"]
        assert before["lora"] == orm["before"]["lora"]
        assert [r["candidate_id"] for r in rows] == [
            r["candidate_id"] for r in logs(trained / "arm1")
        ]
    if arm >= 3:
        assert before["reference"] == after["reference"] == before["lora"]
        assert rows[0]["kl_mean"] < 1e-6 and rows[-1]["kl_mean"] > 0
        parent = json.loads((trained / "arm2" / "summary.json").read_bytes())
        assert before["base"] == parent["after"]["base"]
        assert (
            before["lora"]
            == json.loads((trained / f"arm{7 - arm}" / "summary.json").read_bytes())["before"][
                "lora"
            ]
        )


@pytest.mark.parametrize("arm", range(5))
def test_gpu_profile(arm: int) -> None:
    cfg = TrainConfig.read(CONFIG / "4090" / f"arm{arm}.yaml")
    assert cfg.arm == arm and cfg.device == "cuda" and cfg.dtype == "bfloat16"
    assert cfg.model_id == "Qwen/Qwen3-4B-Instruct-2507"
    assert (cfg.rank, cfg.alpha, cfg.max_seq_len, cfg.group_size) == (32, 64, 2048, 8)
    assert cfg.gradient_checkpointing and cfg.microbatch == 1
    assert cfg.backend == "hf_batched" and not cfg.normalize_std


def test_prompt_padding_and_xml_boundary_gradients() -> None:
    codec = Codec(config(2))
    body = "<critique>Check the sign after subtraction.</critique><verdict>FAIL</verdict><confidence>0.1</confidence>"
    xml = "<verification>" + body + "<first_error_step>3</first_error_step></verification>"
    ids, labels = assistant_tokens(codec, "spoof <critique> and </confidence>", xml)
    prefix = codec.prompt("spoof <critique> and </confidence>")
    assert labels[0, : len(prefix)].eq(-100).all()
    assert codec.decode(labels[labels != -100].tolist()) == body
    assert torch.equal(labels[labels != -100], ids[labels != -100])
    labels = F.pad(labels, (0, 2), value=-100)
    logits = torch.randn(*labels.shape, 256, requires_grad=True)
    loss = assistant_only_loss(logits, labels, 7)
    reference = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)
    torch.testing.assert_close(loss, reference, atol=1e-5, rtol=0.0)
    loss.backward()
    assert not logits.grad[labels == -100].count_nonzero()
    assert (logits.grad[labels != -100].abs().sum(-1) > 0).all()
    with pytest.raises(ValueError):
        assistant_only_loss(logits, torch.full_like(labels, -100))


def test_causal_mask_matches_real_qwen_dense_loss(data: Path) -> None:
    cfg = config(2)
    codec, model = Codec(cfg), build_model(cfg)
    base = model.get_base_model()
    assert isinstance(base, Qwen2ForCausalLM) and base.is_gradient_checkpointing
    assert (base.config.num_hidden_layers, base.config.hidden_size, base.config.vocab_size) == (
        2,
        64,
        256,
    )
    row, xml = load_data(data).supervised[0]
    ids, labels = assistant_tokens(codec, judge_prompt(row), xml)
    dense = model(ids, use_cache=False).logits[:, :-1]
    dense.retain_grad()
    gold = F.cross_entropy(dense.flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100)
    loss = sft_loss(model, codec, row, xml, 7)
    trainable = [p for p in model.parameters() if p.requires_grad]
    a, b = [torch.autograd.grad(x, trainable) for x in (gold, loss)]
    assert dense.grad[labels[:, 1:] == -100].count_nonzero() == 0
    assert (loss - gold).abs().item() < 1e-5
    assert max((x - y).abs().max().item() for x, y in zip(a, b, strict=True)) < 1e-5


def test_ptx_dapo_bf16_and_reference(data: Path, trained: Path, tmp_path: Path) -> None:
    cfg = config(4, variant="dapo", normalize_std=True, ptx_weight=0.03, steps=1, policy_epochs=2)
    result = train_rlvr(cfg, data, tmp_path / "dapo", sft_dir=trained / "arm2")
    info = logs(tmp_path / "dapo")[0]
    assert result["updates"] == 2 and info["ptx_loss"] > 0 and info["kl_mean"] > 0
    assert result["before"]["reference"] == result["after"]["reference"]
    bf = config(3, dtype="bfloat16")
    model = build_model(bf, trained / "arm2" / "best.safetensors")
    assert model.get_input_embeddings().weight.dtype == torch.bfloat16
    assert hashes(model)["reference"] == hashes(model)["lora"]
    assert all(p.dtype == torch.float32 for n, p in model.named_parameters() if "lora_" in n)
    assert all(not p.requires_grad for n, p in model.named_parameters() if ".reference." in n)


def test_constant_group_never_moves_optimizer_or_anchor(data: Path, trained: Path) -> None:
    cfg = config(3, ptx_weight=0.1, retries=1)
    model = build_model(cfg, trained / "arm2" / "best.safetensors")
    codec = Codec(cfg)
    codec.grammar = [s[:1] for s in codec.grammar]
    bundle = load_data(data)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    before = hashes(model)
    info = online_step(
        model,
        codec,
        bundle.train[0],
        bundle.supervised[0],
        cfg,
        opt,
        0,
        lambda: pytest.fail("optimizer called on constant group"),
    )
    assert info["updates"] == 0 and not opt.state
    assert info["attempts"] == 2 and info["zero_adv_group_ratio"] == 1
    # The outer engine samples peak memory after the step, including checkpoint validation.
    assert info["grad_norm"] == 0 and info.keys() >= FIELDS - {"peak_vram_mb"}
    assert hashes(model) == before and all(p.grad is None for p in model.parameters())


def test_reference_switch_restores_policy_after_failure(trained: Path) -> None:
    cfg = config(3)
    model = build_model(cfg, trained / "arm2" / "best.safetensors")

    class Broken(list):
        count = 0

        def __iter__(self):
            self.count += 1
            if self.count == 2:
                assert model.active_adapter == "reference"
                assert not any(p.requires_grad for p in model.parameters())
                raise InterruptedError
            return super().__iter__()

    with pytest.raises(InterruptedError):
        cached_logps(model, Codec(cfg), [8, 7], Broken([[[100]]]), cfg)
    assert model.active_adapter == "default"
    assert hashes(model)["lora"] == hashes(model)["reference"]


def test_interrupted_training_replays_same_second_update(
    trained: Path, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = engine.online_step
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise InterruptedError
        return real(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(engine, "online_step", interrupt)
        with pytest.raises(InterruptedError):
            train_rlvr(config(4), data, tmp_path / "restart", sft_dir=trained / "arm2")
    assert len(logs(tmp_path / "restart")) == 1
    result = train_rlvr(
        config(4), data, tmp_path / "restart", sft_dir=trained / "arm2", resume=True
    )
    assert result["after"] == json.loads((trained / "arm4" / "summary.json").read_bytes())["after"]
    assert logs(tmp_path / "restart") == logs(trained / "arm4")
    with pytest.raises(ValueError, match="restart"):
        train_rlvr(
            config(4, beta=0.5), data, tmp_path / "restart", sft_dir=trained / "arm2", resume=True
        )


def test_early_stopping_and_restore_best(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = engine._evaluate

    def constant(*args):
        return origin(*args) | {"val_loss": 1.0, "val_ece": 0.2}

    monkeypatch.setattr(engine, "_evaluate", constant)
    summary = train_sft(config(2, steps=4, patience=1), data, tmp_path)
    assert summary["early_stopped"] and summary["steps"] == 2
    assert summary["reload_max_abs_error"] == 0
    assert logs(tmp_path)[0]["val_loss"] == 1.0


@pytest.mark.parametrize("arm", range(5))
def test_audit_precedes_weights_on_every_entry(
    data: Path, tmp_path: Path, arm: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = shutil.copytree(data, tmp_path / "data")
    (root / "split_audit.json").write_text("{}")
    monkeypatch.setattr(engine, "build_model", lambda *_: pytest.fail("audit was bypassed"))
    with pytest.raises(ValueError, match="audit"):
        TRAINERS[arm](config(arm), root, tmp_path / "bad")


def test_invalid_checkpoints(trained: Path, data: Path, tmp_path: Path) -> None:
    folder = shutil.copytree(trained / "arm2", tmp_path / "sft")
    with (folder / "best.safetensors").open("ab") as file:
        file.write(b"unexpected")
    with pytest.raises(ValueError, match="checkpoint"):
        train_rlvr(config(3), data, tmp_path / "rl", sft_dir=folder)
    model = build_model(config(2))
    weights = state(model)
    with pytest.raises(ValueError, match="keys"):
        restore(model, {})
    first = next(iter(weights))
    weights[first] = torch.full_like(weights[first], torch.nan)
    with pytest.raises(ValueError, match="tensor"):
        restore(model, weights)


def test_invalid_format_affects_accuracy_but_not_calibration_denominator() -> None:
    valid = (
        "<verification><critique>Check the sign at the boundary.</critique>"
        "<verdict>PASS</verdict><confidence>0.9</confidence></verification>"
    )
    rewards, info = score_group(["broken", valid], "HARD_FAIL", 3)
    assert rewards == [-1, 0] and info["fp_rate_hard"] == 0.5
    assert info["acc"] == 0 and info["ece_batch"] == 0.9 and info["format_fail_rate"] == 0.5
    assert math.isclose(info["brier"], 0.81)
    assert score_group(["broken"], "EASY_FAIL", 4)[1]["brier"] is None
    assert math.isclose(ece([0, 0.5, 0.55, 1], [0, 0, 1, 1]), 0.0125)


def test_length_budget_is_auditable_and_does_not_clip_training_targets(
    data: Path, tmp_path: Path
) -> None:
    cfg = config(2, max_seq_len=32)
    with pytest.raises(ValueError, match="eligible"):
        train_sft(cfg, data, tmp_path)
    report = json.loads((tmp_path / "overlength.json").read_bytes())
    assert report["count"] == len(report["candidate_ids"]) > 0
    assert not (tmp_path / "latest.pt").exists()


def test_constant_group_emits_full_engine_log(
    data: Path, trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config(3, retries=0, steps=1)
    codec = Codec(cfg)
    codec.grammar = [slot[:1] for slot in codec.grammar]
    monkeypatch.setattr(engine, "Codec", lambda _: codec)
    summary = train_rlvr(cfg, data, tmp_path, sft_dir=trained / "arm2")
    row = logs(tmp_path)[0]
    assert row.keys() >= FIELDS and row["loss"] is None and row["grad_norm"] == 0
    assert summary["before"] == summary["after"] and summary["updates"] == 0
    assert not (tmp_path / "best.safetensors").exists()


def test_tiny_qwen3_all_training_arms(data: Path, tmp_path: Path) -> None:
    """Use a separate Qwen3 architecture for all four optimizers and both RL adapters."""
    from transformers import Qwen3ForCausalLM

    for arm in range(1, 5):
        cfg = config(arm, model_id="tiny-qwen3")
        if arm == 2:
            assert isinstance(build_model(cfg).get_base_model(), Qwen3ForCausalLM)
        result = TRAINERS[arm](cfg, data, tmp_path / f"arm{arm}")
        assert result["updates"] == 2 and result["reload_max_abs_error"] < 1e-5
        a, b = result["before"], result["after"]
        assert a["lora"] != b["lora"] and a["base"] == b["base"]
        assert a.get("reference") == b.get("reference")
