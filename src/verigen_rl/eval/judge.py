"""Frozen five-arm inference. Greedy decoding never consults a grading key."""

import json
from contextlib import ExitStack
from html import escape
from pathlib import Path

import torch
from safetensors.torch import load_file

from verigen_rl.data._ledger import digest, encoded
from verigen_rl.data.sft_distill import _INSTRUCTIONS
from verigen_rl.models.backbone import build_model, hashes, restore
from verigen_rl.rewards import InvalidGenRMOutput, parse_genrm_output
from verigen_rl.schemas.records import read_manifest
from verigen_rl.training.codec import ROOT, STOP, Codec
from verigen_rl.training.config import TrainConfig
from verigen_rl.training.engine import checksum


def _export(path: Path, parent_hash: str | None = None) -> tuple:
    cfg = TrainConfig.read(path / "config.json")
    run = read_manifest(path / "run_manifest.json")
    summary = json.loads((path / "summary.json").read_bytes())
    identity = digest([cfg.model_dump(), run.data_sha256, parent_hash])
    expected = (cfg.arm, cfg.device, cfg.seed, cfg.model_id, identity, summary["mode"])
    observed = (run.arm, run.device, run.seed, run.model_id, run.config_sha256, run.mode)
    if observed != expected or run.run_id != f"arm{cfg.arm}-{identity[:16]}":
        raise ValueError("training manifest mismatch")
    if run.mode == "benchmark" and (cfg.tiny or cfg.device != "cuda" or run.model_revision != "local"):
        raise ValueError("ineligible benchmark export")
    if cfg.arm and not (
        summary["run_id"] == run.run_id and summary["updates"] > 0 and summary["best_sha256"] == checksum(path / "best.safetensors")
    ):
        raise ValueError("incomplete or modified checkpoint")
    return cfg, run, summary


class Judge:
    """Restore the exported best policy, including the validation-fitted ORM temperature."""

    def __init__(self, train_dir: Path, parent: Path | None = None, model_path: Path | None = None):
        rl = TrainConfig.read(train_dir / "config.json").arm >= 3
        parent = parent or train_dir.parent / "arm2"
        if rl:
            source, sft, info = _export(parent)
        cfg, self.run, summary = _export(train_dir, info["best_sha256"] if rl else None)
        if rl and (source.arm, sft.data_sha256, sft.mode) != (2, self.run.data_sha256, self.run.mode):
            raise ValueError("incompatible SFT parent")
        if model_path is not None:
            cfg = TrainConfig.model_validate(cfg.model_dump() | {"model_path": str(model_path)})
        self.cfg, self.codec = cfg, Codec(cfg)
        self.model = build_model(cfg, parent / "best.safetensors" if rl else None)
        if hashes(self.model) != summary["before"]:
            raise ValueError("initial model hash mismatch")
        if cfg.arm:
            restore(self.model, load_file(train_dir / "best.safetensors"))
        self.model.requires_grad_(False).eval()
        self.tokens = {"prompt_tokens": 0, "completion_tokens": 0}
        self.last_xml: str | None = None

    def _decode(self, ids: list[int], grammar: list[list[int]], verify: bool) -> str:
        """Use cached greedy logits. Tiny-only XML grammar restricts confidence *before* decoding."""
        cache, result = None, []
        self.tokens["prompt_tokens"] += len(ids)
        for choices in grammar or [[]] * self.cfg.max_new_tokens:
            x = torch.tensor([ids], device=self.cfg.device)
            out = self.model(input_ids=x, use_cache=True, past_key_values=cache, logits_to_keep=1)
            logits, cache = out.logits[0, -1], out.past_key_values
            if grammar and choices == grammar[-2]:
                passed = self.codec.ids["PASS"] in result
                choices = [i for i in choices if (float(self.codec.vocab[i]) >= 0.5) == passed]
            tok = choices[logits[choices].argmax().item()] if choices else logits.argmax().item()
            self.tokens["completion_tokens"] += 1
            if tok == self.codec.eos:
                break
            result.append(tok)
            ids = [tok]
            if verify and STOP in self.codec.decode(result[-12:]):
                break
        return self.codec.decode(result)

    @torch.inference_mode()
    def __call__(self, prompt: str, solution: str, critique_prefix: str | None = None) -> tuple[float | None, str | None]:
        """Return P(PASS) and critique. Preserve malformed XML without repairing it."""
        self.last_xml = None
        text = _INSTRUCTIONS + encoded({"problem": prompt, "solution": solution})
        if self.cfg.arm == 1:
            if critique_prefix is not None:
                raise ValueError("ORM cannot continue a critique")
            ids = torch.tensor([self.codec.prompt(text, root=False)], device=self.cfg.device)
            self.tokens["prompt_tokens"] += ids.numel()
            return self.model.probabilities(self.model(ids, torch.ones_like(ids))).item(), None
        prefix = "" if critique_prefix is None else f"<critique>{escape(critique_prefix)}</critique>"
        forced = self.codec.encode(prefix)
        ids = self.codec.prompt(text, reserve=len(forced) + self.cfg.max_new_tokens)
        suffix = self._decode(ids + forced, self.codec.grammar[5 if prefix else 0 :], True)
        self.last_xml = ROOT + prefix + suffix + ("</verification>" if suffix.rstrip().endswith(STOP) else "")
        try:
            report = parse_genrm_output(self.last_xml)
        except InvalidGenRMOutput:
            return None, None
        return report.confidence, report.critique

    @torch.inference_mode()
    def solve(self, prompt: str, solution: str, critique: str) -> str:
        """One greedy revision from the same unadapted solver for all generative arms."""
        fields = {"problem": prompt, "solution": solution, "critique": critique}
        text = "Revise this solution once. Return only the revised solution.\n" + encoded(fields)
        ids = self.codec.prompt(text, root=False, reserve=self.cfg.max_new_tokens)
        with ExitStack() as stack:
            if self.cfg.arm:
                stack.callback(self.model.requires_grad_, False)  # PEFT re-enables gradients on exit.
                stack.enter_context(self.model.disable_adapter())
            return self._decode(ids, [], False)
