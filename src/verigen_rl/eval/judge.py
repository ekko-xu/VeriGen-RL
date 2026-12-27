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
from verigen_rl.training.codec import ROOT, STOP, Codec, TooLong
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

    def _decode(self, model: torch.nn.Module, x: torch.Tensor, mask: torch.Tensor, grammar: list, verify: bool) -> list:
        """Synchronize once per block. Trim each row at its own EOS/XML boundary, then compact its KV cache."""
        codec, cache = self.codec, None
        width = x.shape[1]
        limit = len(grammar) or self.cfg.max_new_tokens
        pos = (mask.long().cumsum(1) - 1).clamp_min_(0)
        mask = torch.nn.functional.pad(mask, (0, limit), value=True)
        active = list(range(len(x)))
        sequences, counts = [[] for _ in active], [0] * len(active)
        block = []
        for t in range(limit):
            # Prefill needs a causal mask. On cached one-token steps the only invisible keys are the left pads.
            visible = mask[:, None, None, : width + t] if t else mask[:, :width]
            out = model(
                input_ids=x, attention_mask=visible, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cache, logits = out.past_key_values, out.logits[:, -1]
            pos = pos[:, -1:] + 1
            if grammar:  # CPU tiny-only decoder, including the shortened intervention grammar.
                allowed = torch.tensor(grammar[t], device=x.device)
                scores = logits[:, allowed]
                if t == limit - 2:
                    positive = torch.tensor([float(codec.vocab[i]) >= 0.5 for i in grammar[t]], device=x.device)
                    scores.masked_fill_(positive != (block[-3] == codec.ids["PASS"]), -torch.inf)
                x = allowed[scores.argmax(1, keepdim=True)]
            else:
                x = logits.argmax(1, keepdim=True)
            block.append(x)
            if (t + 1) % 16 and t + 1 < limit:
                continue
            keep = []
            for j, tokens in enumerate(torch.cat(block, 1).tolist()):
                index = active[j]
                seq = sequences[index]
                check_stop = verify and STOP in codec.decode(seq[-12:] + tokens)
                for token in tokens:
                    counts[index] += 1
                    if token == codec.eos:
                        break
                    seq.append(token)
                    if check_stop and STOP in codec.decode(seq[-12:]):
                        break
                else:
                    keep.append(j)
            block.clear()
            if not keep or t + 1 == limit:
                break
            if len(keep) != len(active):
                idx = torch.tensor(keep, device=x.device)
                cache.batch_select_indices(idx)
                x, mask, pos = x[idx], mask[idx], pos[idx]
                active = [active[j] for j in keep]
        return [(codec.decode(seq), n) for seq, n in zip(sequences, counts, strict=True)]

    @torch.inference_mode()
    def _batch(self, requests: list, solve: bool) -> list[dict]:
        orm = self.cfg.arm == 1 and not solve
        outputs, groups = [], {}
        for prompt, solution, critique in requests:
            fields = {"problem": prompt, "solution": solution}
            if solve:
                fields["critique"] = critique
            elif orm and critique is not None:
                raise ValueError("ORM cannot continue a critique")
            instruction = "Revise this solution once. Return only the revised solution.\n" if solve else _INSTRUCTIONS
            prefix = "" if solve or critique is None else f"<critique>{escape(critique)}</critique>"
            forced = self.codec.encode(prefix)
            output = {"revision": None} if solve else {"p": None, "critique": None, "raw": None}
            output.update(error=None, prompt_tokens=0, completion_tokens=0)
            outputs.append(output)
            try:
                reserve = 0 if orm else len(forced) + self.cfg.max_new_tokens
                ids = self.codec.prompt(instruction + encoded(fields), root=not (solve or orm), reserve=reserve) + forced
            except TooLong:
                output["error"] = "overlength"
                continue
            output["prompt_tokens"] = len(ids)
            offset = 5 if prefix and self.codec.grammar else 0
            groups.setdefault(offset, []).append((output, ids, prefix))
        for offset, group in groups.items():
            width = max(len(ids) for _, ids, _ in group)
            pad = [width - len(ids) for _, ids, _ in group]
            x = torch.tensor(
                [[self.codec.pad] * n + ids for n, (_, ids, _) in zip(pad, group, strict=True)], device=self.cfg.device
            )
            mask = torch.arange(width, device=x.device) >= torch.tensor(pad, device=x.device)[:, None]
            if orm:
                for (row, _, _), p in zip(group, self.model.probabilities(self.model(x, mask)).tolist(), strict=True):
                    row["p"] = p
                continue
            model = self.model.backbone if self.cfg.arm == 1 else self.model
            with ExitStack() as stack:
                if solve and self.cfg.arm:
                    stack.callback(model.requires_grad_, False)  # PEFT re-enables gradients on exit.
                    stack.enter_context(model.disable_adapter())
                answers = self._decode(model, x, mask, [] if solve else self.codec.grammar[offset:], not solve)
            for (row, _, prefix), (suffix, n) in zip(group, answers, strict=True):
                row["completion_tokens"] = n
                if solve:
                    row["revision"] = suffix
                    continue
                row["raw"] = ROOT + prefix + suffix + ("</verification>" if suffix.rstrip().endswith(STOP) else "")
                try:
                    report = parse_genrm_output(row["raw"])
                except InvalidGenRMOutput:
                    continue
                row.update(p=report.confidence, critique=report.critique)
        for key in self.tokens:
            self.tokens[key] += sum(r[key] for r in outputs)
        return outputs

    def batch(self, requests: list[tuple[str, str, str | None]]) -> list[dict]:
        """Judge heterogeneous inputs in request order, retaining malformed strings and length failures."""
        return self._batch(requests, False)

    def solve_batch(self, requests: list[tuple[str, str, str]]) -> list[dict]:
        """Perform one greedy revision per input using the unadapted frozen solver."""
        return self._batch(requests, True)

    def __call__(self, prompt: str, solution: str, critique_prefix: str | None = None) -> tuple[float | None, str | None]:
        row = self.batch([(prompt, solution, critique_prefix)])[0]
        self.last_xml = row["raw"]
        if row["error"]:
            raise TooLong(row["error"])
        return row["p"], row["critique"]

    def solve(self, prompt: str, solution: str, critique: str) -> str:
        row = self.solve_batch([(prompt, solution, critique)])[0]
        if row["error"]:
            raise TooLong(row["error"])
        return row["revision"]
