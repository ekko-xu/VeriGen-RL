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


def assemble_xml(prefix: str, suffix: str) -> str:
    """Complete only the closing root fragment carried by the token that ended confidence."""
    body, tag, tail = suffix.partition(STOP)
    close = "</verification>"
    return ROOT + prefix + (body + tag + close if tag and close.startswith(tail.strip()) else suffix)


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

    def __init__(self, train_dir: Path, parent: Path | None = None, model_path: Path | None = None, *, merge: bool = False):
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
        if rl:
            self.model.delete_adapter("reference")
        net = self.model.backbone if cfg.arm == 1 else self.model
        if cfg.device == "cuda" and net.config._attn_implementation != "sdpa":
            raise ValueError("cached boolean masks require SDPA")
        self.model.requires_grad_(False).eval()
        self._pristine = {}
        if merge and cfg.arm >= 2:
            self._pristine = {p: p.to("cpu", copy=True) for k, p in net.named_parameters() if k.endswith("base_layer.weight")}
            net.merge_adapter()
        self.tokens = {"prompt_tokens": 0, "completion_tokens": 0}
        self.last_xml: str | None = None

    def _decode(self, model: torch.nn.Module, x: torch.Tensor, mask: torch.Tensor, grammar: list, verify: bool) -> list:
        """Synchronize once per block. Trim each row at its own EOS/XML boundary, then compact its KV cache."""
        codec, cache = self.codec, None
        width, limit = x.shape[1], len(grammar) or self.cfg.max_new_tokens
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
                index, seq = active[j], sequences[active[j]]
                check_stop = verify and STOP in codec.decode(seq[-len(STOP) :] + tokens)
                for token in tokens:
                    counts[index] += 1
                    if token == codec.eos:
                        break
                    seq.append(token)
                    if check_stop and STOP in codec.decode(seq[-len(STOP) :]):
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

    def _generate(self, group: list, offset: int, solve: bool) -> list:
        ids = [x for _, x, _ in group]
        width = max(map(len, ids))
        pad = [width - len(row) for row in ids]
        x = torch.tensor([[self.codec.pad] * n + row for n, row in zip(pad, ids, strict=True)], device=self.cfg.device)
        mask = torch.arange(x.shape[1], device=x.device) >= torch.tensor(pad, device=x.device)[:, None]
        if self.cfg.arm == 1 and not solve:
            return [(p, 0) for p in self.model.probabilities(self.model(x, mask)).tolist()]
        model = self.model.backbone if self.cfg.arm == 1 else self.model
        with ExitStack() as stack:
            if solve and self.cfg.arm:
                if self._pristine:  # BF16 subtraction alone does not restore the original weights.
                    model.unmerge_adapter()
                    for weight, original in self._pristine.items():
                        weight.copy_(original)
                    stack.callback(model.merge_adapter)
                stack.callback(model.requires_grad_, False)
                stack.enter_context(model.disable_adapter())
            return self._decode(model, x, mask, [] if solve else self.codec.grammar[offset:], not solve)

    @torch.inference_mode()
    def _batch(self, requests: list, solve: bool) -> list[dict]:
        orm = self.cfg.arm == 1 and not solve
        outputs, groups = [], {}
        for prompt, solution, critique in requests:
            if orm and critique is not None:
                raise ValueError("ORM cannot continue a critique")
            fields = {"problem": prompt, "solution": solution, **({"critique": critique} if solve else {})}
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
            groups.setdefault(5 if prefix and self.codec.grammar else 0, []).append((output, ids, prefix))
        for offset, group in groups.items():
            answers = self._generate(group, offset, solve)
            for (row, _, prefix), (answer, n) in zip(group, answers, strict=True):
                row["completion_tokens"] = n
                if solve or orm:
                    row["revision" if solve else "p"] = answer
                    continue
                row["raw"] = assemble_xml(prefix, answer)
                if not row["raw"].endswith(STOP + "</verification>"):
                    continue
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
