"""One checked configuration for all five arms, on CPU or a single CUDA device."""

import json
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class TrainConfig(BaseModel):
    """All lengths are tokens. One online batch is one question and one proposed answer."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    arm: int = Field(ge=0, le=4)
    model_id: Literal["tiny-qwen2", "tiny-qwen3", "Qwen/Qwen3-4B-Instruct-2507"]
    device: Literal["cpu", "cuda"]
    dtype: Literal["float32", "bfloat16"]
    model_path: str | None = None
    seed: int = Field(default=42, ge=0, lt=2**32)
    rank: PositiveInt
    alpha: PositiveInt
    max_seq_len: PositiveInt
    max_new_tokens: PositiveInt
    group_size: int = Field(ge=2)
    chunk_size: PositiveInt = 16
    steps: int = Field(ge=0)
    lr: float = Field(gt=0)
    eval_every: PositiveInt = 1
    save_every: PositiveInt = 1
    val_size: PositiveInt = 8
    patience: PositiveInt = 5
    ece_weight: float = Field(default=0.1, ge=0)
    temperature_scaling: bool = True
    gradient_checkpointing: bool = True
    backend: Literal["hf_batched", "vllm_colocated"] = "hf_batched"
    vllm_python: str | None = None
    variant: Literal["dr_grpo", "dapo"] = "dr_grpo"
    normalize_std: bool = False
    epsilon_low: float = Field(default=0.2, ge=0, lt=1)
    epsilon_high: float = Field(default=0.28, ge=0)
    beta: float = Field(default=0.02, ge=0)
    ptx_weight: float = Field(default=0.0, ge=0)
    w_fp: float = Field(default=0.0, ge=0, lt=1)
    retries: int = Field(default=3, ge=0)
    policy_epochs: PositiveInt = 1
    microbatch: PositiveInt = 1

    @property
    def tiny(self) -> bool:
        return self.model_id.startswith("tiny-")

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.max_new_tokens >= self.max_seq_len or (self.steps == 0) != (self.arm == 0):
            raise ValueError("invalid sequence budget or step count")
        if self.device == "cuda" and self.dtype != "bfloat16":
            raise ValueError("single GPU profile requires BF16")
        if self.backend == "vllm_colocated" and (self.device != "cuda" or self.tiny or not self.vllm_python or self.arm < 3):
            raise ValueError("vLLM requires CUDA, a separate interpreter and a local RL model")
        return self

    @classmethod
    def read(cls, path: Path, **overrides: object) -> Self:
        # JSON exports may contain 5e-6, which the YAML 1.1 resolver interprets as a string.
        parse = json.loads if path.suffix == ".json" else yaml.safe_load
        return cls.model_validate(parse(path.read_text(encoding="utf-8")) | overrides)
