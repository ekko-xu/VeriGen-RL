"""Outcome supervision uses the same accepted candidate IDs as critique SFT."""

from pathlib import Path

import torch
from torch import Tensor

from verigen_rl.data import PoolItem
from verigen_rl.models.scalar_orm import ScalarORM

from .codec import Codec
from .config import TrainConfig
from .data import judge_prompt


def orm_logit(model: ScalarORM, codec: Codec, row: PoolItem) -> Tensor:
    """Score a public question/solution without exposing the teacher's XML."""
    ids = torch.tensor(
        [codec.prompt(judge_prompt(row), root=False)], device=model.head.weight.device
    )
    return model(ids, torch.ones_like(ids))[0]


def orm_loss(model: ScalarORM, codec: Codec, row: PoolItem) -> Tensor:
    x = orm_logit(model, codec, row)
    return torch.nn.functional.binary_cross_entropy_with_logits(
        x, x.new_tensor(float(row.verdict == "PASS"))
    )


def train_orm(
    cfg: TrainConfig,
    data_dir: Path,
    out: Path,
    *,
    resume: bool = False,
    sft_dir: Path | None = None,
) -> dict:
    """Run the audited Arm 1 entry point."""
    from .engine import run

    return run(cfg, data_dir, out, resume=resume, sft_dir=sft_dir, expected=(1,))
