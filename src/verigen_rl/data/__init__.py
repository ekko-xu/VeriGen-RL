"""Audited Phase 2 data preparation, candidate verification and teacher filtering."""

from .candidate_pool import (
    BalancedGroupSampler,
    PoolItem,
    build_candidate_pool,
    hard_negative_stratify,
)
from .dataset_builder import AnswerKey, DatasetBundle, build_dataset
from .generators import Generation, Generator, OpenAICompatibleGenerator, TransformersGenerator
from .leakage_guard import assert_zero_leakage
from .sft_distill import distill_sft

__all__ = [
    "AnswerKey",
    "BalancedGroupSampler",
    "DatasetBundle",
    "Generation",
    "Generator",
    "OpenAICompatibleGenerator",
    "PoolItem",
    "TransformersGenerator",
    "assert_zero_leakage",
    "build_candidate_pool",
    "build_dataset",
    "distill_sft",
    "hard_negative_stratify",
]
