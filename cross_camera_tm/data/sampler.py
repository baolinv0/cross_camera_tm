from __future__ import annotations

from collections import Counter
from typing import Any, Iterator, Sequence

import torch
from torch.utils.data import Sampler


class FailureSliceBalancedSampler(Sampler[int]):
    """Inverse-frequency sampler over failure slices with deterministic seed."""

    def __init__(self, samples: Sequence[Any], *, num_samples: int | None = None, seed: int = 0) -> None:
        self.samples = samples
        self.num_samples = int(num_samples if num_samples is not None else len(samples))
        self.seed = int(seed)
        keys = [self._slice(sample) for sample in samples]
        counts = Counter(keys)
        self.weights = torch.tensor([1.0 / counts[key] for key in keys], dtype=torch.double)
        self.epoch = 0

    @staticmethod
    def _slice(sample: Any) -> str:
        if isinstance(sample, dict):
            return str(sample.get("failure_slice", "unknown"))
        return str(getattr(sample, "failure_slice", "unknown"))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        if not self.samples:
            return iter(())
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(self.weights, self.num_samples, replacement=True, generator=generator)
        return iter(indices.tolist())

    def __len__(self) -> int:
        return self.num_samples
