# utils.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass
class UnitGaussianNormalizer:
    """
    Minimal implementation compatible with common FNO/NeuralOperator-style normalizers.

    Purpose here:
    - Make SFEM processed *.pt files unpickle successfully (they reference utils.UnitGaussianNormalizer)
    - Provide encode/decode methods if something later uses them

    This class is intentionally tolerant during unpickling: it accepts arbitrary state fields.
    """
    mean: Optional[torch.Tensor] = None
    std: Optional[torch.Tensor] = None
    eps: float = 1e-5

    def __init__(self, x: Optional[torch.Tensor] = None, eps: float = 1e-5):
        self.eps = float(eps)
        self.mean = None
        self.std = None
        if x is not None:
            self.fit(x)

    def fit(self, x: torch.Tensor) -> "UnitGaussianNormalizer":
        x = torch.as_tensor(x)
        # normalize per-feature along batch dimension (dim=0)
        self.mean = x.mean(dim=0)
        self.std = x.std(dim=0, unbiased=False)
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            return torch.as_tensor(x)
        x = torch.as_tensor(x)
        return (x - self.mean) / (self.std + self.eps)

    def decode(self, x: torch.Tensor, sample_idx: Any = None) -> torch.Tensor:
        # sample_idx kept for API compatibility; ignored in this minimal version
        if self.mean is None or self.std is None:
            return torch.as_tensor(x)
        x = torch.as_tensor(x)
        return x * (self.std + self.eps) + self.mean

    def to(self, device: torch.device | str) -> "UnitGaussianNormalizer":
        if self.mean is not None:
            self.mean = self.mean.to(device)
        if self.std is not None:
            self.std = self.std.to(device)
        return self

    def cuda(self) -> "UnitGaussianNormalizer":
        return self.to("cuda")

    def cpu(self) -> "UnitGaussianNormalizer":
        return self.to("cpu")

    # ---- Pickle tolerance (important!) ----
    def __getstate__(self):
        return {"mean": self.mean, "std": self.std, "eps": self.eps}

    def __setstate__(self, state):
        # Accept whatever the dataset stored; keep unknown keys if present.
        self.mean = state.get("mean", None)
        self.std = state.get("std", None)
        self.eps = float(state.get("eps", 1e-5))
        # swallow any other fields without failing
        for k, v in state.items():
            if not hasattr(self, k):
                setattr(self, k, v)