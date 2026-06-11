"""Mixed-precision management, dynamic gradient clipping, and token-entropy monitoring."""

from __future__ import annotations

import logging
import math
from collections import deque
from contextlib import AbstractContextManager, nullcontext

import torch

log = logging.getLogger(__name__)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


class PrecisionManager:
    """Selects an autocast dtype and manages an optional gradient scaler."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: str = "auto",
        grad_scaler: str = "auto",
    ) -> None:
        if dtype not in {"auto", "bf16", "fp16", "fp32"}:
            raise ValueError(f"unknown dtype: {dtype!r}")
        if grad_scaler not in {"auto", "always", "never"}:
            raise ValueError(f"unknown grad_scaler: {grad_scaler!r}")

        self._device = device
        if dtype == "auto":
            if device.type == "cuda" and torch.cuda.is_bf16_supported():
                self._dtype = torch.bfloat16
            elif device.type == "cuda":
                self._dtype = torch.float16
            else:
                self._dtype = torch.float32
        else:
            self._dtype = _DTYPE_MAP[dtype]

        enabled = grad_scaler == "always" or (
            grad_scaler == "auto" and self._dtype == torch.float16
        )
        self._scaler: torch.amp.GradScaler | None = (
            torch.amp.GradScaler(enabled=enabled) if enabled else None
        )

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def scaler_enabled(self) -> bool:
        return self._scaler is not None

    def autocast(self) -> AbstractContextManager[None]:
        if self._dtype == torch.float32:
            return nullcontext()
        return torch.autocast(device_type=self._device.type, dtype=self._dtype)

    def backward(self, loss: torch.Tensor) -> None:
        if self._scaler is not None:
            self._scaler.scale(loss).backward()
        else:
            loss.backward()

    def unscale(self, optimizer: torch.optim.Optimizer) -> None:
        if self._scaler is not None:
            self._scaler.unscale_(optimizer)

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        if self._scaler is not None:
            self._scaler.step(optimizer)
        else:
            optimizer.step()

    def update(self) -> None:
        if self._scaler is not None:
            self._scaler.update()


class GradientClipper:
    """Dynamically clips gradients using a rolling percentile of observed norms."""

    def __init__(
        self,
        *,
        percentile: float = 90.0,
        history_size: int = 100,
        max_clip_value: float = 6.0,
        min_clip_value: float = 2.0,
        warmup_steps: int = 30,
    ) -> None:
        self.percentile = percentile
        self.history_size = history_size
        self.max_clip_value = max_clip_value
        self.min_clip_value = min_clip_value
        self.warmup_steps = warmup_steps
        self._history: deque[float] = deque(maxlen=history_size)

    def clip(self, model: torch.nn.Module) -> tuple[float, float]:
        if len(self._history) >= self.warmup_steps:
            ordered = sorted(self._history)
            idx = int(len(ordered) * self.percentile / 100)
            idx = min(idx, len(ordered) - 1)
            thr = ordered[idx]
            clip_val = max(min(thr, self.max_clip_value), self.min_clip_value)
        else:
            clip_val = self.max_clip_value

        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
        if torch.isfinite(total_norm):
            self._history.append(total_norm.item())
        return (clip_val, float(total_norm))

    def state_dict(self) -> dict:
        return {
            "history": list(self._history),
            "percentile": self.percentile,
            "history_size": self.history_size,
            "max_clip_value": self.max_clip_value,
            "min_clip_value": self.min_clip_value,
            "warmup_steps": self.warmup_steps,
        }

    def load_state_dict(self, state: dict) -> None:
        self.percentile = state["percentile"]
        self.history_size = state["history_size"]
        self.max_clip_value = state["max_clip_value"]
        self.min_clip_value = state["min_clip_value"]
        self.warmup_steps = state["warmup_steps"]
        self._history = deque(state["history"], maxlen=self.history_size)


def token_entropy(
    token_ids: list[int] | torch.Tensor,
    skip_pad: int | None = None,
) -> float:
    """Compute the Shannon entropy (in bits) of the empirical token-id distribution."""
    ids = token_ids.flatten().tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)

    if skip_pad is not None:
        ids = [tid for tid in ids if tid != skip_pad]

    total = len(ids)
    if total == 0:
        return 0.0

    counts: dict[int, int] = {}
    for tid in ids:
        counts[tid] = counts.get(tid, 0) + 1

    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy
