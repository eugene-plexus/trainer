"""WSD (Warmup-Stable-Decay) learning-rate scheduler and Chinchilla step estimation.

This module provides a pure, self-contained learning-rate scheduler plus a helper
for computing a Chinchilla-optimal number of training steps. It depends only on
``torch`` and the Python standard library and accepts primitive parameters so it
can be reused without importing other engine modules.
"""

from __future__ import annotations

import logging
import math

import torch

log = logging.getLogger(__name__)


def compute_chinchilla_steps(
    num_params: int,
    batch_size: int,
    block_size: int,
    grad_accum_steps: int,
    tokens_per_param: float = 20.0,
) -> int:
    """Return the Chinchilla-optimal number of training steps.

    ``optimal_tokens = ceil(tokens_per_param * num_params)`` and
    ``tokens_per_step = batch_size * block_size * grad_accum_steps``. The result is
    ``max(1, ceil(optimal_tokens / max(1, tokens_per_step)))``.
    """
    optimal_tokens = math.ceil(tokens_per_param * num_params)
    tokens_per_step = batch_size * block_size * grad_accum_steps
    return max(1, math.ceil(optimal_tokens / max(1, tokens_per_step)))


class WSDScheduler:
    """Warmup-Stable-Decay learning-rate scheduler.

    The learning rate ramps linearly up over ``warmup_steps``, holds at ``max_lr``
    through the stable phase, then decays (cosine or linear) to ``min_lr`` over the
    final ``ceil(total_steps * decay_fraction)`` steps.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        warmup_steps: int,
        total_steps: int,
        max_lr: float,
        min_lr: float | None = None,
        decay_type: str = "cosine",
        decay_fraction: float = 0.1,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.max_lr = max_lr
        self.min_lr = max_lr / 10.0 if min_lr is None else min_lr
        self.decay_type = decay_type
        self.decay_fraction = decay_fraction
        self.decay_steps = math.ceil(total_steps * decay_fraction)
        self.decay_start = total_steps - self.decay_steps
        self._step_count = 0
        self._last_lr = self._compute_lr(self._step_count)
        self._apply()

    def _compute_lr(self, step: int) -> float:
        if step < self.warmup_steps:
            # (step + 1) so the first optimizer step gets a non-zero lr (the loop
            # steps the optimizer before the scheduler); reaches max_lr at warmup end.
            return self.max_lr * (step + 1) / max(1, self.warmup_steps)
        if step < self.decay_start:
            return self.max_lr
        progress = (step - self.decay_start) / max(1, self.decay_steps)
        progress = min(1.0, max(0.0, progress))
        if self.decay_type == "linear":
            return self.max_lr + (self.min_lr - self.max_lr) * progress
        return self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

    def _apply(self) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = self._last_lr

    def step(self) -> None:
        """Advance the scheduler by one step and update every param group's lr."""
        self._step_count += 1
        self._last_lr = self._compute_lr(self._step_count)
        self._apply()

    def get_last_lr(self) -> list[float]:
        """Return the most recently computed lr for each optimizer param group."""
        return [self._last_lr for _ in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        """Return the scheduler state (the internal step counter)."""
        return {"step": self._step_count}

    def load_state_dict(self, state: dict) -> None:
        """Restore the scheduler state and re-apply the corresponding lr."""
        self._step_count = state["step"]
        self._last_lr = self._compute_lr(self._step_count)
        self._apply()


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    kind: str = "wsd",
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr: float | None = None,
    decay_type: str = "cosine",
    decay_fraction: float = 0.1,
) -> WSDScheduler:
    """Build a scheduler. Only ``"wsd"`` is implemented.

    For ``"epoch"``, ``"plateau"``, or ``"cosine"`` (or any other ``kind``) this
    falls back to the WSD scheduler rather than raising.
    """
    if kind != "wsd":
        log.warning("Scheduler kind %r is not implemented; falling back to WSD.", kind)
    return WSDScheduler(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        max_lr=max_lr,
        min_lr=min_lr,
        decay_type=decay_type,
        decay_fraction=decay_fraction,
    )
