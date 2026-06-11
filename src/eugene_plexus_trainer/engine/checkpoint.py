"""Checkpoint save/load + the reduced TrainingState.

Serializes model + optimizer + scheduler + gradient-clipper + a 4-field TrainingState
to a single ``.pt`` file. Handles torch.compile's ``_orig_mod.`` key prefix so a
checkpoint saved from a compiled (or uncompiled) model loads into either. TrainingState
tracks {iteration, epoch, tokens, data_iter_position}.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


@dataclass
class TrainingState:
    iteration: int = 0
    epoch: int = 0
    tokens: int = 0
    data_iter_position: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    def update_from_dict(self, data: dict[str, Any]) -> None:
        for key in ("iteration", "epoch", "tokens", "data_iter_position"):
            if key in data and data[key] is not None:
                setattr(self, key, int(data[key]))


def _strip_orig_mod(keys: set[str]) -> bool:
    return any(k.startswith("_orig_mod.") for k in keys)


def _reconcile(model: nn.Module, state: dict[str, Any]) -> dict[str, Any]:
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state.keys())
    model_compiled = _strip_orig_mod(model_keys)
    ckpt_compiled = _strip_orig_mod(ckpt_keys)
    if model_compiled and not ckpt_compiled:
        return {f"_orig_mod.{k}": v for k, v in state.items()}
    if ckpt_compiled and not model_compiled:
        return {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    return state


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    gradient_clipper: Any | None = None,
    training_state: TrainingState,
    meta: dict[str, Any] | None = None,
) -> int:
    """Atomically write a checkpoint; return its size in bytes."""
    base = getattr(model, "_orig_mod", model)
    payload: dict[str, Any] = {
        "model": base.state_dict(),
        "training_state": training_state.to_dict(),
        "optimizer_type": type(optimizer).__name__ if optimizer else None,
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "gradient_clipper": gradient_clipper.state_dict() if gradient_clipper else None,
        "meta": meta or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path.stat().st_size


def load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    gradient_clipper: Any | None = None,
    map_location: str = "cpu",
) -> TrainingState:
    """Restore model (and optionally optimizer/scheduler/clipper) state; return TrainingState."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(_reconcile(model, ckpt["model"]))
    if optimizer is not None and ckpt.get("optimizer"):
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler"):
        scheduler.load_state_dict(ckpt["scheduler"])
    if gradient_clipper is not None and ckpt.get("gradient_clipper"):
        gradient_clipper.load_state_dict(ckpt["gradient_clipper"])
    state = TrainingState()
    state.update_from_dict(ckpt.get("training_state", {}))
    return state
