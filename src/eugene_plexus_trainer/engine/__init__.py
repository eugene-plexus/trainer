"""Training-execution engine for the Eugene Plexus `trainer` component.

A generic PyTorch pretraining stack: a decoder-only transformer
(GQA + RoPE + RMSNorm + SwiGLU, with optional MoE / MoD / differential attention /
block-attention residual), AdamW / SGD / Muon optimizers, a WSD scheduler, AMP mixed
precision, dynamic gradient clipping, GPU discovery, Arrow-shard data loading, and
checkpoint/resume. Runs execute in child processes; the engine owns their lifecycle.
"""

from __future__ import annotations

from .engine import BadRequestError, ConflictError, EngineError, NotFoundError, TrainerEngine

__all__ = [
    "BadRequestError",
    "ConflictError",
    "EngineError",
    "NotFoundError",
    "TrainerEngine",
]
