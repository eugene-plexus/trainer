"""The training loop — builds a run from its TrainingRunRequest and executes it.

A standard PyTorch pretraining loop: fetch batch -> forward under autocast -> loss ->
backward (grad accumulation) -> unscale -> dynamic clip -> optimizer step -> scheduler
step. Periodically logs a metric point, runs a small eval pass, and checkpoints. Status
and metrics are written to the run directory so the trainer service (and the UI) can
poll them. A control channel is polled each step for pause/cancel.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch

from .._generated.common_models import TrainingRunRequest
from . import runstate
from .checkpoint import TrainingState, load_checkpoint, save_checkpoint
from .dataloader import ArrowShardDataLoader
from .model import GPTModel, num_parameters
from .optim import build_optimizer
from .precision import GradientClipper, PrecisionManager, token_entropy
from .scheduler import build_scheduler, compute_chinchilla_steps

_SUPPORTED_KINDS = {"pretraining"}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _enum(value: Any, default: str) -> str:
    if value is None:
        return default
    return getattr(value, "value", value)


def _select_device(hardware: Any) -> torch.device:
    mode = _enum(hardware.mode, "cpu")
    if mode != "cpu" and torch.cuda.is_available():
        idx = (hardware.gpuIndices or [0])[0]
        return torch.device(f"cuda:{idx}")
    return torch.device("cpu")


def run_training(run_dir: Path, *, data_root: Path, checkpoint_dir: Path) -> None:
    """Execute the run described by ``run_dir/request.json``. Never raises; failures
    land in ``run.json`` as status=failed with lastError."""
    try:
        req = TrainingRunRequest.model_validate(runstate.read_request(run_dir))
    except Exception as e:  # malformed request -> failed
        runstate.update_run(run_dir, status="failed", lastError=f"invalid request: {e}")
        return

    kind = _enum(req.recipe.kind, "pretraining")
    if kind not in _SUPPORTED_KINDS:
        supported = sorted(_SUPPORTED_KINDS)
        runstate.update_run(
            run_dir,
            status="failed",
            lastError=f"recipe kind {kind!r} is not supported yet (v0.3 supports {supported})",
        )
        return

    try:
        _execute(req, run_dir, data_root=data_root, checkpoint_dir=checkpoint_dir)
    except Exception as e:  # surface any training failure as a failed run
        runstate.update_run(run_dir, status="failed", lastError=str(e), finishedAt=_now())


def _execute(
    req: TrainingRunRequest, run_dir: Path, *, data_root: Path, checkpoint_dir: Path
) -> None:
    runstate.update_run(run_dir, status="preparing")
    hp = req.hyperparameters
    device = _select_device(req.hardware)

    model = GPTModel(req.architecture).to(device)
    n_params = num_parameters(model)

    opt_cfg = hp.optimizer
    optimizer = build_optimizer(
        model,
        kind=_enum(opt_cfg.kind, "adamw") if opt_cfg else "adamw",
        lr=(opt_cfg.learningRate if opt_cfg else 3e-4),
        weight_decay=(opt_cfg.weightDecay if opt_cfg and opt_cfg.weightDecay is not None else 0.1),
        betas=tuple(opt_cfg.betas) if opt_cfg and opt_cfg.betas else (0.9, 0.95),  # type: ignore[arg-type]
        eps=(opt_cfg.eps if opt_cfg and opt_cfg.eps is not None else 1e-8),
        fused=bool(opt_cfg.fused) if opt_cfg and opt_cfg.fused is not None else True,
    )

    batch_size = hp.batchSize or 8
    grad_accum = hp.gradAccumSteps or 1
    block_size = req.architecture.blockSize
    datasets = [(str(d.datasetId), d.samplingWeight or 1.0) for d in req.datasets]
    loader = ArrowShardDataLoader(
        data_root=data_root, datasets=datasets, batch_size=batch_size, seed=hp.seed or 1337
    )
    self_meta = _self_describing_meta(req, data_root)

    sch_cfg = hp.scheduler
    max_lr = (sch_cfg.maxLr if sch_cfg and sch_cfg.maxLr else None) or (
        opt_cfg.learningRate if opt_cfg else 3e-4
    )
    tokens_per_param = (sch_cfg.chinchillaTokensPerParam if sch_cfg else None) or 20.0
    total_steps = (
        hp.maxSteps
        or (sch_cfg.totalSteps if sch_cfg and sch_cfg.totalSteps else None)
        or compute_chinchilla_steps(n_params, batch_size, block_size, grad_accum, tokens_per_param)
    )
    scheduler = build_scheduler(
        optimizer,
        kind=_enum(sch_cfg.kind, "wsd") if sch_cfg else "wsd",
        warmup_steps=(
            sch_cfg.warmupSteps if sch_cfg and sch_cfg.warmupSteps else min(2000, total_steps // 10)
        ),
        total_steps=total_steps,
        max_lr=max_lr,
        min_lr=(sch_cfg.minLr if sch_cfg and sch_cfg.minLr else None),
        decay_type=_enum(sch_cfg.decayType, "cosine") if sch_cfg else "cosine",
        decay_fraction=(sch_cfg.decayFraction if sch_cfg and sch_cfg.decayFraction else 0.1),
    )

    prec_cfg = hp.precision
    precision = PrecisionManager(
        device=device,
        dtype=_enum(prec_cfg.dtype, "auto") if prec_cfg else "auto",
        grad_scaler=_enum(prec_cfg.gradScaler, "auto") if prec_cfg else "auto",
    )
    clip_cfg = hp.gradientClip
    clipper = GradientClipper(
        percentile=(clip_cfg.percentile if clip_cfg and clip_cfg.percentile else 90.0),
        history_size=(clip_cfg.historySize if clip_cfg and clip_cfg.historySize else 100),
        max_clip_value=(clip_cfg.maxClipValue if clip_cfg and clip_cfg.maxClipValue else 6.0),
        min_clip_value=(clip_cfg.minClipValue if clip_cfg and clip_cfg.minClipValue else 2.0),
    )

    state = TrainingState()
    ckpt_dir = checkpoint_dir / run_dir.name
    latest = ckpt_dir / "latest.pt"
    if latest.exists():  # resume a paused/interrupted run from its last checkpoint
        state = load_checkpoint(
            latest,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            gradient_clipper=clipper,
            map_location=str(device),
        )

    log_interval = max(1, total_steps // 50)
    eval_interval = max(log_interval, total_steps // 5)
    ckpt_interval = max(1, total_steps // 4)
    best_val = float("inf")
    ckpt_count = 0

    runstate.update_run(
        run_dir,
        status="running",
        startedAt=_now(),
        totalSteps=total_steps,
        currentStep=state.iteration,
    )
    model.train()
    start = state.iteration
    t0 = time.time()
    running = 0.0

    for step in range(start, total_steps):
        control = runstate.read_control(run_dir)
        if control in ("cancel", "pause"):
            runstate.clear_control(run_dir)
            ckpt_count += _save(
                run_dir,
                ckpt_dir,
                model,
                optimizer,
                scheduler,
                clipper,
                state,
                step,
                best_val,
                self_meta,
            )
            runstate.update_run(
                run_dir,
                status="cancelled" if control == "cancel" else "paused",
                finishedAt=_now(),
                checkpointCount=ckpt_count,
            )
            return

        optimizer.zero_grad(set_to_none=True)
        last_x = None
        for _ in range(grad_accum):
            batch = loader.next_batch().to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            last_x = x
            with precision.autocast():
                _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            running += loss.item()
            precision.backward(loss / grad_accum)

        precision.unscale(optimizer)
        clip_val, grad_norm = clipper.clip(model)
        precision.step(optimizer)
        precision.update()
        scheduler.step()

        state.iteration = step + 1
        assert last_x is not None
        state.tokens += grad_accum * batch_size * last_x.shape[1]

        if state.iteration % log_interval == 0 or state.iteration == total_steps:
            avg_loss = running / (log_interval * grad_accum)
            running = 0.0
            tok_per_sec = state.tokens / max(1e-6, time.time() - t0)
            val_loss = None
            if state.iteration % eval_interval == 0 or state.iteration == total_steps:
                val_loss = _estimate_loss(model, loader, device)
                best_val = min(best_val, val_loss)
            point = {
                "step": state.iteration,
                "timestamp": _now(),
                "loss": round(avg_loss, 6),
                "valLoss": round(val_loss, 6) if val_loss is not None else None,
                "learningRate": scheduler.get_last_lr()[0],
                "gradNorm": round(grad_norm, 6),
                "gradClipValue": round(clip_val, 6),
                "tokensPerSec": round(tok_per_sec, 2),
                "tokenEntropy": _entropy(model, last_x),
            }
            runstate.append_metric(run_dir, {k: v for k, v in point.items() if v is not None})
            runstate.update_run(
                run_dir,
                currentStep=state.iteration,
                tokensSeen=state.tokens,
                progressFraction=round(state.iteration / total_steps, 4),
                latestMetrics={k: v for k, v in point.items() if v is not None},
                bestValLoss=best_val if best_val != float("inf") else None,
            )

        if state.iteration % ckpt_interval == 0:
            ckpt_count += _save(
                run_dir,
                ckpt_dir,
                model,
                optimizer,
                scheduler,
                clipper,
                state,
                state.iteration,
                best_val,
                self_meta,
            )
            runstate.update_run(run_dir, checkpointCount=ckpt_count)

    ckpt_count += _save(
        run_dir,
        ckpt_dir,
        model,
        optimizer,
        scheduler,
        clipper,
        state,
        state.iteration,
        best_val,
        self_meta,
    )
    runstate.update_run(
        run_dir,
        status="completed",
        finishedAt=_now(),
        progressFraction=1.0,
        checkpointCount=ckpt_count,
        currentStep=state.iteration,
    )


def _read_tokenizer_json(data_root: Path, tokenizer_id: Any) -> str | None:
    """Best-effort read of a dataset tokenizer's ``tokenizer.json`` text, so it
    can travel inside the checkpoint. Returns None if absent/unreadable."""
    path = data_root / "tokenizers" / str(tokenizer_id) / "tokenizer.json"
    try:
        return path.read_text(encoding="utf-8") if path.exists() else None
    except OSError:
        return None


def _self_describing_meta(req: TrainingRunRequest, data_root: Path) -> dict[str, Any]:
    """Architecture + tokenizer embedded in every checkpoint so a consumer
    (eval, inference) can rebuild and run the model standalone — no shared code
    or config with the trainer beyond the schema."""
    return {
        "architecture": req.architecture.model_dump(mode="json"),
        "tokenizer": {
            "tokenizerId": str(req.tokenizer.tokenizerId),
            "vocabFingerprint": req.tokenizer.vocabFingerprint,
            "tokenizerJson": _read_tokenizer_json(data_root, req.tokenizer.tokenizerId),
        },
    }


def _save(
    run_dir: Path,
    ckpt_dir: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    clipper: Any,
    state: TrainingState,
    step: int,
    best_val: float,
    extra_meta: dict[str, Any],
) -> int:
    val = best_val if best_val != float("inf") else None
    meta = {"step": step, "valLoss": val, **extra_meta}
    step_path = ckpt_dir / f"step_{step}.pt"
    size = save_checkpoint(
        step_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        gradient_clipper=clipper,
        training_state=state,
        meta=meta,
    )
    save_checkpoint(
        ckpt_dir / "latest.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        gradient_clipper=clipper,
        training_state=state,
        meta=meta,
    )
    runstate.append_checkpoint(
        run_dir,
        {
            "checkpointId": str(uuid4()),
            "runId": run_dir.name,
            "step": step,
            "path": str(step_path),
            "sizeBytes": size,
            "createdAt": _now(),
            "valLoss": val,
        },
    )
    return 1


@torch.no_grad()
def _estimate_loss(
    model: GPTModel, loader: ArrowShardDataLoader, device: torch.device, n: int = 8
) -> float:
    model.eval()
    total = 0.0
    for _ in range(n):
        batch = loader.next_batch().to(device)
        _, loss = model(batch[:, :-1], batch[:, 1:])
        total += float(loss) if loss is not None else 0.0
    model.train()
    return total / n


@torch.no_grad()
def _entropy(model: GPTModel, x: torch.Tensor | None) -> float | None:
    if x is None:
        return None
    model.eval()
    logits, _ = model(x)
    model.train()
    return round(token_entropy(logits.argmax(dim=-1)), 4)
