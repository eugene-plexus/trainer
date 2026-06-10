"""Trainer domain routes: run control, checkpoints, hardware, estimate.

v0.3 SKELETON. The real training-execution engine is not implemented
yet, so run-control endpoints (start/pause/resume/cancel, events,
metrics, per-run + single checkpoint read/delete) return `501 Not
Implemented` with a standard `Problem` body. The endpoints whose answer
doesn't depend on a running engine are real:

  * `GET /v1/trainer/runs` returns an empty list (no runs exist yet).
  * `GET /v1/trainer/hardware` returns a discovered-device inventory —
    empty in the skeleton (no GPU discovery wired) but the real shape.
  * `POST /v1/trainer/estimate` validates the posted architecture and
    computes param count / VRAM / Chinchilla-token estimates from it.

When the engine lands it replaces the 501s; the wire shapes here are the
long-term contract.
"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Query, Request, Response, status

from .._generated.common_models import Problem
from .._generated.models import (
    ArchitectureConfig,
    RunStatus,
    TrainingRun,
    TrainingRunRequest,
    V1TrainerEstimatePostResponse,
    V1TrainerHardwareGetResponse,
    V1TrainerRunsGetResponse,
    V1TrainerRunsRunIdCheckpointsGetResponse,
    V1TrainerRunsRunIdMetricsGetResponse,
)

router = APIRouter(tags=["trainer"])

_ENGINE_NOT_IMPLEMENTED = (
    "trainer execution engine not implemented in the v0.3 skeleton; "
    "this repo ships the control-plane wire shape only"
)


def _not_implemented(operation: str) -> Response:
    problem = Problem(
        type="https://github.com/eugene-plexus/trainer#engine-not-implemented",
        title="Trainer engine not implemented",
        status=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"{operation}: {_ENGINE_NOT_IMPLEMENTED}.",
        component="trainer",
    )
    return Response(
        content=problem.model_dump_json(exclude_none=True),
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        media_type="application/problem+json",
    )


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #


@router.get("/v1/trainer/runs", response_model=V1TrainerRunsGetResponse)
async def list_runs(
    request: Request,
    projectId: UUID | None = Query(default=None),
    status: RunStatus | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> V1TrainerRunsGetResponse:
    """List training runs. The skeleton has no engine and therefore no
    runs — returns an empty list rather than 501 so callers polling for
    run history get a valid empty result."""
    return V1TrainerRunsGetResponse(runs=[])


@router.post("/v1/trainer/runs", status_code=status.HTTP_201_CREATED)
async def start_run(request: Request, body: TrainingRunRequest) -> Response:
    return _not_implemented("startRun")


@router.get("/v1/trainer/runs/{run_id}", response_model=TrainingRun)
async def get_run(request: Request, run_id: UUID) -> Response:
    return _not_implemented("getRun")


@router.post("/v1/trainer/runs/{run_id}/pause", status_code=202)
async def pause_run(request: Request, run_id: UUID) -> Response:
    return _not_implemented("pauseRun")


@router.post("/v1/trainer/runs/{run_id}/resume", status_code=202)
async def resume_run(request: Request, run_id: UUID) -> Response:
    return _not_implemented("resumeRun")


@router.post("/v1/trainer/runs/{run_id}/cancel", status_code=202)
async def cancel_run(request: Request, run_id: UUID) -> Response:
    return _not_implemented("cancelRun")


@router.get("/v1/trainer/runs/{run_id}/events")
async def stream_run_events(request: Request, run_id: UUID) -> Response:
    return _not_implemented("streamRunEvents")


@router.get(
    "/v1/trainer/runs/{run_id}/metrics",
    response_model=V1TrainerRunsRunIdMetricsGetResponse,
)
async def get_run_metrics(
    request: Request,
    run_id: UUID,
    sinceStep: int | None = Query(default=None, ge=0),
    limit: int = Query(default=1000, ge=1, le=5000),
) -> Response:
    return _not_implemented("getRunMetrics")


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #


@router.get(
    "/v1/trainer/runs/{run_id}/checkpoints",
    response_model=V1TrainerRunsRunIdCheckpointsGetResponse,
)
async def list_run_checkpoints(request: Request, run_id: UUID) -> Response:
    return _not_implemented("listRunCheckpoints")


@router.get("/v1/trainer/checkpoints/{checkpoint_id}")
async def get_checkpoint(request: Request, checkpoint_id: UUID) -> Response:
    return _not_implemented("getCheckpoint")


@router.delete("/v1/trainer/checkpoints/{checkpoint_id}", status_code=204)
async def delete_checkpoint(request: Request, checkpoint_id: UUID) -> Response:
    return _not_implemented("deleteCheckpoint")


# --------------------------------------------------------------------------- #
# Hardware + estimate (engine-independent: real responses)
# --------------------------------------------------------------------------- #


@router.get("/v1/trainer/hardware", response_model=V1TrainerHardwareGetResponse)
async def get_hardware(request: Request) -> V1TrainerHardwareGetResponse:
    """Discovered GPUs + recommended selection.

    The v0.3 skeleton does not wire GPU discovery (no torch/pynvml
    dependency yet), so it reports an empty inventory — the real wire
    shape with no devices, rather than a 501. The engine work adds
    pynvml-backed discovery here.
    """
    return V1TrainerHardwareGetResponse(devices=[])


def _estimate_params(arch: ArchitectureConfig) -> int:
    """Rough decoder-only transformer parameter count.

    Embeddings + per-layer attention and MLP. Uses a 4x MLP expansion as
    a generic default (the recipe's exact ffn ratio isn't carried on the
    bare ArchitectureConfig). Good enough for the pre-run "how big is
    this" affordance; the engine reports exact counts once a model is
    built.
    """
    d = arch.nEmbd
    layers = arch.nLayer
    vocab = arch.vocabSize

    embedding = vocab * d
    attn_per_layer = 4 * d * d  # q, k, v, o projections
    mlp_per_layer = 2 * d * (4 * d)  # up + down with 4x expansion
    per_layer = attn_per_layer + mlp_per_layer
    # weightTying defaults true; count the output head separately only when
    # untied.
    head = 0 if (arch.weightTying is None or arch.weightTying) else vocab * d

    return embedding + layers * per_layer + head


@router.post("/v1/trainer/estimate", response_model=V1TrainerEstimatePostResponse)
async def estimate_architecture(
    request: Request,
    body: ArchitectureConfig,
) -> V1TrainerEstimatePostResponse:
    """Validate an architecture and estimate param count / VRAM / Chinchilla tokens.

    Engine-independent arithmetic, so this is a real response in the
    skeleton. Validates the cross-field constraint the schema can't
    express (nEmbd divisible by nHead) and returns advisory estimates.
    """
    errors: list[str] = []
    if body.nEmbd % body.nHead != 0:
        errors.append(f"nEmbd ({body.nEmbd}) must be divisible by nHead ({body.nHead})")
    if body.nKvHead is not None and body.nHead % body.nKvHead != 0:
        errors.append(f"nHead ({body.nHead}) must be divisible by nKvHead ({body.nKvHead})")

    if errors:
        return V1TrainerEstimatePostResponse(valid=False, validationErrors=errors)

    param_count = _estimate_params(body)

    # Mixed-precision working-set rule of thumb: 2 bytes/param weights +
    # 2 bytes/param grads + 8 bytes/param Adam state (fp32 m + v) = 18
    # bytes/param, plus a ~20% activation pad. Advisory only.
    bytes_per_param = 18
    working_set = param_count * bytes_per_param * 1.2
    estimated_vram_gb = working_set / (1024**3)

    # Chinchilla-optimal: ~20 tokens per parameter.
    chinchilla_tokens = param_count * 20

    return V1TrainerEstimatePostResponse(
        valid=True,
        paramCount=param_count,
        estimatedVramGb=estimated_vram_gb,
        chinchillaTokens=chinchilla_tokens,
    )
