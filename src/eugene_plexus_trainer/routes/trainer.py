"""Trainer domain routes: run control, checkpoints, hardware, estimate.

Drives the TrainerEngine (app.state.engine). When the engine is unavailable (safe
mode or a build failure that left the component degraded) the run/checkpoint routes
return 503 and config stays reachable. Engine errors map to HTTP codes: not-found ->
404, precondition/validation -> 400, single-active-run conflict -> 409. `estimate`
is engine-independent arithmetic and always answers; live SSE `events` are deferred
in v0.3 (poll `/metrics`).
"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Query, Request, Response, status
from fastapi.responses import JSONResponse

from .._generated.common_models import (
    ArchitectureConfig,
    Problem,
    RunStatus,
    TrainingRunRequest,
)
from .._generated.models import V1TrainerEstimatePostResponse
from ..engine.engine import (
    BadRequestError,
    ConflictError,
    EngineError,
    NotFoundError,
    TrainerEngine,
)

router = APIRouter(tags=["trainer"])


def _problem(status_code: int, title: str, detail: str) -> JSONResponse:
    slug = title.replace(" ", "-").lower()
    body = Problem(
        type=f"https://github.com/eugene-plexus/trainer#{slug}",
        title=title,
        status=status_code,
        detail=detail,
        component="trainer",
    )
    return JSONResponse(
        status_code=status_code,
        media_type="application/problem+json",
        content=body.model_dump(exclude_none=True),
    )


def _engine_or_problem(request: Request) -> TrainerEngine | JSONResponse:
    engine: TrainerEngine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        detail = getattr(request.app.state, "engine_error", None) or "trainer engine unavailable"
        return _problem(status.HTTP_503_SERVICE_UNAVAILABLE, "Trainer engine unavailable", detail)
    return engine


def _map_error(e: EngineError) -> JSONResponse:
    if isinstance(e, NotFoundError):
        return _problem(status.HTTP_404_NOT_FOUND, "Not found", str(e))
    if isinstance(e, ConflictError):
        return _problem(status.HTTP_409_CONFLICT, "Conflict", str(e))
    if isinstance(e, BadRequestError):
        return _problem(status.HTTP_400_BAD_REQUEST, "Bad request", str(e))
    return _problem(status.HTTP_500_INTERNAL_SERVER_ERROR, "Engine error", str(e))


def _ok(model: object, status_code: int = status.HTTP_200_OK) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=model.model_dump(mode="json"))  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #
@router.get("/v1/trainer/runs")
async def list_runs(
    request: Request,
    projectId: UUID | None = Query(default=None),
    status: RunStatus | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> JSONResponse:
    engine = _engine_or_problem(request)
    if isinstance(engine, JSONResponse):
        return engine
    runs = engine.list_runs(
        project_id=str(projectId) if projectId else None,
        status=getattr(status, "value", status),
        limit=limit,
    )
    return JSONResponse(content={"runs": [r.model_dump(mode="json") for r in runs]})


@router.post("/v1/trainer/runs")
async def start_run(request: Request, body: TrainingRunRequest) -> JSONResponse:
    engine = _engine_or_problem(request)
    if isinstance(engine, JSONResponse):
        return engine
    try:
        return _ok(engine.start_run(body), status.HTTP_201_CREATED)
    except EngineError as e:
        return _map_error(e)


@router.get("/v1/trainer/runs/{run_id}")
async def get_run(request: Request, run_id: UUID) -> JSONResponse:
    engine = _engine_or_problem(request)
    if isinstance(engine, JSONResponse):
        return engine
    run = engine.get_run(str(run_id))
    if run is None:
        return _problem(status.HTTP_404_NOT_FOUND, "Not found", f"run {run_id} not found")
    return _ok(run)


def _run_action(request: Request, run_id: UUID, action: str) -> JSONResponse:
    engine = _engine_or_problem(request)
    if isinstance(engine, JSONResponse):
        return engine
    try:
        method = getattr(engine, f"{action}_run")
        return _ok(method(str(run_id)), status.HTTP_202_ACCEPTED)
    except EngineError as e:
        return _map_error(e)


@router.post("/v1/trainer/runs/{run_id}/pause")
async def pause_run(request: Request, run_id: UUID) -> JSONResponse:
    return _run_action(request, run_id, "pause")


@router.post("/v1/trainer/runs/{run_id}/resume")
async def resume_run(request: Request, run_id: UUID) -> JSONResponse:
    return _run_action(request, run_id, "resume")


@router.post("/v1/trainer/runs/{run_id}/cancel")
async def cancel_run(request: Request, run_id: UUID) -> JSONResponse:
    return _run_action(request, run_id, "cancel")


@router.get("/v1/trainer/runs/{run_id}/events")
async def stream_run_events(request: Request, run_id: UUID) -> JSONResponse:
    # Live SSE is deferred in v0.3; the UI/peers poll GET /metrics instead.
    return _problem(
        status.HTTP_501_NOT_IMPLEMENTED,
        "Not implemented",
        "live SSE run events are deferred in v0.3; poll GET /v1/trainer/runs/{id}/metrics",
    )


@router.get("/v1/trainer/runs/{run_id}/metrics")
async def get_run_metrics(
    request: Request,
    run_id: UUID,
    sinceStep: int = Query(default=0, ge=0),
    limit: int = Query(default=1000, ge=1, le=5000),
) -> JSONResponse:
    engine = _engine_or_problem(request)
    if isinstance(engine, JSONResponse):
        return engine
    try:
        points = engine.get_run_metrics(str(run_id), since_step=sinceStep, limit=limit)
    except EngineError as e:
        return _map_error(e)
    return JSONResponse(content={"points": [p.model_dump(mode="json") for p in points]})


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
@router.get("/v1/trainer/runs/{run_id}/checkpoints")
async def list_run_checkpoints(request: Request, run_id: UUID) -> JSONResponse:
    engine = _engine_or_problem(request)
    if isinstance(engine, JSONResponse):
        return engine
    try:
        cks = engine.list_run_checkpoints(str(run_id))
    except EngineError as e:
        return _map_error(e)
    return JSONResponse(content={"checkpoints": [c.model_dump(mode="json") for c in cks]})


@router.get("/v1/trainer/checkpoints/{checkpoint_id}")
async def get_checkpoint(request: Request, checkpoint_id: UUID) -> JSONResponse:
    engine = _engine_or_problem(request)
    if isinstance(engine, JSONResponse):
        return engine
    ckpt = engine.get_checkpoint(str(checkpoint_id))
    if ckpt is None:
        return _problem(
            status.HTTP_404_NOT_FOUND, "Not found", f"checkpoint {checkpoint_id} not found"
        )
    return _ok(ckpt)


@router.delete("/v1/trainer/checkpoints/{checkpoint_id}")
async def delete_checkpoint(request: Request, checkpoint_id: UUID) -> Response:
    engine = _engine_or_problem(request)
    if isinstance(engine, JSONResponse):
        return engine
    if not engine.delete_checkpoint(str(checkpoint_id)):
        return _problem(
            status.HTTP_404_NOT_FOUND, "Not found", f"checkpoint {checkpoint_id} not found"
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------------- #
# Hardware + estimate
# --------------------------------------------------------------------------- #
@router.get("/v1/trainer/hardware")
async def get_hardware(request: Request) -> JSONResponse:
    engine = _engine_or_problem(request)
    if isinstance(engine, JSONResponse):
        return engine
    devices = engine.discover_hardware()
    return JSONResponse(content={"devices": [d.model_dump(mode="json") for d in devices]})


def _estimate_params(arch: ArchitectureConfig) -> int:
    d = arch.nEmbd
    layers = arch.nLayer
    vocab = arch.vocabSize
    embedding = vocab * d
    attn_per_layer = 4 * d * d
    mlp_per_layer = 2 * d * (4 * d)
    per_layer = attn_per_layer + mlp_per_layer
    head = 0 if (arch.weightTying is None or arch.weightTying) else vocab * d
    return embedding + layers * per_layer + head


@router.post("/v1/trainer/estimate", response_model=V1TrainerEstimatePostResponse)
async def estimate_architecture(
    request: Request,
    body: ArchitectureConfig,
) -> V1TrainerEstimatePostResponse:
    """Validate an architecture and estimate param count / VRAM / Chinchilla tokens.

    Engine-independent arithmetic, so it answers even in degraded / safe mode.
    """
    errors: list[str] = []
    if body.nEmbd % body.nHead != 0:
        errors.append(f"nEmbd ({body.nEmbd}) must be divisible by nHead ({body.nHead})")
    if body.nKvHead is not None and body.nHead % body.nKvHead != 0:
        errors.append(f"nHead ({body.nHead}) must be divisible by nKvHead ({body.nKvHead})")
    if errors:
        return V1TrainerEstimatePostResponse(valid=False, validationErrors=errors)

    param_count = _estimate_params(body)
    estimated_vram_gb = param_count * 18 * 1.2 / (1024**3)
    return V1TrainerEstimatePostResponse(
        valid=True,
        paramCount=param_count,
        estimatedVramGb=estimated_vram_gb,
        chinchillaTokens=param_count * 20,
    )
