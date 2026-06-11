"""FastAPI app factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI

from . import __version__
from .auth_state import load_auth_state
from .config import ConfigStore
from .dependencies import require_authorized, require_operator
from .engine import TrainerEngine
from .routes import admin as admin_routes
from .routes import config as config_routes
from .routes import health as health_routes
from .routes import trainer as trainer_routes
from .settings import Settings, load_settings

log = logging.getLogger(__name__)


def _parse_gpu_indices(raw: str | None) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    for part in str(raw).split(","):
        part = part.strip()
        if part:
            try:
                out.append(int(part))
            except ValueError:
                log.warning("ignoring non-integer GPU index %r in defaultGpuIndices", part)
    return out


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    config_store = ConfigStore(settings.config_file)
    if settings.safe_mode:
        log.warning(
            "starting in SAFE MODE (EUGENE_PLEXUS_TRN_SAFE_MODE=1); ignoring "
            "%s and running on defaults. Fix config via /v1/config, then "
            "restart without the env var.",
            settings.config_file,
        )
    else:
        config_store.load()
    app.state.config_store = config_store
    app.state.safe_mode = settings.safe_mode

    # v0.2 auth state. Tests can pre-populate `app.state.auth_state` to
    # exercise authed paths; the default lifespan build reads env vars
    # via Settings and produces an auth-disabled state when the watchdog
    # didn't supply AUTH_SIGNING_KEY.
    if not hasattr(app.state, "auth_state"):
        app.state.auth_state = load_auth_state(
            signing_key_b64=settings.auth_signing_key,
            service_token=settings.service_token,
            master_key_b64=settings.master_key,
        )

    # Build the execution engine. Skipped in safe mode (engine stays None,
    # run routes return 503, /healthz degraded, config reachable for repair).
    # A build failure degrades rather than crashing the process, per
    # feedback_degraded_mode_required.md. Tests may pre-inject an engine.
    if not hasattr(app.state, "engine"):
        if settings.safe_mode:
            app.state.engine = None
            app.state.engine_error = (
                "safe mode active (EUGENE_PLEXUS_TRN_SAFE_MODE=1); training "
                "operations are refused until it is cleared"
            )
        else:
            try:
                app.state.engine = TrainerEngine(
                    output_dir=Path(config_store.get("outputDir")),
                    checkpoint_dir=Path(config_store.get("checkpointDir")),
                    data_root=Path(config_store.get("dataRoot")),
                    default_gpu_indices=_parse_gpu_indices(config_store.get("defaultGpuIndices")),
                    min_gpu_memory_gb=float(config_store.get("minGpuMemoryGb") or 8.0),
                )
                app.state.engine_error = None
            except Exception as e:  # degrade instead of crashing the process
                log.exception("failed to build the trainer engine; entering degraded mode")
                app.state.engine = None
                app.state.engine_error = f"trainer engine failed to initialize: {e}"

    yield

    engine = getattr(app.state, "engine", None)
    if engine is not None:
        engine.shutdown()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build a FastAPI app with all routers mounted."""
    settings = settings or load_settings()

    app = FastAPI(
        title="Eugene Plexus — trainer",
        description=(
            "Local LLM training execution engine. v0.3 skeleton ships the "
            "control-plane wire shape; the execution engine is future work."
        ),
        version=__version__,
        lifespan=_lifespan,
    )
    app.state.settings = settings

    # Health stays unauthenticated — supervisors and load balancers need
    # to probe it without holding credentials.
    app.include_router(health_routes.router)

    # Config edits are operator-only — service tokens are rejected so a
    # compromised peer can't reconfigure the trainer (e.g. repoint the
    # checkpoint directory).
    operator = [Depends(require_operator)]
    app.include_router(config_routes.router, dependencies=operator)
    app.include_router(admin_routes.router, dependencies=operator)

    # Run control: the coordinator (service:coordinator) drives runs;
    # operators may also drive runs through the UI.
    app.include_router(trainer_routes.router, dependencies=[Depends(require_authorized)])

    return app
