"""TrainerEngine — owns training runs and their checkpoints.

Torch-free at module load so the trainer service boots (and serves /healthz + /config)
even without torch; the run subprocess is where torch lives. Each run executes in a
child process (isolating a training crash from the control plane); `inline` mode runs
the loop in-process synchronously for tests. Run state lives on disk under the output
dir, so it survives a service restart and is read back into the API.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .._generated.common_models import (
    Checkpoint,
    TrainingMetricPoint,
    TrainingRun,
    TrainingRunRequest,
)
from .._generated.models import Device
from . import runstate

log = logging.getLogger(__name__)

_ACTIVE = {"queued", "preparing", "running", "paused"}
_RUNNING = {"queued", "preparing", "running"}
_SUPPORTED_KINDS = {"pretraining"}


class EngineError(Exception):
    """Base for engine errors mapped to HTTP codes by the routes."""


class NotFoundError(EngineError):
    """Referenced run/checkpoint does not exist (-> 404)."""


class BadRequestError(EngineError):
    """Malformed request or precondition violation (-> 400)."""


class ConflictError(EngineError):
    """Single-active-run-per-project violated (-> 409)."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


class TrainerEngine:
    def __init__(
        self,
        *,
        output_dir: Path,
        checkpoint_dir: Path,
        data_root: Path,
        default_gpu_indices: list[int] | None = None,
        min_gpu_memory_gb: float = 8.0,
        inline: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.data_root = Path(data_root)
        self.default_gpu_indices = default_gpu_indices or []
        self.min_gpu_memory_gb = min_gpu_memory_gb
        self.inline = inline
        for d in (self.output_dir, self.checkpoint_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._reap_stale_runs()

    # ----------------------------------------------------------------- #
    def _run_dir(self, run_id: str) -> Path:
        return self.output_dir / run_id

    def _reap_stale_runs(self) -> None:
        # On a fresh process no child is tracked, so any run that claims to be
        # mid-flight was interrupted by the restart. paused runs are resumable.
        for run_json in self.output_dir.glob("*/run.json"):
            run = runstate.read_run(run_json.parent)
            if run and run.get("status") in _RUNNING:
                runstate.update_run(
                    run_json.parent, status="failed", lastError="interrupted by a trainer restart"
                )

    def shutdown(self) -> None:
        for proc in self._procs.values():
            if proc.poll() is None:
                proc.terminate()

    # ----------------------------------------------------------------- #
    # Runs
    # ----------------------------------------------------------------- #
    def list_runs(
        self, *, project_id: str | None = None, status: str | None = None, limit: int = 50
    ) -> list[TrainingRun]:
        runs: list[TrainingRun] = []
        for run_json in self.output_dir.glob("*/run.json"):
            run = runstate.read_run(run_json.parent)
            if not run:
                continue
            if project_id is not None and str(run.get("projectId")) != str(project_id):
                continue
            if status is not None and run.get("status") != status:
                continue
            try:
                runs.append(TrainingRun.model_validate(run))
            except Exception:
                log.warning("skipping unreadable run %s", run_json.parent.name)
        runs.sort(key=lambda r: r.createdAt, reverse=True)
        return runs[:limit]

    def get_run(self, run_id: str) -> TrainingRun | None:
        run = runstate.read_run(self._run_dir(run_id))
        if not run:
            return None
        try:
            return TrainingRun.model_validate(run)
        except Exception:
            return None

    def start_run(self, req: TrainingRunRequest) -> TrainingRun:
        kind = getattr(req.recipe.kind, "value", req.recipe.kind)
        if kind not in _SUPPORTED_KINDS:
            supported = sorted(_SUPPORTED_KINDS)
            raise BadRequestError(
                f"recipe kind {kind!r} is not supported in v0.3 (supported: {supported})"
            )
        for ref in req.datasets:
            arrow = self.data_root / "datasets" / str(ref.datasetId) / "arrow"
            if not arrow.exists() or not any(arrow.glob("shard-*.arrow")):
                raise BadRequestError(
                    f"dataset {ref.datasetId} has no pretokenized shards under {arrow}"
                )
        project_id = str(req.projectId) if req.projectId else None
        if project_id is not None:
            for existing in self.list_runs(project_id=project_id):
                if getattr(existing.status, "value", existing.status) in _ACTIVE:
                    raise ConflictError(
                        f"project {project_id} already has an active run ({existing.runId}); "
                        "one active run per project"
                    )

        run_id = str(uuid4())
        run_dir = self._run_dir(run_id)
        runstate.write_request(run_dir, req.model_dump(mode="json", warnings=False))
        runstate.write_run(
            run_dir,
            {
                "runId": run_id,
                "projectId": project_id or run_id,
                "status": "queued",
                "createdAt": _now(),
            },
        )
        self._launch(run_id)
        run = self.get_run(run_id)
        assert run is not None
        return run

    def _launch(self, run_id: str) -> None:
        run_dir = self._run_dir(run_id)
        if self.inline:
            from .loop import run_training  # lazy: torch only loaded when actually running

            run_training(run_dir, data_root=self.data_root, checkpoint_dir=self.checkpoint_dir)
            return
        self._procs[run_id] = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "eugene_plexus_trainer.engine.run_entry",
                str(run_dir),
                str(self.data_root),
                str(self.checkpoint_dir),
            ]
        )

    def pause_run(self, run_id: str) -> TrainingRun:
        run = self._require_run(run_id)
        if getattr(run.status, "value", run.status) not in _RUNNING:
            raise BadRequestError(f"run {run_id} is not running")
        runstate.write_control(self._run_dir(run_id), "pause")
        return run

    def resume_run(self, run_id: str) -> TrainingRun:
        run = self._require_run(run_id)
        if getattr(run.status, "value", run.status) != "paused":
            raise BadRequestError(f"run {run_id} is not paused")
        runstate.update_run(self._run_dir(run_id), status="queued", lastError=None)
        self._launch(run_id)
        resumed = self.get_run(run_id)
        assert resumed is not None
        return resumed

    def cancel_run(self, run_id: str) -> TrainingRun:
        run = self._require_run(run_id)
        run_dir = self._run_dir(run_id)
        runstate.write_control(run_dir, "cancel")
        proc = self._procs.get(run_id)
        if proc is not None and proc.poll() is None:
            proc.terminate()
        # Authoritatively mark cancellation for any active state. A terminated
        # subprocess can't write its own status, so without this a killed run
        # would stay "running" forever and block the project's active-run slot.
        if getattr(run.status, "value", run.status) in _ACTIVE:
            runstate.update_run(run_dir, status="cancelled", finishedAt=_now())
        return self.get_run(run_id) or run

    def _require_run(self, run_id: str) -> TrainingRun:
        run = self.get_run(run_id)
        if run is None:
            raise NotFoundError(f"run {run_id} not found")
        return run

    def get_run_metrics(
        self, run_id: str, *, since_step: int = 0, limit: int = 1000
    ) -> list[TrainingMetricPoint]:
        self._require_run(run_id)
        raw = runstate.read_metrics(self._run_dir(run_id), since_step=since_step, limit=limit)
        return [TrainingMetricPoint.model_validate(p) for p in raw]

    # ----------------------------------------------------------------- #
    # Checkpoints
    # ----------------------------------------------------------------- #
    def _run_checkpoints(self, run_id: str) -> list[Checkpoint]:
        records = runstate.read_checkpoints(self._run_dir(run_id))
        if not records:
            return []
        max_step = max(r.get("step", 0) for r in records)
        vals = [r["valLoss"] for r in records if r.get("valLoss") is not None]
        best = min(vals) if vals else None
        out: list[Checkpoint] = []
        for r in records:
            out.append(
                Checkpoint.model_validate(
                    {
                        "checkpointId": r["checkpointId"],
                        "runId": r["runId"],
                        "step": r["step"],
                        "createdAt": r["createdAt"],
                        "path": r.get("path"),
                        "sizeBytes": r.get("sizeBytes"),
                        "valLoss": r.get("valLoss"),
                        "isLatest": r.get("step") == max_step,
                        "isBest": best is not None and r.get("valLoss") == best,
                    }
                )
            )
        return out

    def list_run_checkpoints(self, run_id: str) -> list[Checkpoint]:
        self._require_run(run_id)
        return self._run_checkpoints(run_id)

    def get_checkpoint(self, checkpoint_id: str) -> Checkpoint | None:
        for run_json in self.output_dir.glob("*/run.json"):
            for ckpt in self._run_checkpoints(run_json.parent.name):
                if str(ckpt.checkpointId) == str(checkpoint_id):
                    return ckpt
        return None

    def delete_checkpoint(self, checkpoint_id: str) -> bool:
        for run_json in self.output_dir.glob("*/run.json"):
            run_dir = run_json.parent
            records = runstate.read_checkpoints(run_dir)
            kept = [r for r in records if str(r.get("checkpointId")) != str(checkpoint_id)]
            if len(kept) == len(records):
                continue
            removed = next(r for r in records if str(r.get("checkpointId")) == str(checkpoint_id))
            path = removed.get("path")
            if path:
                Path(path).unlink(missing_ok=True)
            (run_dir / runstate.CHECKPOINTS_FILE).write_text(
                "".join(json.dumps(r, default=str) + "\n" for r in kept), encoding="utf-8"
            )
            return True
        return False

    # ----------------------------------------------------------------- #
    # Hardware
    # ----------------------------------------------------------------- #
    def discover_hardware(self) -> list[Device]:
        try:
            from . import hardware  # lazy: imports torch, keep the service bootable without it
        except Exception:
            log.warning("hardware discovery unavailable (torch not importable)", exc_info=True)
            return []
        devices = hardware.discover_devices(min_memory_gb=self.min_gpu_memory_gb)
        return [Device.model_validate(d) for d in devices]
