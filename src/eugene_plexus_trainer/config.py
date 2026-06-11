"""Runtime configuration: schema declaration + file-backed state + PATCH apply.

Implements the shared Eugene Plexus config protocol:

* `GET /v1/config/schema` -> field metadata for UI rendering (`as_schema()`)
* `GET /v1/config` -> current effective values, secrets redacted (`as_document()`)
* `PATCH /v1/config` -> partial update, per-key validation (`apply_patch()`)

Storage backend in the v0.3 skeleton is a flat YAML file. Sensitive
values are stored plain on disk for now; at-rest encryption is future
work.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import yaml

from ._generated.common_models import (
    ConfigDocument,
    ConfigField,
    ConfigFieldError,
    ConfigSchema,
    ConfigUpdateRequest,
    ConfigUpdateResult,
    ConfigValueType,
)

REDACTED = "<redacted>"

CATEGORY_LABELS: dict[str, str] = {
    "paths": "Paths",
    "hardware": "Hardware",
    "logging": "Logging",
    "wandb": "Weights & Biases",
}

# Schema for the trainer component's config surface. The v0.3 skeleton
# carries the knobs the execution engine will consult once it lands:
# where runs write outputs/checkpoints, which GPUs to use + the floor on
# usable VRAM, and the optional Weights & Biases experiment-tracking
# integration. Ports are owned by the watchdog topology now, passed to
# spawned children via EUGENE_PLEXUS_TRN_BIND_PORT — never a config field.
FIELDS: list[ConfigField] = [
    ConfigField(
        key="outputDir",
        label="Output directory",
        description=(
            "Filesystem directory on the trainer host where training runs "
            "write their working output (logs, sampled generations, "
            "tensorboard event files). Created automatically if absent. "
            "Use an absolute path; relative paths resolve against the "
            "trainer's working directory."
        ),
        category="paths",
        valueType=ConfigValueType.file_path,
        default="trainer-output",
    ),
    ConfigField(
        key="checkpointDir",
        label="Checkpoint directory",
        description=(
            "Filesystem directory where run checkpoints are saved. These "
            "are the model states consumed by the eval and inference "
            "components, so point this at storage with enough room for "
            "several full-model snapshots. Created automatically if absent."
        ),
        category="paths",
        valueType=ConfigValueType.file_path,
        default="trainer-checkpoints",
    ),
    ConfigField(
        key="dataRoot",
        label="Data root directory",
        description=(
            "Filesystem directory where the data component wrote its prepared "
            "datasets and pretokenized Arrow shards. On a single-host install this "
            "is the same path as the data component's `dataRoot`; the trainer "
            "memory-maps `<dataRoot>/datasets/<id>/arrow/shard-*.arrow` for each "
            "dataset a run references. Created automatically if absent."
        ),
        category="paths",
        valueType=ConfigValueType.file_path,
        default="data-root",
    ),
    ConfigField(
        key="defaultGpuIndices",
        label="Default GPU indices",
        description=(
            "Comma-separated list of CUDA device indices the trainer may "
            "use by default (e.g. `0,1`). Leave empty to let the trainer "
            "auto-select from all visible devices that pass the minimum "
            "VRAM threshold. A run request's explicit hardware topology "
            "overrides this."
        ),
        category="hardware",
        valueType=ConfigValueType.string,
        default="",
    ),
    ConfigField(
        key="minGpuMemoryGb",
        label="Minimum GPU memory (GB)",
        description=(
            "Lower bound on free VRAM (in gigabytes) for a GPU to be "
            "considered usable / recommended during hardware discovery. "
            "Devices below this are reported but not marked `recommended`. "
            "Tune to keep the trainer off GPUs that are busy serving "
            "inference."
        ),
        category="hardware",
        valueType=ConfigValueType.number,
        default=8.0,
        minimum=0,
    ),
    ConfigField(
        key="wandbProject",
        label="Weights & Biases project",
        description=(
            "Optional Weights & Biases project name to log runs into. "
            "Leave empty to disable W&B logging. When set, the trainer "
            "creates a W&B run per training run for live curve tracking "
            "outside the built-in metrics stream."
        ),
        category="wandb",
        valueType=ConfigValueType.string,
        default="",
    ),
    ConfigField(
        key="wandbApiKey",
        label="Weights & Biases API key",
        description=(
            "API key used to authenticate with Weights & Biases. Only "
            "consulted when `wandbProject` is set. Stored on disk for now "
            "(at-rest encryption is future work); redacted in config "
            "reads."
        ),
        category="wandb",
        valueType=ConfigValueType.secret,
        sensitive=True,
    ),
    ConfigField(
        key="logLevel",
        label="Log level",
        description=(
            "How chatty the trainer service's terminal output is. "
            "`DEBUG` prints detailed run-lifecycle and step events; "
            "`INFO` is the normal level; `WARNING` and `ERROR` go "
            "progressively quieter."
        ),
        category="logging",
        valueType=ConfigValueType.enum,
        default="INFO",
        enumValues=["DEBUG", "INFO", "WARNING", "ERROR"],
        requiresRestart=True,
    ),
]

_FIELDS_BY_KEY: dict[str, ConfigField] = {f.key: f for f in FIELDS}


def as_schema() -> ConfigSchema:
    return ConfigSchema(
        component="trainer",
        fields=FIELDS,
        categories=CATEGORY_LABELS,
    )


def _defaults() -> dict[str, Any]:
    return {f.key: f.default for f in FIELDS if f.default is not None}


def _validate_value(field: ConfigField, value: Any) -> str | None:
    """Return None if valid, otherwise an error message."""
    if value is None:
        return None  # null clears to default

    vt = field.valueType

    if vt == ConfigValueType.string or vt == ConfigValueType.url or vt == ConfigValueType.file_path:
        if not isinstance(value, str):
            return f"expected string, got {type(value).__name__}"
        if field.pattern is not None:
            import re

            if re.search(field.pattern, value) is None:
                return f"value does not match pattern {field.pattern!r}"
        return None

    if vt == ConfigValueType.secret:
        if not isinstance(value, str):
            return f"expected string, got {type(value).__name__}"
        if value == REDACTED:
            return "refusing to write the literal redacted value back"
        return None

    if vt == ConfigValueType.integer:
        if isinstance(value, bool) or not isinstance(value, int):
            return f"expected integer, got {type(value).__name__}"
        if field.minimum is not None and value < field.minimum:
            return f"must be >= {field.minimum}"
        if field.maximum is not None and value > field.maximum:
            return f"must be <= {field.maximum}"
        return None

    if vt == ConfigValueType.number or vt == ConfigValueType.duration:
        if isinstance(value, bool) or not isinstance(value, int | float):
            return f"expected number, got {type(value).__name__}"
        if field.minimum is not None and value < field.minimum:
            return f"must be >= {field.minimum}"
        if field.maximum is not None and value > field.maximum:
            return f"must be <= {field.maximum}"
        return None

    if vt == ConfigValueType.boolean:
        if not isinstance(value, bool):
            return f"expected boolean, got {type(value).__name__}"
        return None

    if vt == ConfigValueType.enum:
        if not isinstance(value, str):
            return f"expected string, got {type(value).__name__}"
        allowed = field.enumValues or []
        if value not in allowed:
            return f"must be one of {allowed}"
        return None

    return f"unsupported valueType: {vt}"


class ConfigStore:
    """File-backed config state. Thread-safe for the simple read/write pattern."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._values: dict[str, Any] = _defaults()
        self._pending_restart: set[str] = set()

    def load(self) -> None:
        """Load from the configured file, creating it with defaults if absent."""
        with self._lock:
            if self._path.exists():
                raw = yaml.safe_load(self._path.read_text(encoding="utf-8")) or {}
                if not isinstance(raw, dict):
                    raise ValueError(f"config file {self._path} must be a YAML mapping at the root")
                merged = _defaults()
                for k, v in raw.items():
                    if k in _FIELDS_BY_KEY:
                        merged[k] = v
                self._values = merged
            else:
                self._values = _defaults()
                self._write_locked()

    def as_document(self) -> ConfigDocument:
        with self._lock:
            out: dict[str, Any] = {}
            for key, value in self._values.items():
                field = _FIELDS_BY_KEY.get(key)
                if field is not None and field.sensitive and value is not None:
                    out[key] = REDACTED
                else:
                    out[key] = value
            return ConfigDocument.model_validate(out)

    def apply_patch(self, request: ConfigUpdateRequest) -> ConfigUpdateResult:
        applied: list[str] = []
        rejected: list[ConfigFieldError] = []
        pending_restart: list[str] = []

        # ConfigUpdateRequest is a free-form mapping; iterate its raw dict form.
        patch: dict[str, Any] = request.model_dump()

        with self._lock:
            for key, new_value in patch.items():
                field = _FIELDS_BY_KEY.get(key)
                if field is None:
                    rejected.append(ConfigFieldError(key=key, message="unknown field"))
                    continue

                err = _validate_value(field, new_value)
                if err is not None:
                    rejected.append(ConfigFieldError(key=key, message=err))
                    continue

                if new_value is None and field.default is not None:
                    self._values[key] = field.default
                else:
                    self._values[key] = new_value

                applied.append(key)
                if field.requiresRestart:
                    self._pending_restart.add(key)
                    pending_restart.append(key)

            if applied:
                self._write_locked()

            requires_restart = bool(self._pending_restart)
            return ConfigUpdateResult(
                applied=applied,
                rejected=rejected,
                requiresRestart=requires_restart,
                pendingRestart=sorted(self._pending_restart),
            )

    def get(self, key: str) -> Any:
        with self._lock:
            return self._values.get(key)

    def _write_locked(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self._values, f, sort_keys=True, default_flow_style=False)
