"""Run-directory state I/O — deliberately torch-free.

A training run is a directory holding its request, live state, metric stream, and a
control channel. Both the trainer service process and the training subprocess read/write
through here; keeping it torch-free lets the service boot and serve /healthz + /config
even when torch is missing (the run subprocess is where torch is actually needed).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUEST_FILE = "request.json"
RUN_FILE = "run.json"
METRICS_FILE = "metrics.jsonl"
CONTROL_FILE = "control.json"
CHECKPOINTS_FILE = "checkpoints.jsonl"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_request(run_dir: Path, request: dict[str, Any]) -> None:
    _atomic_write(run_dir / REQUEST_FILE, json.dumps(request, indent=2, default=str))


def read_request(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / REQUEST_FILE).read_text(encoding="utf-8"))


def write_run(run_dir: Path, run: dict[str, Any]) -> None:
    _atomic_write(run_dir / RUN_FILE, json.dumps(run, indent=2, default=str))


def read_run(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / RUN_FILE
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def update_run(run_dir: Path, **fields: Any) -> dict[str, Any]:
    run = read_run(run_dir) or {}
    run.update({k: v for k, v in fields.items() if v is not None})
    write_run(run_dir, run)
    return run


def append_metric(run_dir: Path, point: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / METRICS_FILE).open("a", encoding="utf-8") as f:
        f.write(json.dumps(point, default=str) + "\n")


def read_metrics(run_dir: Path, *, since_step: int = 0, limit: int = 1000) -> list[dict[str, Any]]:
    path = run_dir / METRICS_FILE
    if not path.exists():
        return []
    points: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                point = json.loads(line)
            except ValueError:
                continue
            if int(point.get("step", 0)) > since_step:
                points.append(point)
    return points[:limit]


def append_checkpoint(run_dir: Path, record: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / CHECKPOINTS_FILE).open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def read_checkpoints(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / CHECKPOINTS_FILE
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
    return records


def write_control(run_dir: Path, command: str) -> None:
    _atomic_write(run_dir / CONTROL_FILE, json.dumps({"command": command}))


def read_control(run_dir: Path) -> str | None:
    path = run_dir / CONTROL_FILE
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("command")
    except (OSError, ValueError):
        return None


def clear_control(run_dir: Path) -> None:
    (run_dir / CONTROL_FILE).unlink(missing_ok=True)
