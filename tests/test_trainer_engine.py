"""Engine + training-loop tests (inline, CPU).

Exercises the real training stack end to end: that it learns on learnable data,
that the Muon path runs, checkpoint save/load round-trips (with _orig_mod handling),
and that single-active-run + unsupported-kind guards fire.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import pytest
import torch

from eugene_plexus_trainer._generated.common_models import ArchitectureConfig, TrainingRunRequest
from eugene_plexus_trainer.engine import BadRequestError, ConflictError, TrainerEngine
from eugene_plexus_trainer.engine.checkpoint import TrainingState, load_checkpoint, save_checkpoint
from eugene_plexus_trainer.engine.model import GPTModel

_ARCH = {
    "modelType": "decoder_only",
    "nLayer": 2,
    "nHead": 4,
    "nKvHead": 2,
    "nEmbd": 32,
    "blockSize": 16,
    "vocabSize": 64,
}


def _engine(tmp_path: Path) -> TrainerEngine:
    return TrainerEngine(
        output_dir=tmp_path / "out",
        checkpoint_dir=tmp_path / "ckpt",
        data_root=tmp_path / "data-root",
        inline=True,
    )


def _req(
    dataset_id: str,
    *,
    kind: str = "pretraining",
    optimizer: str = "adamw",
    lr: float = 3e-2,
    max_steps: int = 40,
    project_id: str | None = None,
) -> TrainingRunRequest:
    body: dict = {
        "architecture": _ARCH,
        "recipe": {"kind": kind},
        "hyperparameters": {
            "batchSize": 8,
            "maxSteps": max_steps,
            "seed": 0,
            "optimizer": {"kind": optimizer, "learningRate": lr},
        },
        "hardware": {"mode": "cpu"},
        "tokenizer": {"tokenizerId": str(uuid4()), "vocabSize": 64},
        "datasets": [{"datasetId": dataset_id}],
    }
    if project_id:
        body["projectId"] = project_id
    return TrainingRunRequest.model_validate(body)


def test_run_learns_on_learnable_data(tmp_path: Path, make_dataset: Callable[..., str]) -> None:
    dataset_id = make_dataset(learnable=True)
    run = _engine(tmp_path).start_run(_req(dataset_id, max_steps=40))
    assert run.status.value == "completed"
    points = _engine(tmp_path).get_run_metrics(str(run.runId))
    assert len(points) >= 2
    first, last = points[0].loss, points[-1].loss
    assert first is not None and last is not None
    # arithmetic sequences are trivially learnable; loss must drop clearly.
    assert last < first * 0.7, f"loss did not drop: {first:.3f} -> {last:.3f}"


def test_muon_run_completes(tmp_path: Path, make_dataset: Callable[..., str]) -> None:
    dataset_id = make_dataset()
    run = _engine(tmp_path).start_run(_req(dataset_id, optimizer="muon", max_steps=10))
    assert run.status.value == "completed"
    assert run.checkpointCount >= 1


def test_single_active_run_per_project_conflict(
    tmp_path: Path, make_dataset: Callable[..., str]
) -> None:
    dataset_id = make_dataset()
    engine = _engine(tmp_path)  # reap runs at construction, before we plant the active run
    project_id = str(uuid4())
    run_id = str(uuid4())
    run_dir = tmp_path / "out" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "runId": run_id,
                "projectId": project_id,
                "status": "running",
                "createdAt": "2026-06-11T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConflictError):
        engine.start_run(_req(dataset_id, project_id=project_id))


def test_unsupported_recipe_kind_rejected(tmp_path: Path, make_dataset: Callable[..., str]) -> None:
    dataset_id = make_dataset()
    with pytest.raises(BadRequestError):
        _engine(tmp_path).start_run(_req(dataset_id, kind="lora"))


def test_cancel_running_run_is_marked_cancelled(tmp_path: Path) -> None:
    # A terminated subprocess can't write its own status, so the engine must mark
    # a cancelled-while-running run as cancelled (else it stays "running" forever).
    engine = _engine(tmp_path)
    run_id = str(uuid4())
    run_dir = tmp_path / "out" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "runId": run_id,
                "projectId": run_id,
                "status": "running",
                "createdAt": "2026-06-11T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    result = engine.cancel_run(run_id)
    assert result.status.value == "cancelled"
    assert result.finishedAt is not None


def test_checkpoint_is_self_describing(tmp_path: Path, make_dataset: Callable[..., str]) -> None:
    # A saved checkpoint must embed its architecture + tokenizer ref so a
    # consumer (eval, inference) can rebuild and run the model standalone —
    # this mirrors exactly what the inference loader does.
    dataset_id = make_dataset()
    run = _engine(tmp_path).start_run(_req(dataset_id, max_steps=8))
    assert run.status.value == "completed"

    ckpt_path = tmp_path / "ckpt" / str(run.runId) / "latest.pt"
    assert ckpt_path.exists()
    ckpt = torch.load(ckpt_path, weights_only=False)
    meta = ckpt["meta"]
    assert "architecture" in meta
    assert meta["tokenizer"]["tokenizerId"]  # ref travels even without the tokenizer.json

    # Rebuild a fresh model from the embedded architecture and load the saved
    # weights into it — no shared state with the trainer beyond the schema.
    arch = ArchitectureConfig.model_validate(meta["architecture"])
    rebuilt = GPTModel(arch)
    rebuilt.load_state_dict(ckpt["model"])  # strict load => self-describing + coherent


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    arch = ArchitectureConfig.model_validate(_ARCH)
    torch.manual_seed(0)
    trained = GPTModel(arch)
    optimizer = torch.optim.AdamW(trained.parameters(), lr=1e-3)
    state = TrainingState(iteration=5, epoch=1, tokens=1234, data_iter_position=9)
    path = tmp_path / "ckpt.pt"
    size = save_checkpoint(path, model=trained, optimizer=optimizer, training_state=state)
    assert size > 0

    torch.manual_seed(1)
    fresh = GPTModel(arch)
    x = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        before, _ = fresh(x)
        target, _ = trained(x)
    assert not torch.allclose(before, target)

    loaded = load_checkpoint(path, model=fresh)
    with torch.no_grad():
        after, _ = fresh(x)
    assert torch.allclose(after, target, atol=1e-5)
    assert (loaded.iteration, loaded.epoch, loaded.tokens, loaded.data_iter_position) == (
        5,
        1,
        1234,
        9,
    )
