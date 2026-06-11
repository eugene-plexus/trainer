"""Pytest fixtures shared across the test suite."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from eugene_plexus_trainer.app import create_app
from eugene_plexus_trainer.settings import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # Pre-seed config so outputDir / checkpointDir / dataRoot land inside
    # tmp_path — otherwise the defaults would be created relative to CWD and
    # leak between test runs.
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "outputDir": str(tmp_path / "output"),
                "checkpointDir": str(tmp_path / "checkpoints"),
                "dataRoot": str(tmp_path / "data-root"),
            }
        )
    )
    return Settings(config_file=config_path)


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings=settings)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


@pytest.fixture
def inline_client(client: TestClient) -> TestClient:
    """A client whose engine runs training synchronously in-process (no subprocess)."""
    client.app.state.engine.inline = True
    return client


def _write_dataset(
    data_root: Path,
    *,
    n_blocks: int = 256,
    block_len: int = 17,
    vocab: int = 64,
    learnable: bool = True,
) -> str:
    """Write a tiny pretokenized dataset in the data component's Arrow layout.

    learnable=True writes arithmetic sequences (next token = prev+1 mod vocab) so a
    model measurably reduces loss in a handful of steps; False writes random tokens.
    """
    dataset_id = str(uuid4())
    arrow_dir = data_root / "datasets" / dataset_id / "arrow"
    arrow_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("input_ids", pa.list_(pa.int32()))])
    rng = random.Random(0)
    rows: list[list[int]] = []
    for _ in range(n_blocks):
        start = rng.randrange(vocab)
        if learnable:
            rows.append([(start + i) % vocab for i in range(block_len)])
        else:
            rows.append([rng.randrange(vocab) for _ in range(block_len)])
    with (
        pa.OSFile(str(arrow_dir / "shard-00000.arrow"), "wb") as sink,
        pa.ipc.new_file(sink, schema) as writer,
    ):
        writer.write_table(pa.table({"input_ids": rows}, schema=schema))
    return dataset_id


@pytest.fixture
def make_dataset(tmp_path: Path) -> Callable[..., str]:
    """Factory: build a tiny pretokenized dataset under the seeded dataRoot, return its id."""

    def _factory(**kwargs: object) -> str:
        return _write_dataset(tmp_path / "data-root", **kwargs)  # type: ignore[arg-type]

    return _factory
