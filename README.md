# eugene-plexus-trainer

> **Retired as of 2026-09-08.** This repository belongs to the former LLM training
> platform, not the current inference control plane. The documentation below is
> historical. Its contracts were removed from current specs; retain the historical
> pin rather than regenerating against today's schemas. The repository remains
> unarchived on GitHub, but is not maintained as an active component.
> See the [current project overview](https://github.com/eugene-plexus/specs#readme).

Local LLM training execution engine for [Eugene Plexus](https://github.com/eugene-plexus).

## What this is

The trainer component of Eugene Plexus. It is the execution engine of the
local-LLM-training platform: it accepts a fully-resolved `TrainingRunRequest`
(architecture + recipe + hyperparameters + hardware + resolved dataset /
tokenizer references), runs the training job in a child process inside this
service, and owns the resulting `TrainingRun` + `Checkpoint` resources. It
does NOT own the `TrainingProject` aggregate — that lives in the
`coordinator`, which is the usual caller of this API.

```
GET    /v1/trainer/runs                          list runs (newest first)
POST   /v1/trainer/runs                           start a run from a resolved request
GET    /v1/trainer/runs/{runId}                   current status + latest metrics
POST   /v1/trainer/runs/{runId}/pause             pause at next safe boundary
POST   /v1/trainer/runs/{runId}/resume            resume from latest checkpoint
POST   /v1/trainer/runs/{runId}/cancel            stop the run
GET    /v1/trainer/runs/{runId}/events            live progress (SSE)
GET    /v1/trainer/runs/{runId}/metrics           historical metric points
GET    /v1/trainer/runs/{runId}/checkpoints       checkpoints for a run
GET    /v1/trainer/checkpoints/{checkpointId}     one checkpoint's metadata
DELETE /v1/trainer/checkpoints/{checkpointId}     delete a checkpoint
GET    /v1/trainer/hardware                        discovered GPUs + recommendation
POST   /v1/trainer/estimate                        validate arch + estimate params/VRAM
```

Plus the standard Eugene Plexus config trio (`GET /v1/config`,
`GET /v1/config/schema`, `PATCH /v1/config`), `POST /v1/config/test`,
`POST /v1/admin/restart`, and `GET /healthz`.

## v0.3 skeleton status

This repo currently ships the **control-plane skeleton**: the HTTP wire
shape (routes + generated models + config + auth + health + safe mode) is
complete, but the actual training-execution engine is **not implemented
yet**. Run-control endpoints (`start`/`pause`/`resume`/`cancel`,
`events`, `metrics`, per-run `checkpoints`, single-checkpoint
read/delete) return `501 Not Implemented` with a standard `Problem` body
explaining that the execution engine is future work. `GET /v1/trainer/runs`
returns an empty list, and `GET /v1/trainer/hardware` /
`POST /v1/trainer/estimate` return minimal real responses (no-GPU
inventory; param-count / VRAM / Chinchilla-token estimates computed from
the posted `ArchitectureConfig`).

## Quick start

```bash
pip install -e ".[dev]"
python -m eugene_plexus_trainer
# default port 8087; override via PATCH /v1/config or the config file
```

The first run creates a `config.yaml` in the working directory with the
component's defaults. Edit through the UI, through `PATCH /v1/config`, or
by hand.

## Degraded-mode startup

Per the project-wide rule (`feedback_degraded_mode_required.md`), a bad
config never prevents the component from starting. Config endpoints stay
reachable so operators can fix the broken setting through the UI;
domain endpoints behave according to the skeleton (501) until the
execution engine lands.

## Codegen

Pydantic models for the trainer and shared schemas are generated from
the pinned `eugene-plexus/specs` commit:

```bash
python scripts/codegen.py
```

`SPECS_REF` records the commit SHA. Bump it to track a newer specs
release; CI re-runs codegen and fails if the working tree drifts.

## License

Apache-2.0. See [`LICENSE`](LICENSE) and
[`CONTRIBUTING.md`](CONTRIBUTING.md) (DCO sign-off required).
