"""GPU discovery / selection and DDP environment generation for the trainer engine.

This module degrades gracefully on CPU-only or torch-without-CUDA hosts: importing
it and calling :func:`discover_devices` never raises. CUDA inventory comes from
``torch.cuda``; optional per-device utilization/temperature come from ``pynvml`` when
it is importable, otherwise those fields stay ``None``.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

import torch

log = logging.getLogger(__name__)

_BYTES_PER_GB = 1024**3


def cuda_available() -> bool:
    """Return whether CUDA is available, guarded so it never raises."""
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        log.debug("torch.cuda.is_available() raised; treating CUDA as unavailable", exc_info=True)
        return False


def _nvml_metrics(index: int) -> tuple[float | None, float | None]:
    """Best-effort (utilization 0..1, temperatureC) for a device via pynvml.

    Returns ``(None, None)`` if pynvml is missing or any call fails.
    """
    try:
        import pynvml
    except Exception:
        return (None, None)

    utilization: float | None = None
    temperature: float | None = None
    try:
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            try:
                rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
                utilization = float(rates.gpu) / 100.0
            except Exception:
                utilization = None
            try:
                temperature = float(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )
            except Exception:
                temperature = None
        finally:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()
    except Exception:
        log.debug("pynvml metrics collection failed for device %d", index, exc_info=True)
        return (None, None)

    return (utilization, temperature)


def discover_devices(
    *, min_memory_gb: float = 0.0, exclude: list[int] | None = None
) -> list[dict[str, Any]]:
    """Return one descriptor dict per visible CUDA device, or ``[]`` if no CUDA.

    Each dict has exactly the keys: ``index``, ``name``, ``memoryTotalGb``,
    ``memoryFreeGb``, ``utilization``, ``temperatureC``, ``recommended``.
    """
    if not cuda_available():
        return []

    excluded = set(exclude or [])

    try:
        count = int(torch.cuda.device_count())
    except Exception:
        log.debug("torch.cuda.device_count() raised; reporting empty inventory", exc_info=True)
        return []

    devices: list[dict[str, Any]] = []
    for index in range(count):
        name = ""
        memory_total_gb: float | None = None
        memory_free_gb: float | None = None

        try:
            props = torch.cuda.get_device_properties(index)
            name = str(props.name)
            memory_total_gb = float(props.total_memory) / _BYTES_PER_GB
        except Exception:
            log.debug("get_device_properties(%d) failed", index, exc_info=True)

        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            memory_free_gb = float(free_bytes) / _BYTES_PER_GB
            if memory_total_gb is None:
                memory_total_gb = float(total_bytes) / _BYTES_PER_GB
        except Exception:
            log.debug("mem_get_info(%d) failed", index, exc_info=True)

        utilization, temperature = _nvml_metrics(index)

        recommended = (index not in excluded) and (
            memory_free_gb is None or memory_free_gb >= min_memory_gb
        )

        devices.append(
            {
                "index": index,
                "name": name,
                "memoryTotalGb": memory_total_gb,
                "memoryFreeGb": memory_free_gb,
                "utilization": utilization,
                "temperatureC": temperature,
                "recommended": recommended,
            }
        )

    return devices


def select_gpus(
    devices: list[dict[str, Any]],
    *,
    gpu_indices: list[int] | None = None,
    exclude: list[int] | None = None,
    min_memory_gb: float = 0.0,
) -> list[int]:
    """Resolve the GPU indices to use, preserving order.

    If ``gpu_indices`` is given, return it filtered by ``exclude``. Otherwise return
    the indices of recommended devices honoring ``exclude`` and ``min_memory_gb``.
    """
    excluded = set(exclude or [])

    if gpu_indices is not None:
        return [index for index in gpu_indices if index not in excluded]

    selected: list[int] = []
    for device in devices:
        if not device.get("recommended"):
            continue
        index = int(device["index"])
        if index in excluded:
            continue
        free_gb = device.get("memoryFreeGb")
        if free_gb is not None and float(free_gb) < min_memory_gb:
            continue
        selected.append(index)
    return selected


def build_ddp_env(
    *,
    node_rank: int,
    local_rank: int,
    world_size: int,
    num_nodes: int,
    master_addr: str,
    master_port: int,
    gpu_indices: list[int],
    global_rank: int,
) -> dict[str, str]:
    """Build the environment variables for one DDP worker process."""
    return {
        "MASTER_ADDR": str(master_addr),
        "MASTER_PORT": str(master_port),
        "WORLD_SIZE": str(world_size),
        "RANK": str(global_rank),
        "LOCAL_RANK": str(local_rank),
        "NODE_RANK": str(node_rank),
        "CUDA_VISIBLE_DEVICES": ",".join(str(index) for index in gpu_indices),
    }
