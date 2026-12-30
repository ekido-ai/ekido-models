"""Small helpers to choose a 1-GPU or 2-GPU run plan.

Uses only the standard library so CPU tests and CI run without torch.
"""
from __future__ import annotations

import os
import subprocess
from typing import Any, Callable, Sequence

SINGLE_GPU_LAYERS = (999, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0)
TWO_GPU_LAYERS = (999,)


def count_gpus(
    run_fn: Callable[..., Any] | None = None,
    torch_count_fn: Callable[[], int] | None = None,
) -> int:
    """Count visible CUDA GPUs via nvidia-smi, falling back to torch.cuda.device_count()."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return 0
    runner = subprocess.run if run_fn is None else run_fn
    try:
        out = runner(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        names = [line.strip() for line in (out.stdout or "").splitlines() if line.strip()]
        if names:
            return len(names)
    except (OSError, subprocess.SubprocessError):
        pass
    if torch_count_fn is not None:
        try:
            return max(0, int(torch_count_fn()))
        except Exception:
            return 0
    try:
        import torch

        return max(0, int(torch.cuda.device_count()))
    except Exception:
        return 0


def plan_waves(items: Sequence[str], gpu_count: int) -> list[list[tuple[int, str]]]:
    """Plan which item runs on which GPU in which order.

    With 1 GPU, items run one after another on GPU 0.
    With 2 or more GPUs, items run two at a time on GPU 0 and GPU 1, matching the 2-GPU notebooks.
    """
    if gpu_count < 1:
        raise ValueError(f"Need at least 1 GPU, got {gpu_count}")
    width = 2 if gpu_count >= 2 else 1
    names = list(items)
    waves: list[list[tuple[int, str]]] = []
    for start in range(0, len(names), width):
        wave = [(gpu, name) for gpu, name in enumerate(names[start : start + width])]
        waves.append(wave)
    return waves


def teacher_plan(gpu_count: int) -> dict[str, Any]:
    """Return llama-server settings and teacher list for step0a."""
    if gpu_count < 1:
        raise ValueError(f"Need at least 1 GPU, got {gpu_count}")
    if gpu_count >= 2:
        return {
            "run": ["26b", "31b"],
            "skip": {},
            "parallel": 4,
            "ctx_size": 2048 * 4,
            "split_args": ["--split-mode", "layer", "--tensor-split", "1,1"],
            "n_gpu_layers": list(TWO_GPU_LAYERS),
        }
    return {
        "run": ["26b"],
        "skip": {"31b": "needs two GPUs"},
        "parallel": 2,
        "ctx_size": 2048 * 2,
        "split_args": [],
        "n_gpu_layers": list(SINGLE_GPU_LAYERS),
    }


def has_time_for_next(
    remaining_seconds: float,
    needed_seconds: float,
    reserve_seconds: float = 0.0,
) -> bool:
    """Return True if remaining session time fits the next arm plus reserve."""
    return float(remaining_seconds) >= float(needed_seconds) + float(reserve_seconds)
