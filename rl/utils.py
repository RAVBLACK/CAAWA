"""GPU/CUDA diagnostics, device selection, and strict train/val/test seed splits."""

from __future__ import annotations

import warnings
from typing import Any

# Strict non-overlapping seed splits (separate from Tasks 1-9 seeds too)
TRAIN_SEEDS: tuple[int, ...] = tuple(range(1000, 1200))       # 200 training seeds
VALIDATION_SEEDS: tuple[int, ...] = tuple(range(2000, 2020))  # 20 validation seeds
HELD_OUT_TEST_SEEDS: tuple[int, ...] = tuple(range(3000, 3050))  # 50 held-out test seeds


def get_gpu_info() -> dict[str, Any]:
    """Return structured PyTorch + CUDA diagnostics."""
    import torch

    cuda_avail = torch.cuda.is_available()
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "device_count": torch.cuda.device_count() if cuda_avail else 0,
        "device_name": None,
        "total_vram_mb": None,
        "free_vram_mb": None,
        "allocated_vram_mb": None,
    }
    if cuda_avail:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        info["device_name"] = props.name
        info["total_vram_mb"] = round(total_b / (1024 * 1024), 1)
        info["free_vram_mb"] = round(free_b / (1024 * 1024), 1)
        info["allocated_vram_mb"] = round(torch.cuda.memory_allocated(idx) / (1024 * 1024), 2)
    return info


def print_gpu_diagnostics() -> dict[str, Any]:
    """Print clear PyTorch & GPU/CUDA information before training."""
    info = get_gpu_info()
    print("=== GPU & PyTorch Diagnostics ===")
    print(f"PyTorch version:  {info['torch_version']}")
    print(f"CUDA available:   {info['cuda_available']}")
    if info["cuda_available"]:
        print(f"GPU device:       {info['device_name']}")
        print(f"VRAM total/free:  {info['total_vram_mb']} MiB / {info['free_vram_mb']} MiB")
        print(f"VRAM allocated:   {info['allocated_vram_mb']} MiB")
    else:
        print("WARNING: CUDA is NOT available; training would fall back to CPU.")
    print("=================================")
    return info


def select_device(requested: str = "auto") -> str:
    """Resolve training/inference device without silent CPU fallback."""
    import torch

    req = requested.lower()
    if req == "auto":
        if torch.cuda.is_available():
            return "cuda"
        warnings.warn(
            "CUDA requested via device='auto' but torch.cuda.is_available() is False. "
            "Explicitly falling back to CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "cpu"
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device '{requested}', but torch.cuda.is_available() is False."
            )
        return requested
    if req == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device '{requested}'. Choose 'auto', 'cuda', or 'cpu'.")
