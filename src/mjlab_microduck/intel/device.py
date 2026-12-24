"""Device detection and CLI resolution for CUDA, Intel XPU, and CPU environments."""

from __future__ import annotations

import platform
import sys
from typing import Any

SUPPORTED_DEVICES = ("auto", "cuda", "xpu", "cpu")


def has_xpu() -> bool:
    """Return True when PyTorch Intel XPU (Arc iGPU/dGPU/Data Center GPU) is available."""
    try:
        import torch
    except ImportError:
        return False
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())


def has_cuda() -> bool:
    """Return True when a CUDA GPU is available."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def default_torch_device() -> str:
    """Best available PyTorch compute device: cuda:0 -> xpu:0 -> cpu."""
    if has_cuda():
        return "cuda:0"
    if has_xpu():
        return "xpu:0"
    return "cpu"


def default_warp_device() -> str:
    """Best available MuJoCo Warp device: cuda:0 -> cpu (Warp has no XPU/MPS backend)."""
    return "cuda:0" if has_cuda() else "cpu"


def available_openvino_devices() -> list[str]:
    """Return available OpenVINO runtime devices (e.g. ['CPU', 'GPU', 'NPU']), or [] if uninstalled."""
    try:
        import openvino as ov
    except ImportError:
        return []
    try:
        return list(ov.Core().available_devices)
    except Exception:
        return []


def intel_hardware_summary() -> dict[str, Any]:
    """Collect a compact diagnostic snapshot of available Intel/CUDA/OpenVINO devices."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cuda_available": has_cuda(),
        "xpu_available": has_xpu(),
        "openvino_devices": available_openvino_devices(),
    }
    if info["xpu_available"]:
        import torch

        info["xpu_device_count"] = int(torch.xpu.device_count())
        info["xpu_device_name"] = str(torch.xpu.get_device_name(0))
    return info


def _extract_device_arg(argv: list[str]) -> tuple[list[str], str | None]:
    """Pop `--device <val>` or `--device=<val>` from argv, returning (remaining, value)."""
    out: list[str] = []
    device: str | None = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--device":
            if i + 1 >= len(argv):
                sys.exit("--device requires a value: auto, cuda, xpu, or cpu.")
            device = argv[i + 1]
            i += 2
            continue
        if arg.startswith("--device="):
            device = arg.split("=", 1)[1]
            i += 1
            continue
        out.append(arg)
        i += 1
    return out, device


def _has_gpu_ids_arg(argv: list[str]) -> bool:
    return any(a == "--gpu-ids" or a.startswith("--gpu-ids=") for a in argv)


def resolve_train_device_argv(argv: list[str]) -> tuple[list[str], str | None]:
    """Translate `--device {auto,cuda,xpu,cpu}` for mjlab's trainer and avoid CUDA-less crashes.

    Returns ``(new_argv, xpu_device)`` where ``xpu_device`` is ``"xpu:0"`` when hybrid
    Warp-CPU + PyTorch-XPU training should be enabled, else ``None``.

    On a CUDA machine with no `--device` flag this returns ``(argv, None)`` untouched.
    """
    cleaned, device = _extract_device_arg(list(argv))

    if device is not None and device not in SUPPORTED_DEVICES:
        sys.exit(
            f"--device {device!r} is not supported. "
            f"Choose one of: {', '.join(SUPPORTED_DEVICES)}."
        )

    if device == "cuda":
        if not has_cuda():
            sys.exit("--device cuda requested, but torch.cuda.is_available() is False.")
        return cleaned, None

    if device == "cpu":
        if not _has_gpu_ids_arg(cleaned):
            cleaned = [*cleaned, "--gpu-ids", "None"]
        return cleaned, None

    if device == "xpu":
        if not has_xpu():
            sys.exit(
                "--device xpu requested, but torch.xpu.is_available() is False. "
                "Install PyTorch with XPU support (see docs/intel.md)."
            )
        if not _has_gpu_ids_arg(cleaned):
            cleaned = [*cleaned, "--gpu-ids", "None"]
        return cleaned, "xpu:0"

    # Implicit / --device auto: leave CUDA unchanged; fall back cleanly when CUDA is absent.
    if not _has_gpu_ids_arg(cleaned) and not has_cuda():
        if has_xpu():
            print(
                "[INFO] No CUDA GPU detected; Intel XPU is available. "
                "Using hybrid Warp-CPU sim + PyTorch XPU policy updates "
                "(pass --device cpu to force CPU-only)."
            )
            return [*cleaned, "--gpu-ids", "None"], "xpu:0"
        print(
            "[WARN] No CUDA GPU detected - falling back to CPU "
            "(fine for smoke tests; use --device xpu on Intel Arc or --hf-jobs for full runs)."
        )
        return [*cleaned, "--gpu-ids", "None"], None

    return cleaned, None
