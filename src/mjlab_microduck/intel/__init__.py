"""Intel hardware support for Microduck RL (Intel CPU, Intel Arc XPU, OpenVINO)."""

from mjlab_microduck.intel.device import (
    default_torch_device,
    default_warp_device,
    has_xpu,
    intel_hardware_summary,
    resolve_train_device_argv,
)

__all__ = [
    "default_torch_device",
    "default_warp_device",
    "has_xpu",
    "intel_hardware_summary",
    "resolve_train_device_argv",
]
