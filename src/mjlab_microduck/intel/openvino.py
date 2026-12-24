"""OpenVINO runtime adapter, ONNX -> OpenVINO IR export, and latency benchmarking.

Supports both the current 65-D -> 15-action (`mouth-v1`) and legacy 61-D -> 14-action
Microduck ONNX policies while preserving ONNX custom metadata (`layout`, `mouth`,
`gait_period`) so `scripts/infer_policy.py` can swap between `onnxruntime` and
`openvino` (Intel CPU, Arc GPU, AI Boost NPU) with a single CLI flag.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class _TensorInfo:
    name: str
    shape: list[int | str]


@dataclass(frozen=True)
class _ModelMeta:
    custom_metadata_map: dict[str, str]


def _read_onnx_metadata(model_path: str | Path) -> dict[str, str]:
    """Read custom metadata key/value pairs from an ONNX model without requiring ORT."""
    p = Path(model_path)
    if p.suffix.lower() != ".onnx":
        return {}
    try:
        import onnx

        proto = onnx.load(str(p), load_external_data=False)
        return {prop.key: prop.value for prop in proto.metadata_props}
    except Exception:
        return {}


def _ov_partial_shape(pshape: Any) -> list[int | str]:
    dims: list[int | str] = []
    for d in pshape:
        dims.append(int(d.get_length()) if d.is_static else "dynamic")
    return dims


class OpenVINOPolicySession:
    """Drop-in adapter exposing the `onnxruntime.InferenceSession` surface over OpenVINO.

    Accepts either an `.onnx` policy (compiled in memory by OpenVINO) or a pre-converted
    OpenVINO IR `.xml` file, and targets any OpenVINO device (`CPU`, `GPU`, `NPU`, `AUTO`).
    """

    def __init__(self, model_path: str | Path, device: str = "CPU") -> None:
        try:
            import openvino as ov
        except ImportError as exc:
            raise ImportError(
                "OpenVINO backend requires the `openvino` package. "
                "Install it with `uv pip install openvino` or `uv sync --extra intel`."
            ) from exc

        self.model_path = str(model_path)
        self.device = device
        self._core = ov.Core()
        ov_model = self._core.read_model(self.model_path)

        # Resolve static [1, obs_dim] shape for NPU / fixed-batch compilation while
        # preserving dynamic batch support on CPU/GPU when needed.
        in_ps = ov_model.input(0).partial_shape
        if in_ps.rank.is_static and len(in_ps) == 2 and in_ps[0].is_dynamic and in_ps[1].is_static:
            obs_dim = int(in_ps[1].get_length())
            ov_model.reshape({ov_model.input(0).any_name: [1, obs_dim]})

        self._compiled = self._core.compile_model(ov_model, device)
        self._request = self._compiled.create_infer_request()

        in_port = self._compiled.input(0)
        out_port = self._compiled.output(0)
        self._inputs = [_TensorInfo(name=in_port.any_name, shape=_ov_partial_shape(in_port.partial_shape))]
        self._outputs = [_TensorInfo(name=out_port.any_name, shape=_ov_partial_shape(out_port.partial_shape))]
        self._meta = _ModelMeta(custom_metadata_map=_read_onnx_metadata(self.model_path))

    def get_inputs(self) -> list[_TensorInfo]:
        return list(self._inputs)

    def get_outputs(self) -> list[_TensorInfo]:
        return list(self._outputs)

    def get_modelmeta(self) -> _ModelMeta:
        return self._meta

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        del output_names
        arr = np.ascontiguousarray(next(iter(input_feed.values())), dtype=np.float32)
        self._request.infer({0: arr})
        out = np.asarray(self._request.get_output_tensor(0).data, dtype=np.float32).copy()
        return [out]


def create_policy_session(
    model_path: str | Path,
    backend: str = "onnxruntime",
    ov_device: str = "CPU",
) -> Any:
    """Create a policy inference session using either `onnxruntime` or `openvino`."""
    if backend == "onnxruntime":
        import onnxruntime as ort

        return ort.InferenceSession(str(model_path))
    if backend == "openvino":
        return OpenVINOPolicySession(model_path, device=ov_device)
    raise ValueError(f"Unsupported inference backend {backend!r}; expected 'onnxruntime' or 'openvino'.")


def export_onnx_to_openvino(
    onnx_path: str | Path,
    out_xml: str | Path | None = None,
    *,
    fp16: bool = False,
    devices: tuple[str, ...] = ("CPU",),
    benchmark_iters: int = 200,
    check_parity: bool = True,
) -> dict[str, Any]:
    """Convert a Microduck ONNX policy to OpenVINO IR (.xml + .bin) and optionally verify/benchmark.

    Returns a dictionary with `xml_path`, `bin_path`, `obs_dim`, `act_dim`,
    optional `max_abs_diff` vs ONNX Runtime, and per-device latency metrics (ms).
    """
    try:
        import openvino as ov
    except ImportError as exc:
        raise ImportError(
            "OpenVINO IR export requires the `openvino` package. "
            "Install it with `uv pip install openvino` or `uv sync --extra intel`."
        ) from exc

    src = Path(onnx_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"ONNX policy not found: {src}")

    dst = Path(out_xml).resolve() if out_xml is not None else src.with_suffix(".xml")
    dst.parent.mkdir(parents=True, exist_ok=True)

    core = ov.Core()
    ov_model = core.read_model(str(src))

    in_ps = ov_model.input(0).partial_shape
    obs_dim = int(in_ps[1].get_length())
    out_ps = ov_model.output(0).partial_shape
    act_dim = int(out_ps[1].get_length())

    # Freeze batch=1 static shape for predictable low-latency CPU/GPU/NPU execution.
    if in_ps[0].is_dynamic:
        ov_model.reshape({ov_model.input(0).any_name: [1, obs_dim]})

    ov.save_model(ov_model, str(dst), compress_to_fp16=fp16)

    result: dict[str, Any] = {
        "onnx_path": str(src),
        "xml_path": str(dst),
        "bin_path": str(dst.with_suffix(".bin")),
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "fp16": fp16,
        "metadata": _read_onnx_metadata(src),
        "latency_ms": {},
    }

    rng = np.random.default_rng(0)
    sample = rng.standard_normal((1, obs_dim)).astype(np.float32)

    if check_parity:
        import onnxruntime as ort

        ort_sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
        ort_in = ort_sess.get_inputs()[0].name
        ort_out = np.asarray(ort_sess.run(None, {ort_in: sample})[0], dtype=np.float32)

        ov_sess = OpenVINOPolicySession(dst, device="CPU")
        ov_out = ov_sess.run(None, {ov_sess.get_inputs()[0].name: sample})[0]
        result["max_abs_diff"] = float(np.max(np.abs(ort_out - ov_out)))

    avail = set(core.available_devices)
    for dev in devices:
        base_dev = dev.split(".", 1)[0]
        if base_dev not in avail and dev != "AUTO":
            continue
        sess = OpenVINOPolicySession(dst, device=dev)
        in_name = sess.get_inputs()[0].name
        # Warmup
        for _ in range(10):
            sess.run(None, {in_name: sample})
        times_ms = np.empty(benchmark_iters, dtype=np.float64)
        for i in range(benchmark_iters):
            t0 = time.perf_counter()
            sess.run(None, {in_name: sample})
            times_ms[i] = (time.perf_counter() - t0) * 1000.0
        result["latency_ms"][dev] = {
            "p50": round(float(np.percentile(times_ms, 50)), 4),
            "p95": round(float(np.percentile(times_ms, 95)), 4),
            "p99": round(float(np.percentile(times_ms, 99)), 4),
        }

    return result
