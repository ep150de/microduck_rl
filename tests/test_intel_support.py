"""Tests for Intel CPU / Arc XPU / OpenVINO support in mjlab-microduck."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from mjlab_microduck import layout, train_hook
from mjlab_microduck.intel import device as intel_device
from mjlab_microduck.intel.xpu_hybrid import XpuVecEnvWrapper


def _make_dummy_policy_onnx(path: Path, obs_dim: int, act_dim: int, meta: dict[str, str]) -> Path:
    """Create a tiny deterministic linear+Tanh ONNX model with custom metadata via onnx.helper."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(42)
    w = rng.standard_normal((obs_dim, act_dim)).astype(np.float32) * 0.1
    b = rng.standard_normal((act_dim,)).astype(np.float32) * 0.05

    x_in = helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", obs_dim])
    y_out = helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", act_dim])
    w_init = numpy_helper.from_array(w, name="W")
    b_init = numpy_helper.from_array(b, name="B")

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["obs", "W"], ["mm"]),
            helper.make_node("Add", ["mm", "B"], ["lin"]),
            helper.make_node("Tanh", ["lin"], ["actions"]),
        ],
        "microduck_dummy_policy",
        [x_in],
        [y_out],
        initializer=[w_init, b_init],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    for k, v in meta.items():
        entry = proto.metadata_props.add()
        entry.key = k
        entry.value = v
    onnx.checker.check_model(proto)
    onnx.save(proto, str(path))
    return path


def test_resolve_train_device_cpu_flag(monkeypatch):
    monkeypatch.setattr(intel_device, "has_cuda", lambda: True)
    monkeypatch.setattr(intel_device, "has_xpu", lambda: False)
    argv, xpu = intel_device.resolve_train_device_argv(
        ["Mjlab-Velocity-Flat-MicroDuck", "--device", "cpu", "--env.scene.num-envs", "32"]
    )
    assert xpu is None
    assert "--device" not in argv
    assert argv[-2:] == ["--gpu-ids", "None"]


def test_resolve_train_device_auto_noop_on_cuda(monkeypatch):
    monkeypatch.setattr(intel_device, "has_cuda", lambda: True)
    monkeypatch.setattr(intel_device, "has_xpu", lambda: False)
    orig = ["Mjlab-Velocity-Flat-MicroDuck", "--env.scene.num-envs", "4096"]
    argv, xpu = intel_device.resolve_train_device_argv(orig)
    assert argv == orig
    assert xpu is None


def test_resolve_train_device_auto_fallback_cpu_without_cuda_or_xpu(monkeypatch):
    monkeypatch.setattr(intel_device, "has_cuda", lambda: False)
    monkeypatch.setattr(intel_device, "has_xpu", lambda: False)
    argv, xpu = intel_device.resolve_train_device_argv(["Mjlab-Velocity-Flat-MicroDuck"])
    assert xpu is None
    assert argv == ["Mjlab-Velocity-Flat-MicroDuck", "--gpu-ids", "None"]


def test_resolve_train_device_auto_fallback_xpu_when_xpu_present(monkeypatch):
    monkeypatch.setattr(intel_device, "has_cuda", lambda: False)
    monkeypatch.setattr(intel_device, "has_xpu", lambda: True)
    argv, xpu = intel_device.resolve_train_device_argv(["Mjlab-Velocity-Flat-MicroDuck"])
    assert xpu == "xpu:0"
    assert argv == ["Mjlab-Velocity-Flat-MicroDuck", "--gpu-ids", "None"]


def test_resolve_train_device_xpu_flag_errors_without_xpu(monkeypatch):
    monkeypatch.setattr(intel_device, "has_xpu", lambda: False)
    with pytest.raises(SystemExit):
        intel_device.resolve_train_device_argv(["Mjlab-Velocity-Flat-MicroDuck", "--device", "xpu"])


def test_resolve_train_device_invalid_flag_exits():
    with pytest.raises(SystemExit):
        intel_device.resolve_train_device_argv(["Mjlab-Velocity-Flat-MicroDuck", "--device", "tpu"])


def test_train_hook_skips_non_train_commands(monkeypatch):
    monkeypatch.setattr(intel_device, "has_cuda", lambda: False)
    monkeypatch.setattr(intel_device, "has_xpu", lambda: False)
    monkeypatch.setattr(sys, "argv", ["/x/.venv/bin/play", "Mjlab-Velocity-Flat-MicroDuck"])
    train_hook.maybe_resolve_device()
    assert sys.argv == ["/x/.venv/bin/play", "Mjlab-Velocity-Flat-MicroDuck"]


def test_xpu_vec_env_wrapper_bridges_devices():
    target_dev = "xpu:0" if intel_device.has_xpu() else "cpu"

    class _FakeCpuEnv:
        device = torch.device("cpu")
        num_envs = 4
        seen_action_devices: list[str] = []

        def get_observations(self):
            return {"actor": torch.zeros(4, layout.OBS_LEN), "critic": torch.zeros(4, layout.OBS_LEN)}

        def reset(self):
            return self.get_observations(), {"info": torch.ones(4)}

        def step(self, actions):
            self.seen_action_devices.append(actions.device.type)
            return self.get_observations(), torch.zeros(4), torch.zeros(4, dtype=torch.bool), {}

        def close(self):
            pass

    fake = _FakeCpuEnv()
    wrapped = XpuVecEnvWrapper(fake, policy_device=target_dev)
    obs = wrapped.get_observations()
    assert obs["actor"].device.type == torch.device(target_dev).type

    step_obs, rew, dones, _ = wrapped.step(torch.zeros(4, layout.ACTION_LEN, device=target_dev))
    assert fake.seen_action_devices == ["cpu"]
    assert step_obs["actor"].device.type == torch.device(target_dev).type
    assert rew.device.type == torch.device(target_dev).type
    assert dones.device.type == torch.device(target_dev).type


@pytest.mark.parametrize(
    ("obs_dim", "act_dim", "meta"),
    [
        (layout.OBS_LEN, layout.ACTION_LEN, {"layout": layout.LAYOUT_NAME, "mouth": "robot", "gait_period": "0.60"}),
        (layout.LEGACY_OBS_LEN, layout.LEGACY_ACTION_LEN, {"mouth": "robot"}),
    ],
)
def test_openvino_session_and_ir_export_parity(tmp_path: Path, obs_dim: int, act_dim: int, meta: dict[str, str]):
    ov = pytest.importorskip("openvino")
    del ov
    import onnxruntime as ort

    from mjlab_microduck.intel.openvino import (
        OpenVINOPolicySession,
        create_policy_session,
        export_onnx_to_openvino,
    )

    onnx_path = _make_dummy_policy_onnx(tmp_path / f"policy_{obs_dim}_{act_dim}.onnx", obs_dim, act_dim, meta)

    # Direct ONNX compilation via OpenVINOPolicySession (drop-in for infer_policy.py)
    ov_sess = create_policy_session(onnx_path, backend="openvino", ov_device="CPU")
    assert isinstance(ov_sess, OpenVINOPolicySession)
    assert ov_sess.get_inputs()[0].shape == [1, obs_dim]
    assert ov_sess.get_outputs()[0].shape == [1, act_dim]
    assert ov_sess.get_modelmeta().custom_metadata_map == meta

    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(7).standard_normal((1, obs_dim)).astype(np.float32)
    y_ort = ort_sess.run(None, {ort_sess.get_inputs()[0].name: x})[0]
    y_ov = ov_sess.run([ov_sess.get_outputs()[0].name], {ov_sess.get_inputs()[0].name: x})[0]
    assert y_ov.shape == (1, act_dim)
    assert float(np.max(np.abs(y_ort - y_ov))) < 1e-4

    # OpenVINO IR export + latency benchmark across CPU (and GPU/NPU if present on host)
    summary = export_onnx_to_openvino(
        onnx_path,
        out_xml=tmp_path / f"policy_{obs_dim}_{act_dim}.xml",
        devices=("CPU", "GPU", "NPU"),
        benchmark_iters=20,
    )
    assert Path(summary["xml_path"]).exists()
    assert Path(summary["bin_path"]).exists()
    assert summary["obs_dim"] == obs_dim
    assert summary["act_dim"] == act_dim
    assert summary["max_abs_diff"] < 1e-4
    assert "CPU" in summary["latency_ms"]
    assert summary["latency_ms"]["CPU"]["p99"] < 5.0
