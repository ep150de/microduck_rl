# Intel Hardware Support (CPU, Arc XPU, OpenVINO)

`mjlab-microduck` supports Intel platforms (Intel Core Ultra laptops, Intel Arc
iGPU/dGPU, Intel AI Boost NPU, and Intel Xeon workstations) without requiring
NVIDIA CUDA.

## Quickstart

### 1. OpenVINO Policy Inference & Export (Intel CPU / Arc GPU / AI Boost NPU)

Install the optional OpenVINO extra:

```bash
uv sync --extra intel
```

Run MuJoCo deployment rehearsal (`scripts/infer_policy.py`) using OpenVINO
instead of ONNX Runtime — supports both `65 -> 15` (`mouth-v1`) and legacy
`61 -> 14` policies while preserving ONNX custom metadata (`layout`, `mouth`,
`gait_period`):

```bash
# Intel CPU (default)
uv run scripts/infer_policy.py --walking output.onnx --backend openvino --ov-device CPU

# Intel Arc integrated or discrete GPU
uv run scripts/infer_policy.py --walking output.onnx --backend openvino --ov-device GPU

# Intel AI Boost NPU (Core Ultra)
uv run scripts/infer_policy.py --walking output.onnx --backend openvino --ov-device NPU
```

Convert any exported Microduck ONNX policy to OpenVINO IR (`.xml` + `.bin`),
verify numerical parity against ONNX Runtime, and benchmark 200 Hz control-loop
latency across available Intel devices:

```bash
uv run scripts/export_openvino.py output.onnx --devices CPU GPU NPU
```

Or emit OpenVINO IR directly during checkpoint export:

```bash
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck \
    --checkpoint-file model_3000.pt --onnx-file output.onnx --openvino
```

Typical single-step (`[1, obs_dim]`) p99 latencies on Intel Core Ultra 7 268V
(Lunar Lake) are well inside the 5 ms (200 Hz) real-time control budget:
- `CPU`: ~0.55 ms p99
- `GPU` (Intel Arc 140V): ~0.61 ms p99
- `NPU` (Intel AI Boost): ~0.89 ms p99

### 2. Running `train` without CUDA (CPU & Hybrid Intel Arc XPU)

On machines without a CUDA GPU, `uv run train` no longer crashes in
`mjlab.utils.gpu.select_gpus()`:

```bash
# Explicit CPU smoke-test (macOS, Intel CPU-only Linux/Windows)
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 64 --agent.max_iterations 5 --device cpu
```

On Intel Arc iGPU/dGPU/Data Center GPUs with PyTorch XPU wheels installed:

```bash
# Install PyTorch 2.9.1+xpu (Intel Arc / Data Center GPU)
uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/xpu

# Hybrid training: MuJoCo Warp on CPU + rsl_rl PPO actor/critic updates on Intel XPU
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 128 --agent.max_iterations 50 --device xpu
```

Because MuJoCo Warp currently executes simulation kernels on CUDA or CPU (no
XPU/Metal Warp backend), `--device xpu` runs the unmodified `mjlab` environment
on Warp's `cpu` device and bridges observations/actions via `XpuVecEnvWrapper`
so all `rsl_rl` PPO rollouts and gradient updates execute natively on `xpu:0`
across every registered task without duplicating any MDP code.

> **Throughput note:** Warp's CPU backend is intended for development,
> smoke-testing, and debugging (`32–128` envs). For full-scale multi-thousand-env
> training runs without a local CUDA GPU, either add `--hf-jobs` or use a
> native C++ OpenMP MuJoCo + Intel XPU BF16 trainer (e.g., Intel Physical AI
> Studio's `MicroDuckRLEngine`).

### Device Selection Summary

| Flag | Simulation device | Policy / PPO device | Notes |
|---|---|---|---|
| *(default on CUDA)* | `cuda:0` | `cuda:0` | Unchanged upstream behavior |
| `--device cuda` | `cuda:0` | `cuda:0` | Errors loudly if CUDA unavailable |
| `--device xpu` | `cpu` (Warp) | `xpu:0` (PyTorch XPU) | Bridges tensors via `XpuVecEnvWrapper` |
| `--device cpu` | `cpu` (Warp) | `cpu` | Works on Intel CPU & macOS |
| `--hf-jobs` | Remote GPU | Remote GPU | `--device` is never applied locally |
