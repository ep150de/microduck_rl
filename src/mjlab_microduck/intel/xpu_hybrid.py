"""Hybrid Warp-CPU + PyTorch Intel XPU wrapper for mjlab / rsl_rl training.

MuJoCo Warp executes on CUDA or CPU (no Intel XPU kernel backend), whereas PyTorch
supports Intel Arc iGPU/dGPU/Data Center GPUs natively via ``torch.xpu``. This wrapper
bridges the two cleanly without duplicating any task configs or MDP code:

  - ``ManagerBasedRlEnv`` steps on Warp's ``cpu`` device.
  - ``XpuVecEnvWrapper`` transfers observations, rewards, dones, and extras to ``xpu:0``
    for ``rsl_rl`` actor/critic inference and PPO updates, and returns actions to ``cpu``
    for the next simulation step.
"""

from __future__ import annotations

from typing import Any

import torch

_PATCHED = False


def _move_to(obj: Any, device: torch.device | str) -> Any:
    """Recursively move tensors / TensorDicts / mappings to ``device``."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    # TensorDict exposes `.to(device)` directly.
    to_fn = getattr(obj, "to", None)
    if callable(to_fn) and not isinstance(obj, (str, bytes)):
        try:
            return to_fn(device)
        except TypeError:
            pass
    if isinstance(obj, dict):
        return {k: _move_to(v, device) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_move_to(v, device) for v in obj)
    if isinstance(obj, list):
        return [_move_to(v, device) for v in obj]
    return obj


class XpuVecEnvWrapper:
    """Thin device-bridging proxy around an ``RslRlVecEnvWrapper`` on CPU -> Intel XPU."""

    def __init__(self, env: Any, policy_device: str = "xpu:0") -> None:
        self._env = env
        self._sim_device = getattr(env, "device", "cpu")
        self.device = torch.device(policy_device)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def get_observations(self) -> Any:
        return _move_to(self._env.get_observations(), self.device)

    def reset(self) -> Any:
        return _move_to(self._env.reset(), self.device)

    def step(self, actions: torch.Tensor) -> tuple[Any, ...]:
        sim_actions = actions.to(self._sim_device)
        result = self._env.step(sim_actions)
        return tuple(_move_to(item, self.device) for item in result)

    def close(self) -> None:
        self._env.close()


def install_xpu_hybrid_runner_patch(policy_device: str = "xpu:0") -> None:
    """Patch rsl_rl ``OnPolicyRunner.__init__`` to bridge a CPU env onto ``policy_device``.

    Idempotent and only invoked when `--device xpu` (or auto-XPU fallback) is active.
    """
    global _PATCHED
    if _PATCHED:
        return
    from rsl_rl.runners import OnPolicyRunner

    orig_init = OnPolicyRunner.__init__

    def _xpu_init(self, env, train_cfg, log_dir=None, device="cpu", *args, **kwargs):
        env_dev = str(getattr(env, "device", "cpu"))
        if env_dev.startswith("cpu") and not isinstance(env, XpuVecEnvWrapper):
            env = XpuVecEnvWrapper(env, policy_device=policy_device)
            device = policy_device
        return orig_init(self, env, train_cfg, log_dir=log_dir, device=device, *args, **kwargs)

    OnPolicyRunner.__init__ = _xpu_init  # type: ignore[method-assign]
    _PATCHED = True
