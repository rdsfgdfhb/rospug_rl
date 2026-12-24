"""Register the 12-DoF ROSPug quadruped RL tasks with mjlab."""

from copy import deepcopy

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .rospug_velocity_env_cfg import (
    RospugRlCfg,
    make_rospug_velocity_env_cfg,
)


class RospugOnPolicyRunner(VelocityOnPolicyRunner):
    """Strip non-picklable ``_env`` injected into ``symmetry_cfg`` before YAML dump."""

    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Rospug",
    env_cfg=make_rospug_velocity_env_cfg(rough=False),
    play_env_cfg=make_rospug_velocity_env_cfg(play=True, rough=False),
    rl_cfg=deepcopy(RospugRlCfg),
    runner_cls=RospugOnPolicyRunner,
)

_rough_rl_cfg = deepcopy(RospugRlCfg)
_rough_rl_cfg.experiment_name = "rospug_velocity_rough"
_rough_rl_cfg.run_name = "rospug_12dof_rough"
_rough_rl_cfg.max_iterations = 10_000

register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-Rospug",
    env_cfg=make_rospug_velocity_env_cfg(rough=True),
    play_env_cfg=make_rospug_velocity_env_cfg(play=True, rough=True),
    rl_cfg=_rough_rl_cfg,
    runner_cls=RospugOnPolicyRunner,
)
