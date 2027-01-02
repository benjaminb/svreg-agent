"""SVReg planning-evaluation entry point: checkpoint -> env -> CEM MPC.

python projects/svreg/plan.py --config-name=paper/plan_pusht seed=100 \\
    ckpt_path=<run>/checkpoints/model_latest.pt
Tasks: --config-name=paper/plan_pusht | paper/plan_umaze | paper/plan_medium
First person: --config-name=paper/plan_ego_<umaze|medium>_<easy|hard>
Cube: --config-name=paper/plan_cube (then svreg_cube.py <run dirs> for the >=4 cm split)
Shared recipe PushT (unbounded actions): --config-name=shared_recipe/plan_pusht
"""

import logging
from pathlib import Path

import hydra
import svreg_cube  # noqa: F401  (the Cube paper configs' hydra targets)
from omegaconf import DictConfig, OmegaConf

from jepa_agent.models.checkpoint import load_checkpoint
from jepa_agent.planning.runner import run_planning

log = logging.getLogger(__name__)


def require_finished_training(ckpt_path: str | Path) -> None:
    """Refuse a run's ``model_latest.pt`` saved before ``training.max_steps``: training
    overwrites that file as it goes, so planning too early would score a partly trained
    model. The budget comes from the run's ``.hydra/config.yaml``; without one (a
    downloaded checkpoint) or without a step cap there is nothing to check. To evaluate
    an intermediate model on purpose, name its ``model_step<step>.pt``."""
    path = Path(ckpt_path)
    run_config = path.parent.parent / ".hydra" / "config.yaml"
    if path.name != "model_latest.pt" or not path.is_file() or not run_config.is_file():
        return
    max_steps = OmegaConf.select(OmegaConf.load(run_config), "training.max_steps")
    step = load_checkpoint(path).meta.get("global_step")
    if max_steps is not None and step is not None and int(step) < int(max_steps):
        raise RuntimeError(
            f"{path} is from step {step} of {max_steps}: its training has not finished. "
            "Plan once it has, or name a model_step<step>.pt to evaluate that step."
        )


@hydra.main(config_path="configs", config_name="paper/plan_pusht", version_base="1.3")
def main(cfg: DictConfig) -> None:
    require_finished_training(cfg.ckpt_path)
    logs = run_planning(cfg)
    log.info("final eval: %s", logs)


if __name__ == "__main__":
    main()
