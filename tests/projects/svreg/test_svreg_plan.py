"""``plan.py`` refuses the latest checkpoint of a training run that has not finished."""

import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).parents[3] / "projects" / "svreg"


@pytest.fixture
def check(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(PROJECT))
    monkeypatch.delitem(sys.modules, "plan", raising=False)
    import plan

    yield plan.require_finished_training
    sys.modules.pop("plan", None)


def write_run(run, *, step, max_steps="100", name="model_latest.pt"):
    import torch
    from omegaconf import OmegaConf

    from jepa_agent.models.checkpoint import FORMAT_VERSION

    (run / "checkpoints").mkdir(parents=True)
    (run / ".hydra").mkdir()
    (run / ".hydra/config.yaml").write_text(f"training:\n  max_steps: {max_steps}\n")
    payload = {
        "format_version": FORMAT_VERSION,
        "kind": "test",
        "config_yaml": OmegaConf.to_yaml({}),
        "state_dicts": {},
        "action_dim": 1,
        "proprio_dim": 0,
        "meta": {} if step is None else {"global_step": step},
    }
    path = run / "checkpoints" / name
    torch.save(payload, path)
    return path


def test_refuses_an_unfinished_run(check, tmp_path):
    with pytest.raises(RuntimeError, match="step 60 of 100"):
        check(write_run(tmp_path, step=60))


@pytest.mark.parametrize(
    "run",
    [
        {"step": 100},
        {"step": 60, "max_steps": "null"},
        {"step": None},  # a checkpoint from before steps were recorded
        {"step": 60, "name": "model_step60.pt"},  # an intermediate model, on purpose
    ],
)
def test_accepts_everything_else(check, tmp_path, run):
    check(write_run(tmp_path, **run))


def test_accepts_a_checkpoint_without_its_run_config(check, tmp_path):
    path = write_run(tmp_path, step=60)
    (tmp_path / ".hydra/config.yaml").unlink()
    check(path)
    check("hf://org/model")
