"""PVReg's far frame and ``training.diagnostics`` through the trainer."""

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
pytest.importorskip("torchvision")
pytest.importorskip("hydra")

from hydra import compose, initialize_config_module  # noqa: E402
from omegaconf import open_dict  # noqa: E402
from training_helpers import SyntheticTrajDataset  # noqa: E402

from jepa_agent.data.traj_dataset import TrajSlicerDataset  # noqa: E402
from jepa_agent.models.checkpoint import load_checkpoint  # noqa: E402
from jepa_agent.training import Trainer  # noqa: E402
from jepa_agent.training.diagnostics import StepDiagnostics  # noqa: E402

ON = [f"training.diagnostics.{k}=1" for k in ("every", "grad_terms_every", "spectrum_every")]


def make_cfg(objective="pvreg", overrides=(), traj_len=16):
    """SmallResNet (BatchNorm) with the predictor's dropout on, as in the maze runs."""
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(
            config_name="train",
            overrides=[
                "model/encoder=small_resnet",
                "model.encoder.pool=avg",
                "model.encoder.dim=8",
                "model.image_size=32",
                "model/proprio_encoder=none",
                "model/head@model.heads.decoder=none",
                f"model/objective={objective}",
                "model.predictor.num_hist=3",
                "model.predictor.depth=1",
                "model.predictor.heads=2",
                "model.predictor.mlp_dim=16",
                "model.action_emb_dim=4",
                "frameskip=1",
                "training.batch_size=8",
                "training.num_workers=0",
                "training.mixed_precision=no",
                "training.max_steps=5",
                "training.validate_every_x_epoch=0",
                "training.log_every_x_iterations=2",
                "training.val_batches_per_log=1",
                *overrides,
            ],
        )
    with open_dict(cfg):
        cfg.dataset = {
            "_target_": "training_helpers.load_synthetic_dataset",
            "traj_len": traj_len,
        }
    return cfg


def train(tmp_path, monkeypatch, name, *args, **kwargs):
    (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path / name)
    trainer = Trainer(make_cfg(*args, **kwargs))
    trainer.run()
    return trainer


def steps():
    return [json.loads(line) for line in Path("metrics.steps.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("frameskip", [1, 2])
def test_keep_far_frame_serves_the_window_and_the_last_frame(frameskip):
    data = SyntheticTrajDataset(n_traj=2, traj_len=30)
    gap, base = 10, 4
    slicer = TrajSlicerDataset(data, gap + 1, frameskip)
    windows = [tuple(int(v) for v in row) for row in slicer.slices]
    slicer.keep_far_frame(base)
    for idx in (0, len(slicer) - 1):
        episode, start, end = windows[idx]
        obs, act, state = slicer[idx]
        frames = [start + frameskip * t for t in (0, 1, 2, 3, gap)]
        assert frames[-1] == end - frameskip
        assert torch.equal(obs["visual"], data.obses[episode, frames])
        assert torch.equal(state, data.states[episode, frames])
        moves = data.actions[episode, start : start + base * frameskip]
        assert torch.equal(act, moves.reshape(base, -1))
    for bad in (0, gap + 1):
        with pytest.raises(ValueError):
            slicer.keep_far_frame(bad)


@pytest.mark.parametrize("gap", [1, 3])
def test_gaps_inside_the_window_change_neither_data_nor_batches(tmp_path, monkeypatch, gap):
    floor = train(tmp_path, monkeypatch, "svreg", "svreg")
    ours = train(
        tmp_path, monkeypatch, "pvreg", "pvreg", [f"model.objective.losses.pvreg.gap={gap}"]
    )
    assert ours.far_gap is None
    a, b = floor.datasets["train"], ours.datasets["train"]
    assert (a.slices == b.slices).all()
    assert torch.equal(a[0][0]["visual"], b[0][0]["visual"])


def test_the_far_frame_changes_nothing_but_pvreg(tmp_path, monkeypatch):
    """With PVReg logged at weight 0, the terms, the BatchNorm statistics and the weights
    follow a run whose batches never carried the far frame."""
    monkeypatch.chdir(tmp_path)
    trainer = Trainer(make_cfg("pvreg", ["model.objective.losses.pvreg.gap=10"]))
    assert trainer.far_gap == 10
    obs, act, _ = next(iter(trainer.dataloaders["train"]))
    assert obs["visual"].shape[1] == 5 and act.shape[1] == 4
    window, far = trainer._split_far(obs)
    assert far is not None
    assert window["visual"].shape[1] == 4 and far["visual"].shape[1] == 1
    model, start = trainer.wm, {k: v.clone() for k, v in trainer.wm.state_dict().items()}

    def step(far_obs):
        model.load_state_dict(start)
        model.train()
        torch.manual_seed(0)  # the predictor's dropout
        out = model(window, act, far_obs=far_obs, collect_stats=True)
        return out, {k: v.clone() for k, v in model.state_dict().items()}

    with_far, after_far = step(far)
    model.objective.term("pvreg").gap = 3  # the same model, no far frame to read
    without, after = step(None)
    assert torch.equal(with_far.z, without.z) and torch.equal(with_far.z_pred, without.z_pred)
    assert torch.equal(with_far.logs["pred_mse"], without.logs["pred_mse"])
    assert not torch.equal(with_far.logs["pvreg"], without.logs["pvreg"])
    assert all(torch.equal(after_far[k], after[k]) for k in after)


def test_a_far_gap_run_trains_validates_and_guards_resume(tmp_path, monkeypatch):
    far = ["model.objective.losses.pvreg.gap=10", "training.validate_every_x_epoch=1"]
    # recalibration re-encodes training batches, so it must drop the far frame as well
    train(tmp_path, monkeypatch, "run", "pvreg", [*far, "training.bn_recalibrate_batches=1"])
    assert load_checkpoint("checkpoints/model_latest.pt").meta["far_gap"] == 10
    with pytest.raises(ValueError, match="far PVReg gap"):
        Trainer(make_cfg("pvreg"))
    resumed = Trainer(make_cfg("pvreg", [*far, "training.max_steps=6"]))
    resumed.run()
    assert resumed.global_step == 6


@pytest.mark.parametrize("objective", ["pvreg", "svreg", "slow_svreg"])
def test_diagnostics_leave_training_bit_identical(tmp_path, monkeypatch, objective):
    off = train(tmp_path, monkeypatch, "off", objective)
    assert not Path("metrics.steps.jsonl").exists()
    on = train(tmp_path, monkeypatch, "on", objective, ON)
    a, b = off.wm.state_dict(), on.wm.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    means = [(p / "metrics.train.jsonl").read_text() for p in (tmp_path / "off", tmp_path / "on")]
    assert means[0] == means[1]  # the existing metrics keep their keys and values


def test_step_records(tmp_path, monkeypatch):
    train(tmp_path, monkeypatch, "run", "pvreg", ON)
    records = steps()
    assert [r["global_step"] for r in records] == [1, 2, 3, 4, 5]
    for r in records:
        total = r["diag/loss/pred_mse"] + 10 * r["diag/loss/pvreg"]
        assert r["diag/loss/loss"] == pytest.approx(total, rel=1e-4)
        parts = r["diag/pvreg/floor"] + r["diag/pvreg/scale"]
        assert r["diag/loss/pvreg"] == pytest.approx(parts, rel=1e-4, abs=1e-5)
        assert len(r["diag/pvreg/spectrum"]) == 7
        groups = [v for k, v in r.items() if k.startswith("diag/grad_norm/") and "total" not in k]
        assert len(groups) == 3  # encoder, action encoder, predictor
        assert r["diag/grad_norm/total"] == pytest.approx(math.hypot(*groups), rel=1e-4)
        # the encoder's gradient is the sum of the two weighted terms' gradients
        a, b = (r[f"diag/term_grad_norm/{t}"] for t in ("pred_mse", "pvreg"))
        cos = r["diag/grad_cos/pred_mse/pvreg"]
        assert r["diag/grad_norm/encoder"] ** 2 == pytest.approx(
            a * a + b * b + 2 * a * b * cos, rel=1e-2
        )


def test_cadences(tmp_path, monkeypatch):
    prefix = "training.diagnostics."
    train(
        tmp_path,
        monkeypatch,
        "run",
        "svreg",
        [f"{prefix}every=2", f"{prefix}grad_terms_every=4", f"{prefix}spectrum_every=0"],
    )
    records = steps()
    assert [r["global_step"] for r in records] == [1, 2, 4]  # the first step always logs
    with_terms = [r["global_step"] for r in records if "diag/term_grad_norm/variance_floor" in r]
    assert with_terms == [1, 4]


def test_resume_keeps_one_record_per_step(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lines = [json.dumps({"global_step": s}) for s in (1, 2, 3)]
    Path("metrics.steps.jsonl").write_text("\n".join([*lines, '{"global_st']))

    class Run:
        logged, metrics = [], []

        def log(self, data, /):
            self.logged.append(data)

        def define_metric(self, name, /, *, step_metric):
            self.metrics.append((name, step_metric))

    run = Run()
    diag = StepDiagnostics({"every": 1}, run=run, global_step=2, single_process=True, is_main=True)
    assert run.metrics == [("diag/*", "global_step")]
    assert diag.start(3)
    diag.finish()
    diag.flush()
    assert [r["global_step"] for r in steps()] == [1, 2, 3]
    assert run.logged[0]["global_step"] == 3


@pytest.mark.parametrize("value", [-1, 1.5, True, "x"])
def test_invalid_cadences_are_rejected(value):
    from jepa_agent.logging import NullRun

    with pytest.raises(ValueError):
        StepDiagnostics(
            {"every": value}, run=NullRun(), global_step=0, single_process=True, is_main=True
        )
