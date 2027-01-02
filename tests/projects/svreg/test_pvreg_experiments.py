"""``pvreg_experiments.sh``: every command composes, writes where its comment says and uses
nobody else's folder; PVReg configs differ from SVReg's only in the regularizer."""

import functools
import itertools
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict

ROOT = Path(__file__).parents[3]
PROJECT = ROOT / "projects" / "svreg"
SCRIPT = PROJECT / "pvreg_experiments.sh"
CONFIG_DIR = PROJECT / "configs"
RULE = "# " + "-" * 78
FIELDS = ["EXPERIMENT", "COMPARES TO", "NEEDS", "RESULTS"]
SVREG = {  # task: the SVReg config its PVReg run is compared with
    "umaze": "svreg",
    "medium": "svreg",
    "pusht": "svreg",
    "cube": "svreg",
    "reacher": "svreg",
    "ego_umaze": "svreg_hard",
    "ego_medium": "svreg_hard",
}


def parse():
    """``(fields, command)`` of every commented experiment."""
    parts = SCRIPT.read_text().split(RULE + "\n")
    assert len(parts) % 2 == 1
    blocks = []
    for comment, body in zip(parts[1::2], parts[2::2], strict=True):
        fields: dict[str, list[str]] = {}
        for line in comment.splitlines():
            name, text = line[2:13].strip(), line[14:]
            if name:
                current = fields.setdefault(name, [])
            current.append(text)
        lines = body.split("\n\n")[0].splitlines()
        assert lines[0].startswith("bin/ja submit ")  # complete: nothing to fill in first
        blocks.append((fields, "\n".join(lines)))
    return blocks


BLOCKS = parse()
IDS = [f"{i}-{b[0]['EXPERIMENT'][0][:50]}" for i, b in enumerate(BLOCKS)]


def braces(text):
    """Shell brace expansion, without a shell."""
    match = re.search(r"\{([^{}]*,[^{}]*)\}", text)
    if match is None:
        return [text]
    head, tail = text[: match.start()], text[match.end() :]
    return [s for option in match[1].split(",") for s in braces(head + option + tail)]


@functools.cache
def expand(command):
    """The python argv of every job a command submits, through the real sweep script."""
    env = {"PATH": "/usr/bin:/bin", "PWD": "/checkout", "TRAIN": "123"}
    stub = 'PWD=/checkout; capture() { printf "%s\\0" "$@"; }\n'
    text = stub + command.replace("bin/ja submit", "capture", 1)
    done = subprocess.run(
        ["bash", "-uc", text], capture_output=True, text=True, check=True, env=env
    )
    argv = done.stdout.split("\0")[:-1]
    options, job = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
    assert "--gres=gpu:1" in options and "-t" in options
    planning = job[1] == "projects/svreg/plan.py"
    assert ("--dependency=afterok:123" in options) == planning  # waits for its training
    if "--sweep" not in options:
        return [job]
    sweep = ["bash", str(ROOT / "scripts/slurm/sweep.sh"), *job]
    done = subprocess.run(sweep, capture_output=True, text=True, check=True)
    return [shlex.split(line) for line in done.stdout.splitlines()]


def resolve(argv):
    return _resolve(tuple(argv))


@functools.cache
def _resolve(argv):
    """The composed config of one job and the run folder Hydra gives it."""
    monkey = pytest.MonkeyPatch()
    monkey.setenv("DATASET_DIR", "/datasets")
    assert argv[0] == "python" and (ROOT / argv[1]).is_file()
    name = argv[2].removeprefix("--config-name=")
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name=name, overrides=list(argv[3:]), return_hydra_config=True)
        HydraConfig.instance().set_config(cfg)
        try:
            run_dir = str(cfg.hydra.run.dir)
            with open_dict(cfg):
                del cfg["hydra"]
            OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        finally:
            HydraConfig.instance().cfg = None
            monkey.undo()
    return cfg, run_dir.removeprefix("/checkout/")


def documented(fields):
    path = fields["RESULTS"][0]
    return [p.removesuffix("logs.json").rstrip("/") for p in braces(path)]


@pytest.mark.parametrize(("fields", "command"), BLOCKS, ids=IDS)
def test_command_composes_and_writes_where_its_comment_says(fields, command):
    assert list(fields) == FIELDS and all(fields.values())
    jobs = [resolve(argv) for argv in expand(command)]
    run_dirs = [run_dir for _, run_dir in jobs]
    assert len(set(run_dirs)) == len(run_dirs)
    assert sorted(run_dirs) == sorted(documented(fields))
    count = re.search(r"\((\d+) jobs", " ".join(fields["EXPERIMENT"]))
    assert len(jobs) == (int(count[1]) if count else 1)
    for cfg, run_dir in jobs:
        assert (cfg.wandb.mode, cfg.wandb.project, cfg.wandb.entity) == ("online", "pvreg", None)
        assert cfg.wandb.name
        if "ckpt_path" in cfg:
            assert cfg.ckpt_path.startswith("/checkout/")
            assert run_dir.startswith(cfg.run.removeprefix("/checkout/") + "/")
        else:
            instantiate(cfg.model.objective)  # a composed config can still fail to build


def test_every_checkpoint_planned_with_is_trained_first():
    trained: set[str] = set()
    folders: dict[str, object] = {}
    for fields, command in BLOCKS:
        for argv in expand(command):
            cfg, run_dir = resolve(argv)
            if "ckpt_path" in cfg:
                assert cfg.run.removeprefix("/checkout/") in trained, fields["EXPERIMENT"]
            else:
                trained.add(run_dir)
                # the final seed-0 run is the grid's own; any other reuse would resume
                # one experiment from another's checkpoint
                settings = OmegaConf.to_container(cfg, resolve=True)
                assert folders.setdefault(run_dir, settings) == settings, run_dir


def test_running_or_sourcing_the_file_submits_nothing():
    for command in (["bash", str(SCRIPT)], ["bash", "-c", f"source {shlex.quote(str(SCRIPT))}"]):
        done = subprocess.run(command, capture_output=True, text=True)
        assert done.returncode == 1 and done.stdout == ""
        assert "nothing was submitted" in done.stderr


def flat(cfg, prefix=""):
    if not isinstance(cfg, dict):
        return {prefix: cfg}
    return dict(
        itertools.chain.from_iterable(flat(v, f"{prefix}.{k}").items() for k, v in cfg.items())
    )


@pytest.mark.parametrize("task", sorted(SVREG))
def test_pvreg_differs_from_svreg_only_in_the_regularizer(task):
    floor, run_floor = resolve(
        ["python", "projects/svreg/train.py", f"--config-name=paper/{task}/{SVREG[task]}"]
    )
    ours, run_ours = resolve(
        ["python", "projects/svreg/train.py", f"--config-name=paper/{task}/pvreg"]
    )
    assert run_floor != run_ours
    lr = (float(floor.training.encoder_lr), float(ours.training.encoder_lr))
    assert lr[0] == lr[1]  # the starting point; tuning may move it
    a, b = (flat(OmegaConf.to_container(c, resolve=True)) for c in (floor, ours))
    differ = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    allowed = (".model.objective.losses.variance_floor.", ".model.objective.losses.pvreg.")
    assert differ and all(k.startswith(allowed) for k in differ), differ
    assert set(ours.model.objective.losses) == {"pred_mse", "pvreg"}
    pvreg = ours.model.objective.losses.pvreg
    assert pvreg.gap < ours.model.predictor.num_hist + ours.model.predictor.num_pred


def test_reacher_slow_svreg_carries_the_papers_setting():
    base = ["python", "projects/svreg/train.py"]
    slow, _ = resolve([*base, "--config-name=paper/reacher/slow_svreg"])
    svreg, _ = resolve([*base, "--config-name=paper/reacher/svreg"])
    a, b = (c.model.objective.losses.variance_floor for c in (slow, svreg))
    assert (a.weight, a.slow_weight, float(slow.training.encoder_lr)) == (1.0, 1.0, 1e-5)
    assert (a.std, a.epsilon, a.slice_seed) == (b.std, b.epsilon, b.slice_seed)
    assert slow.model.predictor.skip == "identity"


def write_logs(path, *values):
    path.mkdir(parents=True)
    lines = [json.dumps({"mpc/success_rate": 0.0})]
    lines += [json.dumps({"final_eval/success_rate": v}) for v in values]
    (path / "logs.json").write_text("\n".join([*lines, '{"cut']))


def test_summarize_results(tmp_path):
    for train, scores in {"seed0": (0.8, 1.0), "seed1": (0.6, 0.6)}.items():
        for plan, score in zip(("seed100", "seed101"), scores, strict=True):
            write_logs(tmp_path / "umaze/svreg" / train / "plan_umaze" / plan, score)
    write_logs(tmp_path / "umaze/svreg/seed2/plan_umaze/seed100")  # unfinished
    for setting, score in (("lam1", 0.2), ("lam10", 0.7)):
        write_logs(tmp_path / f"umaze/pvreg/{setting}/seed0/tune_plan_umaze/seed7", score)
    python = shutil.which("python3") or sys.executable
    script = [python, str(PROJECT / "summarize_results.py"), str(tmp_path)]
    test = subprocess.run(script, capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(test) == 2 and "umaze/svreg" in test[1] and "75.0 +/- 21.2" in test[1]
    tune = subprocess.run([*script, "--tune"], capture_output=True, text=True, check=True).stdout
    assert [line.split()[1] for line in tune.splitlines()[1:]] == [
        "umaze/pvreg/lam10",
        "umaze/pvreg/lam1",
    ]
