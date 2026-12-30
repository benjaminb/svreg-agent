"""Planning success tables from the runs of ``pvreg_experiments.sh``. Standard library only.

    python3 projects/svreg/summarize_results.py outputs/svreg/paper          # test tasks
    python3 projects/svreg/summarize_results.py outputs/svreg/paper --tune   # PVReg grids

Reads ``<setting>/seed<training seed>/<plan config>/seed<planning seed>/logs.json``. Each
training seed scores its mean over planning seeds; a row gives the mean and sample s.d.
over training seeds, as in the paper. Incomplete rows show how many runs they have.
"""

import argparse
import json
import statistics
from pathlib import Path

METRIC = "final_eval/success_rate"


def success(path: Path):
    """The last final success rate in a ``logs.json``, or None for an unfinished run."""
    value = None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line).get(METRIC, value)
        except json.JSONDecodeError:  # a line still being written
            continue
    return value


def collect(root: Path, *, tune: bool = False):
    """``{(setting, plan config): {training seed: {planning seed: percent}}}``."""
    table: dict = {}
    for path in sorted(root.glob("**/seed*/*plan_*/seed*/logs.json")):
        plan, train = path.parent.parent, path.parent.parent.parent
        if plan.name.startswith("tune_") is not tune:
            continue
        value = success(path)
        if value is None:
            continue
        key = (str(train.parent.relative_to(root)), plan.name)
        table.setdefault(key, {}).setdefault(train.name, {})[path.parent.name] = 100 * value
    return table


def rows(table: dict, *, tune: bool = False):
    """``(plan config, setting, mean, s.d. or None, training seeds, planning runs)``, with
    the best setting of each plan config first when tuning."""
    out = []
    for (setting, plan), seeds in table.items():
        means = [statistics.mean(runs.values()) for runs in seeds.values()]
        sd = statistics.stdev(means) if len(means) > 1 else None
        n_runs = sum(len(runs) for runs in seeds.values())
        out.append((plan, setting, statistics.mean(means), sd, len(means), n_runs))
    return sorted(out, key=lambda r: (r[0], -r[2], r[1]) if tune else (r[0], r[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path, help="folder holding the runs")
    parser.add_argument("--tune", action="store_true", help="the grids' tuning runs instead")
    args = parser.parse_args()
    table = rows(collect(args.root, tune=args.tune), tune=args.tune)
    if not table:
        raise SystemExit(f"no finished planning runs under {args.root}")
    width = max(len(r[1]) for r in table)
    print(f"{'plan':<26} {'setting':<{width}} {'success %':>14}  train seeds  plan runs")
    for plan, setting, mean, sd, n_seeds, n_runs in table:
        score = f"{mean:.1f}" + (f" +/- {sd:.1f}" if sd is not None else "")
        print(f"{plan:<26} {setting:<{width}} {score:>14}  {n_seeds:>11}  {n_runs:>9}")


if __name__ == "__main__":
    main()
