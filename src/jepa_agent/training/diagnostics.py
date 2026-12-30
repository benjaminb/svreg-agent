"""Per-step training diagnostics (``training.diagnostics``).

The trainer's own metrics are running means flushed every
``training.log_every_x_iterations`` steps. :class:`StepDiagnostics` logs single
optimizer steps instead: what the loss terms record during their forward pass
(:meth:`~jepa_agent.models.objectives.LossContext.record`), gradient norms and
peak GPU memory. Nothing here touches the weights, the gradients the optimizers
read or any random state, so a run trains identically with it on or off.

Each record is one line of ``metrics.steps.jsonl`` and one W&B point plotted
against ``global_step``, with every key under ``diag/``.
"""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from jepa_agent.logging import NullRun, RunLogger
from jepa_agent.models.objectives import Objective

STEPS_FILE = "metrics.steps.jsonl"
PREDICTION = "pred_mse"  # the term every other term's gradient is compared with
CADENCES = ("every", "grad_terms_every", "spectrum_every")
_FLUSH_EVERY = 100  # records buffered between writes


def _norm(grads: Iterable[torch.Tensor]) -> torch.Tensor:
    return torch.stack([g.detach().float().square().sum() for g in grads]).sum().sqrt()


def _to_floats(scalars: list[torch.Tensor]) -> list[float]:
    out = [0.0] * len(scalars)
    for device in {s.device for s in scalars}:
        index = [i for i, s in enumerate(scalars) if s.device == device]
        values = torch.stack([scalars[i].float().reshape(()) for i in index]).tolist()
        for i, value in zip(index, values, strict=True):
            out[i] = value
    return out


class StepDiagnostics:
    """Collects one record per due step; a cadence of 0 turns its part off.

    ``every`` logs the terms' statistics, unweighted loss values, gradient norms and
    GPU memory. ``grad_terms_every`` adds the encoder gradient of each weighted term,
    at one extra backward pass per term. ``spectrum_every`` adds the terms' vector
    statistics. The first step of a run is always due.
    """

    def __init__(
        self,
        cfg: Mapping[str, Any] | None,
        *,
        run: RunLogger,
        global_step: int,
        single_process: bool,
        is_main: bool,
    ) -> None:
        cfg = cfg or {}
        cadences = {name: cfg.get(name, 0) or 0 for name in CADENCES}
        for name, value in cadences.items():
            if type(value) is not int or value < 0:
                raise ValueError(f"training.diagnostics.{name} must be an integer >= 0")
        self.every: int = cadences["every"]
        # a second backward would trip DDP's gradient reducer
        self.grad_terms_every: int = cadences["grad_terms_every"] if single_process else 0
        self.spectrum_every: int = cadences["spectrum_every"]
        self.is_main = is_main
        self.run = run
        self._lines: list[str] = []
        self._record: dict[str, torch.Tensor] | None = None
        self._step = 0
        if is_main and any(cadences.values()):
            self._drop_steps_after(global_step)
            run.define_metric("diag/*", step_metric="global_step")

    @staticmethod
    def _drop_steps_after(global_step: int) -> None:
        """A resumed run repeats the steps since its checkpoint; keep one record of each."""
        path = Path(STEPS_FILE)
        if not path.exists():
            return
        kept = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                if json.loads(line)["global_step"] <= global_step:
                    kept.append(line + "\n")
            except json.JSONDecodeError:  # the line an interrupted write cut short
                continue
        path.write_text("".join(kept), encoding="utf-8")

    @staticmethod
    def _due(cadence: int, step: int) -> bool:
        return cadence > 0 and (step == 1 or step % cadence == 0)

    def start(self, step: int) -> bool:
        """Open the record of optimizer step ``step`` (from 1); whether one is due."""
        self._step = step
        due = any(self._due(getattr(self, name), step) for name in CADENCES)
        self._record = {} if due else None
        return due

    def forward_done(
        self,
        logs: Mapping[str, torch.Tensor],
        stats: Mapping[str, torch.Tensor],
        objective: Objective,
        encoder: nn.Module,
    ) -> None:
        """After the forward pass and before backward, while the graph is alive."""
        if self._record is None:
            return
        self._record.update({f"loss/{name}": value.detach() for name, value in logs.items()})
        self._record.update(stats)
        if self._due(self.grad_terms_every, self._step):
            self._term_gradients(logs, objective, encoder)

    def _term_gradients(
        self, logs: Mapping[str, torch.Tensor], objective: Objective, encoder: nn.Module
    ) -> None:
        assert self._record is not None
        params = [p for p in encoder.parameters() if p.requires_grad]
        if not params:
            return
        flat: dict[str, torch.Tensor] = {}
        for name, term in objective.terms():
            if name not in logs or term.weight == 0 or not logs[name].requires_grad:
                continue
            grads = torch.autograd.grad(
                term.weight * logs[name], params, retain_graph=True, allow_unused=True
            )
            if all(g is None for g in grads):
                continue
            flat[name] = torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g).float().flatten()
                    for p, g in zip(params, grads, strict=True)
                ]
            )
            self._record[f"term_grad_norm/{name}"] = flat[name].norm()
        if PREDICTION in flat:
            for name, grad in flat.items():
                if name != PREDICTION:
                    self._record[f"grad_cos/{PREDICTION}/{name}"] = torch.cosine_similarity(
                        flat[PREDICTION], grad, dim=0
                    )

    def backward_done(self, optimizers: Mapping[str, Any], *, loss_scale: float = 1.0) -> None:
        """After backward, before clipping: the gradient norm of each optimizer group."""
        if self._record is None:
            return
        norms = {}
        for name, opt in optimizers.items():
            grads = [p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None]
            if grads:
                norms[name] = _norm(grads) / loss_scale
        if norms:
            self._record.update({f"grad_norm/{name}": value for name, value in norms.items()})
            self._record["grad_norm/total"] = torch.stack(list(norms.values())).norm()

    def finish(self) -> None:
        """Log the open record, if any."""
        record, self._record = self._record, None
        if record is None or not self.is_main:
            return
        names = [name for name, value in record.items() if value.numel() == 1]
        # one device-to-host copy per device for all scalars
        values = _to_floats([record[name] for name in names])
        entry: dict[str, Any] = {"global_step": self._step}
        entry.update({f"diag/{name}": v for name, v in zip(names, values, strict=True)})
        if torch.cuda.is_available():
            entry["diag/gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        vectors = {}
        if self._due(self.spectrum_every, self._step):
            vectors = {f"diag/{k}": v.float().tolist() for k, v in record.items() if v.numel() > 1}
        self._lines.append(json.dumps({**entry, **vectors}) + "\n")
        if len(self._lines) >= _FLUSH_EVERY:
            self.flush()
        if isinstance(self.run, NullRun):
            return
        if vectors:
            import wandb

            entry.update({key: wandb.Histogram(value) for key, value in vectors.items()})
        self.run.log(entry)

    def flush(self) -> None:
        if self._lines:
            with Path(STEPS_FILE).open("a", encoding="utf-8") as stream:
                stream.writelines(self._lines)
            self._lines = []
