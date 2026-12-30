"""PVReg: a spectral floor on what two frames of a window have in common.

A variance floor asks the latents of a batch to spread out. PVReg asks the same of
the spread that *persists* over ``gap`` model frames: what is independent between a
window's two frames adds nothing to the cross-covariance on average, so only
directions that carry over from one frame to the other can satisfy the floor.

Ported from ``persistent_floor_loss`` in JABS-JEPA, without its prediction term
(``pred_mse`` with an online target plays that role here).
"""

from collections.abc import Callable, Iterable, Mapping
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from jepa_agent.models.objectives.base import Loss, LossContext

Recorder = Callable[[str, torch.Tensor], None]


def pvreg(
    p: torch.Tensor,
    q: torch.Tensor,
    *,
    threshold: float = 1.0,
    scale_weight: float = 1.0,
    record: Recorder | None = None,
) -> torch.Tensor:
    """The floor for ``(pairs, batch, dim)`` latents, averaged over ``pairs``.

    ``p[k, i]`` and ``q[k, i]`` are two frames of window ``i``. Each pair is centered
    over the batch and scored on its own, in float32 on the local rank:

    - ``floor``: squared hinge of the ``batch - 1`` eigenvalues of the symmetrized
      cross-Gram matrix ``(P Q^T + Q P^T) / (2 (batch - 1))`` at ``threshold``, a
      variance. Centering adds one zero eigenvalue; its ``threshold ** 2`` is
      subtracted, so a satisfied floor is 0.
    - ``scale``: the same hinge on the top singular value of ``P`` and of ``Q`` over
      ``sqrt(batch - 1)``, a standard deviation, at ``sqrt(threshold)``. ``floor`` has
      no gradient at collapsed latents; this has one.

    ``record`` receives the statistics logged by ``training.diagnostics``.
    """
    if p.ndim != 3 or p.shape != q.shape:
        raise ValueError(f"PVReg needs two (pairs, batch, dim) tensors, got {p.shape}, {q.shape}")
    n, device = p.shape[1] - 1, p.device
    if n < 1:
        # one window (the short last batch of a validation pass) has no spread to score
        return (p.sum() + q.sum()) * 0.0
    with torch.autocast(device_type=p.device.type, enabled=False):
        p, q = p.float(), q.float()
        p = p - p.mean(dim=1, keepdim=True)
        q = q - q.mean(dim=1, keepdim=True)
        if p.device.type == "mps":  # no eigvalsh there
            p, q = p.cpu(), q.cpu()
        cross = p @ q.mT
        eig = torch.linalg.eigvalsh((cross + cross.mT) / (2 * n))  # ascending, per pair
        floor = (F.relu(threshold - eig).square().sum(dim=-1) - threshold**2) / n
        top = torch.stack([torch.linalg.svdvals(x)[:, 0] for x in (p, q)]) / n**0.5
        scale = F.relu(threshold**0.5 - top).square().mean(dim=0)
        if record is not None:
            with torch.no_grad():
                record("floor", floor.mean())
                record("scale", scale_weight * scale.mean())
                record("top_sv_p", top[0].mean())
                record("top_sv_q", top[1].mean())
                record("shared", F.cosine_similarity(p.flatten(1), q.flatten(1), dim=1).mean())
                _record_spectrum(eig, threshold, record)
        return (floor + scale_weight * scale).mean().to(device)


def _record_spectrum(eig: torch.Tensor, threshold: float, record: Recorder) -> None:
    """Statistics of the ``batch - 1`` eigenvalues left after dropping, per pair, the
    one closest to zero: centering always creates it, and rounding gives it a sign."""
    keep = torch.ones_like(eig, dtype=torch.bool)
    keep.scatter_(1, eig.abs().argmin(dim=1, keepdim=True), False)
    eig = eig[keep].view(eig.shape[0], -1)
    positive = F.relu(eig)
    record("eig_min", eig.min())
    # NaN when no eigenvalue is positive
    smallest = torch.where(eig > 0, eig, torch.inf).min()
    record("eig_min_pos", torch.where(smallest.isinf(), torch.nan, smallest))
    record("eig_mean", eig.mean())
    record("eig_max", eig.max())
    record("frac_neg", (eig < 0).float().mean())
    record("frac_ge_1", (eig >= threshold).float().mean())
    tiny = torch.finfo(eig.dtype).tiny
    rank = positive.sum(dim=1).square() / positive.square().sum(dim=1).clamp_min(tiny)
    record("eff_rank", rank.mean())
    record("spectrum", eig.mean(dim=0))  # sorted ascending, averaged over the pairs


class PVReg(Loss):
    """Spectral floor on what frames ``gap`` model frames apart share.

    Every pair of frames ``(t, t + gap)`` inside the window is scored and the pairs
    are averaged. A ``gap`` past the window pairs its first frame with the one far
    frame the trainer loads for it (:func:`far_gap`). Each window gives one row, its
    tokens averaged.
    """

    params: ClassVar[tuple[str, ...]] = ("gap", "threshold", "scale_weight")

    def __init__(
        self,
        *,
        gap: int = 3,
        threshold: float = 1.0,
        scale_weight: float = 1.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        if type(gap) is not int or gap < 1:
            raise ValueError(f"gap must be a positive integer number of model frames, got {gap!r}")
        if not threshold > 0:
            raise ValueError("threshold must be positive")
        if not scale_weight >= 0:
            raise ValueError("scale_weight must be non-negative")
        self.gap = gap
        self.threshold = float(threshold)
        self.scale_weight = float(scale_weight)

    def forward(self, ctx: LossContext) -> torch.Tensor:
        z = ctx.z.mean(dim=2).transpose(0, 1)  # (frames, batch, dim)
        if self.gap < z.shape[0]:
            p, q = z[: -self.gap], z[self.gap :]
        elif ctx.z_far is not None:
            p, q = z[:1], ctx.z_far.mean(dim=2).transpose(0, 1)
        else:
            raise ValueError(
                f"PVReg gap {self.gap} is past the {z.shape[0]}-frame window and the batch "
                "carries no far frame"
            )
        return pvreg(
            p,
            q,
            threshold=self.threshold,
            scale_weight=self.scale_weight,
            record=ctx.record if ctx.stats is not None else None,
        )


def far_gap(losses: Iterable[Mapping[str, Any]], window: int) -> int | None:
    """The gap whose target frame lies past a ``window``-frame training window, from the
    objective's loss configs; None when every pair fits. One extra frame is loaded per
    window, so all such terms must agree on it."""
    gaps = {
        int(spec.get("gap", 3))
        for spec in losses
        if str(spec.get("_target_", "")).endswith(".PVReg") and int(spec.get("gap", 3)) >= window
    }
    if len(gaps) > 1:
        raise ValueError(
            f"one far frame is loaded per window, but PVReg gaps {sorted(gaps)} differ"
        )
    return gaps.pop() if gaps else None
