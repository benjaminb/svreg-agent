"""PVReg: parity with JABS-JEPA, frame pairing, the far frame and the logged statistics."""

import copy
from typing import Any

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from jepa_agent.models import Encoder  # noqa: E402
from jepa_agent.models.jepa_wm import _batch_stats_only  # noqa: E402
from jepa_agent.models.objectives import LossContext, PVReg, VarianceFloor, pvreg  # noqa: E402
from jepa_agent.models.objectives.pvreg import far_gap  # noqa: E402


def persistent_floor_loss(x, y, ctx, sim_coeff, floor_coeff):
    """Verbatim from JABS-JEPA, physics_jepa/model.py."""
    sim_loss = F.mse_loss(x, y)

    # Create centered input encoding and centered target encoding
    p = ctx.flatten(2).mean(dim=2).float()
    q = y.flatten(2).mean(dim=2).float()
    p = p - p.mean(dim=0, keepdim=True)
    q = q - q.mean(dim=0, keepdim=True)
    n = p.shape[0] - 1

    # Symmetric part of the cross-Gram matrix
    eig = torch.linalg.eigvalsh((p @ q.T + q @ p.T) / (2 * n))
    floor = (F.relu(1.0 - eig).pow(2).sum() - 1.0) / n
    top = torch.stack([torch.linalg.svdvals(p)[0], torch.linalg.svdvals(q)[0]]) / n**0.5
    scale = F.relu(1.0 - top).pow(2).mean()

    loss_dict = {
        "loss": sim_coeff * sim_loss + floor_coeff * (floor + scale),
        "sim_loss": sim_loss,
        "floor_loss": floor,
        "scale_loss": scale,
        "shared": F.cosine_similarity(p.flatten(), q.flatten(), dim=0).detach(),
    }
    return loss_dict


def context(z, z_far=None, stats=None):
    return LossContext(
        obs={},
        act=torch.zeros(z.shape[0], z.shape[1], 2),
        z=z,
        z_pred=z[:, :-1],
        z_tgt=z[:, 1:],
        heads={},
        split=lambda t: {},
        z_far=z_far,
        stats=stats,
    )


@pytest.mark.parametrize("batch", [4, 16, 32])
@pytest.mark.parametrize("spread", [0.05, 0.7, 3.0])
def test_value_and_gradient_match_jabs(batch, spread):
    torch.manual_seed(batch)
    base = torch.randn(batch, 24)
    # JABS layout (B, C, T, H, W); here tokens take the place of its positions
    ctx = (spread * (base + 0.5 * torch.randn(batch, 24)))[:, :, None, None, None]
    ctx = (ctx + 0.1 * torch.randn(batch, 24, 1, 2, 2)).requires_grad_()
    tgt = (spread * (base + 0.5 * torch.randn(batch, 24)))[:, :, None, None, None]
    tgt = (tgt + 0.1 * torch.randn(batch, 24, 1, 2, 2)).requires_grad_()
    ref = persistent_floor_loss(torch.zeros_like(tgt), tgt, ctx, 0.0, 1.0)
    ref_grads = torch.autograd.grad(ref["loss"], [ctx, tgt])

    z = torch.stack([x.flatten(2).mT for x in (ctx, tgt)], dim=1)  # (B, 2, tokens, C)
    stats: dict[str, Any] = {}
    value = PVReg(gap=1)(context(z, stats=stats))
    grads = torch.autograd.grad(value, [ctx, tgt])
    # a satisfied floor is a difference of near-equal sums: 0 up to float32 rounding
    assert torch.allclose(value, ref["loss"], rtol=1e-5, atol=1e-5)
    for ours, theirs in zip(grads, ref_grads, strict=True):
        assert torch.allclose(ours, theirs, atol=1e-6, rtol=1e-4)
    for name, key in (("floor", "floor_loss"), ("scale", "scale_loss"), ("shared", "shared")):
        assert torch.allclose(stats[name], ref[key], atol=1e-5)


def test_a_satisfied_floor_is_zero_at_any_threshold():
    n = 7
    basis, _ = torch.linalg.qr(torch.cat([torch.ones(n + 1, 1), torch.randn(n + 1, n)], dim=1))
    for threshold in (0.25, 1.0, 2.0):
        p = basis[:, 1:] * (n * threshold) ** 0.5 * 1.001  # centered, equal variances
        assert pvreg(p[None], p[None], threshold=threshold).abs() < 1e-5


@pytest.mark.parametrize("noise", [0.0, 1e-6])
def test_collapsed_latents_have_finite_gradients_and_an_active_scale(noise):
    torch.manual_seed(0)
    z = (torch.ones(8, 4, 1, 16) + noise * torch.randn(8, 4, 1, 16)).requires_grad_()
    stats: dict[str, Any] = {}
    value = PVReg(gap=3)(context(z, stats=stats))
    value.backward()
    assert torch.isfinite(z.grad).all()
    assert stats["scale"] == pytest.approx(1.0, abs=1e-3)
    if noise:
        assert z.grad.abs().max() > 1e-3
    else:  # exactly constant frames carry no positive eigenvalue
        assert stats["eff_rank"] == 0 and stats["eig_min_pos"].isnan()


@pytest.mark.parametrize(("gap", "pairs"), [(1, 3), (2, 2), (3, 1)])
def test_gaps_inside_the_window_average_over_their_pairs(gap, pairs):
    torch.manual_seed(1)
    z = torch.randn(8, 4, 1, 16)
    single = [pvreg(z[:, t].mT[None, ..., 0], z[:, t + gap].mT[None, ..., 0]) for t in range(pairs)]
    assert torch.allclose(PVReg(gap=gap)(context(z)), torch.stack(single).mean(), rtol=1e-5)


def test_a_far_gap_pairs_frame_zero_with_the_far_frame():
    torch.manual_seed(2)
    z, z_far = torch.randn(8, 4, 1, 16), torch.randn(8, 1, 1, 16)
    expected = pvreg(z[:, 0, 0][None], z_far[:, 0, 0][None])
    assert torch.equal(PVReg(gap=10)(context(z, z_far)), expected)
    with pytest.raises(ValueError, match="far frame"):
        PVReg(gap=10)(context(z))


def test_statistics_match_a_direct_calculation():
    torch.manual_seed(3)
    batch, n = 12, 11
    p, q = torch.randn(batch, 32), torch.randn(batch, 32)
    stats: dict[str, Any] = {}
    pvreg(p[None], q[None], record=stats.__setitem__)
    pc, qc = (p - p.mean(0)).double(), (q - q.mean(0)).double()
    # project the centering direction out instead of dropping an eigenvalue
    basis = torch.linalg.qr(torch.cat([torch.ones(batch, 1), torch.randn(batch, n)], 1).double())[0]
    gram = basis[:, 1:].T @ (pc @ qc.T + qc @ pc.T) @ basis[:, 1:] / (2 * n)
    eig = torch.linalg.eigvalsh(gram).float()
    pos = eig[eig > 0]
    assert torch.allclose(stats["spectrum"], eig, atol=1e-5)
    direct = {
        "eig_min": eig.min(),
        "eig_min_pos": pos.min(),
        "eig_mean": eig.mean(),
        "eig_max": eig.max(),
        "frac_neg": (eig < 0).float().mean(),
        "frac_ge_1": (eig >= 1).float().mean(),
        "eff_rank": pos.sum() ** 2 / pos.square().sum(),
    }
    for name, value in direct.items():
        assert stats[name] == pytest.approx(float(value), rel=1e-3, abs=1e-5), name


def test_the_centering_zero_is_never_the_smallest_positive_eigenvalue():
    for seed in range(20):
        torch.manual_seed(seed)
        x = torch.randn(1, 32, 128)
        stats: dict[str, Any] = {}
        pvreg(x, x, record=stats.__setitem__)
        assert stats["spectrum"].shape == (31,)
        assert stats["eig_min_pos"] > 0.01 and stats["frac_neg"] == 0


def test_a_single_window_batch_scores_zero():
    z = torch.randn(1, 4, 1, 8, requires_grad=True)
    value = PVReg()(context(z))
    value.backward()
    assert value == 0 and torch.equal(z.grad, torch.zeros_like(z))


@pytest.mark.parametrize(
    "kwargs", [{"gap": 0}, {"gap": 1.5}, {"gap": True}, {"threshold": 0.0}, {"scale_weight": -1.0}]
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        PVReg(**kwargs)


def test_far_gap_reads_the_loss_configs():
    target = "jepa_agent.models.objectives.PVReg"
    other = {"_target_": "jepa_agent.models.objectives.PredMSE"}
    assert far_gap([other], 4) is None
    assert far_gap([other, {"_target_": target, "gap": 3}], 4) is None
    assert far_gap([other, {"_target_": target, "gap": 4}], 4) == 4
    with pytest.raises(ValueError, match="differ"):
        far_gap([{"_target_": target, "gap": g} for g in (5, 6)], 4)


def test_variance_floor_records_its_parts():
    torch.manual_seed(4)
    z = 0.8 * torch.randn(8, 4, 1, 16)
    term = VarianceFloor(form="sliced", slow_groups=8, slow_blocks=1, slow_weight=0.1)
    stats: dict[str, Any] = {}
    value = term(context(z, stats=stats))
    assert torch.equal(value, term(context(z)))  # recording changes nothing
    assert torch.allclose(stats["floor"] + stats["slow"], value)
    assert stats["std_min"] <= stats["std_mean"] <= stats["std_max"]
    assert 0 < stats["frac_below"] <= 1


class BatchNormEncoder(Encoder):
    def __init__(self):
        super().__init__()
        self.emb_dim, self.num_tokens = 8, 1
        self.conv, self.bn = nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8)

    def forward(self, x):
        b, t = x.shape[:2]
        return self.bn(self.conv(x.flatten(0, 1))).mean((2, 3)).unflatten(0, (b, t)).unsqueeze(2)


def test_the_far_pass_leaves_batchnorm_statistics_alone():
    torch.manual_seed(5)
    encoder = BatchNormEncoder()
    encoder(torch.randn(4, 2, 3, 8, 8))
    before = copy.deepcopy(encoder.state_dict())
    x = 5 + torch.randn(4, 1, 3, 8, 8)
    with _batch_stats_only(encoder):
        far = encoder(x)
    assert all(torch.equal(v, before[k]) for k, v in encoder.state_dict().items())
    assert encoder.bn.track_running_stats
    assert torch.allclose(far, encoder(x))  # the training-mode output, batch statistics
    encoder.eval()
    expected = encoder(x)
    with _batch_stats_only(encoder):
        assert torch.equal(encoder(x), expected)  # eval still uses the running statistics
