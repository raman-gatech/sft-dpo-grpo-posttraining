"""Mathematical & gradient verification tests for from-scratch PyTorch RLVR core (grpo_core.py)."""
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

import grpo_core


def test_gather_per_token_logps_matches_log_softmax():
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 17)
    targets = torch.randint(0, 17, (3, 5))
    got = grpo_core.gather_per_token_logps(logits, targets)
    ref = F.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(got, ref, atol=1e-6)


def test_group_advantages_grpo_vs_dr_grpo_and_zero_variance_safety():
    # Group 0: all wrong (0 variance); Group 1: 1/4 right (skewed); Group 2: 2/4 right (balanced); Group 3: all right
    rewards = torch.tensor([
        0.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
        1.0, 1.0, 0.0, 0.0,
        1.0, 1.0, 1.0, 1.0,
    ])
    adv_grpo, active, stats = grpo_core.compute_group_advantages(rewards, group_size=4, normalize_std=True)
    adv_dr, _, _ = grpo_core.compute_group_advantages(rewards, group_size=4, normalize_std=False)

    assert active.tolist() == [False, True, True, False]
    assert stats["active_groups"] == 2 and stats["zero_var_groups"] == 2
    # Zero-variance groups must produce exact zeros (no NaN / inf)
    assert torch.all(adv_grpo[:4] == 0.0) and torch.all(adv_grpo[12:] == 0.0)
    assert torch.all(adv_dr[:4] == 0.0) and torch.all(adv_dr[12:] == 0.0)
    # Difficulty bias demonstration: standard GRPO gives the lone winner in 1/4 a larger magnitude than 2/4
    assert adv_grpo[4].item() > adv_grpo[8].item()
    # Dr. GRPO removes std division: exact centered reward r - mean
    assert abs(adv_dr[4].item() - 0.75) < 1e-6
    assert abs(adv_dr[8].item() - 0.50) < 1e-6


def test_dynamic_sampling_filter_drops_zero_var_groups():
    rewards = torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    keep_mask, active_frac = grpo_core.filter_zero_variance_groups(rewards, group_size=2)
    assert keep_mask.tolist() == [False, False, True, True, False, False]
    assert abs(active_frac - 1 / 3) < 1e-6


def test_schulman_k3_kl_non_negative_and_exact_zero():
    torch.manual_seed(1)
    p = torch.randn(4, 10)
    q = torch.randn(4, 10)
    kl_same = grpo_core.schulman_k3_kl(p, p)
    assert torch.allclose(kl_same, torch.zeros_like(kl_same), atol=1e-6)
    kl_diff = grpo_core.schulman_k3_kl(p, q)
    assert torch.all(kl_diff >= -1e-7)
    # Second-order check for tiny perturbation: exp(d) - d - 1 ≈ 0.5 * d^2
    delta = 1e-2
    kl_small = grpo_core.schulman_k3_kl(torch.zeros(1), torch.tensor([delta]))
    assert abs(kl_small.item() - 0.5 * delta * delta) < 1e-5


def test_completion_mask_handles_eos_and_truncated_filtering():
    eos = 2
    comp = torch.tensor([
        [5, 6, 2, 2, 9],  # ends at idx 2 -> keep 0,1,2
        [5, 6, 7, 8, 9],  # truncated (no EOS)
    ])
    m_keep = grpo_core.build_completion_mask(comp, eos_token_id=eos, mask_truncated=False)
    assert m_keep[0].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert m_keep[1].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0]

    m_drop = grpo_core.build_completion_mask(comp, eos_token_id=eos, mask_truncated=True)
    assert m_drop[0].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert m_drop[1].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]


def test_rlvr_loss_on_policy_clip_noop_and_clip_higher_behavior():
    mask = torch.ones(2, 4)
    adv = torch.tensor([1.0, -1.0])
    old_lp = torch.full((2, 4), -1.0)
    ref_lp = old_lp.clone()

    # 1. On-policy step (num_iterations=1 -> policy == old): ratio == 1.0, clip_fraction == 0.0
    pol_same = old_lp.clone().requires_grad_(True)
    out_same = grpo_core.compute_rlvr_loss(
        pol_same, old_lp, adv, mask, ref_logps=ref_lp, loss_type="grpo", epsilon_low=0.2, beta=0.04,
    )
    assert abs(out_same.mean_ratio.item() - 1.0) < 1e-6
    assert out_same.clip_fraction.item() == 0.0
    assert out_same.kl_mean.item() == 0.0
    out_same.loss.backward()
    assert torch.isfinite(pol_same.grad).all() and pol_same.grad.abs().sum() > 0

    # 2. Off-policy step (ratio = 1.25 on positive advantage):
    #    Symmetric eps=0.2 clips it; DAPO Clip-Higher (0.2, 0.28) does NOT clip it!
    import math
    pol_up = torch.tensor([[math.log(1.25)] * 4, [0.0] * 4]) + old_lp
    out_sym = grpo_core.compute_rlvr_loss(
        pol_up, old_lp, adv, mask, loss_type="dapo", epsilon_low=0.2, epsilon_high=0.2, beta=0.0,
    )
    out_hi = grpo_core.compute_rlvr_loss(
        pol_up, old_lp, adv, mask, loss_type="dapo", epsilon_low=0.2, epsilon_high=0.28, beta=0.0,
    )
    assert abs(out_sym.clip_fraction.item() - 0.5) < 1e-6
    assert out_hi.clip_fraction.item() == 0.0


def test_loss_normalization_modes_grpo_vs_dr_grpo_vs_dapo():
    # Sequence 0 has 2 tokens (adv +1), Sequence 1 has 6 tokens (adv -1)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.float32)
    adv = torch.tensor([1.0, -1.0])
    lp = torch.zeros(2, 6, requires_grad=True)
    old = torch.zeros(2, 6)

    # Under GRPO (per-sequence mean): (-1 + +1) / 2 = 0.0
    out_grpo = grpo_core.compute_rlvr_loss(lp, old, adv, mask, loss_type="grpo", beta=0.0)
    assert abs(out_grpo.loss.item() - 0.0) < 1e-6

    # Under DAPO (token-level batch mean): (-2 + 6) / 8 = +0.5
    out_dapo = grpo_core.compute_rlvr_loss(lp, old, adv, mask, loss_type="dapo", beta=0.0)
    assert abs(out_dapo.loss.item() - 0.5) < 1e-6

    # Under Dr. GRPO (fixed L_max=6): (-2 + 6) / (2 * 6) = +1/3
    out_dr = grpo_core.compute_rlvr_loss(lp, old, adv, mask, loss_type="dr_grpo", beta=0.0, max_completion_length=6)
    assert abs(out_dr.loss.item() - (4.0 / 12.0)) < 1e-6
