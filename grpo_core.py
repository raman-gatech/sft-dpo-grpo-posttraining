"""From-scratch PyTorch RLVR core: GRPO, Dr. GRPO, and DAPO loss, clipping, KL, and dynamic sampling.

Self-contained reference implementation with zero TRL dependency, built to:
1. Make every algorithmic nuance explicit and unit-testable (group advantage normalization,
   Schulman k3 KL estimation, asymmetric Clip-Higher, padding/EOS masking, and dynamic sampling).
2. Demonstrate exact numerical equivalence against TRL's GRPO/Dr.GRPO/DAPO objectives on controlled
   synthetic batches and expose failure modes (e.g., clip_fraction == 0 when num_iterations == 1).

References:
- DeepSeekMath / GRPO (Shao et al., 2024)
- Dr. GRPO: Understanding R1-Zero-Like Training (Liu et al., 2025)
- DAPO: An Open-Source LLM Reinforcement Learning System at Scale (Yu et al., 2025)
"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class RLVRLossOutput:
    """Structured loss and diagnostic telemetry for one RLVR policy update."""
    loss: torch.Tensor
    pg_loss: torch.Tensor
    kl_mean: torch.Tensor
    clip_fraction: torch.Tensor
    approx_kl_old: torch.Tensor
    mean_ratio: torch.Tensor
    active_tokens: int


def gather_per_token_logps(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Compute per-token log-probabilities log p(target_ids | context) without materializing float64.

    Args:
        logits: [B, T, V] raw next-token logits aligned with target_ids.
        target_ids: [B, T] integer token indices.

    Returns:
        [B, T] float32 per-token log-probabilities.
    """
    logits_f32 = logits.float()
    log_z = torch.logsumexp(logits_f32, dim=-1)
    selected = torch.gather(logits_f32, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return selected - log_z


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    *,
    normalize_std: bool = True,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Compute group-relative advantages for flat rollout rewards of length (num_groups * group_size).

    - Standard GRPO (normalize_std=True): A_i = (r_i - mean_g) / (std_g + eps)
    - Dr. GRPO (normalize_std=False):     A_i = r_i - mean_g (removes difficulty bias on 1/G, (G-1)/G groups)

    Zero-variance groups (max_g - min_g <= 1e-8) receive exact 0.0 advantage so they never inject
    numerical noise.
    """
    if rewards.ndim != 1:
        raise ValueError(f"Expected 1D rewards tensor, got shape {tuple(rewards.shape)}")
    if group_size <= 0 or rewards.numel() % group_size != 0:
        raise ValueError(f"rewards length ({rewards.numel()}) must be divisible by group_size ({group_size})")

    r = rewards.float().view(-1, group_size)
    mean = r.mean(dim=-1, keepdim=True)
    spread = r.max(dim=-1, keepdim=True).values - r.min(dim=-1, keepdim=True).values
    active_group = (spread > 1e-8).squeeze(-1)  # [num_groups]

    centered = r - mean
    if normalize_std:
        # Population std (unbiased=False) matches GRPO/TRL convention when G is small
        std = r.std(dim=-1, unbiased=False, keepdim=True)
        adv = torch.where(spread > 1e-8, centered / (std + eps), torch.zeros_like(centered))
    else:
        adv = torch.where(spread > 1e-8, centered, torch.zeros_like(centered))

    n_groups = r.shape[0]
    n_active = int(active_group.sum().item())
    stats = {
        "num_groups": n_groups,
        "active_groups": n_active,
        "zero_var_groups": n_groups - n_active,
        "active_group_fraction": n_active / max(n_groups, 1),
        "mean_reward": float(r.mean().item()),
    }
    return adv.view(-1), active_group, stats


def filter_zero_variance_groups(rewards: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, float]:
    """DAPO Dynamic Sampling mask: returns per-completion keep mask dropping all sigma_r == 0 groups."""
    _, active_group, stats = compute_group_advantages(rewards, group_size, normalize_std=False)
    row_mask = active_group.repeat_interleave(group_size)
    return row_mask, stats["active_group_fraction"]


def schulman_k3_kl(
    policy_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    clamp_val: float = 20.0,
) -> torch.Tensor:
    """Non-negative unbiased Schulman k3 KL divergence estimator:

        D_KL(pi_theta || pi_ref) ≈ exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1 >= 0
    """
    log_ratio = (ref_logps - policy_logps).clamp(min=-clamp_val, max=clamp_val)
    return torch.exp(log_ratio) - log_ratio - 1.0


def build_completion_mask(
    completion_ids: torch.Tensor,
    eos_token_id: int,
    *,
    pad_token_id: Optional[int] = None,
    mask_truncated: bool = False,
) -> torch.Tensor:
    """Build [B, T] float mask (1.0 on generated tokens up to and including first EOS, 0.0 after).

    If mask_truncated=True (DAPO overlong completion filtering), sequences that never emit EOS
    receive an all-zero mask so clipped incomplete rollouts do not corrupt policy gradients.
    """
    is_eos = completion_ids == eos_token_id
    eos_cumsum = torch.cumsum(is_eos.int(), dim=1)
    # Include the first EOS token itself, mask everything strictly after it
    mask = (eos_cumsum == 0) | (is_eos & (eos_cumsum == 1))
    if pad_token_id is not None and pad_token_id != eos_token_id:
        mask = mask & (completion_ids != pad_token_id)
    if mask_truncated:
        has_eos = is_eos.any(dim=1, keepdim=True)
        mask = mask & has_eos
    return mask.float()


def compute_rlvr_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    ref_logps: Optional[torch.Tensor] = None,
    *,
    loss_type: str = "grpo",
    epsilon_low: float = 0.2,
    epsilon_high: Optional[float] = None,
    beta: float = 0.04,
    max_completion_length: Optional[int] = None,
) -> RLVRLossOutput:
    """Compute clipped RLVR policy-gradient + KL loss for GRPO, Dr. GRPO, or DAPO.

    Args:
        policy_logps: [B, T] log pi_theta(a_t | s_t) (requires_grad=True during training).
        old_logps:    [B, T] detached log pi_old(a_t | s_t) from rollout generation.
        advantages:   [B] group-relative scalar advantages per completion.
        completion_mask: [B, T] binary mask (1.0 for active completion tokens, 0.0 for pad/post-EOS).
        ref_logps:    Optional [B, T] detached log pi_ref(a_t | s_t); required when beta > 0.
        loss_type:    "grpo" (sequence mean), "dr_grpo" (fixed length denominator), or "dapo" (batch token mean).
        epsilon_low:  Lower PPO clip bound (default 0.2).
        epsilon_high: Upper PPO clip bound (defaults to epsilon_low; e.g., 0.28 for DAPO Clip-Higher).
        beta:         KL penalty coefficient (0.0 disables KL regularization).
        max_completion_length: Fixed normalizer L_max for Dr. GRPO (defaults to T).
    """
    if loss_type not in ("grpo", "dr_grpo", "dapo"):
        raise ValueError(f"Unsupported loss_type={loss_type!r}; expected 'grpo', 'dr_grpo', or 'dapo'")
    if beta > 0.0 and ref_logps is None:
        raise ValueError("ref_logps must be provided when beta > 0")

    eps_hi = epsilon_low if epsilon_high is None else epsilon_high
    mask = completion_mask.float()
    adv = advantages.float().unsqueeze(-1)  # [B, 1]

    log_ratio = (policy_logps - old_logps.detach()).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - epsilon_low, 1.0 + eps_hi)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    per_token_pg = -torch.minimum(surr1, surr2)

    if beta > 0.0:
        per_token_kl = schulman_k3_kl(policy_logps, ref_logps.detach())
    else:
        per_token_kl = torch.zeros_like(policy_logps)

    per_token_loss = per_token_pg + beta * per_token_kl

    active_tokens = mask.sum().clamp(min=1.0)
    if loss_type == "grpo":
        # Sequence-level average first, then mean across batch (DeepSeekMath Eq. 3)
        seq_lens = mask.sum(dim=-1).clamp(min=1.0)
        seq_losses = (per_token_loss * mask).sum(dim=-1) / seq_lens
        loss = seq_losses.mean()
        pg_loss = ((per_token_pg * mask).sum(dim=-1) / seq_lens).mean()
    elif loss_type == "dr_grpo":
        # Fixed max_completion_length denominator eliminates response-length bias (Liu et al., 2025)
        norm_len = float(max_completion_length or policy_logps.shape[1])
        loss = (per_token_loss * mask).sum(dim=-1).mean() / norm_len
        pg_loss = (per_token_pg * mask).sum(dim=-1).mean() / norm_len
    else:  # dapo
        # Token-level batch normalization weights every completion token equally (Yu et al., 2025)
        loss = (per_token_loss * mask).sum() / active_tokens
        pg_loss = (per_token_pg * mask).sum() / active_tokens

    with torch.no_grad():
        is_clipped = ((adv > 0) & (ratio > 1.0 + eps_hi)) | ((adv < 0) & (ratio < 1.0 - epsilon_low))
        clip_fraction = (is_clipped.float() * mask).sum() / active_tokens
        kl_mean = (per_token_kl * mask).sum() / active_tokens
        approx_kl_old = (0.5 * (log_ratio ** 2) * mask).sum() / active_tokens
        mean_ratio = (ratio * mask).sum() / active_tokens

    return RLVRLossOutput(
        loss=loss,
        pg_loss=pg_loss.detach(),
        kl_mean=kl_mean,
        clip_fraction=clip_fraction,
        approx_kl_old=approx_kl_old,
        mean_ratio=mean_ratio,
        active_tokens=int(mask.sum().item()),
    )


@torch.no_grad()
def compute_ref_logps_via_adapter_toggle(
    peft_model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_len: int,
) -> torch.Tensor:
    """Recover frozen pi_ref log-probabilities with zero duplicate VRAM by toggling off Stage-2 LoRA."""
    with peft_model.disable_adapter():
        outputs = peft_model(input_ids=input_ids, attention_mask=attention_mask)
        # Shift by 1: logits at position t predict token at position t + 1
        logits = outputs.logits[:, -(completion_len + 1):-1, :]
        targets = input_ids[:, -completion_len:]
        return gather_per_token_logps(logits, targets)
