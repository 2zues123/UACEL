"""Local marginal utility and allowed action set construction (Section 3.4, Eqs. 11-12)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from uacel.metrics import local_primary_deltas


@dataclass
class UtilitySupervision:
    """Supervision tensors derived from observed out-of-fold predictions."""

    utilities: Tensor       # [N, C, 1 + 2V]
    action_valid: Tensor    # [N, C, 1 + 2V]
    selected_mask: Tensor   # [N, C] active set S
    allowed_mask: Tensor    # [N, C, 1 + 2V] allowed sets B_ic
    regret_scale: float     # s_R normalizing uniform regret on S


def candidate_logits(
    view_logits: Tensor,
    view_mask: Tensor,
    fused_logits: Tensor,
    *,
    gamma: float,
) -> tuple[Tensor, Tensor]:
    """Build bounded candidate logits zeta_ic(a) for keep, raise(v), lower(v).

    Action order: [keep (0), raise(0..V-1), lower(0..V-1)].

    Returns
    -------
    endpoints : Tensor of shape [N, C, 1 + 2V]
    legal     : Tensor of shape [N, 1 + 2V], bool
    """
    if view_logits.ndim != 3 or fused_logits.shape != (view_logits.shape[0], view_logits.shape[2]):
        raise ValueError("Incompatible view_logits and fused_logits shapes.")
    if view_mask.shape != view_logits.shape[:2]:
        raise ValueError("view_mask shape mismatch.")
    if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("Step factor gamma must lie in [0, 1].")

    observed = view_mask.bool()
    if not observed.any(dim=1).all():
        raise ValueError("Every sample must have at least one observed view.")

    # e_ivc arranged as [N, C, V]
    e_view = view_logits.permute(0, 2, 1)
    z_base = fused_logits.unsqueeze(-1)
    safe_e = torch.where(observed.unsqueeze(1), e_view, z_base)
    step = float(gamma) * (safe_e - z_base).abs()

    endpoints = torch.cat([z_base, z_base + step, z_base - step], dim=-1)
    legal = torch.cat([torch.ones_like(observed[:, :1]), observed, observed], dim=-1)
    return endpoints, legal


@torch.no_grad()
def compute_local_utility(
    endpoints: Tensor,
    fused_logits: Tensor,
    labels: Tensor,
    observed_mask: Tensor,
    legal_mask: Tensor,
) -> Tensor:
    """Compute exact local marginal utility U_hat_ic(a) over M_Omega (Eq. 11).

    Returns utilities of shape [N, C, 1 + 2V].
    """
    cand_np = endpoints.detach().cpu().double().permute(0, 2, 1).numpy()  # [N, A, C]
    base_np = fused_logits.detach().cpu().double().numpy()               # [N, C]
    labels_np = labels.detach().cpu().double().numpy()
    obs_np = observed_mask.detach().cpu().bool().numpy()
    legal_np = legal_mask.detach().cpu().bool().numpy()

    cand_prob = 1.0 / (1.0 + np.exp(-np.clip(cand_np, -60.0, 60.0)))
    base_prob = 1.0 / (1.0 + np.exp(-np.clip(base_np, -60.0, 60.0)))

    ap_d, rl_d, auc_d = local_primary_deltas(cand_prob, base_prob, labels_np, obs_np, legal_np)
    utility_np = (ap_d + rl_d + auc_d) / 3.0
    utility_np = np.nan_to_num(utility_np, nan=0.0).astype(np.float32)
    return torch.from_numpy(utility_np).transpose(1, 2).contiguous()


@torch.no_grad()
def build_allowed_action_sets(
    utilities: Tensor,
    legal_mask: Tensor,
    observed_mask: Tensor,
    *,
    budget_rate: float = 0.2,
    epsilon: float = 1e-12,
    tie_margin: float = 0.05,
) -> tuple[Tensor, Tensor, float]:
    """Select active set S within budget and build allowed action sets B_ic (Eq. 12).

    Returns
    -------
    selected_mask : BoolTensor [N, C] representing active set S
    allowed_mask  : BoolTensor [N, C, 1 + 2V] representing B_ic
    regret_scale  : float s_R (mean uniform regret over S)
    """
    if utilities.ndim != 3 or observed_mask.shape != utilities.shape[:2]:
        raise ValueError("Invalid utilities or observed_mask shape.")
    if not 0.0 <= budget_rate <= 1.0:
        raise ValueError("budget_rate must lie in [0, 1].")

    observed = observed_mask.bool()
    action_valid = legal_mask.bool().unsqueeze(1).expand_as(utilities)

    shift_valid = action_valid[..., 1:]
    shift_utils = torch.where(shift_valid, utilities[..., 1:], torch.full_like(utilities[..., 1:], -torch.inf))
    peak_gain, _ = shift_utils.max(dim=-1)  # U^*_{ic}

    # Select top budget_rate fraction of observed entries with U^*_{ic} > epsilon.
    eligible = observed & (peak_gain > epsilon)
    capacity = int(budget_rate * int(observed.sum().item()))
    selected = torch.zeros_like(observed)
    flat_pos = torch.nonzero(eligible.reshape(-1), as_tuple=False).flatten()
    if capacity > 0 and flat_pos.numel() > 0:
        order = torch.argsort(peak_gain.reshape(-1)[flat_pos], descending=True, stable=True)
        selected.reshape(-1)[flat_pos[order[:capacity]]] = True

    # Build B_ic (Eq. 12): qualifying shifts within relative tolerance eta on S; {0} on Omega \ S.
    allowed = torch.zeros_like(action_valid)
    allowed[..., 0] = observed & ~selected
    qualifying = (
        shift_valid
        & selected.unsqueeze(-1)
        & (utilities[..., 1:] > epsilon)
        & ((peak_gain.unsqueeze(-1) - utilities[..., 1:]) <= tie_margin * peak_gain.unsqueeze(-1).clamp_min(epsilon))
    )
    allowed[..., 1:] = qualifying

    # Compute mean uniform regret s_R on active set S (Eq. 15).
    regret_scale = 1.0
    if selected.any():
        u_s = utilities[selected][:, 1:]
        v_s = action_valid[selected][:, 1:]
        best_s = u_s.masked_fill(~v_s, -torch.inf).max(dim=-1).values
        uniform_regret = ((best_s.unsqueeze(-1) - u_s).masked_fill(~v_s, 0.0).double().sum(dim=-1) / v_s.sum(dim=-1).clamp_min(1)).mean().item()
        if math.isfinite(uniform_regret) and uniform_regret > 0.0:
            regret_scale = float(uniform_regret)

    return selected, allowed, regret_scale


@torch.no_grad()
def build_utility_supervision(
    view_logits: Tensor,
    view_mask: Tensor,
    fused_logits: Tensor,
    labels: Tensor,
    observed_mask: Tensor,
    *,
    gamma: float = 0.3,
    budget_rate: float = 0.2,
    epsilon: float = 1e-12,
    tie_margin: float = 0.05,
) -> UtilitySupervision:
    """Build complete local utility supervision tensors for training policy pi."""
    endpoints, legal = candidate_logits(view_logits, view_mask, fused_logits, gamma=gamma)
    utilities = compute_local_utility(endpoints, fused_logits, labels, observed_mask, legal)
    selected, allowed, regret_scale = build_allowed_action_sets(
        utilities,
        legal,
        observed_mask,
        budget_rate=budget_rate,
        epsilon=epsilon,
        tie_margin=tie_margin,
    )
    action_valid = legal.bool().unsqueeze(1).expand_as(utilities).clone()
    return UtilitySupervision(
        utilities=utilities,
        action_valid=action_valid,
        selected_mask=selected,
        allowed_mask=allowed,
        regret_scale=regret_scale,
    )
