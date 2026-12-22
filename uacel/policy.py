"""Utility-aware sample-label policy network and soft execution (Section 3.4, Eqs. 13-16)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from uacel.base_anchor import masked_bce_with_logits
from uacel.utility import UtilitySupervision, candidate_logits


@dataclass
class PolicyOutput:
    """Outputs of the utility-aware policy network pi."""

    action_logits: Tensor         # [N, C, 1 + 2V]
    action_probs: Tensor          # [N, C, 1 + 2V]
    refined_logits: Tensor        # [N, C] soft-executed Z_hat
    action_valid: Tensor          # [N, C, 1 + 2V]
    endpoints: Tensor             # [N, C, 1 + 2V]
    keep_prob: Tensor             # [N, C]
    update_prob: Tensor           # [N, C]


class UtilityPolicy(nn.Module):
    """Cross-view sample-label policy predicting action probabilities and soft-executed logits (Eq. 13)."""

    def __init__(
        self,
        num_views: int,
        num_labels: int,
        *,
        hidden_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 1,
        chunk_size: int = 2048,
    ) -> None:
        super().__init__()
        if min(num_views, num_labels, hidden_dim, num_heads, num_layers, chunk_size) <= 0:
            raise ValueError("Policy dimensions must be positive.")
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")

        self.num_views = int(num_views)
        self.num_labels = int(num_labels)
        self.hidden_dim = int(hidden_dim)
        self.chunk_size = int(chunk_size)

        # 4D relative geometry: [e_ivc, z_ic^F, e_ivc - z_ic^F, |e_ivc - z_ic^F|].
        self.geometry_proj = nn.Linear(4, hidden_dim)
        self.view_embedding = nn.Parameter(torch.empty(num_views, hidden_dim))
        self.label_embedding = nn.Parameter(torch.empty(num_labels, hidden_dim))
        nn.init.normal_(self.view_embedding, std=0.02)
        nn.init.normal_(self.label_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=4 * hidden_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

        # Zero-initialized action head so raise/lower probabilities are symmetric at initialization,
        # ensuring exact identity Z_hat = Z^F at epoch 0.
        self.action_head = nn.Linear(hidden_dim, 2)
        nn.init.zeros_(self.action_head.weight)
        nn.init.zeros_(self.action_head.bias)
        self.keep_bias = nn.Parameter(torch.zeros(num_labels))

    def forward(
        self,
        view_logits: Tensor,
        view_mask: Tensor,
        fused_logits: Tensor,
        *,
        gamma: float = 0.3,
    ) -> PolicyOutput:
        n_samples, n_views, n_labels = view_logits.shape
        if (n_views, n_labels) != (self.num_views, self.num_labels):
            raise ValueError("Input dimensions do not match policy configuration.")

        endpoints, legal = candidate_logits(view_logits, view_mask, fused_logits, gamma=gamma)
        observed = view_mask.bool()

        e_view = view_logits.permute(0, 2, 1)  # [N, C, V]
        z_base = fused_logits.unsqueeze(-1).expand_as(e_view)
        safe_e = torch.where(observed.unsqueeze(1), e_view, z_base)
        diff = safe_e - z_base
        geom = torch.stack([safe_e, z_base, diff, diff.abs()], dim=-1)  # [N, C, V, 4]

        tokens = (
            self.geometry_proj(geom)
            + self.view_embedding.view(1, 1, n_views, self.hidden_dim)
            + self.label_embedding.view(1, n_labels, 1, self.hidden_dim)
        )
        tokens = tokens.reshape(n_samples * n_labels, n_views, self.hidden_dim)
        pad_mask = (~observed).unsqueeze(1).expand(n_samples, n_labels, n_views).reshape(n_samples * n_labels, n_views)

        encoded_chunks = [
            self.encoder(tokens[s : s + self.chunk_size], src_key_padding_mask=pad_mask[s : s + self.chunk_size])
            for s in range(0, tokens.shape[0], self.chunk_size)
        ]
        encoded = torch.cat(encoded_chunks, dim=0)
        pair_scores = self.action_head(encoded).reshape(n_samples, n_labels, n_views, 2)

        keep_scores = self.keep_bias.view(1, n_labels, 1).expand(n_samples, -1, -1)
        action_logits = torch.cat([keep_scores, pair_scores[..., 0], pair_scores[..., 1]], dim=-1)
        action_valid = legal.unsqueeze(1).expand_as(action_logits)
        action_logits = action_logits.masked_fill(~action_valid, -torch.inf)
        action_probs = torch.softmax(action_logits, dim=-1)

        # Differentiable soft execution (Eq. 13): z_hat_ic = sum_a q_ic(a) zeta_ic(a).
        refined_logits = (action_probs * endpoints).sum(dim=-1)
        keep_prob = action_probs[..., 0]
        return PolicyOutput(
            action_logits=action_logits,
            action_probs=action_probs,
            refined_logits=refined_logits,
            action_valid=action_valid,
            endpoints=endpoints,
            keep_prob=keep_prob,
            update_prob=1.0 - keep_prob,
        )


def set_nll_loss(action_logits: Tensor, allowed_mask: Tensor, observed_mask: Tensor) -> Tensor:
    """Set negative log-likelihood L_set over Omega (Eq. 14)."""
    observed = observed_mask.bool()
    allowed = allowed_mask.bool()
    supervised = observed & allowed.any(dim=-1)
    if not supervised.any():
        return action_logits.sum() * 0.0
    log_probs = F.log_softmax(action_logits, dim=-1)
    masked_log_probs = log_probs.masked_fill(~allowed, -torch.inf)
    per_entry = -torch.logsumexp(masked_log_probs, dim=-1)
    return per_entry[supervised].mean()


def normalized_regret_loss(
    action_logits: Tensor,
    utilities: Tensor,
    action_valid: Tensor,
    observed_mask: Tensor,
    selected_mask: Tensor,
    *,
    regret_scale: float = 1.0,
) -> Tensor:
    """Normalized regret loss L_regret over shift actions Q_i^+ on active set S (Eq. 15)."""
    scope = observed_mask.bool() & selected_mask.bool()
    shift_valid = action_valid[..., 1:].bool()
    scope = scope & shift_valid.any(dim=-1)
    if not scope.any():
        return action_logits.sum() * 0.0

    shift_logits = action_logits[scope][:, 1:]
    shift_utils = utilities[scope][:, 1:]
    valid = shift_valid[scope]

    # Renormalize q_ic(a) over shift actions Q_i^+ into q_bar_ic(a).
    q_bar = torch.softmax(shift_logits.masked_fill(~valid, -torch.inf), dim=-1)
    u_star = shift_utils.masked_fill(~valid, -torch.inf).max(dim=-1, keepdim=True).values
    regret = (u_star - shift_utils).masked_fill(~valid, 0.0)
    expected_regret = (q_bar * regret).sum(dim=-1)
    return (expected_regret / max(float(regret_scale), 1e-12)).mean()


def policy_loss(
    output: PolicyOutput,
    labels: Tensor,
    observed_mask: Tensor,
    supervision: UtilitySupervision,
) -> dict[str, Tensor]:
    """Total policy objective L_R = L_obs(Z_hat) + L_set + L_regret (Eq. 16)."""
    obs_bce = masked_bce_with_logits(output.refined_logits, labels, observed_mask)
    l_set = set_nll_loss(output.action_logits, supervision.allowed_mask, observed_mask)
    l_regret = normalized_regret_loss(
        output.action_logits,
        supervision.utilities,
        output.action_valid,
        observed_mask,
        supervision.selected_mask,
        regret_scale=supervision.regret_scale,
    )
    total = obs_bce + l_set + l_regret
    return {"total": total, "obs_bce": obs_bce, "set_loss": l_set, "regret_loss": l_regret}
