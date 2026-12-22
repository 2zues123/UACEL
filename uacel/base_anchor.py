"""Base multi-view encoders, shared linear classifier, and classifier-anchor constraint (Section 3.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class BaseModelOutput:
    """Outputs of the base view encoders and shared linear classifier."""

    view_embeddings: Tensor
    fused_embedding: Tensor
    fused_logits: Tensor
    view_logits: Tensor


def masked_bce_with_logits(logits: Tensor, labels: Tensor, observed_mask: Tensor) -> Tensor:
    """Compute observed-label binary cross-entropy L_obs(Z)."""
    mask = observed_mask.bool()
    if not mask.any():
        return logits.sum() * 0.0
    safe_labels = torch.where(mask, labels.float(), torch.zeros_like(labels, dtype=torch.float32))
    losses = F.binary_cross_entropy_with_logits(logits.float(), safe_labels, reduction="none")
    return torch.where(mask, losses, torch.zeros_like(losses)).sum() / mask.sum().clamp_min(1)


def _make_view_encoder(input_dim: int, embed_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, embed_dim),
    )


class BaseViewModel(nn.Module):
    """View-specific encoders {f_v} paired with a shared linear classifier f_B (Eq. 1)."""

    def __init__(
        self,
        input_dims: Sequence[int],
        num_labels: int,
        embed_dim: int = 512,
        hidden_dim: int = 2048,
    ) -> None:
        super().__init__()
        if not input_dims or any(dim <= 0 for dim in input_dims):
            raise ValueError("All view input dimensions must be positive.")
        if min(num_labels, embed_dim, hidden_dim) <= 0:
            raise ValueError("Model dimensions must be positive.")

        self.input_dims = tuple(int(dim) for dim in input_dims)
        self.num_views = len(self.input_dims)
        self.num_labels = int(num_labels)
        self.embed_dim = int(embed_dim)
        self.encoders = nn.ModuleList(
            _make_view_encoder(dim, embed_dim, hidden_dim) for dim in self.input_dims
        )
        self.classifier = nn.Linear(embed_dim, num_labels)

    def forward(self, features: Sequence[Tensor], view_mask: Tensor) -> BaseModelOutput:
        if len(features) != self.num_views:
            raise ValueError(f"Expected {self.num_views} views, got {len(features)}.")
        observed = view_mask.bool()
        if observed.ndim != 2 or observed.shape[1] != self.num_views:
            raise ValueError("view_mask must have shape [batch, num_views].")
        if not observed.any(dim=1).all():
            raise ValueError("Every sample must have at least one available view.")

        batch_size = observed.shape[0]
        encoded_views: list[Tensor] = []
        for v, (x_v, encoder) in enumerate(zip(features, self.encoders)):
            h_v = x_v.new_zeros((batch_size, self.embed_dim))
            idx = torch.nonzero(observed[:, v], as_tuple=False).flatten()
            if idx.numel() > 0:
                h_obs = encoder(x_v.index_select(0, idx))
                h_v = h_v.index_copy(0, idx, h_obs.to(dtype=h_v.dtype))
            encoded_views.append(h_v)

        view_embeddings = torch.stack(encoded_views, dim=1)
        weights = observed.unsqueeze(-1).to(dtype=view_embeddings.dtype)
        fused_embedding = (view_embeddings * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        fused_logits = self.classifier(fused_embedding)
        view_logits = self.classifier(view_embeddings) * weights
        return BaseModelOutput(
            view_embeddings=view_embeddings,
            fused_embedding=fused_embedding,
            fused_logits=fused_logits,
            view_logits=view_logits,
        )


@torch.no_grad()
def rowspace_basis(weight: Tensor, rtol: float = 1e-6) -> Tensor:
    """Compute an orthonormal basis R for the row space of a weight matrix via SVD."""
    if weight.ndim != 2 or not torch.isfinite(weight).all():
        raise ValueError("Weight matrix must be 2D and finite.")
    matrix = weight.detach().to(device="cpu", dtype=torch.float64)
    _, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    tol = max(matrix.shape) * torch.finfo(matrix.dtype).eps * float(singular[0])
    threshold = max(tol, float(singular[0]) * rtol)
    rank = int((singular > threshold).sum().item())
    if rank == 0:
        raise ValueError("Weight matrix has zero numerical rank.")
    return vh[:rank].T.contiguous().to(device=weight.device, dtype=torch.float32)


def anchor_compatibility_scores(fused_embedding: Tensor, classifier_weight: Tensor) -> tuple[Tensor, Tensor]:
    """Compute row-space projected cosine compatibility s_ic with detached anchors (Eq. 2)."""
    w_detached = classifier_weight.detach().float()
    basis = rowspace_basis(w_detached)
    h = fused_embedding.float()
    h_proj = (h @ basis) @ basis.T
    h_unit = F.normalize(h_proj, dim=-1, eps=1e-8)
    anchors = F.normalize(w_detached, dim=-1, eps=1e-8)
    valid_anchors = w_detached.norm(dim=-1) > 1e-8
    return h_unit @ anchors.T, valid_anchors


def anchor_ranking_loss(
    scores: Tensor,
    labels: Tensor,
    observed_mask: Tensor,
    *,
    valid_anchors: Tensor | None = None,
    tau: float = 0.1,
    margin: float = 0.0,
) -> Tensor:
    """Margin ranking loss aligning fused features with observed positive category anchors (Eq. 3)."""
    if tau <= 0:
        raise ValueError("Temperature tau must be positive.")
    known = observed_mask.bool()
    if valid_anchors is not None:
        known = known & valid_anchors.unsqueeze(0)
    positive = known & (labels > 0.5)
    negative = known & (labels <= 0.5)
    valid_rows = positive.any(dim=1) & negative.any(dim=1)
    if not valid_rows.any():
        return scores.sum() * 0.0

    # diff[i, p, n] = (s_{in} - s_{ip} + delta_a) / tau
    diff = (scores.unsqueeze(1) - scores.unsqueeze(2) + margin) / tau
    diff = diff.masked_fill(~negative.unsqueeze(1), -torch.inf)
    zeros = scores.new_zeros((*scores.shape, 1))
    per_pos = torch.logsumexp(torch.cat([zeros, diff], dim=-1), dim=-1)
    per_sample = (per_pos * positive).sum(dim=1) / positive.sum(dim=1).clamp_min(1)
    return (per_sample * valid_rows).sum() / valid_rows.sum().clamp_min(1)


def base_loss(
    output: BaseModelOutput,
    labels: Tensor,
    view_mask: Tensor,
    label_mask: Tensor,
    classifier_weight: Tensor,
    *,
    lambda_view: float = 1.0,
    lambda_anchor: float = 0.05,
    tau: float = 0.1,
    margin: float = 0.0,
) -> dict[str, Tensor]:
    """Compute base objective L_B = L_obs(Z^B) + lambda_v L_view + lambda_a L_anchor (Eq. 4)."""
    fused_bce = masked_bce_with_logits(output.fused_logits, labels, label_mask)
    view_obs_mask = view_mask.bool().unsqueeze(-1) & label_mask.bool().unsqueeze(1)
    expanded_labels = labels.unsqueeze(1).expand_as(output.view_logits)
    view_bce = masked_bce_with_logits(output.view_logits, expanded_labels, view_obs_mask)

    if lambda_anchor > 0.0:
        scores, valid_anchors = anchor_compatibility_scores(output.fused_embedding, classifier_weight)
        anchor = anchor_ranking_loss(scores, labels, label_mask, valid_anchors=valid_anchors, tau=tau, margin=margin)
    else:
        anchor = fused_bce.new_zeros(())

    total = fused_bce + lambda_view * view_bce + lambda_anchor * anchor
    return {"total": total, "fused_bce": fused_bce, "view_bce": view_bce, "anchor": anchor}
