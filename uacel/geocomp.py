"""Geometry-Guided Complementary Learning (GeoComp, Section 3.3, Eqs. 9-10)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from uacel.base_anchor import rowspace_basis


@dataclass
class GeoCompOutput:
    """Outputs of the GeoComp module."""

    fused_logits: Tensor
    geo_coordinates: Tensor
    cond_logits: Tensor
    cond_view_mask: Tensor
    kl_loss: Tensor


def decompose_readout_subspaces(features: Tensor, basis: Tensor) -> tuple[Tensor, Tensor]:
    """Decompose features into row-space h^|| = P h and null-space h^perp = (I - P) h (Eq. 9)."""
    row_component = (features @ basis) @ basis.T
    null_component = features - row_component
    return row_component, null_component


class GeoCompModule(nn.Module):
    """Row/null-space decomposition and residual complementary injection into R_ad (Eqs. 9-10)."""

    def __init__(
        self,
        adapted_weight: Tensor,
        adapted_bias: Tensor,
        num_views: int,
        *,
        feature_scale: float = 1.0,
        hidden_dim: int = 32,
        latent_dim: int = 32,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or hidden_dim % num_heads != 0 or latent_dim <= 0 or num_views <= 0:
            raise ValueError("Invalid GeoComp dimensions.")
        if not math.isfinite(feature_scale) or feature_scale <= 0:
            raise ValueError("feature_scale must be finite and positive.")

        basis = rowspace_basis(adapted_weight)
        self.num_views = int(num_views)
        self.num_labels, self.embed_dim = int(adapted_weight.shape[0]), int(adapted_weight.shape[1])
        self.rank = int(basis.shape[1])
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)

        # Frozen readout geometry of f_ad^* (never updated during GeoComp training).
        w_frozen = adapted_weight.detach().float().clone()
        self.register_buffer("row_basis", basis.float())
        self.register_buffer("readable_weight", w_frozen @ basis.float())
        self.register_buffer("feature_scale", torch.tensor(float(feature_scale), dtype=torch.float32))

        # Separate encoders E_|| and E_perp for row-space and null-space components.
        self.row_encoder = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.null_encoder = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.view_embedding = nn.Embedding(self.num_views, hidden_dim)
        self.token_encoder = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Geometric variational bottleneck with fixed N(0, I) prior.
        self.posterior = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )
        self.latent_proj = nn.Linear(latent_dim, hidden_dim)

        # Auxiliary conditional head conditioned on z_ic^ad to target residual discriminative evidence.
        self.label_embedding = nn.Embedding(self.num_labels, hidden_dim)
        self.cond_head = nn.Sequential(
            nn.Linear(latent_dim + 2 * hidden_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Cross-view self-attention and label-queried cross-attention.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=2 * hidden_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.view_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1, enable_nested_tensor=False)
        self.label_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.0, batch_first=True)

        # Zero-initialized residual coordinate decoder in basis R_ad (reproduces Z^ad at epoch 0).
        self.coord_decoder = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.rank),
        )
        nn.init.zeros_(self.coord_decoder[-1].weight)
        nn.init.zeros_(self.coord_decoder[-1].bias)

    def forward(self, adapted_features: Tensor, view_mask: Tensor, ccrl_logits: Tensor) -> GeoCompOutput:
        observed = view_mask.bool()
        if adapted_features.ndim != 3 or adapted_features.shape[1:] != (self.num_views, self.embed_dim):
            raise ValueError("Invalid adapted_features shape.")
        if observed.shape != adapted_features.shape[:2] or not observed.any(dim=1).all():
            raise ValueError("Invalid view_mask or empty observed view set.")
        if ccrl_logits.shape != (adapted_features.shape[0], self.num_labels):
            raise ValueError("ccrl_logits shape mismatch.")

        h = torch.where(
            observed.unsqueeze(-1),
            adapted_features.float(),
            torch.zeros_like(adapted_features, dtype=torch.float32),
        )
        h_scaled = h / self.feature_scale
        h_row, h_null = decompose_readout_subspaces(h_scaled, self.row_basis)

        batch_size = h.shape[0]
        row_tok = self.row_encoder(h_row)
        null_tok = self.null_encoder(h_null)
        view_ids = self.view_embedding.weight.unsqueeze(0).expand(batch_size, -1, -1)
        tokens = self.token_encoder(torch.cat([row_tok, null_tok, view_ids], dim=-1))
        tokens = torch.where(observed.unsqueeze(-1), tokens, torch.zeros_like(tokens))

        # Geometric variational bottleneck; deterministic posterior mean at evaluation.
        mu, logvar = self.posterior(tokens).chunk(2, dim=-1)
        logvar = logvar.clamp(-8.0, 8.0)
        u = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        u = torch.where(observed.unsqueeze(-1), u, torch.zeros_like(u))
        kl_per_view = 0.5 * (torch.exp(logvar) + mu.square() - 1.0 - logvar).mean(dim=-1)
        kl_loss = (kl_per_view * observed).sum() / observed.sum().clamp_min(1)

        # Leave-one-view-out auxiliary context strictly over |A_i \ {v}| > 0.
        view_counts = observed.sum(dim=1, keepdim=True)
        peer_counts = view_counts - observed.long()
        exclude_self = ~torch.eye(self.num_views, dtype=torch.bool, device=tokens.device)
        peer_mask = observed.unsqueeze(1) & exclude_self.unsqueeze(0)
        peer_context = torch.einsum("bvu,buh->bvh", peer_mask.to(dtype=tokens.dtype), tokens)
        peer_context = peer_context / peer_counts.clamp_min(1).unsqueeze(-1)
        cond_view_mask = observed & (peer_counts > 0)
        peer_context = torch.where(cond_view_mask.unsqueeze(-1), peer_context, torch.zeros_like(peer_context))

        label_queries = self.label_embedding.weight.unsqueeze(0).expand(batch_size, -1, -1)
        if self.training:
            base_cond = ccrl_logits.detach().float().unsqueeze(-1)
            cond_per_view = []
            for v in range(self.num_views):
                inp = torch.cat(
                    [
                        u[:, v : v + 1, :].expand(-1, self.num_labels, -1),
                        peer_context[:, v : v + 1, :].expand(-1, self.num_labels, -1),
                        base_cond,
                        label_queries,
                    ],
                    dim=-1,
                )
                cond_per_view.append(self.cond_head(inp).squeeze(-1))
            cond_logits = torch.stack(cond_per_view, dim=1)
        else:
            cond_logits = h.new_zeros((batch_size, self.num_views, self.num_labels))

        contextual = self.view_transformer(self.latent_proj(u), src_key_padding_mask=~observed)
        evidence, _ = self.label_attention(
            label_queries, contextual, contextual, key_padding_mask=~observed, need_weights=False
        )
        geo_coordinates = self.coord_decoder(torch.cat([evidence, label_queries], dim=-1))

        # Exact Eq. 10: z_ic^F = z_ic^ad + (W_ad^* R_ad)_c alpha_ic^geo without shifting W_ad^*.
        residual = torch.einsum("bcr,cr->bc", geo_coordinates, self.readable_weight)
        fused_logits = ccrl_logits.float() + residual

        return GeoCompOutput(
            fused_logits=fused_logits,
            geo_coordinates=geo_coordinates,
            cond_logits=cond_logits,
            cond_view_mask=cond_view_mask,
            kl_loss=kl_loss,
        )
