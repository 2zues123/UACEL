"""Conditional Complementary Representation Learning (CCRL, Section 3.3, Eqs. 5-8)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from uacel.base_anchor import masked_bce_with_logits, rowspace_basis


@dataclass
class CCRLOutput:
    """Outputs of the CCRL module."""

    adapted_features: Tensor
    adapted_mean: Tensor
    adapted_logits: Tensor
    coordinates: Tensor
    cond_logits: Tensor
    cond_view_mask: Tensor
    kl_loss: Tensor


class CCRLModule(nn.Module):
    """Variational bottleneck, peer conditioning, feature adaptation, and adapted readout."""

    def __init__(
        self,
        base_weight: Tensor,
        base_bias: Tensor,
        num_views: int,
        *,
        feature_scale: float = 1.0,
        hidden_dim: int = 32,
        latent_dim: int = 32,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or hidden_dim % num_heads != 0 or latent_dim <= 0 or num_views <= 0:
            raise ValueError("Invalid CCRL dimensions.")
        if not math.isfinite(feature_scale) or feature_scale <= 0:
            raise ValueError("feature_scale must be finite and positive.")

        basis = rowspace_basis(base_weight)
        self.num_views = int(num_views)
        self.num_labels, self.embed_dim = int(base_weight.shape[0]), int(base_weight.shape[1])
        self.rank = int(basis.shape[1])
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)

        self.register_buffer("row_basis", basis.float())
        self.register_buffer("feature_scale", torch.tensor(float(feature_scale), dtype=torch.float32))

        # Trainable adapted classifier f_ad initialized from base classifier f_B.
        self.adapted_classifier = nn.Linear(self.embed_dim, self.num_labels)
        with torch.no_grad():
            self.adapted_classifier.weight.copy_(base_weight.detach().float())
            self.adapted_classifier.bias.copy_(base_bias.detach().float())

        # Token encoder E(h_iv, v) operating on full view features.
        self.feature_encoder = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.view_embedding = nn.Embedding(self.num_views, hidden_dim)
        self.token_encoder = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Diagonal Gaussian posterior q_phi(u_iv | t_iv).
        self.posterior = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )
        self.latent_proj = nn.Linear(latent_dim, hidden_dim)

        # Peer-conditioned auxiliary head g(u_iv, a_iv, l_c) used strictly during training.
        self.label_embedding = nn.Embedding(self.num_labels, hidden_dim)
        self.cond_head = nn.Sequential(
            nn.Linear(latent_dim + 2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Interaction module G: cross-view self-attention and label-queried cross-attention.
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

        # Zero-initialized residual feature adaptation (multi-view samples only).
        self.feature_delta = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.embed_dim),
        )
        nn.init.zeros_(self.feature_delta[-1].weight)
        nn.init.zeros_(self.feature_delta[-1].bias)

        # Zero-initialized coordinate decoder mapping category evidence into row-space basis R_B.
        self.coord_decoder = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.rank),
        )
        nn.init.zeros_(self.coord_decoder[-1].weight)
        nn.init.zeros_(self.coord_decoder[-1].bias)

    def forward(self, view_embeddings: Tensor, view_mask: Tensor) -> CCRLOutput:
        observed = view_mask.bool()
        if view_embeddings.ndim != 3 or view_embeddings.shape[1:] != (self.num_views, self.embed_dim):
            raise ValueError("Invalid view_embeddings shape.")
        if observed.shape != view_embeddings.shape[:2] or not observed.any(dim=1).all():
            raise ValueError("Invalid view_mask or empty observed view set.")

        h = torch.where(observed.unsqueeze(-1), view_embeddings.float(), torch.zeros_like(view_embeddings, dtype=torch.float32))
        batch_size = h.shape[0]

        # Encode view tokens t_iv = E(h_iv, v).
        h_enc = self.feature_encoder(h / self.feature_scale)
        view_ids = self.view_embedding.weight.unsqueeze(0).expand(batch_size, -1, -1)
        tokens = self.token_encoder(torch.cat([h_enc, view_ids], dim=-1))
        tokens = torch.where(observed.unsqueeze(-1), tokens, torch.zeros_like(tokens))

        # Variational bottleneck (Eq. 5); deterministic posterior mean at evaluation.
        mu, logvar = self.posterior(tokens).chunk(2, dim=-1)
        logvar = logvar.clamp(-8.0, 8.0)
        u = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        u = torch.where(observed.unsqueeze(-1), u, torch.zeros_like(u))
        kl_per_view = 0.5 * (torch.exp(logvar) + mu.square() - 1.0 - logvar).mean(dim=-1)
        kl_loss = (kl_per_view * observed).sum() / observed.sum().clamp_min(1)

        # Peer-view auxiliary context a_iv strictly over A_i \ {v} (Eq. 6).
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
            cond_per_view = []
            for v in range(self.num_views):
                inp = torch.cat(
                    [
                        u[:, v : v + 1, :].expand(-1, self.num_labels, -1),
                        peer_context[:, v : v + 1, :].expand(-1, self.num_labels, -1),
                        label_queries,
                    ],
                    dim=-1,
                )
                cond_per_view.append(self.cond_head(inp).squeeze(-1))
            cond_logits = torch.stack(cond_per_view, dim=1)
        else:
            cond_logits = h.new_zeros((batch_size, self.num_views, self.num_labels))

        # Cross-view interaction G: self-attention adapts multi-view features while leaving single-view untouched.
        latent_hidden = self.latent_proj(u)
        contextual = self.view_transformer(latent_hidden, src_key_padding_mask=~observed)
        contextual = torch.where(observed.unsqueeze(-1), contextual, torch.zeros_like(contextual))

        delta = self.feature_delta(torch.cat([latent_hidden, contextual], dim=-1)) * self.feature_scale
        editable = observed & (view_counts > 1)
        adapted_features = h + torch.where(editable.unsqueeze(-1), delta, torch.zeros_like(delta))
        adapted_mean = adapted_features.sum(dim=1) / view_counts.clamp_min(1).to(dtype=adapted_features.dtype)

        # Label-queried cross-attention produces category coordinates alpha_ic in basis R_B (Eq. 7).
        evidence, _ = self.label_attention(
            label_queries, contextual, contextual, key_padding_mask=~observed, need_weights=False
        )
        coordinates = self.coord_decoder(torch.cat([evidence, label_queries], dim=-1))

        # Exact Eq. 7: z_ic^ad = f_ad(h_bar_i^ad + R_B alpha_ic) using live adapted_classifier weights.
        base_ad_logits = self.adapted_classifier(adapted_mean)
        readable_weight = self.adapted_classifier.weight @ self.row_basis
        coord_delta = torch.einsum("bcr,cr->bc", coordinates, readable_weight)
        adapted_logits = base_ad_logits + coord_delta

        return CCRLOutput(
            adapted_features=adapted_features,
            adapted_mean=adapted_mean,
            adapted_logits=adapted_logits,
            coordinates=coordinates,
            cond_logits=cond_logits,
            cond_view_mask=cond_view_mask,
            kl_loss=kl_loss,
        )


def complementary_loss(
    fused_logits: Tensor,
    cond_logits: Tensor,
    cond_view_mask: Tensor,
    kl_loss: Tensor,
    labels: Tensor,
    observed_mask: Tensor,
    *,
    lambda_cond: float = 1.0,
    beta_kl: float = 1e-3,
) -> dict[str, Tensor]:
    """Compute complementary training objective L_comp(Z) = L_obs(Z) + lambda_cond L_cond + beta L_KL (Eq. 8)."""
    obs_loss = masked_bce_with_logits(fused_logits, labels, observed_mask)
    omega_cond = observed_mask.bool().unsqueeze(1) & cond_view_mask.bool().unsqueeze(-1)
    expanded_labels = labels.unsqueeze(1).expand_as(cond_logits)
    cond_loss = masked_bce_with_logits(cond_logits, expanded_labels, omega_cond)
    total = obs_loss + lambda_cond * cond_loss + beta_kl * kl_loss
    return {"total": total, "obs_bce": obs_loss, "cond_bce": cond_loss, "kl": kl_loss}
