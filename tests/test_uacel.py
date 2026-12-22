"""Critical-path mathematical and end-to-end verification tests for UACEL."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from uacel.base_anchor import BaseViewModel, anchor_compatibility_scores, anchor_ranking_loss
from uacel.ccrl import CCRLModule, complementary_loss
from uacel.data import make_synthetic_dataset
from uacel.geocomp import GeoCompModule, decompose_readout_subspaces
from uacel.metrics import evaluate_observed_primary
from uacel.pipeline import evaluate_checkpoint, run_split
from uacel.policy import UtilityPolicy, policy_loss
from uacel.utility import build_utility_supervision, candidate_logits, compute_local_utility
from uacel.utils import load_config


def test_anchor_unidirectional_gradient() -> None:
    """L_anchor must update view encoders without shifting classifier weights W_B."""
    torch.manual_seed(0)
    model = BaseViewModel([12, 16, 10], num_labels=6, embed_dim=24, hidden_dim=32)
    features = [torch.randn(8, d) for d in (12, 16, 10)]
    view_mask = torch.tensor([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=torch.bool)
    labels = torch.randint(0, 2, (8, 6)).float()
    labels[:, 0] = 1.0
    labels[:, 1] = 0.0
    observed = torch.ones_like(labels, dtype=torch.bool)

    out = model(features, view_mask)
    scores, valid_anchors = anchor_compatibility_scores(out.fused_embedding, model.classifier.weight)
    loss = anchor_ranking_loss(scores, labels, observed, valid_anchors=valid_anchors)
    loss.backward()

    assert model.classifier.weight.grad is None
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.encoders.parameters())


def test_ccrl_single_view_invariance_and_epoch0_identity() -> None:
    """CCRL must leave single-view features untouched, exclude them from Omega_cond, and match f_B at epoch 0."""
    torch.manual_seed(1)
    base = BaseViewModel([10, 12, 14], num_labels=5, embed_dim=20, hidden_dim=24)
    features = [torch.randn(6, d) for d in (10, 12, 14)]
    view_mask = torch.tensor(
        [[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
        dtype=torch.bool,
    )
    base_out = base(features, view_mask)
    ccrl = CCRLModule(base.classifier.weight, base.classifier.bias, num_views=3, hidden_dim=16, latent_dim=16, num_heads=4)
    ccrl.eval()
    ccrl_out = ccrl(base_out.view_embeddings, view_mask)

    assert torch.allclose(ccrl_out.adapted_logits, base_out.fused_logits, atol=1e-5)
    assert torch.allclose(ccrl_out.adapted_features[:2], base_out.view_embeddings[:2], atol=1e-6)
    assert not ccrl_out.cond_view_mask[:2].any()
    assert ccrl_out.cond_view_mask[2:].any()

    ccrl.train()
    train_out = ccrl(base_out.view_embeddings.detach(), view_mask)
    labels = torch.randint(0, 2, (6, 5)).float()
    observed = torch.ones_like(labels, dtype=torch.bool)
    losses = complementary_loss(
        train_out.adapted_logits,
        train_out.cond_logits,
        train_out.cond_view_mask,
        train_out.kl_loss,
        labels,
        observed,
    )
    losses["total"].backward()
    assert torch.isfinite(losses["total"])


def test_geocomp_orthogonal_decomposition_and_epoch0_identity() -> None:
    """GeoComp null component must satisfy W_ad^* h^perp = 0 and reproduce Z^ad at epoch 0."""
    torch.manual_seed(2)
    weight = torch.randn(5, 24)
    bias = torch.randn(5)
    geocomp = GeoCompModule(weight, bias, num_views=3, hidden_dim=16, latent_dim=16, num_heads=4)

    feats = torch.randn(6, 3, 24)
    h_row, h_null = decompose_readout_subspaces(feats, geocomp.row_basis)
    assert torch.allclose(h_row + h_null, feats, atol=1e-5)
    null_readout = torch.einsum("cd,bvd->bvc", weight, h_null)
    assert null_readout.abs().max().item() < 1e-5

    view_mask = torch.tensor([[1, 1, 0], [1, 0, 1], [1, 0, 0], [0, 1, 1], [1, 1, 1], [0, 0, 1]], dtype=torch.bool)
    ccrl_logits = torch.randn(6, 5)
    geocomp.eval()
    out = geocomp(feats, view_mask, ccrl_logits)
    assert torch.allclose(out.fused_logits, ccrl_logits, atol=1e-6)


def test_local_utility_matches_bruteforce() -> None:
    """Fast local utility U_hat_ic(a) must match brute-force single-entry metric recomputation."""
    rng = np.random.default_rng(7)
    n, v, c = 10, 3, 6
    fused = torch.from_numpy(rng.normal(0.0, 1.0, size=(n, c)).astype(np.float64))
    views = torch.from_numpy(rng.normal(0.0, 1.2, size=(n, v, c)).astype(np.float64))
    view_mask = torch.tensor([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 0]] * 2, dtype=torch.bool)
    labels = torch.from_numpy((rng.uniform(size=(n, c)) > 0.5).astype(np.float64))
    labels[:, 0] = 1.0
    labels[:, 1] = 0.0
    observed = torch.from_numpy((rng.uniform(size=(n, c)) > 0.35))
    observed[:, :2] = True

    endpoints, legal = candidate_logits(views, view_mask, fused, gamma=0.4)
    fast_u = compute_local_utility(endpoints, fused, labels, observed, legal)

    base_primary = evaluate_observed_primary(fused, labels, observed)["Primary"]
    max_err = 0.0
    for i in range(n):
        for col in range(c):
            if not observed[i, col]:
                continue
            for act in range(1 + 2 * v):
                if not legal[i, act]:
                    continue
                perturbed = fused.clone()
                perturbed[i, col] = endpoints[i, col, act]
                brute = evaluate_observed_primary(perturbed, labels, observed)["Primary"] - base_primary
                max_err = max(max_err, abs(float(fast_u[i, col, act].item()) - brute))
    assert max_err < 1e-6


def test_policy_epoch0_identity_and_losses() -> None:
    """UtilityPolicy must equal Z^F at epoch 0, mask unavailable views, and backprop L_R cleanly."""
    torch.manual_seed(3)
    n, v, c = 12, 3, 6
    fused = torch.randn(n, c)
    views = torch.randn(n, v, c)
    view_mask = torch.tensor([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]] * 3, dtype=torch.bool)
    labels = torch.randint(0, 2, (n, c)).float()
    labels[:, 0] = 1.0
    labels[:, 1] = 0.0
    observed = torch.ones((n, c), dtype=torch.bool)

    sup = build_utility_supervision(views, view_mask, fused, labels, observed, gamma=0.3, budget_rate=0.25)
    policy = UtilityPolicy(num_views=v, num_labels=c, hidden_dim=16, num_heads=4, num_layers=1)
    out = policy(views, view_mask, fused, gamma=0.3)

    assert torch.allclose(out.refined_logits, fused, atol=1e-6)
    invalid = ~out.action_valid
    assert out.action_probs[invalid].abs().max().item() == 0.0

    losses = policy_loss(out, labels, observed, sup)
    losses["total"].backward()
    assert torch.isfinite(losses["total"])
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in policy.parameters())


def test_end_to_end_pipeline_and_ablations(tmp_path: Path) -> None:
    """End-to-end Algorithm 1 run, checkpoint test replay, and module ablation switches."""
    repo_root = Path(__file__).resolve().parents[1]
    base_cfg = load_config(
        repo_root / "configs" / "default.yaml",
        overrides={
            "embed_dim": 16,
            "encoder_hidden_dim": 32,
            "hidden_dim": 16,
            "latent_dim": 16,
            "num_heads": 4,
            "batch_size": 32,
            "microbatch_size": 16,
            "base_epochs": 2,
            "ccrl_epochs": 2,
            "geocomp_epochs": 2,
            "policy_epochs": 2,
            "policy_batch_size": 32,
            "inner_splits": 2,
        },
    )
    dataset = make_synthetic_dataset(num_samples=90, num_views=3, num_labels=6, num_splits=1, seed=42)
    device = torch.device("cpu")

    full_dir = tmp_path / "full"
    res = run_split(dataset, 0, base_cfg, full_dir, device)
    replayed = evaluate_checkpoint(full_dir / "split_0" / "checkpoint.pt", dataset, device)
    for k in ("AP", "1-HL", "1-RL", "AUC", "1-OE", "1-Cov"):
        assert abs(res["test_uacel"][k] - replayed[k]) < 1e-6

    # Verify representative ablation configurations run cleanly.
    for name, toggles in [
        ("base_only", {"use_anchor": False, "use_ccrl": False, "use_geocomp": False, "use_utility": False}),
        ("wo_ccrl", {"use_anchor": True, "use_ccrl": False, "use_geocomp": True, "use_utility": True}),
        ("wo_geocomp", {"use_anchor": True, "use_ccrl": True, "use_geocomp": False, "use_utility": True}),
        ("wo_utility", {"use_anchor": True, "use_ccrl": True, "use_geocomp": True, "use_utility": False}),
    ]:
        cfg = dict(base_cfg, **toggles)
        out = run_split(dataset, 0, cfg, tmp_path / name, device)
        assert np.isfinite(out["test_uacel"]["Primary"])
