"""End-to-end UACEL training and inference pipeline (Algorithm 1)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from uacel.base_anchor import BaseViewModel, base_loss
from uacel.ccrl import CCRLModule, complementary_loss
from uacel.data import (
    MultiViewSplit,
    RawMultiViewDataset,
    apply_saved_scalers,
    build_internal_partitions,
    build_internal_splits,
    build_outer_splits,
)
from uacel.geocomp import GeoCompModule
from uacel.metrics import evaluate_all_metrics, evaluate_observed_primary
from uacel.policy import UtilityPolicy, policy_loss
from uacel.utility import UtilitySupervision, build_utility_supervision
from uacel.utils import autocast_context, save_json, set_seed


class MultiViewPredictor(nn.Module):
    """Unified multi-view predictor F_theta composing BaseViewModel, CCRL, and GeoComp."""

    def __init__(
        self,
        base_model: BaseViewModel,
        ccrl: CCRLModule | None = None,
        geocomp: GeoCompModule | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.ccrl = ccrl
        self.geocomp = geocomp

    def forward_fused(self, features: tuple[Tensor, ...], view_mask: Tensor) -> Tensor:
        base_out = self.base_model(features, view_mask)
        if self.ccrl is not None:
            ccrl_out = self.ccrl(base_out.view_embeddings, view_mask)
            adapted_features = ccrl_out.adapted_features
            logits = ccrl_out.adapted_logits
        else:
            adapted_features = base_out.view_embeddings
            logits = base_out.fused_logits

        if self.geocomp is not None:
            geo_out = self.geocomp(adapted_features, view_mask, logits)
            logits = geo_out.fused_logits
        return logits


def _score_logits(logits: Tensor, split: MultiViewSplit, *, masked: bool) -> dict[str, float]:
    if masked:
        return evaluate_observed_primary(logits, split.labels, split.label_mask)
    return evaluate_all_metrics(logits, split.labels)


@torch.no_grad()
def _extract_base_embeddings(
    model: BaseViewModel,
    split: MultiViewSplit,
    batch_size: int,
    device: torch.device,
    precision: str,
) -> tuple[Tensor, Tensor]:
    model.eval()
    emb_parts: list[Tensor] = []
    logit_parts: list[Tensor] = []
    for start in range(0, len(split), batch_size):
        idx = torch.arange(start, min(start + batch_size, len(split)))
        x, _, m, _ = split.batch(idx, device)
        with autocast_context(device, precision):
            out = model(x, m)
        emb_parts.append(out.view_embeddings.float().cpu())
        logit_parts.append(out.fused_logits.float().cpu())
    return torch.cat(emb_parts, dim=0), torch.cat(logit_parts, dim=0)


@torch.no_grad()
def _compute_feature_scale(embeddings: Tensor, view_mask: Tensor) -> float:
    observed = view_mask.bool()
    vals = embeddings[observed].double()
    if vals.numel() == 0:
        return 1.0
    rms = float(vals.square().mean().sqrt().item())
    return max(rms, 1e-12)


@torch.no_grad()
def extract_evidence(
    predictor: MultiViewPredictor,
    split: MultiViewSplit,
    batch_size: int,
    device: torch.device,
) -> dict[str, Tensor]:
    """Extract fused logits Z^F and single-view logits E from frozen F_theta (posterior means)."""
    predictor.eval()
    n_samples, n_views, n_labels = len(split), split.num_views, split.num_labels

    fused_parts: list[Tensor] = []
    for start in range(0, n_samples, batch_size):
        idx = torch.arange(start, min(start + batch_size, n_samples))
        x, _, m, _ = split.batch(idx, device)
        fused_parts.append(predictor.forward_fused(x, m).float().cpu())
    fused_logits = torch.cat(fused_parts, dim=0)

    view_logits = torch.zeros((n_samples, n_views, n_labels), dtype=torch.float32)
    for v in range(n_views):
        rows = torch.nonzero(split.view_mask[:, v], as_tuple=False).flatten()
        for start in range(0, len(rows), batch_size):
            idx = rows[start : start + batch_size]
            x, _, _, _ = split.batch(idx, device)
            single_mask = torch.zeros((len(idx), n_views), dtype=torch.bool, device=device)
            single_mask[:, v] = True
            view_logits[idx, v] = predictor.forward_fused(x, single_mask).float().cpu()

    return {
        "fused_logits": fused_logits,
        "view_logits": view_logits,
        "view_mask": split.view_mask.clone(),
        "labels": split.labels.clone(),
        "label_mask": split.label_mask.clone(),
        "ids": split.ids.clone(),
    }


def train_base_stage(
    train_split: MultiViewSplit,
    val_split: MultiViewSplit,
    config: dict[str, Any],
    device: torch.device,
    *,
    masked_val: bool = False,
) -> BaseViewModel:
    """Stage 1: Train view encoders {f_v} and shared classifier f_B with L_B (Eqs. 1-4)."""
    seed = int(config["seed"])
    torch.manual_seed(seed)
    model = BaseViewModel(
        input_dims=train_split.input_dims,
        num_labels=train_split.num_labels,
        embed_dim=int(config["embed_dim"]),
        hidden_dim=int(config["encoder_hidden_dim"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["base_lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    lambda_anchor = float(config["lambda_anchor"]) if config["use_anchor"] else 0.0
    batch_size = int(config["batch_size"])
    microbatch = min(int(config["microbatch_size"]), batch_size)
    precision = str(config.get("precision", "fp32"))

    best_score = -float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    for epoch in range(1, int(config["base_epochs"]) + 1):
        model.train()
        order = torch.randperm(len(train_split), generator=torch.Generator().manual_seed(seed + epoch))
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            n_micro = max(1, (len(batch_idx) + microbatch - 1) // microbatch)
            for m_start in range(0, len(batch_idx), microbatch):
                sub_idx = batch_idx[m_start : m_start + microbatch]
                x, y, vm, lm = train_split.batch(sub_idx, device)
                with autocast_context(device, precision):
                    out = model(x, vm)
                    losses = base_loss(
                        out,
                        y,
                        vm,
                        lm,
                        model.classifier.weight,
                        lambda_view=float(config["lambda_view"]),
                        lambda_anchor=lambda_anchor,
                        tau=float(config["anchor_tau"]),
                        margin=float(config["anchor_margin"]),
                    )
                (losses["total"] / n_micro).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip"]))
            optimizer.step()

        _, val_logits = _extract_base_embeddings(model, val_split, microbatch, device, precision)
        val_metrics = _score_logits(val_logits, val_split, masked=masked_val)
        if val_metrics["Primary"] > best_score + float(config["base_min_delta"]):
            best_score = val_metrics["Primary"]
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= int(config["base_patience"]):
            break

    model.load_state_dict(best_state)
    model.eval().requires_grad_(False)
    return model


@torch.no_grad()
def _eval_ccrl(model: CCRLModule, embeddings: Tensor, split: MultiViewSplit, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
    model.eval()
    feat_parts: list[Tensor] = []
    logit_parts: list[Tensor] = []
    for start in range(0, len(split), batch_size):
        sl = slice(start, min(start + batch_size, len(split)))
        out = model(embeddings[sl].to(device), split.view_mask[sl].to(device))
        feat_parts.append(out.adapted_features.float().cpu())
        logit_parts.append(out.adapted_logits.float().cpu())
    return torch.cat(feat_parts, dim=0), torch.cat(logit_parts, dim=0)


def train_ccrl_stage(
    base_model: BaseViewModel,
    train_emb: Tensor,
    val_emb: Tensor,
    train_split: MultiViewSplit,
    val_split: MultiViewSplit,
    feature_scale: float,
    config: dict[str, Any],
    device: torch.device,
    *,
    masked_val: bool = False,
) -> CCRLModule:
    """Stage 2a: Train CCRL and adapted classifier f_ad via L_comp(Z^ad) (Eqs. 5-8)."""
    seed = int(config["seed"])
    torch.manual_seed(seed)
    ccrl = CCRLModule(
        base_model.classifier.weight,
        base_model.classifier.bias,
        train_split.num_views,
        feature_scale=feature_scale,
        hidden_dim=int(config["hidden_dim"]),
        latent_dim=int(config["latent_dim"]),
        num_heads=int(config["num_heads"]),
    ).to(device)

    batch_size = int(config["batch_size"])
    _, val_logits0 = _eval_ccrl(ccrl, val_emb, val_split, batch_size, device)
    best_score = _score_logits(val_logits0, val_split, masked=masked_val)["Primary"]
    best_state = copy.deepcopy(ccrl.state_dict())

    optimizer = torch.optim.AdamW(
        ccrl.parameters(),
        lr=float(config["comp_lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    warmup = max(1, int(config["kl_warmup_epochs"]))

    for epoch in range(1, int(config["ccrl_epochs"]) + 1):
        ccrl.train()
        beta = float(config["beta_kl"]) * min(1.0, epoch / warmup)
        order = torch.randperm(len(train_split), generator=torch.Generator().manual_seed(seed + epoch - 1))
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            out = ccrl(train_emb[idx].to(device), train_split.view_mask[idx].to(device))
            losses = complementary_loss(
                out.adapted_logits,
                out.cond_logits,
                out.cond_view_mask,
                out.kl_loss,
                train_split.labels[idx].to(device),
                train_split.label_mask[idx].to(device),
                lambda_cond=float(config["lambda_cond"]),
                beta_kl=beta,
            )
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(ccrl.parameters(), float(config["grad_clip"]))
            optimizer.step()

        _, val_logits = _eval_ccrl(ccrl, val_emb, val_split, batch_size, device)
        score = _score_logits(val_logits, val_split, masked=masked_val)["Primary"]
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(ccrl.state_dict())

    ccrl.load_state_dict(best_state)
    ccrl.eval().requires_grad_(False)
    return ccrl


@torch.no_grad()
def _eval_geocomp(
    model: GeoCompModule,
    adapted_emb: Tensor,
    base_logits: Tensor,
    split: MultiViewSplit,
    batch_size: int,
    device: torch.device,
) -> Tensor:
    model.eval()
    parts: list[Tensor] = []
    for start in range(0, len(split), batch_size):
        sl = slice(start, min(start + batch_size, len(split)))
        out = model(
            adapted_emb[sl].to(device),
            split.view_mask[sl].to(device),
            base_logits[sl].to(device),
        )
        parts.append(out.fused_logits.float().cpu())
    return torch.cat(parts, dim=0)


def train_geocomp_stage(
    adapted_weight: Tensor,
    adapted_bias: Tensor,
    train_emb: Tensor,
    val_emb: Tensor,
    train_logits: Tensor,
    val_logits: Tensor,
    train_split: MultiViewSplit,
    val_split: MultiViewSplit,
    feature_scale: float,
    config: dict[str, Any],
    device: torch.device,
    *,
    masked_val: bool = False,
) -> GeoCompModule:
    """Stage 2b: Freeze CCRL and f_ad^*, train GeoComp via L_comp(Z^F) (Eqs. 9-10)."""
    seed = int(config["seed"])
    torch.manual_seed(seed)
    geocomp = GeoCompModule(
        adapted_weight,
        adapted_bias,
        train_split.num_views,
        feature_scale=feature_scale,
        hidden_dim=int(config["hidden_dim"]),
        latent_dim=int(config["latent_dim"]),
        num_heads=int(config["num_heads"]),
    ).to(device)

    batch_size = int(config["batch_size"])
    val_logits0 = _eval_geocomp(geocomp, val_emb, val_logits, val_split, batch_size, device)
    best_score = _score_logits(val_logits0, val_split, masked=masked_val)["Primary"]
    best_state = copy.deepcopy(geocomp.state_dict())

    optimizer = torch.optim.AdamW(
        geocomp.parameters(),
        lr=float(config["comp_lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    warmup = max(1, int(config["kl_warmup_epochs"]))

    for epoch in range(1, int(config["geocomp_epochs"]) + 1):
        geocomp.train()
        beta = float(config["beta_kl"]) * min(1.0, epoch / warmup)
        order = torch.randperm(len(train_split), generator=torch.Generator().manual_seed(seed + epoch - 1))
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            out = geocomp(
                train_emb[idx].to(device),
                train_split.view_mask[idx].to(device),
                train_logits[idx].to(device),
            )
            losses = complementary_loss(
                out.fused_logits,
                out.cond_logits,
                out.cond_view_mask,
                out.kl_loss,
                train_split.labels[idx].to(device),
                train_split.label_mask[idx].to(device),
                lambda_cond=float(config["lambda_cond"]),
                beta_kl=beta,
            )
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(geocomp.parameters(), float(config["grad_clip"]))
            optimizer.step()

        cur_val = _eval_geocomp(geocomp, val_emb, val_logits, val_split, batch_size, device)
        score = _score_logits(cur_val, val_split, masked=masked_val)["Primary"]
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(geocomp.state_dict())

    geocomp.load_state_dict(best_state)
    geocomp.eval().requires_grad_(False)
    return geocomp


def fit_predictor(
    train_split: MultiViewSplit,
    val_split: MultiViewSplit,
    config: dict[str, Any],
    device: torch.device,
    *,
    masked_val: bool = False,
) -> tuple[MultiViewPredictor, float]:
    """Fit multi-view predictor F_theta (BaseAnchor -> optional CCRL -> optional GeoComp)."""
    base_model = train_base_stage(train_split, val_split, config, device, masked_val=masked_val)
    microbatch = int(config["microbatch_size"])
    precision = str(config.get("precision", "fp32"))

    train_emb, train_logits = _extract_base_embeddings(base_model, train_split, microbatch, device, precision)
    val_emb, val_logits = _extract_base_embeddings(base_model, val_split, microbatch, device, precision)
    feature_scale = _compute_feature_scale(train_emb, train_split.view_mask)

    ccrl: CCRLModule | None = None
    cur_weight = base_model.classifier.weight.detach().float().cpu()
    cur_bias = base_model.classifier.bias.detach().float().cpu()

    if config["use_ccrl"]:
        ccrl = train_ccrl_stage(
            base_model,
            train_emb,
            val_emb,
            train_split,
            val_split,
            feature_scale,
            config,
            device,
            masked_val=masked_val,
        )
        batch_size = int(config["batch_size"])
        train_emb, train_logits = _eval_ccrl(ccrl, train_emb, train_split, batch_size, device)
        val_emb, val_logits = _eval_ccrl(ccrl, val_emb, val_split, batch_size, device)
        cur_weight = ccrl.adapted_classifier.weight.detach().float().cpu()
        cur_bias = ccrl.adapted_classifier.bias.detach().float().cpu()

    geocomp: GeoCompModule | None = None
    if config["use_geocomp"]:
        geocomp = train_geocomp_stage(
            cur_weight,
            cur_bias,
            train_emb,
            val_emb,
            train_logits,
            val_logits,
            train_split,
            val_split,
            feature_scale,
            config,
            device,
            masked_val=masked_val,
        )

    predictor = MultiViewPredictor(base_model, ccrl=ccrl, geocomp=geocomp).eval().requires_grad_(False)
    return predictor, feature_scale


def generate_oof_evidence(
    dataset: RawMultiViewDataset,
    split_index: int,
    outer_train: MultiViewSplit,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, Tensor]:
    """Generate pooled K-fold internal out-of-fold logits (Z^F, E) on outer_train (Algorithm 1, lines 1-12)."""
    n_train = len(outer_train)
    n_views = outer_train.num_views
    n_labels = outer_train.num_labels
    partitions = build_internal_partitions(
        n_train,
        num_internal_splits=int(config["inner_splits"]),
        seed=int(config["seed"]),
    )

    oof_fused = torch.empty((n_train, n_labels), dtype=torch.float32)
    oof_views = torch.empty((n_train, n_views, n_labels), dtype=torch.float32)
    covered = torch.zeros(n_train, dtype=torch.bool)
    outer_ids = outer_train.ids.numpy()

    for part in partitions:
        inner = build_internal_splits(dataset, split_index, outer_ids, part)
        inner_predictor, _ = fit_predictor(inner["train"], inner["val"], config, device, masked_val=True)
        hold_ev = extract_evidence(inner_predictor, inner["holdout"], int(config["microbatch_size"]), device)
        pos = torch.from_numpy(part["holdout"]).long()
        oof_fused[pos] = hold_ev["fused_logits"]
        oof_views[pos] = hold_ev["view_logits"]
        covered[pos] = True

    if not covered.all():
        raise RuntimeError("Internal OOF partitions did not cover all training samples.")

    return {
        "fused_logits": oof_fused,
        "view_logits": oof_views,
        "view_mask": outer_train.view_mask.clone(),
        "labels": outer_train.labels.clone(),
        "label_mask": outer_train.label_mask.clone(),
        "ids": outer_train.ids.clone(),
    }


@torch.no_grad()
def predict_policy(
    policy: UtilityPolicy,
    evidence: dict[str, Tensor],
    batch_size: int,
    gamma: float,
    device: torch.device,
) -> Tensor:
    policy.eval()
    parts: list[Tensor] = []
    n_samples = int(evidence["fused_logits"].shape[0])
    for start in range(0, n_samples, batch_size):
        sl = slice(start, min(start + batch_size, n_samples))
        out = policy(
            evidence["view_logits"][sl].to(device),
            evidence["view_mask"][sl].to(device),
            evidence["fused_logits"][sl].to(device),
            gamma=gamma,
        )
        parts.append(out.refined_logits.float().cpu())
    return torch.cat(parts, dim=0)


def train_policy_stage(
    oof_evidence: dict[str, Tensor],
    val_evidence: dict[str, Tensor],
    config: dict[str, Any],
    device: torch.device,
) -> UtilityPolicy:
    """Stage 3: Compute local utilities, build B_ic, and train policy pi via L_R (Algorithm 1, lines 14-19)."""
    gamma = float(config["gamma"])
    supervision = build_utility_supervision(
        oof_evidence["view_logits"],
        oof_evidence["view_mask"],
        oof_evidence["fused_logits"],
        oof_evidence["labels"],
        oof_evidence["label_mask"],
        gamma=gamma,
        budget_rate=float(config["budget_rate"]),
        epsilon=float(config["utility_epsilon"]),
        tie_margin=float(config["tie_margin"]),
    )

    seed = int(config["seed"])
    torch.manual_seed(seed)
    n_views = int(oof_evidence["view_mask"].shape[1])
    n_labels = int(oof_evidence["fused_logits"].shape[1])
    policy = UtilityPolicy(
        num_views=n_views,
        num_labels=n_labels,
        hidden_dim=int(config["hidden_dim"]),
        num_heads=int(config["num_heads"]),
        num_layers=1,
    ).to(device)

    batch_size = int(config["policy_batch_size"])
    val_logits0 = predict_policy(policy, val_evidence, batch_size, gamma, device)
    best_score = evaluate_all_metrics(val_logits0, val_evidence["labels"])["Primary"]
    best_state = copy.deepcopy(policy.state_dict())

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=float(config["policy_lr"]),
        weight_decay=float(config["policy_weight_decay"]),
    )
    gen = torch.Generator().manual_seed(seed)
    n_train = int(oof_evidence["fused_logits"].shape[0])

    for _ in range(1, int(config["policy_epochs"]) + 1):
        policy.train()
        order = torch.randperm(n_train, generator=gen)
        for start in range(0, n_train, batch_size):
            idx = order[start : start + batch_size]
            out = policy(
                oof_evidence["view_logits"][idx].to(device),
                oof_evidence["view_mask"][idx].to(device),
                oof_evidence["fused_logits"][idx].to(device),
                gamma=gamma,
            )
            sub_sup = UtilitySupervision(
                utilities=supervision.utilities[idx].to(device),
                action_valid=supervision.action_valid[idx].to(device),
                selected_mask=supervision.selected_mask[idx].to(device),
                allowed_mask=supervision.allowed_mask[idx].to(device),
                regret_scale=supervision.regret_scale,
            )
            losses = policy_loss(
                out,
                oof_evidence["labels"][idx].to(device),
                oof_evidence["label_mask"][idx].to(device),
                sub_sup,
            )
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), float(config["grad_clip"]))
            optimizer.step()

        cur_val = predict_policy(policy, val_evidence, batch_size, gamma, device)
        score = evaluate_all_metrics(cur_val, val_evidence["labels"])["Primary"]
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(policy.state_dict())

    policy.load_state_dict(best_state)
    policy.eval().requires_grad_(False)
    return policy


def run_split(
    dataset: RawMultiViewDataset,
    split_index: int,
    config: dict[str, Any],
    output_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Run Algorithm 1 end-to-end on one predefined split and evaluate on the test subset."""
    set_seed(int(config["seed"]))
    split_dir = Path(output_dir) / f"split_{split_index}"
    split_dir.mkdir(parents=True, exist_ok=True)

    splits, scaler_states = build_outer_splits(
        dataset,
        split_index,
        train_ratio=float(config["train_ratio"]),
        val_ratio=float(config["val_ratio"]),
    )

    # Lines 1-12: internal K-split out-of-fold evidence (only needed when utility policy is enabled).
    oof_evidence = (
        generate_oof_evidence(dataset, split_index, splits["train"], config, device)
        if config["use_utility"]
        else None
    )

    # Line 13: refit F_theta on the full outer training split.
    predictor, feature_scale = fit_predictor(splits["train"], splits["val"], config, device, masked_val=False)
    val_evidence = extract_evidence(predictor, splits["val"], int(config["microbatch_size"]), device)
    test_evidence = extract_evidence(predictor, splits["test"], int(config["microbatch_size"]), device)

    predictor_val_metrics = evaluate_all_metrics(val_evidence["fused_logits"], splits["val"].labels)
    predictor_test_metrics = evaluate_all_metrics(test_evidence["fused_logits"], splits["test"].labels)

    # Lines 14-19: train utility-aware policy pi and perform deterministic soft execution.
    policy: UtilityPolicy | None = None
    if config["use_utility"]:
        assert oof_evidence is not None
        policy = train_policy_stage(oof_evidence, val_evidence, config, device)
        val_final_logits = predict_policy(
            policy, val_evidence, int(config["policy_batch_size"]), float(config["gamma"]), device
        )
        test_final_logits = predict_policy(
            policy, test_evidence, int(config["policy_batch_size"]), float(config["gamma"]), device
        )
    else:
        val_final_logits = val_evidence["fused_logits"]
        test_final_logits = test_evidence["fused_logits"]

    final_val_metrics = evaluate_all_metrics(val_final_logits, splits["val"].labels)
    final_test_metrics = evaluate_all_metrics(test_final_logits, splits["test"].labels)

    checkpoint = {
        "split_index": split_index,
        "config": config,
        "input_dims": splits["train"].input_dims,
        "num_views": splits["train"].num_views,
        "num_labels": splits["train"].num_labels,
        "feature_scale": feature_scale,
        "base_state": {k: v.cpu() for k, v in predictor.base_model.state_dict().items()},
        "ccrl_state": {k: v.cpu() for k, v in predictor.ccrl.state_dict().items()} if predictor.ccrl is not None else None,
        "geocomp_state": {k: v.cpu() for k, v in predictor.geocomp.state_dict().items()} if predictor.geocomp is not None else None,
        "policy_state": {k: v.cpu() for k, v in policy.state_dict().items()} if policy is not None else None,
        "scalers": scaler_states,
        "test_ids": splits["test"].ids.numpy(),
    }
    torch.save(checkpoint, split_dir / "checkpoint.pt")

    result = {
        "split_index": split_index,
        "val_predictor": predictor_val_metrics,
        "val_uacel": final_val_metrics,
        "test_predictor": predictor_test_metrics,
        "test_uacel": final_test_metrics,
    }
    save_json(split_dir / "metrics.json", result)
    return result


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: Path,
    dataset: RawMultiViewDataset,
    device: torch.device,
) -> dict[str, float]:
    """Load a saved split checkpoint and evaluate strictly on its held-out test subset."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    split_index = int(ckpt["split_index"])
    test_ids = np.asarray(ckpt["test_ids"], dtype=np.int64)

    view_mask = dataset.folds_data[split_index]
    label_mask = dataset.folds_label[split_index]
    test_views = apply_saved_scalers(dataset.views, view_mask, test_ids, ckpt["scalers"])
    test_split = MultiViewSplit(
        features=test_views,
        labels=torch.from_numpy(dataset.labels[test_ids].copy()),
        view_mask=torch.from_numpy(view_mask[test_ids].copy()),
        label_mask=torch.from_numpy(label_mask[test_ids].copy()),
        ids=torch.from_numpy(test_ids.copy()),
    )

    base_model = BaseViewModel(
        input_dims=ckpt["input_dims"],
        num_labels=ckpt["num_labels"],
        embed_dim=int(config["embed_dim"]),
        hidden_dim=int(config["encoder_hidden_dim"]),
    ).to(device)
    base_model.load_state_dict(ckpt["base_state"])
    base_model.eval()

    ccrl: CCRLModule | None = None
    cur_weight = base_model.classifier.weight.detach().float().cpu()
    cur_bias = base_model.classifier.bias.detach().float().cpu()
    if ckpt["ccrl_state"] is not None:
        ccrl = CCRLModule(
            cur_weight,
            cur_bias,
            ckpt["num_views"],
            feature_scale=float(ckpt["feature_scale"]),
            hidden_dim=int(config["hidden_dim"]),
            latent_dim=int(config["latent_dim"]),
            num_heads=int(config["num_heads"]),
        ).to(device)
        ccrl.load_state_dict(ckpt["ccrl_state"])
        ccrl.eval()
        cur_weight = ccrl.adapted_classifier.weight.detach().float().cpu()
        cur_bias = ccrl.adapted_classifier.bias.detach().float().cpu()

    geocomp: GeoCompModule | None = None
    if ckpt["geocomp_state"] is not None:
        geocomp = GeoCompModule(
            cur_weight,
            cur_bias,
            ckpt["num_views"],
            feature_scale=float(ckpt["feature_scale"]),
            hidden_dim=int(config["hidden_dim"]),
            latent_dim=int(config["latent_dim"]),
            num_heads=int(config["num_heads"]),
        ).to(device)
        geocomp.load_state_dict(ckpt["geocomp_state"])
        geocomp.eval()

    predictor = MultiViewPredictor(base_model, ccrl=ccrl, geocomp=geocomp).eval()
    evidence = extract_evidence(predictor, test_split, int(config["microbatch_size"]), device)

    if ckpt["policy_state"] is not None:
        policy = UtilityPolicy(
            num_views=ckpt["num_views"],
            num_labels=ckpt["num_labels"],
            hidden_dim=int(config["hidden_dim"]),
            num_heads=int(config["num_heads"]),
            num_layers=1,
        ).to(device)
        policy.load_state_dict(ckpt["policy_state"])
        policy.eval()
        final_logits = predict_policy(
            policy, evidence, int(config["policy_batch_size"]), float(config["gamma"]), device
        )
    else:
        final_logits = evidence["fused_logits"]

    return evaluate_all_metrics(final_logits, test_split.labels)
