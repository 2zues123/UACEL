"""Standard multi-label metrics and observed-label local metric evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def _sigmoid_np(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(logits, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _row_ranks_descending(probs: np.ndarray) -> np.ndarray:
    """Return 1-based descending rank matrix matching standard MLC evaluation."""
    n_samples, n_labels = probs.shape
    order = np.argsort(probs, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(n_samples)[:, None]
    ranks[rows, order] = np.arange(n_labels)
    return (n_labels - ranks).astype(np.float64)


def compute_average_precision(probs: np.ndarray, labels: np.ndarray) -> float:
    ranks = _row_ranks_descending(probs)
    total = 0.0
    for i in range(labels.shape[0]):
        pos_mask = labels[i] > 0.5
        n_pos = int(pos_mask.sum())
        if n_pos == 0:
            continue
        pos_ranks = ranks[i, pos_mask]
        order = np.argsort(pos_ranks)
        pos_order = np.empty_like(order)
        pos_order[order] = np.arange(1, n_pos + 1)
        total += float((pos_order / pos_ranks).sum() / n_pos)
    return total / labels.shape[0]


def compute_hamming_loss(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> float:
    preds = (probs > threshold).astype(np.float64)
    return float(np.mean(preds != (labels > 0.5)))


def compute_ranking_loss(probs: np.ndarray, labels: np.ndarray) -> float:
    total = 0.0
    for i in range(labels.shape[0]):
        pos = probs[i, labels[i] > 0.5]
        neg = probs[i, labels[i] <= 0.5]
        if pos.size == 0 or neg.size == 0:
            continue
        total += float((neg[:, None] >= pos[None, :]).mean())
    return total / labels.shape[0]


def compute_one_error(probs: np.ndarray, labels: np.ndarray) -> float:
    top_idx = np.argmax(probs, axis=1)
    return float(np.mean(labels[np.arange(labels.shape[0]), top_idx] < 0.5))


def compute_coverage(probs: np.ndarray, labels: np.ndarray) -> float:
    ranks = _row_ranks_descending(probs)
    total = 0.0
    for i in range(labels.shape[0]):
        pos_mask = labels[i] > 0.5
        if pos_mask.any():
            total += float(ranks[i, pos_mask].max())
    return float((total / labels.shape[0] - 1.0) / labels.shape[1])


def compute_mlc_auc(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute top-k multi-label ROC AUC used across IMVMLC benchmarks."""
    n_samples, n_labels = labels.shape
    order = np.argsort(probs, axis=1)[:, ::-1]
    positives = labels > 0.5
    ranked = np.take_along_axis(positives, order, axis=1)
    tp = np.cumsum(ranked, axis=1, dtype=np.float64).sum(axis=0)
    total_pos = float(positives.sum())
    total_neg = float(n_samples * n_labels - total_pos)
    if total_pos <= 0 or total_neg <= 0:
        return 0.0
    fp = n_samples * np.arange(1, n_labels + 1, dtype=np.float64) - tp
    tpr = tp / total_pos
    fpr = fp / total_neg
    span = fpr[-1] - fpr[0]
    if span <= 0:
        return 0.0
    area = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))
    return area / float(span)


def evaluate_all_metrics(logits: torch.Tensor | np.ndarray, labels: torch.Tensor | np.ndarray) -> dict[str, float]:
    """Compute the six reported higher-is-better benchmark metrics and primary mean."""
    logits_np = logits.detach().cpu().numpy() if torch.is_tensor(logits) else np.asarray(logits)
    labels_np = labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    probs = _sigmoid_np(logits_np)
    ap = compute_average_precision(probs, labels_np)
    one_minus_hl = 1.0 - compute_hamming_loss(probs, labels_np)
    one_minus_rl = 1.0 - compute_ranking_loss(probs, labels_np)
    auc = compute_mlc_auc(probs, labels_np)
    one_minus_oe = 1.0 - compute_one_error(probs, labels_np)
    one_minus_cov = 1.0 - compute_coverage(probs, labels_np)
    return {
        "AP": float(ap),
        "1-HL": float(one_minus_hl),
        "1-RL": float(one_minus_rl),
        "AUC": float(auc),
        "1-OE": float(one_minus_oe),
        "1-Cov": float(one_minus_cov),
        "Primary": float((ap + one_minus_rl + auc) / 3.0),
    }


@dataclass(frozen=True)
class ObservedAucState:
    """Cached global top-k ROC statistics over observed labels for exact local updates."""

    coefficients: np.ndarray
    positive_curve: np.ndarray
    selected_curve: np.ndarray
    positive_total: int
    negative_total: int
    numerator: float
    denominator: float
    auc: float


def compute_observed_auc_state(probs: np.ndarray, labels: np.ndarray, observed: np.ndarray) -> ObservedAucState:
    """Compute top-k ROC AUC strictly over observed entries Omega."""
    _, n_labels = labels.shape
    positive = np.zeros(n_labels, dtype=np.float64)
    selected = np.zeros(n_labels, dtype=np.float64)
    positive_total = 0
    negative_total = 0
    ranks = np.arange(1, n_labels + 1)

    for scores, y, mask in zip(probs, labels, observed):
        row_scores = scores[mask]
        row_y = y[mask]
        m = len(row_y)
        if m == 0:
            continue
        ranked = row_y[np.argsort(row_scores)[::-1]]
        prefix = np.concatenate(([0.0], np.cumsum(ranked)))
        count = np.minimum(ranks, m)
        positive += prefix[count]
        selected += count
        pos_i = int(row_y.sum())
        positive_total += pos_i
        negative_total += m - pos_i

    coefficients = np.zeros(n_labels, dtype=np.float64)
    if n_labels > 1:
        step = np.diff(selected)
        coefficients[:-1] += step
        coefficients[1:] += step
    numerator = float(coefficients @ positive + positive[0] ** 2 - positive_total**2) if n_labels else 0.0
    denominator = float(2 * positive_total * (negative_total - selected[0] + positive[0])) if n_labels else 0.0
    auc = numerator / denominator if positive_total > 0 and negative_total > 0 and denominator > 0 else float("nan")
    return ObservedAucState(
        coefficients=coefficients,
        positive_curve=positive,
        selected_curve=selected,
        positive_total=positive_total,
        negative_total=negative_total,
        numerator=numerator,
        denominator=denominator,
        auc=auc,
    )


def evaluate_observed_primary(logits: torch.Tensor | np.ndarray, labels: torch.Tensor | np.ndarray, observed: torch.Tensor | np.ndarray) -> dict[str, float]:
    """Compute M_Omega(Z, Y) = (AP + (1 - RL) + AUC) / 3 over observed entries Omega."""
    logits_np = logits.detach().cpu().numpy() if torch.is_tensor(logits) else np.asarray(logits)
    labels_np = labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    obs_np = (observed.detach().cpu().numpy() if torch.is_tensor(observed) else np.asarray(observed)).astype(bool)
    probs = _sigmoid_np(logits_np)

    ap_list: list[float] = []
    rl_list: list[float] = []
    for scores, y, mask in zip(probs, labels_np, obs_np):
        row_scores = scores[mask]
        row_y = y[mask]
        if row_y.size == 0:
            continue
        ranked = row_y[np.argsort(row_scores)[::-1]]
        n_pos = float(row_y.sum())
        ap_list.append(float((ranked * np.cumsum(ranked) / np.arange(1, row_y.size + 1)).sum() / n_pos) if n_pos > 0 else 0.0)
        pos = row_scores[row_y > 0.5]
        neg = row_scores[row_y <= 0.5]
        rl_list.append(float((neg[:, None] >= pos[None, :]).mean()) if pos.size > 0 and neg.size > 0 else 0.0)

    if not ap_list:
        raise ValueError("Observed primary evaluation requires at least one observed label.")
    auc_state = compute_observed_auc_state(probs, labels_np, obs_np)
    ap = float(np.mean(ap_list))
    one_minus_rl = float(1.0 - np.mean(rl_list))
    auc = float(auc_state.auc) if np.isfinite(auc_state.auc) else 0.0
    return {
        "AP": ap,
        "1-RL": one_minus_rl,
        "AUC": auc,
        "Primary": float((ap + one_minus_rl + auc) / 3.0),
    }


def local_primary_deltas(
    candidate_probs: np.ndarray,
    base_probs: np.ndarray,
    labels: np.ndarray,
    observed: np.ndarray,
    action_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact single-entry AP, (1 - RL), and AUC deltas on observed labels Omega.

    Parameters
    ----------
    candidate_probs : np.ndarray of shape [N, A, C]
    base_probs      : np.ndarray of shape [N, C]
    labels          : np.ndarray of shape [N, C]
    observed        : np.ndarray of shape [N, C], bool
    action_valid    : np.ndarray of shape [N, A], bool

    Returns
    -------
    ap_delta, rl_delta, auc_delta : each np.ndarray of shape [N, A, C]
    """
    n_samples, n_actions, n_labels = candidate_probs.shape
    ap_delta = np.full((n_samples, n_actions, n_labels), np.nan, dtype=np.float64)
    rl_delta = np.full_like(ap_delta, np.nan)
    auc_delta = np.full_like(ap_delta, np.nan)

    row_count = int(observed.any(axis=1).sum())
    if row_count == 0:
        return ap_delta, rl_delta, auc_delta

    auc_state = compute_observed_auc_state(base_probs, labels, observed)
    for i in range(n_samples):
        obs_ids = np.flatnonzero(observed[i])
        m = len(obs_ids)
        if m == 0:
            continue
        scores = base_probs[i, obs_ids]
        y = labels[i, obs_ids]
        old_order = np.argsort(scores)[::-1]
        old_prefix = np.cumsum(y[old_order])

        variants = np.broadcast_to(scores, (n_actions, m, m)).copy()
        diag = np.arange(m)
        variants[:, diag, diag] = candidate_probs[i][:, obs_ids]
        new_order = np.argsort(variants, axis=-1)[..., ::-1]
        new_pos = y[new_order]
        new_prefix = np.cumsum(new_pos, axis=-1)

        n_pos = int(y.sum())
        n_neg = m - n_pos
        ranks = np.arange(1, m + 1)

        if n_pos > 0:
            old_ap = float((y[old_order] * old_prefix / ranks).sum() / n_pos)
            new_ap = (new_pos * new_prefix / ranks).sum(axis=-1) / n_pos
            ap_delta[i][:, obs_ids] = (new_ap - old_ap) / row_count
        else:
            ap_delta[i][:, obs_ids] = 0.0

        if n_pos > 0 and n_neg > 0:
            replacement = candidate_probs[i][:, obs_ids, None]
            is_pos = y > 0.5
            is_neg = ~is_pos
            new_wrong_p = (is_neg[None, None, :] & (scores[None, None, :] >= replacement)).sum(axis=-1)
            new_wrong_n = (is_pos[None, None, :] & (scores[None, None, :] <= replacement)).sum(axis=-1)
            old_wrong_p = (is_neg[None, :] & (scores[None, :] >= scores[:, None])).sum(axis=-1)
            old_wrong_n = (is_pos[None, :] & (scores[None, :] <= scores[:, None])).sum(axis=-1)
            old_wrong = np.where(is_pos, old_wrong_p, old_wrong_n)
            new_wrong = np.where(is_pos[None, :], new_wrong_p, new_wrong_n)
            rl_delta[i][:, obs_ids] = -(new_wrong - old_wrong) / (n_pos * n_neg * row_count)
        else:
            rl_delta[i][:, obs_ids] = 0.0

        if np.isfinite(auc_state.auc):
            delta_prefix = new_prefix - old_prefix
            first_pos = auc_state.positive_curve[0] + delta_prefix[..., 0]
            num = auc_state.numerator + (delta_prefix * auc_state.coefficients[:m]).sum(axis=-1) + first_pos**2 - auc_state.positive_curve[0] ** 2
            den = auc_state.denominator + 2.0 * auc_state.positive_total * delta_prefix[..., 0]
            new_auc = np.full((n_actions, m), np.nan, dtype=np.float64)
            np.divide(num, den, out=new_auc, where=den > 0)
            auc_delta[i][:, obs_ids] = new_auc - auc_state.auc
        else:
            auc_delta[i][:, obs_ids] = 0.0

    for comp in (ap_delta, rl_delta, auc_delta):
        comp[:, 1:] = np.where(action_valid[:, 1:, None], comp[:, 1:], np.nan)
        comp[:, 0] = 0.0
    return ap_delta, rl_delta, auc_delta
