"""Dataset loading, predefined split handling, and leakage-free standardization."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler


@dataclass
class MultiViewSplit:
    """Standardized multi-view split tensors."""

    features: tuple[torch.Tensor, ...]
    labels: torch.Tensor
    view_mask: torch.Tensor
    label_mask: torch.Tensor
    ids: torch.Tensor

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    @property
    def num_views(self) -> int:
        return len(self.features)

    @property
    def num_labels(self) -> int:
        return int(self.labels.shape[1])

    @property
    def input_dims(self) -> list[int]:
        return [int(view.shape[1]) for view in self.features]

    def batch(self, indices: torch.Tensor, device: torch.device) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.as_tensor(indices, dtype=torch.long, device="cpu")
        return (
            tuple(view[idx].to(device) for view in self.features),
            self.labels[idx].to(device),
            self.view_mask[idx].to(device),
            self.label_mask[idx].to(device),
        )


@dataclass
class RawMultiViewDataset:
    """Unnormalized multi-view dataset loaded from MATLAB files or synthesized."""

    labels: np.ndarray
    views: list[np.ndarray]
    folds_data: list[np.ndarray]
    folds_label: list[np.ndarray]
    folds_order: list[np.ndarray]

    @property
    def num_samples(self) -> int:
        return int(self.labels.shape[0])

    @property
    def num_views(self) -> int:
        return len(self.views)

    @property
    def num_labels(self) -> int:
        return int(self.labels.shape[1])

    @property
    def num_splits(self) -> int:
        return len(self.folds_order)


def load_mat_dataset(dataset_path: Path, mask_path: Path | None = None, *, complete: bool = False, num_splits: int = 5, seed: int = 2026) -> RawMultiViewDataset:
    """Load standard benchmark .mat dataset and optional predefined missingness masks."""
    mat = loadmat(str(dataset_path), variable_names=["X", "label"])
    if "X" not in mat or "label" not in mat:
        raise ValueError("Dataset .mat file must contain 'X' and 'label'.")
    labels = np.asarray(mat["label"], dtype=np.float32)
    views = [np.asarray(v, dtype=np.float32) for v in mat["X"].reshape(-1)]
    if labels.ndim != 2 or not views or any(v.ndim != 2 for v in views):
        raise ValueError("Invalid label or view matrix dimensions.")
    if not all(labels.shape[0] in v.shape for v in views):
        labels = labels.T
    n_samples = labels.shape[0]
    views = [v if v.shape[0] == n_samples else v.T for v in views]
    if any(v.shape[0] != n_samples for v in views):
        raise ValueError("View sample counts do not match label count.")
    if np.all(np.isin(labels, [-1.0, 1.0])):
        labels = (labels + 1.0) / 2.0
    if not np.all(np.isin(labels, [0.0, 1.0])):
        raise ValueError("Ground-truth labels must be binary in {0, 1}.")

    n_views, n_labels = len(views), labels.shape[1]
    folds_data: list[np.ndarray] = []
    folds_label: list[np.ndarray] = []
    folds_order: list[np.ndarray] = []

    if mask_path is not None:
        mask_mat = loadmat(str(mask_path), variable_names=["folds_data", "folds_label", "folds_sample_index"])
        for key in ("folds_data", "folds_label", "folds_sample_index"):
            if key not in mask_mat:
                raise ValueError(f"Mask .mat file missing required key: {key}")
        split_count = mask_mat["folds_sample_index"].shape[1]
        for s in range(split_count):
            order = np.asarray(mask_mat["folds_sample_index"][0, s]).reshape(-1).astype(np.int64) - 1
            if complete:
                v_mask = np.ones((n_samples, n_views), dtype=bool)
                l_mask = np.ones((n_samples, n_labels), dtype=bool)
            else:
                v_mask = np.asarray(mask_mat["folds_data"][0, s]).astype(bool)
                l_mask = np.asarray(mask_mat["folds_label"][0, s]).astype(bool)
            folds_data.append(v_mask)
            folds_label.append(l_mask)
            folds_order.append(order)
    else:
        rng = np.random.default_rng(seed)
        for _ in range(num_splits):
            folds_order.append(rng.permutation(n_samples).astype(np.int64))
            folds_data.append(np.ones((n_samples, n_views), dtype=bool))
            folds_label.append(np.ones((n_samples, n_labels), dtype=bool))

    return RawMultiViewDataset(
        labels=labels,
        views=views,
        folds_data=folds_data,
        folds_label=folds_label,
        folds_order=folds_order,
    )


def make_synthetic_dataset(
    num_samples: int = 240,
    num_views: int = 4,
    num_labels: int = 10,
    view_dims: Sequence[int] | None = None,
    view_missing_rate: float = 0.5,
    label_missing_rate: float = 0.5,
    num_splits: int = 2,
    seed: int = 2026,
) -> RawMultiViewDataset:
    """Create a synthetic double-incomplete multi-view multi-label dataset for quick verification."""
    rng = np.random.default_rng(seed)
    dims = list(view_dims) if view_dims is not None else [24 + 8 * v for v in range(num_views)]
    latent = rng.normal(0.0, 1.0, size=(num_samples, 16)).astype(np.float32)
    label_weights = rng.normal(0.0, 1.2, size=(16, num_labels)).astype(np.float32)
    probs = 1.0 / (1.0 + np.exp(-(latent @ label_weights - 0.5)))
    labels = (rng.uniform(0.0, 1.0, size=probs.shape) < probs).astype(np.float32)
    # Guarantee every sample has at least one positive and one negative label.
    for i in range(num_samples):
        if labels[i].sum() == 0:
            labels[i, rng.integers(0, num_labels)] = 1.0
        elif labels[i].sum() == num_labels:
            labels[i, rng.integers(0, num_labels)] = 0.0

    views: list[np.ndarray] = []
    for v, dim in enumerate(dims):
        proj = rng.normal(0.0, 0.8, size=(16, dim)).astype(np.float32)
        view_specific = rng.normal(0.0, 0.35 + 0.1 * v, size=(num_samples, dim)).astype(np.float32)
        views.append(latent @ proj + view_specific)

    folds_data: list[np.ndarray] = []
    folds_label: list[np.ndarray] = []
    folds_order: list[np.ndarray] = []
    for _ in range(num_splits):
        order = rng.permutation(num_samples).astype(np.int64)
        v_mask = rng.uniform(0.0, 1.0, size=(num_samples, num_views)) >= view_missing_rate
        for i in range(num_samples):
            if not v_mask[i].any():
                v_mask[i, rng.integers(0, num_views)] = True
        for v in range(num_views):
            if not v_mask[:, v].any():
                v_mask[rng.integers(0, num_samples), v] = True
        l_mask = rng.uniform(0.0, 1.0, size=(num_samples, num_labels)) >= label_missing_rate
        for i in range(num_samples):
            if not l_mask[i].any():
                l_mask[i, rng.integers(0, num_labels)] = True
        folds_data.append(v_mask)
        folds_label.append(l_mask)
        folds_order.append(order)

    return RawMultiViewDataset(
        labels=labels,
        views=views,
        folds_data=folds_data,
        folds_label=folds_label,
        folds_order=folds_order,
    )


def fit_and_transform_views(
    views: list[np.ndarray],
    view_mask: np.ndarray,
    fit_ids: np.ndarray,
    subsets: dict[str, np.ndarray],
) -> tuple[dict[str, tuple[torch.Tensor, ...]], list[dict[str, np.ndarray]]]:
    """Fit per-view StandardScaler strictly on observed fit_ids and zero-fill missing views."""
    transformed: dict[str, list[torch.Tensor]] = {name: [] for name in subsets}
    scaler_states: list[dict[str, np.ndarray]] = []
    for v, view in enumerate(views):
        observed_fit = fit_ids[view_mask[fit_ids, v]]
        if observed_fit.size == 0:
            raise ValueError(f"View {v} has no observed training samples.")
        scaler = StandardScaler().fit(view[observed_fit])
        scaler_states.append(
            {
                "mean": scaler.mean_.astype(np.float64),
                "scale": scaler.scale_.astype(np.float64),
                "var": scaler.var_.astype(np.float64),
            }
        )
        for name, ids in subsets.items():
            visible = view_mask[ids, v]
            safe = np.where(visible[:, None], view[ids], 0.0)
            normed = scaler.transform(safe).astype(np.float32)
            normed[~visible] = 0.0
            transformed[name].append(torch.from_numpy(normed))
    return {name: tuple(tensors) for name, tensors in transformed.items()}, scaler_states


def apply_saved_scalers(
    views: list[np.ndarray],
    view_mask: np.ndarray,
    ids: np.ndarray,
    scaler_states: list[dict[str, np.ndarray]],
) -> tuple[torch.Tensor, ...]:
    """Apply previously saved training scalers to an evaluation subset."""
    out: list[torch.Tensor] = []
    for v, (view, state) in enumerate(zip(views, scaler_states)):
        visible = view_mask[ids, v]
        safe = np.where(visible[:, None], view[ids], 0.0)
        scale = np.where(state["scale"] == 0.0, 1.0, state["scale"])
        normed = ((safe - state["mean"]) / scale).astype(np.float32)
        normed[~visible] = 0.0
        out.append(torch.from_numpy(normed))
    return tuple(out)


def build_outer_splits(
    dataset: RawMultiViewDataset,
    split_index: int,
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> tuple[dict[str, MultiViewSplit], list[dict[str, np.ndarray]]]:
    """Build train, validation, and test splits for one predefined partition."""
    if not 0 <= split_index < dataset.num_splits:
        raise ValueError(f"split_index {split_index} out of range [0, {dataset.num_splits}).")
    order = dataset.folds_order[split_index]
    view_mask = dataset.folds_data[split_index]
    label_mask = dataset.folds_label[split_index]

    n_samples = dataset.num_samples
    n_train = ceil(n_samples * train_ratio)
    n_val = ceil(n_samples * val_ratio)
    if n_train + n_val >= n_samples:
        raise ValueError("Invalid train/validation ratios leaving no test samples.")

    subsets = {
        "train": order[:n_train],
        "val": order[n_train : n_train + n_val],
        "test": order[n_train + n_val :],
    }
    norm_views, scaler_states = fit_and_transform_views(dataset.views, view_mask, subsets["train"], subsets)

    splits: dict[str, MultiViewSplit] = {}
    for name, ids in subsets.items():
        splits[name] = MultiViewSplit(
            features=norm_views[name],
            labels=torch.from_numpy(dataset.labels[ids].copy()),
            view_mask=torch.from_numpy(view_mask[ids].copy()),
            label_mask=torch.from_numpy(label_mask[ids].copy()),
            ids=torch.from_numpy(ids.copy()),
        )
    return splits, scaler_states


def build_internal_partitions(num_train: int, num_internal_splits: int = 3, seed: int = 2026) -> list[dict[str, np.ndarray]]:
    """Create K disjoint holdout partitions inside the outer training set (Algorithm 1)."""
    if num_internal_splits < 2:
        raise ValueError("num_internal_splits must be at least 2.")
    if num_train < num_internal_splits * 4:
        raise ValueError("Training set too small for internal splitting.")
    holdouts = np.array_split(np.random.default_rng(seed).permutation(num_train), num_internal_splits)
    partitions: list[dict[str, np.ndarray]] = []
    for k, holdout in enumerate(holdouts):
        pool = np.setdiff1d(np.arange(num_train), holdout)
        pool = np.random.default_rng(seed + k).permutation(pool)
        n_dev = max(1, int(ceil(0.1 * len(pool))))
        partitions.append({"train": pool[n_dev:], "val": pool[:n_dev], "holdout": holdout})
    return partitions


def build_internal_splits(
    dataset: RawMultiViewDataset,
    split_index: int,
    outer_train_ids: np.ndarray,
    partition: dict[str, np.ndarray],
) -> dict[str, MultiViewSplit]:
    """Build leakage-free inner train/val/holdout splits with fit-only standardization."""
    view_mask = dataset.folds_data[split_index]
    label_mask = dataset.folds_label[split_index]
    subsets = {name: outer_train_ids[idx] for name, idx in partition.items()}
    norm_views, _ = fit_and_transform_views(dataset.views, view_mask, subsets["train"], subsets)
    return {
        name: MultiViewSplit(
            features=norm_views[name],
            labels=torch.from_numpy(dataset.labels[ids].copy()),
            view_mask=torch.from_numpy(view_mask[ids].copy()),
            label_mask=torch.from_numpy(label_mask[ids].copy()),
            ids=torch.from_numpy(ids.copy()),
        )
        for name, ids in subsets.items()
    }
