"""Configuration, determinism, and reporting utilities."""

from __future__ import annotations

import csv
import json
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(default_path: Path, dataset_path: Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load default YAML config and merge optional dataset config and CLI overrides."""
    with Path(default_path).open("r", encoding="utf-8") as stream:
        config: dict[str, Any] = yaml.safe_load(stream) or {}
    if dataset_path is not None:
        with Path(dataset_path).open("r", encoding="utf-8") as stream:
            dataset_cfg = yaml.safe_load(stream) or {}
        config.update(dataset_cfg)
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                config[key] = value
    return config


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve target compute device."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available.")
    return device


def autocast_context(device: torch.device, precision: str):
    """Return an autocast context for supported mixed precision settings."""
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "cuda" and precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def save_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=False)


def load_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def summarize_split_metrics(per_split: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Compute mean and sample standard deviation across splits."""
    if not per_split:
        return {}
    summary: dict[str, dict[str, float]] = {}
    for metric_name in per_split[0]:
        values = np.asarray([row[metric_name] for row in per_split], dtype=np.float64)
        summary[metric_name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "n": int(len(values)),
        }
    return summary


def save_metrics_csv(path: Path, dataset_name: str, summary: dict[str, dict[str, float]]) -> None:
    """Export aggregated multi-split metrics to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "metric", "mean", "std", "n"])
        for metric_name, stats in summary.items():
            writer.writerow([dataset_name, metric_name, f"{stats['mean']:.6f}", f"{stats['std']:.6f}", stats["n"]])
