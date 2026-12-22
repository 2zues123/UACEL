"""Standalone frozen-checkpoint evaluation CLI for UACEL."""

from __future__ import annotations

import argparse
from pathlib import Path

from uacel.data import load_mat_dataset, make_synthetic_dataset
from uacel.pipeline import evaluate_checkpoint
from uacel.utils import load_config, resolve_device, save_json, summarize_split_metrics

REPO_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved UACEL split checkpoints on held-out test splits.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Training output directory containing split_*/checkpoint.pt.")
    parser.add_argument("--dataset", type=str, choices=["corel5k", "pascal07", "iaprtc12", "espgame", "mirflickr"], default="pascal07")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--mask-file", type=str, default=None)
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    checkpoints = sorted(args.run_dir.glob("split_*/checkpoint.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under {args.run_dir}")

    if args.synthetic:
        dataset = make_synthetic_dataset(num_splits=len(checkpoints))
    else:
        cfg = load_config(REPO_ROOT / "configs" / "default.yaml", REPO_ROOT / "configs" / f"{args.dataset}.yaml")
        mat_path = args.data_dir / cfg["dataset_file"]
        mask_name = args.mask_file or cfg.get("mask_file")
        mask_path = (args.data_dir / mask_name) if mask_name else None
        dataset = load_mat_dataset(mat_path, mask_path, complete=args.complete)

    rows = []
    for ckpt_path in checkpoints:
        metrics = evaluate_checkpoint(ckpt_path, dataset, device)
        rows.append(metrics)
        print(
            f"[{ckpt_path.parent.name}] "
            f"AP={metrics['AP']:.4f}  1-HL={metrics['1-HL']:.4f}  1-RL={metrics['1-RL']:.4f}  "
            f"AUC={metrics['AUC']:.4f}  1-OE={metrics['1-OE']:.4f}  1-Cov={metrics['1-Cov']:.4f}"
        )

    summary = summarize_split_metrics(rows)
    save_json(args.run_dir / "eval_summary.json", summary)
    print("\n=== Test Mean ± Std ===")
    for metric in ("AP", "1-HL", "1-RL", "AUC", "1-OE", "1-Cov"):
        st = summary[metric]
        print(f"  {metric:5s}: {st['mean']:.4f} ± {st['std']:.4f}")


if __name__ == "__main__":
    main()
