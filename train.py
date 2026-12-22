"""Main CLI entrypoint for training and evaluating UACEL across predefined splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from uacel.data import load_mat_dataset, make_synthetic_dataset
from uacel.pipeline import run_split
from uacel.utils import load_config, resolve_device, save_json, save_metrics_csv, summarize_split_metrics

REPO_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate UACEL on incomplete multi-view multi-label data.")
    parser.add_argument("--dataset", type=str, choices=["corel5k", "pascal07", "iaprtc12", "espgame", "mirflickr"], default="pascal07")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing .mat benchmark and mask files.")
    parser.add_argument("--mask-file", type=str, default=None, help="Override mask .mat filename (e.g., for missingness sweeps).")
    parser.add_argument("--complete", action="store_true", help="Evaluate under 0% missingness (complete observations).")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/run"), help="Directory to store checkpoints and metrics.")
    parser.add_argument("--splits", nargs="+", type=int, default=None, help="Predefined split indices to run (default: 0 1 2 3 4).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=None)

    # Hyperparameter overrides
    parser.add_argument("--lambda-anchor", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--base-epochs", type=int, default=None)
    parser.add_argument("--ccrl-epochs", type=int, default=None)
    parser.add_argument("--geocomp-epochs", type=int, default=None)
    parser.add_argument("--policy-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)

    # Ablation switches matching Table 4
    parser.add_argument("--no-anchor", action="store_true", help="Disable classifier-anchor constraint L_anchor.")
    parser.add_argument("--no-ccrl", action="store_true", help="Disable CCRL module.")
    parser.add_argument("--no-geocomp", action="store_true", help="Disable GeoComp module.")
    parser.add_argument("--no-utility", action="store_true", help="Disable utility-aware soft execution policy.")

    # Quick synthetic verification mode
    parser.add_argument("--synthetic", action="store_true", help="Run on a small synthetic dataset without external .mat files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    default_cfg = REPO_ROOT / "configs" / "default.yaml"
    dataset_cfg = None if args.synthetic else (REPO_ROOT / "configs" / f"{args.dataset}.yaml")
    overrides = {
        "seed": args.seed,
        "lambda_anchor": args.lambda_anchor,
        "gamma": args.gamma,
        "base_epochs": args.base_epochs,
        "ccrl_epochs": args.ccrl_epochs,
        "geocomp_epochs": args.geocomp_epochs,
        "policy_epochs": args.policy_epochs,
        "batch_size": args.batch_size,
        "use_anchor": False if args.no_anchor else None,
        "use_ccrl": False if args.no_ccrl else None,
        "use_geocomp": False if args.no_geocomp else None,
        "use_utility": False if args.no_utility else None,
    }
    config = load_config(default_cfg, dataset_cfg, overrides)
    if args.splits is not None:
        config["splits"] = args.splits

    device = resolve_device(args.device)
    if args.synthetic:
        dataset_name = "synthetic"
        dataset = make_synthetic_dataset(seed=int(config["seed"]), num_splits=len(config["splits"]))
    else:
        dataset_name = args.dataset
        mat_path = args.data_dir / config["dataset_file"]
        mask_name = args.mask_file or config.get("mask_file")
        mask_path = (args.data_dir / mask_name) if mask_name else None
        dataset = load_mat_dataset(mat_path, mask_path, complete=args.complete, seed=int(config["seed"]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "config.json", config)

    split_results = []
    for split_idx in config["splits"]:
        res = run_split(dataset, int(split_idx), config, args.output_dir, device)
        split_results.append(res)
        m = res["test_uacel"]
        print(
            f"[{dataset_name} | split {split_idx}] "
            f"AP={m['AP']:.4f}  1-HL={m['1-HL']:.4f}  1-RL={m['1-RL']:.4f}  "
            f"AUC={m['AUC']:.4f}  1-OE={m['1-OE']:.4f}  1-Cov={m['1-Cov']:.4f}"
        )

    summary = {
        "dataset": dataset_name,
        "complete": bool(args.complete),
        "splits": config["splits"],
        "test_uacel": summarize_split_metrics([r["test_uacel"] for r in split_results]),
        "test_predictor": summarize_split_metrics([r["test_predictor"] for r in split_results]),
    }
    save_json(args.output_dir / "summary.json", summary)
    save_metrics_csv(args.output_dir / "summary.csv", dataset_name, summary["test_uacel"])

    print("\n=== Mean ± Std across splits ===")
    for metric in ("AP", "1-HL", "1-RL", "AUC", "1-OE", "1-Cov"):
        st = summary["test_uacel"][metric]
        print(f"  {metric:5s}: {st['mean']:.4f} ± {st['std']:.4f}")


if __name__ == "__main__":
    main()
