"""End-to-end CLI pipeline: synthetic data generation, training, ONNX export, and plots."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from fallback_estimator.dataset import (
    FEATURE_SETS,
    TARGET_COL,
    generate_and_save_dataset,
    load_clean_dataframe,
)
from fallback_estimator.train import TrainConfig, run_benchmark
from fallback_estimator.types import RoverConfig
from fallback_estimator.visualize import generate_all_plots


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the full estimation and plotting pipeline."""
    parser = argparse.ArgumentParser(
        description="Run synthetic rover data generation, PyTorch benchmark, ONNX export, and plots."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--n-train", type=int, default=80)
    parser.add_argument("--n-val", type=int, default=15)
    parser.add_argument("--n-test", type=int, default=15)
    parser.add_argument("--duration-s", type=float, default=12.0)
    parser.add_argument("--window-size", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--encoder-bits",
        type=int,
        default=12,
        help="Encoder resolution in bits (e.g. 8, 12, 14).",
    )
    parser.add_argument(
        "--angle-noise-deg",
        type=float,
        default=0.05,
        help="Gaussian white noise std on wheel angle in degrees.",
    )
    parser.add_argument(
        "--skip-data",
        action="store_true",
        help="Reuse existing train/val/test CSV files in <output-dir>/data.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Skip data generation and training, regenerate plots from <output-dir>.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast smoke configuration (6/3/3 episodes, 4 s each, 5 epochs).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the configured pipeline and return exit code."""
    args = parse_args(argv)
    out_dir: Path = args.output_dir
    data_dir = out_dir / "data"
    rover_cfg = RoverConfig(
        encoder_bits=args.encoder_bits,
        angle_noise_deg=args.angle_noise_deg,
    )

    if args.quick:
        args.n_train = 6
        args.n_val = 3
        args.n_test = 3
        args.duration_s = 4.0
        args.epochs = 5
        args.patience = 3

    if not args.plots_only:
        if args.skip_data:
            csv_paths = {
                "train": data_dir / "train.csv",
                "val": data_dir / "val.csv",
                "test": data_dir / "test.csv",
            }
            for split_name, path in csv_paths.items():
                if not path.exists():
                    raise FileNotFoundError(
                        f"Missing {split_name} CSV at {path} with --skip-data enabled"
                    )
        else:
            print(
                f"[1/3] Generating synthetic episodes ({args.n_train}/{args.n_val}/{args.n_test}, "
                f"{args.duration_s:.1f} s each, bits={rover_cfg.encoder_bits}, "
                f"noise={rover_cfg.angle_noise_deg:.3f} deg) -> {data_dir}"
            )
            csv_paths = generate_and_save_dataset(
                output_dir=data_dir,
                n_train=args.n_train,
                n_val=args.n_val,
                n_test=args.n_test,
                duration_s=args.duration_s,
                config=rover_cfg,
                seed=args.seed,
            )

        req_cols = [*FEATURE_SETS["F3_full_control"], TARGET_COL]
        train_df = load_clean_dataframe(csv_paths["train"], required_cols=req_cols)
        val_df = load_clean_dataframe(csv_paths["val"], required_cols=req_cols)
        test_df = load_clean_dataframe(csv_paths["test"], required_cols=req_cols)

        train_cfg = TrainConfig(
            window_size=args.window_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            patience=args.patience,
            lr=args.lr,
            seed=args.seed,
            device=args.device,
        )
        print(f"[2/3] Training benchmark (epochs={train_cfg.epochs}, window={train_cfg.window_size})")
        metrics_df, best_res, onnx_path = run_benchmark(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            output_dir=out_dir,
            config=train_cfg,
        )
        print(
            f"Best model: {best_res.model_name} + {best_res.feature_set} | "
            f"test_rmse={best_res.test_rmse:.4f} deg/step | device={best_res.device} | "
            f"onnx={onnx_path}"
        )
        print(metrics_df[["model", "feature_set", "test_rmse", "test_mae"]].to_string(index=False))

    print(f"[3/3] Generating plots (dpi={args.dpi}) -> {out_dir / 'plots'}")
    plot_paths = generate_all_plots(output_dir=out_dir, config=rover_cfg, dpi=args.dpi)
    for name, path in plot_paths.items():
        print(f"  - {name}: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
