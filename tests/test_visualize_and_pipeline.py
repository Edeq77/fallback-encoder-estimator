"""Unit and CLI smoke tests for visualization plots, closed-loop callback, and run_pipeline."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

from fallback_estimator.dataset import (
    FEATURE_SETS,
    TARGET_COL,
    FeatureNormalizer,
    generate_and_save_dataset,
    load_clean_dataframe,
)
from fallback_estimator.models import build_model
from fallback_estimator.synthetic import simulate_closed_loop_fault
from fallback_estimator.train import TrainConfig, run_benchmark
from fallback_estimator.types import DriveProfile, EncoderFaultType
from fallback_estimator.visualize import generate_all_plots, make_online_estimator_fn

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_online_estimator_fn_closed_loop_modes(tmp_path: Path) -> None:
    paths = generate_and_save_dataset(
        output_dir=tmp_path / "data",
        n_train=2,
        n_val=1,
        n_test=1,
        duration_s=1.0,
        seed=15,
    )
    cols = FEATURE_SETS["F2_encoders_cmd"]
    train_df = load_clean_dataframe(paths["train"], [*cols, TARGET_COL])
    norm = FeatureNormalizer.fit(train_df, cols)

    for model_name in ("SingleStepMLP", "RecurrentGRU"):
        model = build_model(model_name, input_dim=len(cols), window_size=16).eval()
        est_fn = make_online_estimator_fn(model, norm, window_size=16)
        assert est_fn([]) == 0.0

        steps = simulate_closed_loop_fault(
            duration_s=2.0,
            profile=DriveProfile.SINE_SLALOM,
            fault_wheel_idx=3,
            fault_type=EncoderFaultType.STUCK_ZERO,
            fault_start_s=1.0,
            mode="fallback_estimator",
            estimator_fn=est_fn,
            seed=23,
        )
        assert len(steps) == 100
        assert all(math.isfinite(s.pid_outputs[3]) for s in steps)
        assert all(math.isfinite(s.true_wheel_radps[3]) for s in steps)


def test_generate_all_plots_creates_four_valid_pngs(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    paths = generate_and_save_dataset(
        output_dir=data_dir,
        n_train=4,
        n_val=2,
        n_test=2,
        duration_s=1.2,
        seed=19,
    )
    req_cols = [*FEATURE_SETS["F3_full_control"], TARGET_COL]
    train_df = load_clean_dataframe(paths["train"], req_cols)
    val_df = load_clean_dataframe(paths["val"], req_cols)
    test_df = load_clean_dataframe(paths["test"], req_cols)

    cfg = TrainConfig(window_size=16, batch_size=32, epochs=2, patience=2, device="cpu")
    run_benchmark(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        output_dir=out_dir,
        config=cfg,
        model_names=("SingleStepMLP", "RecurrentGRU"),
        feature_sets=("F1_encoders_only", "F2_encoders_cmd"),
    )

    plot_paths = generate_all_plots(out_dir, dpi=100)
    expected_files = {
        "01_quantization_and_noise.png",
        "02_wheel_estimation_comparison.png",
        "03_closed_loop_pid_recovery.png",
        "04_benchmark_features_and_models.png",
    }
    assert {p.name for p in plot_paths.values()} == expected_files
    for p in plot_paths.values():
        assert p.exists()
        raw = p.read_bytes()
        assert len(raw) > 10_000
        assert raw[:8] == PNG_SIGNATURE


def test_run_pipeline_cli_quick_and_plots_only(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    script_path = project_root / "scripts" / "run_pipeline.py"
    out_dir = tmp_path / "cli_out"

    res_quick = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--quick",
            "--device",
            "cpu",
            "--dpi",
            "100",
            "--encoder-bits",
            "10",
            "--angle-noise-deg",
            "0.10",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_quick.returncode == 0, f"stderr:\n{res_quick.stderr}\nstdout:\n{res_quick.stdout}"

    for rel in (
        "data/train.csv",
        "data/val.csv",
        "data/test.csv",
        "metrics_summary.csv",
        "best_estimator.onnx",
        "best_model_meta.json",
        "plots/01_quantization_and_noise.png",
        "plots/02_wheel_estimation_comparison.png",
        "plots/03_closed_loop_pid_recovery.png",
        "plots/04_benchmark_features_and_models.png",
    ):
        assert (out_dir / rel).exists(), f"Missing expected artifact: {rel}"

    res_plots = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--plots-only",
            "--dpi",
            "100",
            "--encoder-bits",
            "10",
            "--angle-noise-deg",
            "0.10",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_plots.returncode == 0, f"stderr:\n{res_plots.stderr}\nstdout:\n{res_plots.stdout}"
