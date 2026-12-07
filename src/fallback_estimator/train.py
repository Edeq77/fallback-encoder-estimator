"""Training loop, GPU/CPU benchmark across feature sets, and ONNX artifact generation."""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch import nn

from .dataset import (
    FEATURE_SETS,
    TARGET_COL,
    FeatureNormalizer,
    SequenceDataset,
    StepDataset,
)
from .models import build_model, count_parameters
from .onnx_export import export_to_onnx, verify_onnx_parity


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters and runtime settings for neural estimator training."""

    window_size: int = 16
    batch_size: int = 256
    epochs: int = 40
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 7
    loss_fn: Literal["mse", "smooth_l1"] = "mse"
    seed: int = 42
    device: str | None = None


@dataclass
class TrainResult:
    """Full training history and test evaluation metrics for one (model, feature_set) run."""

    model_name: str
    feature_set: str
    model: nn.Module
    normalizer: FeatureNormalizer
    train_rmse_history: list[float]
    val_rmse_history: list[float]
    best_epoch: int
    best_val_rmse: float
    test_rmse: float
    test_mae: float
    test_max_error: float
    inference_ms_per_sample: float
    params: int
    device: str


def _resolve_device(device: str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def filter_aligned_rows(df: pd.DataFrame, window_size: int = 16) -> pd.DataFrame:
    """Keep strictly the rows that correspond to valid SequenceDataset window endpoints."""
    if window_size < 1:
        raise ValueError("window_size must be >= 1")

    frames: list[pd.DataFrame] = []
    for _, ep_df in df.groupby("episode_id", sort=True):
        ep_sorted = ep_df.sort_values("step_idx", kind="mergesort")
        if len(ep_sorted) < window_size:
            continue
        step_ids = ep_sorted["step_idx"].to_numpy(dtype=np.int64)
        valid_mask = np.zeros(len(ep_sorted), dtype=bool)
        for end_idx in range(window_size - 1, len(ep_sorted)):
            start_idx = end_idx - window_size + 1
            if int(step_ids[end_idx] - step_ids[start_idx]) == window_size - 1:
                valid_mask[end_idx] = True
        if valid_mask.any():
            frames.append(ep_sorted.iloc[valid_mask])

    if not frames:
        return df.iloc[0:0].copy()
    return pd.concat(frames, axis=0).reset_index(drop=True)


def evaluate_copy_baseline(test_df: pd.DataFrame, window_size: int = 16) -> dict[str, Any]:
    """Evaluate naive copy baseline (FR -> RR) on the exact sequence-aligned test targets."""
    aligned = filter_aligned_rows(test_df, window_size=window_size)
    if len(aligned) == 0:
        raise ValueError("No aligned test rows available for baseline evaluation")
    err = aligned["meas_delta_angle_fr_deg"].to_numpy(dtype=np.float64) - aligned[TARGET_COL].to_numpy(
        dtype=np.float64
    )
    return {
        "model": "Baseline_Copy_FR_to_RR",
        "feature_set": "FR_only",
        "params": 0,
        "best_epoch": 0,
        "best_val_rmse": float("nan"),
        "test_rmse": float(np.sqrt(np.mean(err * err))),
        "test_mae": float(np.mean(np.abs(err))),
        "test_max_error": float(np.max(np.abs(err))),
        "inference_ms_per_sample": 0.0,
        "device": "none",
    }


def measure_single_sample_latency_ms(
    model: nn.Module,
    input_shape: tuple[int, ...],
    n_runs: int = 300,
) -> float:
    """Measure average CPU single-sample inference latency in milliseconds."""
    cpu_model = copy.deepcopy(model).cpu().eval()
    sample = torch.randn((1, *input_shape), dtype=torch.float32)

    with torch.no_grad():
        for _ in range(30):
            _ = cpu_model(sample)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = cpu_model(sample)
        elapsed_s = time.perf_counter() - t0
    return (elapsed_s / n_runs) * 1000.0


def _build_datasets(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    window_size: int,
) -> tuple[
    StepDataset | SequenceDataset,
    StepDataset | SequenceDataset,
    StepDataset | SequenceDataset,
]:
    if getattr(model, "is_sequence_model", False):
        return (
            SequenceDataset(train_df, normalizer, window_size=window_size),
            SequenceDataset(val_df, normalizer, window_size=window_size),
            SequenceDataset(test_df, normalizer, window_size=window_size),
        )

    aligned_val = filter_aligned_rows(val_df, window_size=window_size)
    aligned_test = filter_aligned_rows(test_df, window_size=window_size)
    return (
        StepDataset(train_df, normalizer),
        StepDataset(aligned_val, normalizer),
        StepDataset(aligned_test, normalizer),
    )


def _evaluate_tensor_metrics(
    model: nn.Module,
    x_dev: torch.Tensor,
    y_cpu: np.ndarray,
    normalizer: FeatureNormalizer,
    batch_size: int = 2048,
) -> tuple[float, float, float]:
    """Compute physical RMSE, MAE, and MaxError in deg/step on pre-staged tensors."""
    model.eval()
    preds_list: list[np.ndarray] = []
    n_samples = int(x_dev.shape[0])
    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            pred_norm = model(x_dev[start : start + batch_size]).cpu().numpy()
            preds_list.append(pred_norm)

    pred_radps = np.asarray(
        normalizer.inverse_transform_y(np.concatenate(preds_list, axis=0)),
        dtype=np.float64,
    )
    true_radps = np.asarray(normalizer.inverse_transform_y(y_cpu), dtype=np.float64)
    err = pred_radps - true_radps
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    max_err = float(np.max(np.abs(err)))
    return rmse, mae, max_err


def train_single_model(
    model_name: str,
    feature_set_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: TrainConfig | None = None,
) -> TrainResult:
    """Train one neural estimator on GPU/CPU with early stopping and test evaluation."""
    if feature_set_name not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set_name: {feature_set_name!r}")

    cfg = config or TrainConfig()
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.patience < 1:
        raise ValueError("epochs, batch_size, and patience must be >= 1")
    _seed_everything(cfg.seed)
    device = _resolve_device(cfg.device)

    feature_cols = FEATURE_SETS[feature_set_name]
    normalizer = FeatureNormalizer.fit(train_df, feature_cols)
    model = build_model(
        model_name=model_name,
        input_dim=len(feature_cols),
        window_size=cfg.window_size,
    ).to(device)

    train_ds, val_ds, test_ds = _build_datasets(
        model=model,
        normalizer=normalizer,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        window_size=cfg.window_size,
    )
    if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
        raise ValueError("Datasets must be non-empty after alignment and windowing")

    # Stage compact dataset tensors directly on the target device to avoid Python DataLoader overhead.
    x_train_dev = train_ds.x.to(device)
    y_train_dev = train_ds.y.to(device)
    y_train_cpu = train_ds.y.numpy()
    x_val_dev = val_ds.x.to(device)
    y_val_cpu = val_ds.y.numpy()
    x_test_dev = test_ds.x.to(device)
    y_test_cpu = test_ds.y.numpy()
    n_train = int(x_train_dev.shape[0])

    criterion: nn.Module = nn.SmoothL1Loss() if cfg.loss_fn == "smooth_l1" else nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val_rmse = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improve = 0

    train_rmse_history: list[float] = []
    val_rmse_history: list[float] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, cfg.batch_size):
            batch_idx = perm[start : start + cfg.batch_size]
            xb = x_train_dev[batch_idx]
            yb = y_train_dev[batch_idx]
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

        train_rmse, _, _ = _evaluate_tensor_metrics(model, x_train_dev, y_train_cpu, normalizer)
        val_rmse, _, _ = _evaluate_tensor_metrics(model, x_val_dev, y_val_cpu, normalizer)
        train_rmse_history.append(train_rmse)
        val_rmse_history.append(val_rmse)

        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    test_rmse, test_mae, test_max_error = _evaluate_tensor_metrics(
        model,
        x_test_dev,
        y_test_cpu,
        normalizer,
    )

    cpu_model = model.cpu().eval()
    sample_shape = (
        (cfg.window_size, len(feature_cols))
        if getattr(cpu_model, "is_sequence_model", False)
        else (len(feature_cols),)
    )
    latency_ms = measure_single_sample_latency_ms(cpu_model, sample_shape)

    return TrainResult(
        model_name=model_name,
        feature_set=feature_set_name,
        model=cpu_model,
        normalizer=normalizer,
        train_rmse_history=train_rmse_history,
        val_rmse_history=val_rmse_history,
        best_epoch=best_epoch,
        best_val_rmse=best_val_rmse,
        test_rmse=test_rmse,
        test_mae=test_mae,
        test_max_error=test_max_error,
        inference_ms_per_sample=latency_ms,
        params=count_parameters(cpu_model),
        device=str(device),
    )


def _extract_raw_sample_batch(
    test_df: pd.DataFrame,
    result: TrainResult,
    window_size: int,
    max_samples: int = 8,
) -> np.ndarray:
    """Build unnormalized sample batch matching the winning model's input shape."""
    cols = list(result.normalizer.feature_cols)
    if not getattr(result.model, "is_sequence_model", False):
        aligned = filter_aligned_rows(test_df, window_size=window_size)
        return aligned[cols].to_numpy(dtype=np.float32)[:max_samples]

    windows: list[np.ndarray] = []
    for _, ep_df in test_df.groupby("episode_id", sort=True):
        ep_sorted = ep_df.sort_values("step_idx", kind="mergesort")
        step_ids = ep_sorted["step_idx"].to_numpy(dtype=np.int64)
        raw_x = ep_sorted[cols].to_numpy(dtype=np.float32)
        for end_idx in range(window_size - 1, len(ep_sorted)):
            start_idx = end_idx - window_size + 1
            if int(step_ids[end_idx] - step_ids[start_idx]) == window_size - 1:
                windows.append(raw_x[start_idx : end_idx + 1])
                if len(windows) >= max_samples:
                    return np.stack(windows, axis=0).astype(np.float32)
    if not windows:
        raise ValueError("Unable to extract raw sample batch for ONNX verification")
    return np.stack(windows, axis=0).astype(np.float32)


def run_benchmark(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path,
    config: TrainConfig | None = None,
    model_names: Sequence[str] = ("SingleStepMLP", "WindowMLP", "RecurrentGRU"),
    feature_sets: Sequence[str] = ("F1_encoders_only", "F2_encoders_cmd", "F3_full_control"),
) -> tuple[pd.DataFrame, TrainResult, Path]:
    """Run full benchmark across models and feature sets, export best ONNX, and save artifacts."""
    if not model_names or not feature_sets:
        raise ValueError("model_names and feature_sets must be non-empty")
    cfg = config or TrainConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = [evaluate_copy_baseline(test_df, window_size=cfg.window_size)]
    histories: dict[str, dict[str, list[float]]] = {}
    results: list[TrainResult] = []

    for model_name in model_names:
        for feat_name in feature_sets:
            res = train_single_model(
                model_name=model_name,
                feature_set_name=feat_name,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                config=cfg,
            )
            results.append(res)
            histories[f"{model_name}__{feat_name}"] = {
                "train_rmse": res.train_rmse_history,
                "val_rmse": res.val_rmse_history,
            }
            rows.append(
                {
                    "model": res.model_name,
                    "feature_set": res.feature_set,
                    "params": res.params,
                    "best_epoch": res.best_epoch,
                    "best_val_rmse": res.best_val_rmse,
                    "test_rmse": res.test_rmse,
                    "test_mae": res.test_mae,
                    "test_max_error": res.test_max_error,
                    "inference_ms_per_sample": res.inference_ms_per_sample,
                    "device": res.device,
                }
            )

    best_result = min(results, key=lambda r: r.best_val_rmse)

    metrics_df = pd.DataFrame(rows).sort_values("test_rmse", ascending=True).reset_index(drop=True)
    metrics_df.to_csv(out_dir / "metrics_summary.csv", index=False)

    (out_dir / "training_histories.json").write_text(
        json.dumps(histories, indent=2),
        encoding="utf-8",
    )
    torch.save(best_result.model.state_dict(), out_dir / "best_model.pt")

    onnx_path = export_to_onnx(
        model=best_result.model,
        normalizer=best_result.normalizer,
        output_path=out_dir / "best_estimator.onnx",
        window_size=cfg.window_size,
    )
    sample_raw_x = _extract_raw_sample_batch(test_df, best_result, window_size=cfg.window_size)
    onnx_max_diff = verify_onnx_parity(
        model=best_result.model,
        normalizer=best_result.normalizer,
        onnx_path=onnx_path,
        sample_raw_x=sample_raw_x,
    )

    meta = {
        "model_name": best_result.model_name,
        "feature_set": best_result.feature_set,
        "target_col": TARGET_COL,
        "target_unit": "deg/step",
        "window_size": cfg.window_size,
        "params": best_result.params,
        "best_epoch": best_result.best_epoch,
        "best_val_rmse": best_result.best_val_rmse,
        "test_rmse": best_result.test_rmse,
        "test_mae": best_result.test_mae,
        "test_max_error": best_result.test_max_error,
        "inference_ms_per_sample": best_result.inference_ms_per_sample,
        "device": best_result.device,
        "onnx_max_abs_diff": onnx_max_diff,
        "normalizer": best_result.normalizer.to_dict(),
    }
    (out_dir / "best_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return metrics_df, best_result, onnx_path
