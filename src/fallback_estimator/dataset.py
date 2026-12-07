"""Pandas CSV pipeline, feature selection, anti-leakage normalization, and PyTorch datasets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .synthetic import generate_multi_episode_runs
from .types import RoverConfig, WheelTelemetryStep

TARGET_COL = "true_delta_angle_rr_deg"

FEATURE_SETS: dict[str, list[str]] = {
    "F1_encoders_only": [
        "meas_delta_angle_fl_deg",
        "meas_delta_angle_fr_deg",
        "meas_delta_angle_rl_deg",
    ],
    "F2_encoders_cmd": [
        "meas_delta_angle_fl_deg",
        "meas_delta_angle_fr_deg",
        "meas_delta_angle_rl_deg",
        "cmd_linear_mps",
        "cmd_angular_rps",
    ],
    "F3_full_control": [
        "meas_delta_angle_fl_deg",
        "meas_delta_angle_fr_deg",
        "meas_delta_angle_rl_deg",
        "cmd_linear_mps",
        "cmd_angular_rps",
        "pid_u_fl",
        "pid_u_fr",
        "pid_u_rl",
        "target_delta_angle_rr_deg",
    ],
}

FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset(
    {
        "true_w_rr",
        "meas_w_rr",
        "true_delta_angle_rr_deg",
        "meas_delta_angle_rr_deg",
        "pid_u_rr",
        "true_angle_rr_deg",
        "quant_angle_rr_deg",
    }
)


def validate_feature_cols(feature_cols: Sequence[str]) -> None:
    """Reject any feature column that leaks ground-truth or faulty RR encoder signals."""
    leaked = FORBIDDEN_FEATURE_COLS.intersection(feature_cols)
    if leaked:
        raise ValueError(f"Data leakage detected in feature_cols: {sorted(leaked)}")


def steps_to_dataframe(steps: Sequence[WheelTelemetryStep]) -> pd.DataFrame:
    """Convert telemetry steps into a flat Pandas DataFrame."""
    rows: list[dict[str, Any]] = []
    step_counters: dict[int, int] = {}

    for step in steps:
        ep_id = step.episode_id
        step_idx = step_counters.get(ep_id, 0)
        step_counters[ep_id] = step_idx + 1

        rows.append(
            {
                "episode_id": ep_id,
                "step_idx": step_idx,
                "t_s": step.t_s,
                "profile": step.profile,
                "fault_type": step.fault_type.value,
                "faulty_wheel_idx": step.faulty_wheel_idx,
                "cmd_linear_mps": step.cmd_linear_mps,
                "cmd_angular_rps": step.cmd_angular_rps,
                "target_w_fl": step.target_wheel_radps[0],
                "target_w_fr": step.target_wheel_radps[1],
                "target_w_rl": step.target_wheel_radps[2],
                "target_w_rr": step.target_wheel_radps[3],
                "true_w_fl": step.true_wheel_radps[0],
                "true_w_fr": step.true_wheel_radps[1],
                "true_w_rl": step.true_wheel_radps[2],
                "true_w_rr": step.true_wheel_radps[3],
                "meas_w_fl": step.measured_wheel_radps[0],
                "meas_w_fr": step.measured_wheel_radps[1],
                "meas_w_rl": step.measured_wheel_radps[2],
                "meas_w_rr": step.measured_wheel_radps[3],
                "true_angle_fl_deg": step.true_angle_deg[0],
                "true_angle_fr_deg": step.true_angle_deg[1],
                "true_angle_rl_deg": step.true_angle_deg[2],
                "true_angle_rr_deg": step.true_angle_deg[3],
                "quant_angle_fl_deg": step.quantized_angle_deg[0],
                "quant_angle_fr_deg": step.quantized_angle_deg[1],
                "quant_angle_rl_deg": step.quantized_angle_deg[2],
                "quant_angle_rr_deg": step.quantized_angle_deg[3],
                "target_delta_angle_fl_deg": step.target_delta_angle_deg[0],
                "target_delta_angle_fr_deg": step.target_delta_angle_deg[1],
                "target_delta_angle_rl_deg": step.target_delta_angle_deg[2],
                "target_delta_angle_rr_deg": step.target_delta_angle_deg[3],
                "true_delta_angle_fl_deg": step.true_delta_angle_deg[0],
                "true_delta_angle_fr_deg": step.true_delta_angle_deg[1],
                "true_delta_angle_rl_deg": step.true_delta_angle_deg[2],
                "true_delta_angle_rr_deg": step.true_delta_angle_deg[3],
                "meas_delta_angle_fl_deg": step.measured_delta_angle_deg[0],
                "meas_delta_angle_fr_deg": step.measured_delta_angle_deg[1],
                "meas_delta_angle_rl_deg": step.measured_delta_angle_deg[2],
                "meas_delta_angle_rr_deg": step.measured_delta_angle_deg[3],
                "pid_u_fl": step.pid_outputs[0],
                "pid_u_fr": step.pid_outputs[1],
                "pid_u_rl": step.pid_outputs[2],
                "pid_u_rr": step.pid_outputs[3],
                "imu_yaw_rps": step.imu_yaw_rps,
            }
        )

    return pd.DataFrame(rows)


def generate_and_save_dataset(
    output_dir: str | Path,
    n_train: int = 80,
    n_val: int = 15,
    n_test: int = 15,
    duration_s: float = 12.0,
    config: RoverConfig | None = None,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate disjoint run-level train/val/test episodes and save them to CSV via Pandas."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg = config or RoverConfig()

    splits = (
        ("train", n_train, 0, seed),
        ("val", n_val, n_train, seed + 10_000),
        ("test", n_test, n_train + n_val, seed + 20_000),
    )

    saved_paths: dict[str, Path] = {}
    for split_name, n_eps, start_ep_id, split_seed in splits:
        runs = generate_multi_episode_runs(
            n_episodes=n_eps,
            duration_s=duration_s,
            config=cfg,
            base_seed=split_seed,
            start_episode_id=start_ep_id,
        )
        flat_steps = [step for run in runs for step in run]
        df = steps_to_dataframe(flat_steps)
        csv_path = out_path / f"{split_name}.csv"
        df.to_csv(csv_path, index=False)
        saved_paths[split_name] = csv_path

    return saved_paths


def load_clean_dataframe(
    csv_path: str | Path,
    required_cols: Sequence[str] | None = None,
    check_leakage: bool = True,
) -> pd.DataFrame:
    """Load CSV with Pandas and drop rows containing NaN/inf only in required model columns."""
    df = pd.read_csv(csv_path)
    cols = (
        list(required_cols)
        if required_cols is not None
        else [*FEATURE_SETS["F3_full_control"], TARGET_COL]
    )
    if check_leakage:
        validate_feature_cols(c for c in cols if c != TARGET_COL)

    clean = df.replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(subset=cols).reset_index(drop=True)
    return clean


@dataclass(frozen=True)
class FeatureNormalizer:
    """Z-score normalizer fitted strictly on training split features and target."""

    feature_cols: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    target_mean: float
    target_std: float

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        feature_cols: Sequence[str],
        target_col: str = TARGET_COL,
    ) -> FeatureNormalizer:
        """Fit mean and std on training DataFrame only."""
        validate_feature_cols(feature_cols)
        cols = tuple(feature_cols)
        x = train_df[list(cols)].to_numpy(dtype=np.float32)
        y = train_df[target_col].to_numpy(dtype=np.float32)

        mean = x.mean(axis=0).astype(np.float32)
        std = np.maximum(x.std(axis=0), 1e-6).astype(np.float32)
        t_mean = float(y.mean())
        t_std = float(max(float(y.std()), 1e-6))

        return cls(
            feature_cols=cols,
            mean=mean,
            std=std,
            target_mean=t_mean,
            target_std=t_std,
        )

    def transform_x(self, x: np.ndarray) -> np.ndarray:
        """Standardize input features."""
        return ((x.astype(np.float32) - self.mean) / self.std).astype(np.float32)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        """Standardize target angle increment (deg/step)."""
        return ((y.astype(np.float32) - self.target_mean) / self.target_std).astype(np.float32)

    def inverse_transform_y(self, y_norm: np.ndarray | float) -> np.ndarray | float:
        """Convert normalized model prediction back to deg/step."""
        return y_norm * self.target_std + self.target_mean

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalizer statistics to JSON-compatible dict."""
        return {
            "feature_cols": list(self.feature_cols),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "target_mean": self.target_mean,
            "target_std": self.target_std,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FeatureNormalizer:
        """Deserialize normalizer statistics from dict."""
        return cls(
            feature_cols=tuple(payload["feature_cols"]),
            mean=np.array(payload["mean"], dtype=np.float32),
            std=np.array(payload["std"], dtype=np.float32),
            target_mean=float(payload["target_mean"]),
            target_std=float(payload["target_std"]),
        )


class StepDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Single-step PyTorch dataset returning (features[D], target[1])."""

    def __init__(
        self,
        df: pd.DataFrame,
        normalizer: FeatureNormalizer,
        target_col: str = TARGET_COL,
        normalize_target: bool = True,
    ) -> None:
        raw_x = df[list(normalizer.feature_cols)].to_numpy(dtype=np.float32)
        raw_y = df[target_col].to_numpy(dtype=np.float32)

        x_arr = normalizer.transform_x(raw_x)
        y_arr = normalizer.transform_y(raw_y) if normalize_target else raw_y

        self.x = torch.from_numpy(x_arr)
        self.y = torch.from_numpy(y_arr.reshape(-1, 1))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class SequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding-window PyTorch dataset grouped strictly within each episode_id."""

    def __init__(
        self,
        df: pd.DataFrame,
        normalizer: FeatureNormalizer,
        window_size: int = 16,
        target_col: str = TARGET_COL,
        normalize_target: bool = True,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = window_size

        windows_x: list[np.ndarray] = []
        windows_y: list[float] = []

        for _, ep_df in df.groupby("episode_id", sort=True):
            ep_sorted = ep_df.sort_values("step_idx", kind="mergesort")
            step_ids = ep_sorted["step_idx"].to_numpy(dtype=np.int64)
            raw_x = ep_sorted[list(normalizer.feature_cols)].to_numpy(dtype=np.float32)
            raw_y = ep_sorted[target_col].to_numpy(dtype=np.float32)

            if len(ep_sorted) < window_size:
                continue

            x_norm = normalizer.transform_x(raw_x)
            y_arr = normalizer.transform_y(raw_y) if normalize_target else raw_y

            for end_idx in range(window_size - 1, len(ep_sorted)):
                start_idx = end_idx - window_size + 1
                if int(step_ids[end_idx] - step_ids[start_idx]) != window_size - 1:
                    continue
                windows_x.append(x_norm[start_idx : end_idx + 1])
                windows_y.append(float(y_arr[end_idx]))

        if windows_x:
            self.x = torch.from_numpy(np.stack(windows_x, axis=0).astype(np.float32))
            self.y = torch.from_numpy(np.array(windows_y, dtype=np.float32).reshape(-1, 1))
        else:
            n_feat = len(normalizer.feature_cols)
            self.x = torch.empty((0, window_size, n_feat), dtype=torch.float32)
            self.y = torch.empty((0, 1), dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]
