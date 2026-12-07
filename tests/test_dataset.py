"""Tests for Pandas CSV pipeline, anti-leakage checks, normalizer, and PyTorch datasets."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from fallback_estimator.dataset import (
    FEATURE_SETS,
    FORBIDDEN_FEATURE_COLS,
    TARGET_COL,
    FeatureNormalizer,
    SequenceDataset,
    StepDataset,
    generate_and_save_dataset,
    load_clean_dataframe,
    validate_feature_cols,
)


def test_feature_sets_have_no_leakage() -> None:
    for name, cols in FEATURE_SETS.items():
        assert FORBIDDEN_FEATURE_COLS.isdisjoint(cols), f"Leakage in {name}"
        validate_feature_cols(cols)

    for forbidden in (
        "pid_u_rr",
        "meas_w_rr",
        "true_w_rr",
        "meas_delta_angle_rr_deg",
        "true_delta_angle_rr_deg",
    ):
        with pytest.raises(ValueError):
            validate_feature_cols(["meas_delta_angle_fl_deg", forbidden])


def test_generate_and_save_dataset_run_level_split(tmp_path: Path) -> None:
    paths = generate_and_save_dataset(
        output_dir=tmp_path,
        n_train=5,
        n_val=5,
        n_test=5,
        duration_s=2.0,
        seed=11,
    )
    assert set(paths.keys()) == {"train", "val", "test"}

    train_df = load_clean_dataframe(paths["train"])
    val_df = load_clean_dataframe(paths["val"])
    test_df = load_clean_dataframe(paths["test"])

    assert len(train_df) == 5 * 100
    assert len(val_df) == 5 * 100
    assert len(test_df) == 5 * 100

    train_eps = set(train_df["episode_id"].unique())
    val_eps = set(val_df["episode_id"].unique())
    test_eps = set(test_df["episode_id"].unique())

    assert train_eps.isdisjoint(val_eps)
    assert train_eps.isdisjoint(test_eps)
    assert val_eps.isdisjoint(test_eps)
    assert train_df["profile"].nunique() == 5


def test_load_clean_dataframe_drops_nan_in_required_cols_only(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    df = pd.DataFrame(
        {
            "episode_id": [0, 0, 0],
            "step_idx": [0, 1, 2],
            "faulty_wheel_idx": [np.nan, np.nan, 3.0],
            "meas_delta_angle_fl_deg": [1.0, np.nan, 3.0],
            "meas_delta_angle_fr_deg": [1.0, 2.0, 3.0],
            "meas_delta_angle_rl_deg": [1.0, 2.0, 3.0],
            TARGET_COL: [1.0, 2.0, 3.0],
        }
    )
    df.to_csv(csv_path, index=False)

    clean = load_clean_dataframe(
        csv_path,
        required_cols=[*FEATURE_SETS["F1_encoders_only"], TARGET_COL],
    )
    assert len(clean) == 2
    assert list(clean["step_idx"]) == [0, 2]


def test_normalizer_and_pytorch_datasets(tmp_path: Path) -> None:
    paths = generate_and_save_dataset(
        output_dir=tmp_path,
        n_train=3,
        n_val=2,
        n_test=2,
        duration_s=1.0,
        seed=21,
    )
    cols = FEATURE_SETS["F3_full_control"]
    train_df = load_clean_dataframe(paths["train"], [*cols, TARGET_COL])
    val_df = load_clean_dataframe(paths["val"], [*cols, TARGET_COL])

    norm = FeatureNormalizer.fit(train_df, cols)
    recovered_norm = FeatureNormalizer.from_dict(norm.to_dict())
    assert np.allclose(norm.mean, recovered_norm.mean)
    assert np.allclose(norm.std, recovered_norm.std)

    y_sample = np.array([2.5, -1.0], dtype=np.float32)
    y_roundtrip = norm.inverse_transform_y(norm.transform_y(y_sample))
    assert np.allclose(y_sample, y_roundtrip, atol=1e-5)

    step_ds = StepDataset(val_df, norm)
    assert len(step_ds) == len(val_df)
    x0, y0 = step_ds[0]
    assert x0.shape == (len(cols),)
    assert y0.shape == (1,)
    assert x0.dtype == torch.float32

    window_size = 16
    seq_ds = SequenceDataset(val_df, norm, window_size=window_size)
    ep_len = 50  # 1.0 s at 50 Hz
    expected_len = 2 * (ep_len - window_size + 1)
    assert len(seq_ds) == expected_len
    xs, ys = seq_ds[0]
    assert xs.shape == (window_size, len(cols))
    assert ys.shape == (1,)
    assert xs.dtype == torch.float32


def test_sequence_dataset_skips_windows_across_step_gaps(tmp_path: Path) -> None:
    paths = generate_and_save_dataset(
        output_dir=tmp_path,
        n_train=1,
        n_val=1,
        n_test=1,
        duration_s=0.8,
        seed=33,
    )
    cols = FEATURE_SETS["F1_encoders_only"]
    train_df = load_clean_dataframe(paths["train"], [*cols, TARGET_COL])
    assert len(train_df) == 40

    gapped_df = train_df[train_df["step_idx"] != 20].reset_index(drop=True)
    norm = FeatureNormalizer.fit(gapped_df, cols)
    seq_ds = SequenceDataset(gapped_df, norm, window_size=16)

    # First contiguous segment: step_idx 0..19 (len 20 -> 5 windows).
    # Second contiguous segment: step_idx 21..39 (len 19 -> 4 windows).
    assert len(seq_ds) == 9


def test_load_clean_dataframe_check_leakage_flag(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    df = pd.DataFrame(
        {
            "meas_delta_angle_fl_deg": [1.0, 2.0],
            "meas_delta_angle_rr_deg": [1.1, 2.1],
            TARGET_COL: [1.0, 2.0],
        }
    )
    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError):
        load_clean_dataframe(
            csv_path,
            required_cols=["meas_delta_angle_fl_deg", "meas_delta_angle_rr_deg", TARGET_COL],
        )

    loaded = load_clean_dataframe(
        csv_path,
        required_cols=["meas_delta_angle_fl_deg", "meas_delta_angle_rr_deg", TARGET_COL],
        check_leakage=False,
    )
    assert len(loaded) == 2
