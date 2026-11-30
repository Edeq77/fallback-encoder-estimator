"""Tests for PyTorch models, ONNX export parity, and benchmark pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from fallback_estimator.dataset import (
    FEATURE_SETS,
    TARGET_COL,
    FeatureNormalizer,
    generate_and_save_dataset,
    load_clean_dataframe,
)
from fallback_estimator.models import (
    RecurrentGRU,
    SingleStepMLP,
    WindowMLP,
    build_model,
    count_parameters,
)
from fallback_estimator.onnx_export import (
    NormalizedEstimatorWrapper,
    OnnxEstimator,
    export_to_onnx,
    verify_onnx_parity,
)
from fallback_estimator.train import TrainConfig, run_benchmark


def _make_dummy_normalizer(n_features: int = 5) -> FeatureNormalizer:
    cols = tuple(FEATURE_SETS["F2_encoders_cmd"][:n_features])
    return FeatureNormalizer(
        feature_cols=cols,
        mean=np.linspace(-1.0, 1.0, n_features, dtype=np.float32),
        std=np.linspace(0.5, 2.0, n_features, dtype=np.float32),
        target_mean=3.5,
        target_std=2.2,
    )


def test_models_forward_shapes_and_param_counts() -> None:
    m1 = build_model("SingleStepMLP", input_dim=9)
    assert isinstance(m1, SingleStepMLP)
    assert m1(torch.randn(4, 9)).shape == (4, 1)
    assert count_parameters(m1) > 0

    m2 = build_model("WindowMLP", input_dim=9, window_size=16)
    assert isinstance(m2, WindowMLP)
    assert m2(torch.randn(4, 16, 9)).shape == (4, 1)
    assert count_parameters(m2) > count_parameters(m1)

    m3 = build_model("RecurrentGRU", input_dim=9, window_size=16)
    assert isinstance(m3, RecurrentGRU)
    assert m3(torch.randn(4, 16, 9)).shape == (4, 1)
    assert count_parameters(m3) > 0

    with pytest.raises(ValueError):
        build_model("TransformerXL", input_dim=9)


def test_normalized_wrapper_and_onnx_parity_all_architectures(tmp_path: Path) -> None:
    norm = _make_dummy_normalizer(n_features=5)
    rng = np.random.default_rng(7)

    # 1. 2D SingleStepMLP
    mlp = SingleStepMLP(input_dim=5).eval()
    raw_2d = rng.normal(size=(6, 5)).astype(np.float32)
    wrapper_2d = NormalizedEstimatorWrapper(mlp, norm).eval()
    expected_2d = (
        mlp(torch.from_numpy(norm.transform_x(raw_2d))).detach().numpy() * norm.target_std
        + norm.target_mean
    )
    with torch.no_grad():
        actual_2d = wrapper_2d(torch.from_numpy(raw_2d)).numpy()
    assert np.allclose(actual_2d, expected_2d, atol=1e-5)

    onnx_mlp = export_to_onnx(mlp, norm, tmp_path / "mlp.onnx")
    diff_mlp = verify_onnx_parity(mlp, norm, onnx_mlp, raw_2d, atol=1e-4)
    assert diff_mlp < 1e-4
    assert OnnxEstimator(onnx_mlp).predict(raw_2d).shape == (6, 1)

    # 2. 3D WindowMLP & RecurrentGRU
    raw_3d = rng.normal(size=(6, 16, 5)).astype(np.float32)
    for name in ("WindowMLP", "RecurrentGRU"):
        seq_model = build_model(name, input_dim=5, window_size=16).eval()
        onnx_path = export_to_onnx(
            seq_model,
            norm,
            tmp_path / f"{name}.onnx",
            window_size=16,
        )
        diff = verify_onnx_parity(seq_model, norm, onnx_path, raw_3d, atol=1e-4)
        assert diff < 1e-4
        pred_single = OnnxEstimator(onnx_path).predict(raw_3d[:1])
        assert pred_single.shape == (1, 1)


def test_run_benchmark_smoke_and_artifacts(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    paths = generate_and_save_dataset(
        output_dir=data_dir,
        n_train=3,
        n_val=2,
        n_test=2,
        duration_s=1.0,
        seed=55,
    )
    req_cols = [*FEATURE_SETS["F3_full_control"], TARGET_COL]
    train_df = load_clean_dataframe(paths["train"], req_cols)
    val_df = load_clean_dataframe(paths["val"], req_cols)
    test_df = load_clean_dataframe(paths["test"], req_cols)

    cfg = TrainConfig(window_size=16, batch_size=32, epochs=2, patience=2, device="cpu")
    metrics_df, best_res, onnx_path = run_benchmark(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        output_dir=out_dir,
        config=cfg,
        model_names=("SingleStepMLP", "RecurrentGRU"),
        feature_sets=("F1_encoders_only", "F3_full_control"),
    )

    assert len(metrics_df) == 5  # 1 baseline + 2x2 trained
    assert (out_dir / "metrics_summary.csv").exists()
    assert (out_dir / "training_histories.json").exists()
    assert (out_dir / "best_model.pt").exists()
    assert onnx_path.exists()
    assert (out_dir / "best_model_meta.json").exists()

    summary_disk = pd.read_csv(out_dir / "metrics_summary.csv")
    assert len(summary_disk) == 5
    assert best_res.test_rmse >= 0.0
