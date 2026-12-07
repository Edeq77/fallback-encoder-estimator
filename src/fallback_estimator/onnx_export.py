"""ONNX export with embedded normalization and onnxruntime parity verification."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from .dataset import FeatureNormalizer


class NormalizedEstimatorWrapper(nn.Module):
    """Wraps a trained PyTorch estimator with z-score input/output normalization."""

    x_mean: torch.Tensor
    x_std: torch.Tensor
    y_mean: torch.Tensor
    y_std: torch.Tensor

    def __init__(self, model: nn.Module, normalizer: FeatureNormalizer) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("x_mean", torch.from_numpy(normalizer.mean.copy()).float())
        self.register_buffer("x_std", torch.from_numpy(normalizer.std.copy()).float())
        self.register_buffer(
            "y_mean",
            torch.tensor(normalizer.target_mean, dtype=torch.float32),
        )
        self.register_buffer(
            "y_std",
            torch.tensor(normalizer.target_std, dtype=torch.float32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.x_mean) / self.x_std
        y_norm = self.model(x_norm)
        return y_norm * self.y_std + self.y_mean


def export_to_onnx(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    output_path: str | Path,
    window_size: int | None = None,
) -> Path:
    """Export trained model + normalization wrapper into a single ONNX file."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = copy.deepcopy(model).cpu().eval()
    wrapper = NormalizedEstimatorWrapper(cpu_model, normalizer).eval()
    n_features = len(normalizer.feature_cols)

    if getattr(model, "is_sequence_model", False):
        if window_size is None or window_size < 1:
            raise ValueError("window_size >= 1 is required when exporting sequence models")
        dummy = torch.zeros((2, window_size, n_features), dtype=torch.float32)
    else:
        dummy = torch.zeros((2, n_features), dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_path),
        input_names=["features"],
        output_names=["delta_angle_rr_deg"],
        dynamic_shapes={"x": {0: torch.export.Dim.DYNAMIC}},
        dynamo=True,
        external_data=False,
    )
    return out_path


class OnnxEstimator:
    """Lightweight CPU inference wrapper around an exported ONNX estimator."""

    def __init__(self, onnx_path: str | Path) -> None:
        self.onnx_path = Path(onnx_path)
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, raw_x: np.ndarray) -> np.ndarray:
        """Run inference on unnormalized float32 features of shape (B, D) or (B, K, D)."""
        arr = np.asarray(raw_x, dtype=np.float32)
        outputs = self.session.run([self.output_name], {self.input_name: arr})
        return np.asarray(outputs[0], dtype=np.float32)


def verify_onnx_parity(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    onnx_path: str | Path,
    sample_raw_x: np.ndarray,
    atol: float = 1e-4,
) -> float:
    """Verify PyTorch wrapper and onnxruntime outputs match on full and single-sample batches."""
    arr = np.array(sample_raw_x, dtype=np.float32, copy=True)
    if arr.shape[0] < 1:
        raise ValueError("sample_raw_x must contain at least 1 sample")

    wrapper = NormalizedEstimatorWrapper(copy.deepcopy(model).cpu().eval(), normalizer).eval()
    ort_est = OnnxEstimator(onnx_path)

    max_diff = 0.0
    for batch in (arr, arr[:1]):
        with torch.no_grad():
            y_pt = wrapper(torch.from_numpy(batch)).numpy()
        y_ort = ort_est.predict(batch)
        batch_diff = float(np.max(np.abs(y_pt - y_ort)))
        max_diff = max(max_diff, batch_diff)

    if max_diff > atol:
        raise AssertionError(
            f"ONNX parity check failed: max_abs_diff={max_diff:.6e} > atol={atol:.6e}"
        )
    return max_diff
