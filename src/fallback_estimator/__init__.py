"""Fallback wheel encoder estimator for a 4-wheel skid-steer rover."""

from .dataset import (
    FEATURE_SETS,
    FORBIDDEN_FEATURE_COLS,
    TARGET_COL,
    FeatureNormalizer,
    SequenceDataset,
    StepDataset,
    generate_and_save_dataset,
    load_clean_dataframe,
    steps_to_dataframe,
    validate_feature_cols,
)
from .models import (
    RecurrentGRU,
    SingleStepMLP,
    WindowMLP,
    build_model,
    count_parameters,
)
from .onnx_export import (
    NormalizedEstimatorWrapper,
    OnnxEstimator,
    export_to_onnx,
    verify_onnx_parity,
)
from .pid import (
    WheelPIDController,
    angle_diff_deg,
    angle_diff_radps,
    integrate_angle_deg,
    quantize_angle_deg,
)
from .train import TrainConfig, TrainResult, run_benchmark, train_single_model
from .types import DriveProfile, EncoderFaultType, RoverConfig, WheelTelemetryStep
from .visualize import (
    generate_all_plots,
    make_online_estimator_fn,
    plot_benchmark_and_learning_curves,
    plot_closed_loop_pid_recovery,
    plot_quantization_and_noise,
    plot_wheel_estimation_comparison,
)

__all__ = [
    "FEATURE_SETS",
    "FORBIDDEN_FEATURE_COLS",
    "TARGET_COL",
    "DriveProfile",
    "EncoderFaultType",
    "FeatureNormalizer",
    "NormalizedEstimatorWrapper",
    "OnnxEstimator",
    "RecurrentGRU",
    "RoverConfig",
    "SequenceDataset",
    "SingleStepMLP",
    "StepDataset",
    "TrainConfig",
    "TrainResult",
    "WheelPIDController",
    "WheelTelemetryStep",
    "WindowMLP",
    "angle_diff_deg",
    "angle_diff_radps",
    "build_model",
    "count_parameters",
    "export_to_onnx",
    "generate_all_plots",
    "generate_and_save_dataset",
    "integrate_angle_deg",
    "load_clean_dataframe",
    "make_online_estimator_fn",
    "plot_benchmark_and_learning_curves",
    "plot_closed_loop_pid_recovery",
    "plot_quantization_and_noise",
    "plot_wheel_estimation_comparison",
    "quantize_angle_deg",
    "run_benchmark",
    "steps_to_dataframe",
    "train_single_model",
    "validate_feature_cols",
    "verify_onnx_parity",
]
