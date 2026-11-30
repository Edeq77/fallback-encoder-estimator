"""Fallback wheel encoder estimator package for KNR Rover Team."""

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
from .pid import (
    WheelPIDController,
    angle_diff_deg,
    angle_diff_radps,
    integrate_angle_deg,
    quantize_angle_deg,
)
from .types import DriveProfile, EncoderFaultType, RoverConfig, WheelTelemetryStep

__all__ = [
    "FEATURE_SETS",
    "FORBIDDEN_FEATURE_COLS",
    "TARGET_COL",
    "DriveProfile",
    "EncoderFaultType",
    "FeatureNormalizer",
    "RoverConfig",
    "SequenceDataset",
    "StepDataset",
    "WheelPIDController",
    "WheelTelemetryStep",
    "angle_diff_deg",
    "angle_diff_radps",
    "generate_and_save_dataset",
    "integrate_angle_deg",
    "load_clean_dataframe",
    "quantize_angle_deg",
    "steps_to_dataframe",
    "validate_feature_cols",
]
