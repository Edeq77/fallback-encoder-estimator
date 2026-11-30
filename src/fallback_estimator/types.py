"""Core data structures for rover kinematics, telemetry, and encoder fault modeling."""

from dataclasses import dataclass
from enum import StrEnum


class EncoderFaultType(StrEnum):
    """Supported wheel encoder fault modes."""

    NONE = "none"
    STUCK_ZERO = "stuck_zero"
    FROZEN = "frozen"
    DROPOUT = "dropout"
    BIAS = "bias"


class DriveProfile(StrEnum):
    """Supported driving maneuver profiles for synthetic episode generation."""

    STRAIGHT_ACCEL = "straight_accel"
    SINE_SLALOM = "sine_slalom"
    PIVOT_TURN = "pivot_turn"
    STOP_AND_GO = "stop_and_go"
    REVERSE_MANEUVER = "reverse_maneuver"


@dataclass(frozen=True, slots=True)
class RoverConfig:
    """Physical, control, and sensor parameters of a 4-wheel skid-steer rover."""

    wheel_radius_m: float = 0.14
    track_width_m: float = 0.65
    effective_track_scale: float = 1.15
    dt_s: float = 0.02  # 50 Hz default loop
    max_wheel_radps: float = 18.0
    motor_tau_wheels_s: tuple[float, float, float, float] = (0.12, 0.13, 0.17, 0.18)
    pid_kp: float = 0.12
    pid_ki: float = 0.85
    pid_kd: float = 0.003
    pid_u_limit: float = 1.0
    encoder_bits: int = 12
    angle_noise_deg: float = 0.05


@dataclass(frozen=True, slots=True)
class WheelTelemetryStep:
    """Single simulation/telemetry step for 4 driven wheels (FL, FR, RL, RR)."""

    t_s: float
    cmd_linear_mps: float
    cmd_angular_rps: float
    target_wheel_radps: tuple[float, float, float, float]
    true_wheel_radps: tuple[float, float, float, float]
    measured_wheel_radps: tuple[float, float, float, float]
    true_angle_deg: tuple[float, float, float, float]
    quantized_angle_deg: tuple[float, float, float, float]
    pid_outputs: tuple[float, float, float, float]
    imu_yaw_rps: float
    faulty_wheel_idx: int | None = None
    fault_type: EncoderFaultType = EncoderFaultType.NONE
    profile: str = DriveProfile.SINE_SLALOM.value
    episode_id: int = 0
