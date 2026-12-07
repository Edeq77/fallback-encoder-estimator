"""Synthetic trajectory, PID control, bit-quantized encoder, and fault generator."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np

from .pid import (
    WheelPIDController,
    angle_diff_deg,
    integrate_angle_deg,
    quantize_angle_deg,
)
from .types import DriveProfile, EncoderFaultType, RoverConfig, WheelTelemetryStep

WHEEL_NAMES: tuple[str, str, str, str] = ("FL", "FR", "RL", "RR")


def cmd_vel_to_wheel_radps(
    linear_mps: float,
    angular_rps: float,
    config: RoverConfig,
) -> tuple[float, float, float, float]:
    """Convert body velocity commands (v, omega) to (FL, FR, RL, RR) wheel angular speeds."""
    half_eff_track = 0.5 * config.track_width_m * config.effective_track_scale
    v_left = linear_mps - angular_rps * half_eff_track
    v_right = linear_mps + angular_rps * half_eff_track

    w_left = v_left / config.wheel_radius_m
    w_right = v_right / config.wheel_radius_m
    return (w_left, w_right, w_left, w_right)


def _smooth_step(x: np.ndarray) -> np.ndarray:
    x_clamped = np.clip(x, 0.0, 1.0)
    return x_clamped * x_clamped * (3.0 - 2.0 * x_clamped)


def _generate_command_trajectory(
    profile: DriveProfile,
    n_steps: int,
    dt_s: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate randomized (cmd_v, cmd_w) trajectories for a given driving profile."""
    t = np.arange(n_steps, dtype=np.float64) * dt_s
    duration_s = max(n_steps * dt_s, dt_s)
    phase = float(rng.uniform(0.0, 2.0 * np.pi))

    if profile == DriveProfile.STRAIGHT_ACCEL:
        v_peak = float(rng.uniform(0.7, 1.35))
        ramp_up = _smooth_step(t / max(0.25 * duration_s, 0.5))
        ramp_down = 1.0 - _smooth_step((t - 0.72 * duration_s) / max(0.22 * duration_s, 0.5))
        cmd_v = v_peak * ramp_up * ramp_down + 0.12 * np.sin(1.2 * t + phase) * ramp_up
        cmd_w = float(rng.uniform(-0.08, 0.08)) * np.sin(0.6 * t + phase)
    elif profile == DriveProfile.SINE_SLALOM:
        v_base = float(rng.uniform(0.55, 1.05))
        v_amp = float(rng.uniform(0.15, 0.35))
        w_amp = float(rng.uniform(0.35, 0.85))
        freq_v = float(rng.uniform(0.45, 0.9))
        freq_w = float(rng.uniform(0.55, 1.1))
        ramp = _smooth_step(t / 0.8)
        cmd_v = ramp * (v_base + v_amp * np.sin(freq_v * t + phase))
        cmd_w = ramp * w_amp * np.cos(freq_w * t + 0.5 * phase)
    elif profile == DriveProfile.PIVOT_TURN:
        v_drift = float(rng.uniform(-0.12, 0.18))
        w_amp = float(rng.uniform(0.8, 1.45))
        freq_w = float(rng.uniform(0.4, 0.8))
        ramp = _smooth_step(t / 0.6)
        cmd_v = ramp * (v_drift + 0.08 * np.sin(0.9 * t + phase))
        cmd_w = ramp * w_amp * np.tanh(2.2 * np.sin(freq_w * t + phase))
    elif profile == DriveProfile.STOP_AND_GO:
        v_cruise = float(rng.uniform(0.65, 1.15))
        w_cruise = float(rng.uniform(-0.45, 0.45))
        cycle = (t / duration_s) * 2.5
        gate = np.where((cycle % 1.0) < 0.65, 1.0, 0.0)
        # Smooth edges of stop-and-go gate to avoid infinite acceleration impulses.
        kernel = np.ones(11, dtype=np.float64) / 11.0
        smooth_gate = np.convolve(gate, kernel, mode="same")
        cmd_v = v_cruise * smooth_gate
        cmd_w = w_cruise * smooth_gate * np.sin(0.9 * t + phase)
    elif profile == DriveProfile.REVERSE_MANEUVER:
        v_fwd = float(rng.uniform(0.55, 0.95))
        v_rev = float(rng.uniform(0.5, 0.9))
        s1 = _smooth_step(t / 0.8)
        s2 = _smooth_step((t - 0.42 * duration_s) / 0.8)
        s3 = _smooth_step((t - 0.56 * duration_s) / 0.8)
        cmd_v = v_fwd * s1 * (1.0 - s2) - v_rev * s3
        cmd_w = float(rng.uniform(0.25, 0.65)) * np.sin(0.8 * t + phase)
    else:
        raise ValueError(f"Unsupported DriveProfile: {profile}")

    return cmd_v.astype(np.float64), cmd_w.astype(np.float64)


def _generate_load_disturbances(
    cmd_v: np.ndarray,
    cmd_w: np.ndarray,
    dt_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Precompute per-wheel load disturbances (rad/s equiv) with axle delay and cornering slip."""
    n_steps = len(cmd_v)
    t = np.arange(n_steps, dtype=np.float64) * dt_s
    loads = np.zeros((n_steps, 4), dtype=np.float64)

    # Common smooth terrain resistance (grade / rolling drag).
    grade_amp = float(rng.uniform(0.2, 1.1))
    grade_freq = float(rng.uniform(0.25, 0.65))
    grade_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    common_grade = grade_amp * np.sin(grade_freq * t + grade_phase) * np.tanh(3.0 * cmd_v)
    loads += common_grade[:, None]

    # Localized terrain patches (sand/bumps) hitting front axle first, rear axle after wheelbase lag.
    total_s = max(n_steps * dt_s, dt_s)
    axle_delay_steps = min(int(rng.integers(6, 13)), max(1, n_steps - 1))
    n_patches = int(rng.integers(2, 5))
    for _ in range(n_patches):
        center_s = float(rng.uniform(0.15 * total_s, 0.85 * total_s))
        width_s = float(rng.uniform(0.25, 0.7))
        bump_amp = float(rng.uniform(0.6, 2.1))
        side = int(rng.choice([0, 1, 2]))  # 0=left, 1=right, 2=both
        bump = bump_amp * np.exp(-0.5 * ((t - center_s) / width_s) ** 2)
        if n_steps > 1:
            bump_rear = np.roll(bump, axle_delay_steps)
            bump_rear[:axle_delay_steps] = 0.0
        else:
            bump_rear = np.zeros_like(bump)

        if side in (0, 2):
            loads[:, 0] += bump
            loads[:, 2] += 1.05 * bump_rear
        if side in (1, 2):
            loads[:, 1] += bump
            loads[:, 3] += 1.05 * bump_rear

    # Skid-steer cornering scrub/slip asymmetry between front and rear axles.
    slip_gain = float(rng.uniform(0.35, 0.85))
    corner_term = slip_gain * cmd_w * (0.4 + 0.6 * np.abs(cmd_v))
    loads[:, 0] -= 0.45 * corner_term
    loads[:, 1] += 0.45 * corner_term
    loads[:, 2] += 0.75 * corner_term
    loads[:, 3] -= 0.75 * corner_term

    # Small per-wheel stochastic micro-roughness (correlated in time for smoothness).
    raw_noise = rng.normal(0.0, 0.25, size=(n_steps, 4))
    for w_idx in range(4):
        smooth_w = np.convolve(raw_noise[:, w_idx], np.ones(5) / 5.0, mode="same")
        loads[:, w_idx] += smooth_w

    return np.clip(loads, -3.5, 3.5)


def _apply_sensor_fault(
    meas_w: np.ndarray,
    quant_angles: np.ndarray,
    meas_delta_deg: np.ndarray,
    fault_wheel_idx: int,
    fault_type: EncoderFaultType,
    dt_s: float,
    frozen_w: float | None,
    frozen_angle: float | None,
    frozen_delta: float | None,
    encoder_bits: int = 12,
) -> tuple[float | None, float | None, float | None]:
    """Inject sensor fault onto measured velocity, quantized angle, and angle delta for one wheel."""
    if fault_type == EncoderFaultType.STUCK_ZERO:
        meas_w[fault_wheel_idx] = 0.0
        quant_angles[fault_wheel_idx] = 0.0
        meas_delta_deg[fault_wheel_idx] = 0.0
    elif fault_type == EncoderFaultType.FROZEN:
        if frozen_w is None:
            frozen_w = float(meas_w[fault_wheel_idx])
        if frozen_angle is None:
            frozen_angle = float(quant_angles[fault_wheel_idx])
        if frozen_delta is None:
            frozen_delta = float(meas_delta_deg[fault_wheel_idx])
        meas_w[fault_wheel_idx] = frozen_w
        quant_angles[fault_wheel_idx] = frozen_angle
        meas_delta_deg[fault_wheel_idx] = frozen_delta
    elif fault_type == EncoderFaultType.DROPOUT:
        meas_w[fault_wheel_idx] = float("nan")
        quant_angles[fault_wheel_idx] = float("nan")
        meas_delta_deg[fault_wheel_idx] = float("nan")
    elif fault_type == EncoderFaultType.BIAS:
        meas_w[fault_wheel_idx] += 2.5
        meas_delta_deg[fault_wheel_idx] += math.degrees(2.5 * dt_s)
        quant_angles[fault_wheel_idx] = quantize_angle_deg(
            float(quant_angles[fault_wheel_idx]) + 45.0,
            encoder_bits,
        )
    return frozen_w, frozen_angle, frozen_delta


def _run_simulation_core(
    duration_s: float,
    config: RoverConfig,
    profile: DriveProfile,
    fault_wheel_idx: int | None,
    fault_type: EncoderFaultType,
    fault_start_s: float,
    encoder_bits: int,
    angle_noise_deg: float,
    imu_noise_std: float,
    seed: int,
    episode_id: int,
    closed_loop_mode: Literal["dataset_healthy_pid", "healthy", "blind_pid", "fallback_estimator"],
    estimator_fn: Callable[[Sequence[WheelTelemetryStep]], float] | None = None,
) -> list[WheelTelemetryStep]:
    """Shared deterministic physics + PID + quantized-encoder simulation loop."""
    if duration_s <= 0.0:
        raise ValueError("duration_s must be > 0")
    if fault_wheel_idx is not None and not 0 <= fault_wheel_idx <= 3:
        raise ValueError("fault_wheel_idx must be between 0 and 3 (FL, FR, RL, RR)")
    if closed_loop_mode == "fallback_estimator" and estimator_fn is None:
        raise ValueError("estimator_fn is required when mode='fallback_estimator'")

    rng = np.random.default_rng(seed)
    n_steps = max(1, round(duration_s / config.dt_s))
    dt_s = config.dt_s

    cmd_v_arr, cmd_w_arr = _generate_command_trajectory(profile, n_steps, dt_s, rng)
    loads = _generate_load_disturbances(cmd_v_arr, cmd_w_arr, dt_s, rng)
    angle_noise_seq = rng.normal(0.0, angle_noise_deg, size=(n_steps, 4))
    imu_noise_seq = rng.normal(0.0, imu_noise_std, size=n_steps)

    pids = [
        WheelPIDController(
            kp=config.pid_kp,
            ki=config.pid_ki,
            kd=config.pid_kd,
            u_limit=config.pid_u_limit,
        )
        for _ in range(4)
    ]

    wheel_state = np.zeros(4, dtype=np.float64)
    true_angles = np.zeros(4, dtype=np.float64)
    prev_healthy_quant_angles = np.zeros(4, dtype=np.float64)
    prev_healthy_meas_w = np.zeros(4, dtype=np.float64)
    prev_corrupted_meas_w = np.zeros(4, dtype=np.float64)

    frozen_w: float | None = None
    frozen_angle: float | None = None
    frozen_delta: float | None = None
    steps: list[WheelTelemetryStep] = []

    for k in range(n_steps):
        t = k * dt_s
        cmd_v = float(cmd_v_arr[k])
        cmd_w = float(cmd_w_arr[k])
        targets = np.array(cmd_vel_to_wheel_radps(cmd_v, cmd_w, config), dtype=np.float64)
        target_delta_deg = np.degrees(targets * dt_s)

        fault_active = (
            fault_wheel_idx is not None
            and fault_type != EncoderFaultType.NONE
            and t >= fault_start_s
        )

        # Select feedback presented to each wheel's PID controller.
        pid_feedback = prev_healthy_meas_w.copy()
        if fault_active and fault_wheel_idx is not None:
            if closed_loop_mode == "blind_pid":
                fb = prev_corrupted_meas_w[fault_wheel_idx]
                pid_feedback[fault_wheel_idx] = 0.0 if np.isnan(fb) else fb
            elif closed_loop_mode == "fallback_estimator":
                if estimator_fn is None:
                    raise ValueError("estimator_fn is required when mode='fallback_estimator'")
                pid_feedback[fault_wheel_idx] = float(estimator_fn(steps))

        pid_u = np.array(
            [pids[i].step(float(targets[i]), float(pid_feedback[i]), dt_s) for i in range(4)],
            dtype=np.float64,
        )

        # First-order motor/wheel plant dynamics with asymmetric wheel time constants and terrain load.
        for i in range(4):
            tau_i = max(config.motor_tau_wheels_s[i], dt_s)
            alpha_i = dt_s / tau_i
            drive_target = config.max_wheel_radps * pid_u[i] - loads[k, i]
            wheel_state[i] += alpha_i * (drive_target - wheel_state[i])
            true_angles[i] = integrate_angle_deg(true_angles[i], float(wheel_state[i]), dt_s)

        # Quantized encoder measurement and circular angle-increment differentiation across 0/360 wrap.
        true_delta_deg = np.degrees(wheel_state * dt_s)
        healthy_quant_angles = np.array(
            [
                quantize_angle_deg(float(true_angles[i] + angle_noise_seq[k, i]), encoder_bits)
                for i in range(4)
            ],
            dtype=np.float64,
        )
        healthy_meas_delta_deg = np.array(
            [
                angle_diff_deg(
                    float(prev_healthy_quant_angles[i]),
                    float(healthy_quant_angles[i]),
                )
                for i in range(4)
            ],
            dtype=np.float64,
        )
        healthy_meas_w = np.radians(healthy_meas_delta_deg) / dt_s

        prev_healthy_quant_angles = healthy_quant_angles.copy()
        prev_healthy_meas_w = healthy_meas_w.copy()

        meas_w = healthy_meas_w.copy()
        quant_angles = healthy_quant_angles.copy()
        meas_delta_deg = healthy_meas_delta_deg.copy()
        active_fault = EncoderFaultType.NONE
        active_idx: int | None = None

        if fault_active and fault_wheel_idx is not None and closed_loop_mode != "healthy":
            active_fault = fault_type
            active_idx = fault_wheel_idx
            frozen_w, frozen_angle, frozen_delta = _apply_sensor_fault(
                meas_w=meas_w,
                quant_angles=quant_angles,
                meas_delta_deg=meas_delta_deg,
                fault_wheel_idx=fault_wheel_idx,
                fault_type=fault_type,
                dt_s=dt_s,
                frozen_w=frozen_w,
                frozen_angle=frozen_angle,
                frozen_delta=frozen_delta,
                encoder_bits=encoder_bits,
            )

        prev_corrupted_meas_w = meas_w.copy()

        v_left = 0.5 * (wheel_state[0] + wheel_state[2]) * config.wheel_radius_m
        v_right = 0.5 * (wheel_state[1] + wheel_state[3]) * config.wheel_radius_m
        true_yaw = (v_right - v_left) / (config.track_width_m * config.effective_track_scale)
        imu_yaw = float(true_yaw + imu_noise_seq[k])

        steps.append(
            WheelTelemetryStep(
                t_s=round(t, 6),
                cmd_linear_mps=cmd_v,
                cmd_angular_rps=cmd_w,
                target_wheel_radps=tuple(float(x) for x in targets),
                true_wheel_radps=tuple(float(x) for x in wheel_state),
                measured_wheel_radps=tuple(float(x) for x in meas_w),
                true_angle_deg=tuple(float(x) for x in true_angles),
                quantized_angle_deg=tuple(float(x) for x in quant_angles),
                target_delta_angle_deg=tuple(float(x) for x in target_delta_deg),
                true_delta_angle_deg=tuple(float(x) for x in true_delta_deg),
                measured_delta_angle_deg=tuple(float(x) for x in meas_delta_deg),
                pid_outputs=tuple(float(x) for x in pid_u),
                imu_yaw_rps=imu_yaw,
                faulty_wheel_idx=active_idx,
                fault_type=active_fault,
                profile=profile.value,
                episode_id=episode_id,
            )
        )

    return steps


def generate_synthetic_run(
    duration_s: float = 10.0,
    config: RoverConfig | None = None,
    profile: DriveProfile | str = DriveProfile.SINE_SLALOM,
    fault_wheel_idx: int | None = None,
    fault_type: EncoderFaultType = EncoderFaultType.NONE,
    fault_start_s: float = 4.0,
    encoder_bits: int | None = None,
    angle_noise_deg: float | None = None,
    imu_noise_std: float = 0.02,
    seed: int = 42,
    episode_id: int = 0,
) -> list[WheelTelemetryStep]:
    """Generate a synthetic 4-wheel PID-controlled run with bit quantization and optional fault."""
    cfg = config or RoverConfig()
    resolved_profile = DriveProfile(profile)
    bits = cfg.encoder_bits if encoder_bits is None else encoder_bits
    ang_noise = cfg.angle_noise_deg if angle_noise_deg is None else angle_noise_deg

    return _run_simulation_core(
        duration_s=duration_s,
        config=cfg,
        profile=resolved_profile,
        fault_wheel_idx=fault_wheel_idx,
        fault_type=fault_type,
        fault_start_s=fault_start_s,
        encoder_bits=bits,
        angle_noise_deg=ang_noise,
        imu_noise_std=imu_noise_std,
        seed=seed,
        episode_id=episode_id,
        closed_loop_mode="dataset_healthy_pid",
    )


def generate_multi_episode_runs(
    n_episodes: int = 110,
    duration_s: float = 12.0,
    config: RoverConfig | None = None,
    base_seed: int = 42,
    start_episode_id: int = 0,
) -> list[list[WheelTelemetryStep]]:
    """Generate multiple independent rover episodes balanced across all 5 drive profiles."""
    cfg = config or RoverConfig()
    profiles = list(DriveProfile)
    runs: list[list[WheelTelemetryStep]] = []

    for idx in range(n_episodes):
        ep_id = start_episode_id + idx
        profile = profiles[idx % len(profiles)]
        runs.append(
            generate_synthetic_run(
                duration_s=duration_s,
                config=cfg,
                profile=profile,
                seed=base_seed + idx,
                episode_id=ep_id,
            )
        )
    return runs


def simulate_closed_loop_fault(
    duration_s: float = 10.0,
    config: RoverConfig | None = None,
    profile: DriveProfile | str = DriveProfile.SINE_SLALOM,
    fault_wheel_idx: int = 3,
    fault_type: EncoderFaultType = EncoderFaultType.STUCK_ZERO,
    fault_start_s: float = 4.0,
    mode: Literal["healthy", "blind_pid", "fallback_estimator"] = "blind_pid",
    estimator_fn: Callable[[Sequence[WheelTelemetryStep]], float] | None = None,
    seed: int = 123,
) -> list[WheelTelemetryStep]:
    """Simulate closed-loop PID control under an encoder fault with or without fallback estimation."""
    cfg = config or RoverConfig()
    resolved_profile = DriveProfile(profile)

    return _run_simulation_core(
        duration_s=duration_s,
        config=cfg,
        profile=resolved_profile,
        fault_wheel_idx=fault_wheel_idx,
        fault_type=fault_type,
        fault_start_s=fault_start_s,
        encoder_bits=cfg.encoder_bits,
        angle_noise_deg=cfg.angle_noise_deg,
        imu_noise_std=0.02,
        seed=seed,
        episode_id=0,
        closed_loop_mode=mode,
        estimator_fn=estimator_fn,
    )
