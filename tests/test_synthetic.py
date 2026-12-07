"""Tests for synthetic 4-wheel rover kinematics, quantization, profiles, and fault modes."""

import math

import numpy as np
import pytest

from fallback_estimator import DriveProfile, EncoderFaultType, RoverConfig
from fallback_estimator.pid import angle_diff_deg, angle_diff_radps
from fallback_estimator.synthetic import (
    cmd_vel_to_wheel_radps,
    generate_synthetic_run,
    simulate_closed_loop_fault,
)


def test_cmd_vel_straight_symmetry() -> None:
    cfg = RoverConfig(wheel_radius_m=0.1)
    fl, fr, rl, rr = cmd_vel_to_wheel_radps(1.0, 0.0, cfg)
    assert math.isclose(fl, 10.0)
    assert math.isclose(fr, 10.0)
    assert math.isclose(rl, 10.0)
    assert math.isclose(rr, 10.0)


def test_synthetic_run_injects_stuck_zero_fault() -> None:
    steps = generate_synthetic_run(
        duration_s=2.0,
        fault_wheel_idx=2,
        fault_type=EncoderFaultType.STUCK_ZERO,
        fault_start_s=1.0,
    )
    assert len(steps) == 100
    pre_fault = [s for s in steps if s.t_s < 1.0]
    post_fault = [s for s in steps if s.t_s >= 1.0]
    assert all(s.fault_type == EncoderFaultType.NONE for s in pre_fault)
    assert all(s.fault_type == EncoderFaultType.STUCK_ZERO for s in post_fault)
    assert all(s.measured_wheel_radps[2] == 0.0 for s in post_fault)


def test_all_drive_profiles_generate_bounded_values() -> None:
    for profile in DriveProfile:
        steps = generate_synthetic_run(duration_s=4.0, profile=profile, seed=7)
        assert len(steps) == 200
        assert all(s.profile == profile.value for s in steps)
        assert all(0.0 <= ang < 360.0 for s in steps for ang in s.quantized_angle_deg)
        assert all(np.isfinite(s.true_wheel_radps).all() for s in steps)


def test_all_fault_modes_and_quantization_resolution() -> None:
    for fault in (
        EncoderFaultType.STUCK_ZERO,
        EncoderFaultType.FROZEN,
        EncoderFaultType.DROPOUT,
        EncoderFaultType.BIAS,
    ):
        steps = generate_synthetic_run(
            duration_s=2.0,
            fault_wheel_idx=3,
            fault_type=fault,
            fault_start_s=1.0,
            encoder_bits=8,
        )
        post = [s for s in steps if s.t_s >= 1.0]
        if fault == EncoderFaultType.STUCK_ZERO:
            assert all(s.measured_wheel_radps[3] == 0.0 for s in post)
        elif fault == EncoderFaultType.FROZEN:
            frozen_val = post[0].measured_wheel_radps[3]
            assert all(s.measured_wheel_radps[3] == frozen_val for s in post)
        elif fault == EncoderFaultType.DROPOUT:
            assert all(math.isnan(s.measured_wheel_radps[3]) for s in post)
        elif fault == EncoderFaultType.BIAS:
            diffs = [abs(s.measured_wheel_radps[3] - s.true_wheel_radps[3]) for s in post]
            assert np.mean(diffs) > 1.5
            healthy_ref = generate_synthetic_run(
                duration_s=2.0,
                fault_wheel_idx=None,
                encoder_bits=8,
            )
            angle_deltas = [
                abs(angle_diff_deg(h.quantized_angle_deg[3], b.quantized_angle_deg[3]))
                for h, b in zip(healthy_ref, steps, strict=True)
                if b.t_s >= 1.0
            ]
            assert np.mean(angle_deltas) > 30.0

    # Verify 8-bit quantization creates larger discretization step than 12-bit.
    step_8 = 360.0 / 256.0
    run_8 = generate_synthetic_run(duration_s=2.0, encoder_bits=8, angle_noise_deg=0.0)
    angles_8 = [s.quantized_angle_deg[3] for s in run_8]
    assert all(math.isclose(a / step_8, round(a / step_8), abs_tol=1e-7) for a in angles_8)


def test_short_duration_and_invalid_duration() -> None:
    short_run = generate_synthetic_run(duration_s=0.1, seed=5)
    assert len(short_run) == 5
    assert all(np.isfinite(s.true_wheel_radps).all() for s in short_run)

    for bad_duration in (0.0, -1.0):
        with pytest.raises(ValueError):
            generate_synthetic_run(duration_s=bad_duration)


def test_step_zero_uses_quantized_velocity() -> None:
    cfg = RoverConfig()
    steps = generate_synthetic_run(
        duration_s=0.2,
        config=cfg,
        encoder_bits=8,
        angle_noise_deg=0.0,
        seed=12,
    )
    step0 = steps[0]
    for i in range(4):
        expected_delta = angle_diff_deg(0.0, step0.quantized_angle_deg[i])
        expected_w = angle_diff_radps(0.0, step0.quantized_angle_deg[i], cfg.dt_s)
        assert math.isclose(step0.measured_delta_angle_deg[i], expected_delta, abs_tol=1e-9)
        assert math.isclose(step0.measured_wheel_radps[i], expected_w, abs_tol=1e-9)


def test_closed_loop_pid_recovery_with_fallback_estimator() -> None:
    healthy = simulate_closed_loop_fault(
        duration_s=8.0,
        profile=DriveProfile.STRAIGHT_ACCEL,
        fault_wheel_idx=3,
        fault_type=EncoderFaultType.STUCK_ZERO,
        fault_start_s=3.0,
        mode="healthy",
        seed=99,
    )
    blind = simulate_closed_loop_fault(
        duration_s=8.0,
        profile=DriveProfile.STRAIGHT_ACCEL,
        fault_wheel_idx=3,
        fault_type=EncoderFaultType.STUCK_ZERO,
        fault_start_s=3.0,
        mode="blind_pid",
        seed=99,
    )

    # Idealized online estimator using previous step's true wheel velocity to verify loop recovery.
    def oracle_prev_step(history: list) -> float:
        return history[-1].true_wheel_radps[3] if history else 0.0

    recovered = simulate_closed_loop_fault(
        duration_s=8.0,
        profile=DriveProfile.STRAIGHT_ACCEL,
        fault_wheel_idx=3,
        fault_type=EncoderFaultType.STUCK_ZERO,
        fault_start_s=3.0,
        mode="fallback_estimator",
        estimator_fn=oracle_prev_step,
        seed=99,
    )

    def post_fault_mae(run: list) -> float:
        errs = [
            abs(s.target_wheel_radps[3] - s.true_wheel_radps[3])
            for s in run
            if s.t_s >= 3.5
        ]
        return float(np.mean(errs))

    mae_healthy = post_fault_mae(healthy)
    mae_blind = post_fault_mae(blind)
    mae_recovered = post_fault_mae(recovered)

    assert mae_healthy < 1.0
    assert mae_blind > mae_healthy + 2.0
    assert mae_recovered < mae_blind * 0.4


def test_rover_config_validates_sensor_parameters() -> None:
    cfg_zero_noise = RoverConfig(encoder_bits=12, angle_noise_deg=0.0)
    assert cfg_zero_noise.angle_noise_deg == 0.0

    with pytest.raises(ValueError):
        RoverConfig(encoder_bits=0)
    with pytest.raises(ValueError):
        RoverConfig(angle_noise_deg=-0.1)
    with pytest.raises(ValueError):
        RoverConfig(motor_tau_wheels_s=(0.1, 0.1, 0.1))
