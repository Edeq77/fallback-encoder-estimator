"""Unit tests for PID controller, anti-windup, angle quantization, and 0/360 wrap."""

import math

import pytest

from fallback_estimator.pid import (
    WheelPIDController,
    angle_diff_deg,
    angle_diff_radps,
    integrate_angle_deg,
    quantize_angle_deg,
)


def test_quantize_angle_deg_8bit_and_12bit() -> None:
    step_8 = 360.0 / 256.0
    step_12 = 360.0 / 4096.0

    q8 = quantize_angle_deg(1.0, bits=8)
    q12 = quantize_angle_deg(1.0, bits=12)
    assert math.isclose(q8, 0.0)
    assert abs(q12 - 1.0) <= step_12
    assert step_8 > step_12

    for angle in (0.0, 360.0, -1e-12, 725.3, -45.2):
        q = quantize_angle_deg(angle, bits=12)
        assert 0.0 <= q < 360.0


def test_quantize_invalid_bits() -> None:
    with pytest.raises(ValueError):
        quantize_angle_deg(10.0, bits=0)


def test_angle_diff_across_zero_wrap() -> None:
    assert math.isclose(angle_diff_deg(359.0, 1.0), 2.0, abs_tol=1e-9)
    assert math.isclose(angle_diff_deg(1.0, 359.0), -2.0, abs_tol=1e-9)
    assert math.isclose(angle_diff_deg(10.0, 15.5), 5.5, abs_tol=1e-9)

    dt = 0.02
    expected_radps = math.radians(2.0) / dt
    assert math.isclose(angle_diff_radps(359.0, 1.0, dt), expected_radps, rel_tol=1e-9)


def test_integrate_angle_deg_wraps() -> None:
    next_deg = integrate_angle_deg(359.0, math.radians(100.0), 0.02)
    assert math.isclose(next_deg, 1.0, abs_tol=1e-9)


def test_pid_tracks_setpoint_and_saturates() -> None:
    pid = WheelPIDController(kp=0.12, ki=0.85, kd=0.003, u_limit=1.0)
    w = 0.0
    dt = 0.02
    tau = 0.15
    for _ in range(150):
        u = pid.step(target=8.0, measured=w, dt_s=dt)
        assert -1.0 <= u <= 1.0
        w += (dt / tau) * (18.0 * u - w - 1.5)
    assert abs(w - 8.0) < 0.05


def test_pid_anti_windup_recovers_promptly() -> None:
    pid = WheelPIDController(kp=0.12, ki=1.2, kd=0.0, u_limit=1.0)
    # Drive huge positive error for 5 seconds while actuator stays saturated at +1.0.
    for _ in range(250):
        u = pid.step(target=15.0, measured=0.0, dt_s=0.02)
        assert math.isclose(u, 1.0)

    # Without anti-windup, integral would be huge (~75) and u would stay pegged at +1.0.
    # With conditional anti-windup, reversing the error immediately pulls output down.
    u_after_reversal = pid.step(target=0.0, measured=10.0, dt_s=0.02)
    assert u_after_reversal < 0.0
