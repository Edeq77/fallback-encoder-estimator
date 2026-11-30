"""Wheel PID controller with anti-windup and encoder angle quantization helpers."""

from __future__ import annotations

import math


def quantize_angle_deg(angle_deg: float, bits: int = 12) -> float:
    """Quantize a continuous wheel angle into [0, 360) degrees with N-bit resolution."""
    if bits < 1:
        raise ValueError("bits must be >= 1")
    wrapped = angle_deg % 360.0
    levels = 1 << bits
    step = 360.0 / levels
    code = math.floor(wrapped / step) % levels
    return code * step


def angle_diff_deg(prev_deg: float, curr_deg: float) -> float:
    """Compute shortest signed angular delta in [-180, 180) degrees across 0/360 wrap."""
    return (curr_deg - prev_deg + 180.0) % 360.0 - 180.0


def angle_diff_radps(prev_deg: float, curr_deg: float, dt_s: float) -> float:
    """Differentiate two wrapped angles (deg) into angular velocity (rad/s)."""
    if dt_s <= 0.0:
        raise ValueError("dt_s must be > 0")
    return math.radians(angle_diff_deg(prev_deg, curr_deg)) / dt_s


def integrate_angle_deg(prev_deg: float, omega_radps: float, dt_s: float) -> float:
    """Integrate angular velocity (rad/s) into wrapped [0, 360) degrees."""
    return (prev_deg + math.degrees(omega_radps * dt_s)) % 360.0


class WheelPIDController:
    """Discrete wheel velocity PID controller with saturation and anti-windup."""

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        u_limit: float = 1.0,
    ) -> None:
        if u_limit <= 0.0:
            raise ValueError("u_limit must be > 0")
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.u_limit = float(u_limit)
        self._integral = 0.0
        self._prev_error: float | None = None

    def reset(self) -> None:
        """Reset controller integrator and derivative history."""
        self._integral = 0.0
        self._prev_error = None

    def step(self, target: float, measured: float, dt_s: float) -> float:
        """Compute saturated control effort u in [-u_limit, u_limit]."""
        if dt_s <= 0.0:
            raise ValueError("dt_s must be > 0")

        error = float(target - measured)
        p_term = self.kp * error
        d_term = 0.0 if self._prev_error is None else self.kd * (error - self._prev_error) / dt_s

        candidate_integral = self._integral + error * dt_s
        raw_u = p_term + self.ki * candidate_integral + d_term

        # Conditional integration anti-windup: stop winding up when saturated in error direction.
        if (
            -self.u_limit <= raw_u <= self.u_limit
            or (raw_u > self.u_limit and error < 0.0)
            or (raw_u < -self.u_limit and error > 0.0)
        ):
            self._integral = candidate_integral

        u = p_term + self.ki * self._integral + d_term
        self._prev_error = error
        return float(max(-self.u_limit, min(self.u_limit, u)))
