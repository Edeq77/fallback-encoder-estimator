"""Visualization utilities (300 DPI plots) and online estimator wrapper for closed-loop PID."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from .dataset import FeatureNormalizer
from .models import build_model
from .onnx_export import NormalizedEstimatorWrapper
from .pid import angle_diff_deg, quantize_angle_deg
from .synthetic import generate_synthetic_run, simulate_closed_loop_fault
from .types import DriveProfile, EncoderFaultType, RoverConfig, WheelTelemetryStep

# Okabe-Ito colorblind-safe palette
_BLUE = "#0072B2"
_VERMILION = "#D55E00"
_GREEN = "#009E73"
_ORANGE = "#E69F00"
_PURPLE = "#CC79A7"
_SKY = "#56B4E9"
_DARK = "#1F2937"
_GRAY = "#6B7280"

_FEATURE_EXTRACTORS: dict[str, Callable[[WheelTelemetryStep], float]] = {
    "meas_delta_angle_fl_deg": lambda s: s.measured_delta_angle_deg[0],
    "meas_delta_angle_fr_deg": lambda s: s.measured_delta_angle_deg[1],
    "meas_delta_angle_rl_deg": lambda s: s.measured_delta_angle_deg[2],
    "meas_w_fl": lambda s: s.measured_wheel_radps[0],
    "meas_w_fr": lambda s: s.measured_wheel_radps[1],
    "meas_w_rl": lambda s: s.measured_wheel_radps[2],
    "cmd_linear_mps": lambda s: s.cmd_linear_mps,
    "cmd_angular_rps": lambda s: s.cmd_angular_rps,
    "pid_u_fl": lambda s: s.pid_outputs[0],
    "pid_u_fr": lambda s: s.pid_outputs[1],
    "pid_u_rl": lambda s: s.pid_outputs[2],
    "target_delta_angle_rr_deg": lambda s: s.target_delta_angle_deg[3],
    "target_w_rr": lambda s: s.target_wheel_radps[3],
}


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)


def _save_figure(fig: plt.Figure, output_path: str | Path, dpi: int) -> Path:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _break_angle_wraps(t: np.ndarray, angles_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Insert NaN breaks across 0/360 degree wraps so angle plots stay clean."""
    t_arr = np.asarray(t, dtype=np.float64).copy()
    ang_arr = np.asarray(angles_deg, dtype=np.float64).copy()
    if len(ang_arr) < 2:
        return t_arr, ang_arr

    diffs = np.abs(np.diff(ang_arr))
    wrap_indices = np.where(diffs > 180.0)[0] + 1
    if len(wrap_indices) == 0:
        return t_arr, ang_arr

    t_out = np.insert(t_arr, wrap_indices, np.nan)
    ang_out = np.insert(ang_arr, wrap_indices, np.nan)
    return t_out, ang_out


def step_to_feature_vector(step: WheelTelemetryStep, feature_cols: Sequence[str]) -> np.ndarray:
    """Map one telemetry step into a float32 feature vector."""
    values: list[float] = []
    for col in feature_cols:
        extractor = _FEATURE_EXTRACTORS.get(col)
        if extractor is None:
            raise ValueError(f"Unsupported feature column: {col!r}")
        values.append(float(extractor(step)))
    return np.asarray(values, dtype=np.float32)


def make_online_estimator_fn(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    window_size: int = 16,
    dt_s: float = 0.02,
) -> Callable[[Sequence[WheelTelemetryStep]], float]:
    """Create a causal online estimator callback returning rad/s for closed-loop PID simulation."""
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    if dt_s <= 0.0:
        raise ValueError("dt_s must be > 0")

    cpu_model = copy.deepcopy(model).cpu().eval()
    wrapper = NormalizedEstimatorWrapper(cpu_model, normalizer).eval()
    is_seq = bool(getattr(cpu_model, "is_sequence_model", False))
    cols = normalizer.feature_cols

    def _estimate(steps: Sequence[WheelTelemetryStep]) -> float:
        if not steps:
            return 0.0

        if not is_seq:
            feat = step_to_feature_vector(steps[-1], cols)
            x_tensor = torch.from_numpy(feat).unsqueeze(0)
        else:
            recent = list(steps[-window_size:])
            if len(recent) < window_size:
                pad_count = window_size - len(recent)
                recent = [recent[0]] * pad_count + recent
            seq_arr = np.stack([step_to_feature_vector(s, cols) for s in recent], axis=0)
            x_tensor = torch.from_numpy(seq_arr).unsqueeze(0)

        with torch.no_grad():
            pred = wrapper(x_tensor).numpy()
        pred_delta_deg = float(pred[0, 0])
        return float(math.radians(pred_delta_deg) / dt_s)

    return _estimate


def _predict_episode_rr(
    steps: Sequence[WheelTelemetryStep],
    model: nn.Module,
    normalizer: FeatureNormalizer,
    window_size: int,
) -> np.ndarray:
    """Predict RR wheel velocity across an episode without future leakage."""
    n_steps = len(steps)
    preds = np.full(n_steps, np.nan, dtype=np.float64)
    if n_steps == 0:
        return preds

    cpu_model = copy.deepcopy(model).cpu().eval()
    wrapper = NormalizedEstimatorWrapper(cpu_model, normalizer).eval()
    is_seq = bool(getattr(cpu_model, "is_sequence_model", False))
    cols = normalizer.feature_cols

    feat_mat = np.stack([step_to_feature_vector(s, cols) for s in steps], axis=0)

    with torch.no_grad():
        if not is_seq:
            out = wrapper(torch.from_numpy(feat_mat)).numpy().reshape(-1)
            return out.astype(np.float64)

        if n_steps < window_size:
            return preds

        windows = np.stack(
            [feat_mat[end - window_size + 1 : end + 1] for end in range(window_size - 1, n_steps)],
            axis=0,
        )
        out = wrapper(torch.from_numpy(windows)).numpy().reshape(-1)
        preds[window_size - 1 :] = out.astype(np.float64)
        return preds


def _quantized_series_from_true_angles(
    true_angles: np.ndarray,
    noise_deg: np.ndarray,
    bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    q_angles = np.array(
        [quantize_angle_deg(float(a + n), bits=bits) for a, n in zip(true_angles, noise_deg, strict=True)],
        dtype=np.float64,
    )
    meas_delta = np.zeros_like(q_angles)
    prev = 0.0
    for idx, curr in enumerate(q_angles):
        meas_delta[idx] = angle_diff_deg(prev, float(curr))
        prev = float(curr)
    return q_angles, meas_delta


def plot_quantization_and_noise(
    output_path: str | Path,
    config: RoverConfig | None = None,
    seed: int = 42,
    dpi: int = 300,
) -> Path:
    """Plot continuous angle/delta vs 8-bit and 12-bit encoder quantization and noise."""
    cfg = config or RoverConfig()
    steps = generate_synthetic_run(
        duration_s=8.0,
        config=cfg,
        profile=DriveProfile.SINE_SLALOM,
        encoder_bits=12,
        seed=seed,
    )
    t = np.array([s.t_s for s in steps], dtype=np.float64)
    true_ang = np.array([s.true_angle_deg[3] for s in steps], dtype=np.float64)
    true_delta = np.array([s.true_delta_angle_deg[3] for s in steps], dtype=np.float64)

    rng = np.random.default_rng(seed + 1000)
    noise = rng.normal(0.0, cfg.angle_noise_deg, size=len(steps))

    q8_ang, d8 = _quantized_series_from_true_angles(true_ang, noise, bits=8)
    q12_ang, d12 = _quantized_series_from_true_angles(true_ang, noise, bits=12)

    err8 = d8 - true_delta
    err12 = d12 - true_delta
    rmse8 = float(np.sqrt(np.mean(err8 * err8)))
    rmse12 = float(np.sqrt(np.mean(err12 * err12)))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), constrained_layout=True)

    # Panel (0, 0): Zoomed angle showing 8-bit vs 12-bit steps
    ax = axes[0, 0]
    zoom_mask = (t >= 1.2) & (t <= 2.0)
    t_z = t[zoom_mask]
    t_z_true, ang_z_true = _break_angle_wraps(t_z, true_ang[zoom_mask])
    t_z_8, ang_z_8 = _break_angle_wraps(t_z, q8_ang[zoom_mask])
    t_z_12, ang_z_12 = _break_angle_wraps(t_z, q12_ang[zoom_mask])
    ax.plot(t_z_true, ang_z_true, color=_DARK, linewidth=2.0, label="Kąt prawdziwy")
    ax.step(t_z_8, ang_z_8, where="post", color=_VERMILION, linewidth=1.8, label="8 bitów (krok 1.41 deg)")
    ax.step(t_z_12, ang_z_12, where="post", color=_BLUE, linewidth=1.3, alpha=0.9, label="12 bitów (krok 0.09 deg)")
    ax.set_title("Zbliżenie kwantyzacji kąta RR (okno 0.8 s)")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Kąt koła [deg]")
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    _style_axes(ax)

    # Panel (0, 1): Full 0-360 angle wrap
    ax = axes[0, 1]
    t_full, ang_full = _break_angle_wraps(t, true_ang)
    t_f12, ang_f12 = _break_angle_wraps(t, q12_ang)
    ax.plot(t_full, ang_full, color=_DARK, linewidth=1.6, label="Prawdziwy kąt RR")
    ax.plot(t_f12, ang_f12, color=_BLUE, linewidth=1.0, linestyle="--", alpha=0.85, label="Odczyt 12-bit")
    ax.set_title("Pełny przebieg kąta 0-360 deg (przejście przez zero)")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Kąt koła [deg]")
    ax.set_ylim(-10.0, 370.0)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    _style_axes(ax)

    # Panel (1, 0): Angle increment staircases per step
    ax = axes[1, 0]
    ax.step(t, d8, where="post", color=_VERMILION, linewidth=1.2, alpha=0.8, label="8 bitów (skok 1.41 deg)")
    ax.step(t, d12, where="post", color=_BLUE, linewidth=1.3, alpha=0.9, label="12 bitów (skok 0.09 deg)")
    ax.plot(t, true_delta, color=_DARK, linewidth=1.7, label="Przyrost prawdziwy")
    ax.set_title("Przyrost kąta na krok (50 Hz)")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Przyrost kąta RR [deg/krok]")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    _style_axes(ax)

    # Panel (1, 1): Angle increment measurement error
    ax = axes[1, 1]
    ax.plot(t, err8, color=_VERMILION, linewidth=1.1, alpha=0.8, label=f"8 bitów (RMSE = {rmse8:.3f} deg)")
    ax.plot(t, err12, color=_BLUE, linewidth=1.2, alpha=0.95, label=f"12 bitów (RMSE = {rmse12:.3f} deg)")
    ax.axhline(0.0, color=_DARK, linewidth=0.9, linestyle=":")
    ax.set_title("Błąd pomiaru przyrostu kąta (kwantyzacja + szum)")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Błąd [deg/krok]")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    _style_axes(ax)

    fig.suptitle("Wpływ rozdzielczości bitowej enkodera na pomiar kąta i przyrostu", fontsize=13, fontweight="bold")
    return _save_figure(fig, output_path, dpi)


def plot_wheel_estimation_comparison(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    output_path: str | Path,
    window_size: int = 16,
    config: RoverConfig | None = None,
    fault_type: EncoderFaultType = EncoderFaultType.STUCK_ZERO,
    fault_start_s: float = 4.0,
    seed: int = 77,
    dpi: int = 300,
) -> Path:
    """Plot reconstructed 0-360 deg RR angle, 4 wheel angle increments, and error vs baseline."""
    cfg = config or RoverConfig()
    steps = generate_synthetic_run(
        duration_s=10.0,
        config=cfg,
        profile=DriveProfile.SINE_SLALOM,
        fault_wheel_idx=3,
        fault_type=fault_type,
        fault_start_s=fault_start_s,
        seed=seed,
    )

    t = np.array([s.t_s for s in steps], dtype=np.float64)
    d_fl = np.array([s.measured_delta_angle_deg[0] for s in steps], dtype=np.float64)
    d_fr = np.array([s.measured_delta_angle_deg[1] for s in steps], dtype=np.float64)
    d_rl = np.array([s.measured_delta_angle_deg[2] for s in steps], dtype=np.float64)
    d_rr_meas = np.array([s.measured_delta_angle_deg[3] for s in steps], dtype=np.float64)
    d_rr_true = np.array([s.true_delta_angle_deg[3] for s in steps], dtype=np.float64)

    ang_rr_true = np.array([s.true_angle_deg[3] for s in steps], dtype=np.float64)
    ang_rr_meas = np.array([s.quantized_angle_deg[3] for s in steps], dtype=np.float64)

    est_d_rr = _predict_episode_rr(steps, model, normalizer, window_size=window_size)

    # Reconstruct RR angle by modulo accumulation from last healthy quantized reading before fault_start_s
    fault_idx = int(np.argmax(t >= fault_start_s))
    est_ang_rr = np.full(len(steps), np.nan, dtype=np.float64)
    ang_mae: float | None = None
    ang_rmse: float | None = None
    if fault_idx > 0:
        curr_ang = float(ang_rr_meas[fault_idx - 1])
        est_ang_rr[fault_idx - 1] = curr_ang
        for k in range(fault_idx, len(steps)):
            d_val = est_d_rr[k] if np.isfinite(est_d_rr[k]) else float(d_fr[k])
            curr_ang = (curr_ang + float(d_val)) % 360.0
            est_ang_rr[k] = curr_ang

        ang_errs = np.array(
            [
                angle_diff_deg(float(ang_rr_true[k]), float(est_ang_rr[k]))
                for k in range(fault_idx, len(steps))
            ],
            dtype=np.float64,
        )
        if len(ang_errs) > 0:
            ang_mae = float(np.mean(np.abs(ang_errs)))
            ang_rmse = float(np.sqrt(np.mean(ang_errs * ang_errs)))

    post_mask = (t >= fault_start_s) & np.isfinite(est_d_rr)
    model_err = est_d_rr - d_rr_true
    base_err = d_fr - d_rr_true

    model_rmse = float(np.sqrt(np.mean(model_err[post_mask] ** 2)))
    model_mae = float(np.mean(np.abs(model_err[post_mask])))
    base_rmse = float(np.sqrt(np.mean(base_err[post_mask] ** 2)))
    base_mae = float(np.mean(np.abs(base_err[post_mask])))
    lsb_12 = 360.0 / (1 << cfg.encoder_bits)

    fig, axes = plt.subplots(3, 1, figsize=(12.0, 9.5), sharex=True, constrained_layout=True)

    for ax in axes:
        ax.axvspan(fault_start_s, t[-1], color=_VERMILION, alpha=0.07)
        ax.axvline(fault_start_s, color=_VERMILION, linestyle="--", linewidth=1.2)
        _style_axes(ax)

    # Panel 1 (TOP): Reconstructed 0-360 deg angle
    ax = axes[0]
    t_true, a_true = _break_angle_wraps(t, ang_rr_true)
    t_meas, a_meas = _break_angle_wraps(t, ang_rr_meas)
    t_est, a_est = _break_angle_wraps(t, est_ang_rr)
    ax.plot(t_meas, a_meas, color=_VERMILION, linewidth=1.4, linestyle=":", label="RR odczyt enkodera")
    ax.plot(t_true, a_true, color=_DARK, linewidth=2.0, label="RR kąt prawdziwy")
    ax.plot(t_est, a_est, color=_GREEN, linewidth=1.8, linestyle="--", label="RR kąt odtworzony (model)")
    ax.set_ylabel("Kąt RR [deg]")
    ax.set_ylim(-10.0, 370.0)
    ax.set_title("Odtworzony kąt enkodera RR 0-360 deg po awarii STUCK_ZERO (t = 4.0 s)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    if ang_mae is not None and ang_rmse is not None:
        ang_summary_txt = (
            f"Kąt po awarii (t >= {fault_start_s:.1f} s):\n"
            f"MAE = {ang_mae:.2f} deg, RMSE = {ang_rmse:.2f} deg"
        )
        ax.text(
            0.015,
            0.93,
            ang_summary_txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": _GRAY, "alpha": 0.92},
        )

    # Panel 2 (MIDDLE): 4 wheel angle increments
    ax = axes[1]
    ax.plot(t, d_fl, color=_SKY, linewidth=1.0, alpha=0.45, label="FL (sprawny)")
    ax.plot(t, d_fr, color=_ORANGE, linewidth=1.1, alpha=0.55, label="FR (sprawny)")
    ax.plot(t, d_rl, color=_PURPLE, linewidth=1.0, alpha=0.45, label="RL (sprawny)")
    ax.plot(t, d_rr_meas, color=_VERMILION, linewidth=1.5, linestyle=":", label="RR uszkodzony enkoder")
    ax.plot(t, d_rr_true, color=_DARK, linewidth=2.2, label="RR przyrost prawdziwy")
    ax.plot(t, est_d_rr, color=_GREEN, linewidth=1.9, linestyle="--", label="RR estymowany (model)")
    ax.set_ylabel("Przyrost kąta [deg/krok]")
    ax.set_title("Przebieg przyrostu kąta 4 kół w slalomie [deg/krok] (50 Hz)")
    ax.legend(loc="lower left", ncol=3, fontsize=8.5, frameon=True)

    # Panel 3 (BOTTOM): Estimation error
    ax = axes[2]
    ax.plot(t, base_err, color=_ORANGE, linewidth=1.2, alpha=0.8, label="Baseline (kopia FR -> RR)")
    ax.plot(t, model_err, color=_BLUE, linewidth=1.6, label="Estymator sieciowy")
    ax.axhline(0.0, color=_DARK, linewidth=0.9, linestyle=":")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("Błąd RR [deg/krok]")
    ax.set_title("Błąd estymacji przyrostu kąta RR po awarii enkodera")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    summary_txt = (
        f"Po awarii (t >= {fault_start_s:.1f} s, 1 krok {cfg.encoder_bits}-bit = {lsb_12:.3f} deg):\n"
        f"Model:    RMSE = {model_rmse:.3f}, MAE = {model_mae:.3f} deg/krok\n"
        f"Baseline: RMSE = {base_rmse:.3f}, MAE = {base_mae:.3f} deg/krok"
    )
    ax.text(
        0.985,
        0.93,
        summary_txt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": _GRAY, "alpha": 0.92},
    )

    return _save_figure(fig, output_path, dpi)


def plot_closed_loop_pid_recovery(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    output_path: str | Path,
    window_size: int = 16,
    config: RoverConfig | None = None,
    fault_start_s: float = 4.0,
    seed: int = 123,
    dpi: int = 300,
) -> Path:
    """Compare healthy, blind PID, and fallback-estimator closed-loop runs after STUCK_ZERO."""
    cfg = config or RoverConfig()
    estimator_fn = make_online_estimator_fn(
        model,
        normalizer,
        window_size=window_size,
        dt_s=cfg.dt_s,
    )

    common_kwargs: dict[str, Any] = {
        "duration_s": 10.0,
        "config": cfg,
        "profile": DriveProfile.SINE_SLALOM,
        "fault_wheel_idx": 3,
        "fault_type": EncoderFaultType.STUCK_ZERO,
        "fault_start_s": fault_start_s,
        "seed": seed,
    }
    healthy = simulate_closed_loop_fault(mode="healthy", **common_kwargs)
    blind = simulate_closed_loop_fault(mode="blind_pid", **common_kwargs)
    recovered = simulate_closed_loop_fault(
        mode="fallback_estimator",
        estimator_fn=estimator_fn,
        **common_kwargs,
    )

    t = np.array([s.t_s for s in healthy], dtype=np.float64)
    target_w = np.array([s.target_wheel_radps[3] for s in healthy], dtype=np.float64)

    w_healthy = np.array([s.true_wheel_radps[3] for s in healthy], dtype=np.float64)
    w_blind = np.array([s.true_wheel_radps[3] for s in blind], dtype=np.float64)
    w_rec = np.array([s.true_wheel_radps[3] for s in recovered], dtype=np.float64)

    u_healthy = np.array([s.pid_outputs[3] for s in healthy], dtype=np.float64)
    u_blind = np.array([s.pid_outputs[3] for s in blind], dtype=np.float64)
    u_rec = np.array([s.pid_outputs[3] for s in recovered], dtype=np.float64)

    err_healthy = np.abs(target_w - w_healthy)
    err_blind = np.abs(target_w - w_blind)
    err_rec = np.abs(target_w - w_rec)

    eval_mask = t >= (fault_start_s + 0.2)
    mae_h = float(np.mean(err_healthy[eval_mask]))
    mae_b = float(np.mean(err_blind[eval_mask]))
    mae_r = float(np.mean(err_rec[eval_mask]))

    fig, axes = plt.subplots(3, 1, figsize=(12.0, 9.5), sharex=True, constrained_layout=True)

    for ax in axes:
        ax.axvspan(fault_start_s, t[-1], color=_VERMILION, alpha=0.07)
        ax.axvline(fault_start_s, color=_VERMILION, linestyle="--", linewidth=1.2)
        _style_axes(ax)

    # Panel 1: Wheel speed
    ax = axes[0]
    ax.plot(t, target_w, color=_DARK, linewidth=1.6, linestyle=":", label="Zadana prędkość RR")
    ax.plot(t, w_healthy, color=_BLUE, linewidth=1.8, label="Sprawny enkoder")
    ax.plot(t, w_blind, color=_VERMILION, linewidth=1.8, label="Ślepy PID (bez estymatora)")
    ax.plot(t, w_rec, color=_GREEN, linewidth=1.9, linestyle="--", label="PID + estymator sieciowy")
    ax.set_ylabel("Prędkość RR [rad/s]")
    ax.set_title("Uproszczona pętla PID (poglądowo): prędkość z różniczki estymowanego kąta")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=True)

    # Panel 2: PID control output
    ax = axes[1]
    ax.plot(t, u_healthy, color=_BLUE, linewidth=1.6, label="Sprawny enkoder")
    ax.plot(t, u_blind, color=_VERMILION, linewidth=1.8, label="Ślepy PID (nasycenie do +1.0)")
    ax.plot(t, u_rec, color=_GREEN, linewidth=1.8, linestyle="--", label="PID + estymator")
    ax.set_ylabel("Sterowanie PID u_rr")
    ax.set_ylim(-1.12, 1.15)
    ax.set_title("Sygnał sterujący regulatora PID dla koła RR")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel 3: Absolute tracking error
    ax = axes[2]
    ax.plot(t, err_healthy, color=_BLUE, linewidth=1.5, label=f"Sprawny enkoder (MAE = {mae_h:.3f} rad/s)")
    ax.plot(t, err_blind, color=_VERMILION, linewidth=1.7, label=f"Ślepy PID (MAE = {mae_b:.3f} rad/s)")
    ax.plot(t, err_rec, color=_GREEN, linewidth=1.8, linestyle="--", label=f"PID + estymator (MAE = {mae_r:.3f} rad/s)")
    ax.set_xlabel("Czas [s]")
    ax.set_ylabel("|target - true| [rad/s]")
    ax.set_title("Bezwzględny błąd śledzenia zadanej prędkości")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    return _save_figure(fig, output_path, dpi)


def plot_benchmark_and_learning_curves(
    metrics_df: pd.DataFrame,
    histories: dict[str, dict[str, list[float]]],
    output_path: str | Path,
    best_model_key: str | None = None,
    dpi: int = 300,
) -> Path:
    """Plot RMSE bar comparison across models/features alongside train/val learning curves."""
    fig, (ax_bar, ax_curve) = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)

    # Left panel: grouped bar chart
    baseline_rows = metrics_df[metrics_df["model"] == "Baseline_Copy_FR_to_RR"]
    model_rows = metrics_df[metrics_df["model"] != "Baseline_Copy_FR_to_RR"].copy()

    preferred_models = ["SingleStepMLP", "WindowMLP", "RecurrentGRU"]
    preferred_feats = ["F1_encoders_only", "F2_encoders_cmd", "F3_full_control"]
    models = [m for m in preferred_models if m in set(model_rows["model"])]
    for m in model_rows["model"].unique():
        if m not in models:
            models.append(m)

    feats = [f for f in preferred_feats if f in set(model_rows["feature_set"])]
    for f in model_rows["feature_set"].unique():
        if f not in feats:
            feats.append(f)

    feat_colors = {
        "F1_encoders_only": _SKY,
        "F2_encoders_cmd": _BLUE,
        "F3_full_control": _GREEN,
    }
    feat_short = {
        "F1_encoders_only": "F1 (same enkodery)",
        "F2_encoders_cmd": "F2 (+ komendy)",
        "F3_full_control": "F3 (+ PID i target)",
    }

    x = np.arange(len(models), dtype=np.float64)
    n_feats = max(1, len(feats))
    bar_width = 0.72 / n_feats

    max_val = 0.0
    for idx, feat in enumerate(feats):
        offset = (idx - 0.5 * (n_feats - 1)) * bar_width
        heights = []
        for m in models:
            sub = model_rows[(model_rows["model"] == m) & (model_rows["feature_set"] == feat)]
            val = float(sub["test_rmse"].iloc[0]) if not sub.empty else np.nan
            heights.append(val)
            if np.isfinite(val):
                max_val = max(max_val, val)

        bars = ax_bar.bar(
            x + offset,
            heights,
            width=bar_width * 0.92,
            color=feat_colors.get(feat, _ORANGE),
            label=feat_short.get(feat, feat),
            edgecolor="white",
            linewidth=0.6,
        )
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.002,
                    f"{h:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90 if n_feats >= 3 else 0,
                )

    if not baseline_rows.empty:
        base_rmse = float(baseline_rows["test_rmse"].iloc[0])
        max_val = max(max_val, base_rmse)
        ax_bar.axhline(
            base_rmse,
            color=_VERMILION,
            linestyle="--",
            linewidth=1.5,
            label=f"Baseline FR->RR ({base_rmse:.4f})",
        )

    lsb_12 = 360.0 / 4096.0
    max_val = max(max_val, lsb_12)
    ax_bar.axhline(
        lsb_12,
        color=_GRAY,
        linestyle=":",
        linewidth=1.4,
        label=f"Krok kwantyzacji 12-bit ({lsb_12:.3f})",
    )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(models)
    ax_bar.set_ylabel("Test RMSE [deg/krok]")
    ax_bar.set_ylim(0.0, max_val * 1.25 if max_val > 0.0 else 0.2)
    ax_bar.set_title("Porównanie architektur i zestawów cech")
    ax_bar.legend(loc="upper right", fontsize=8.0, frameon=True)
    _style_axes(ax_bar)

    # Right panel: learning curves
    resolved_key = best_model_key
    if resolved_key is None or resolved_key not in histories:
        if not model_rows.empty:
            best_row = model_rows.sort_values("best_val_rmse", ascending=True).iloc[0]
            resolved_key = f"{best_row['model']}__{best_row['feature_set']}"
        elif histories:
            resolved_key = next(iter(histories.keys()))

    feat_tag_map = {
        "F1_encoders_only": "F1",
        "F2_encoders_cmd": "F2",
        "F3_full_control": "F3",
    }

    if resolved_key is not None and resolved_key in histories:
        best_hist = histories[resolved_key]
        if "__" in resolved_key:
            best_model_name, best_feat_name = resolved_key.split("__", maxsplit=1)
        else:
            best_model_name, best_feat_name = resolved_key, ""
        best_feat_tag = feat_tag_map.get(best_feat_name, best_feat_name)
        best_prefix = f"{best_model_name} ({best_feat_tag})" if best_feat_tag else best_model_name

        epochs = np.arange(1, len(best_hist["train_rmse"]) + 1)
        ax_curve.plot(
            epochs,
            best_hist["train_rmse"],
            color=_BLUE,
            linewidth=1.9,
            label=f"{best_prefix}: trening (train)",
        )
        ax_curve.plot(
            epochs,
            best_hist["val_rmse"],
            color=_GREEN,
            linewidth=1.9,
            linestyle="--",
            label=f"{best_prefix}: walidacja (val)",
        )
        best_ep_idx = int(np.argmin(best_hist["val_rmse"])) + 1
        best_ep_val = float(min(best_hist["val_rmse"]))
        ax_curve.plot(
            [best_ep_idx],
            [best_ep_val],
            marker="o",
            markersize=6.5,
            color=_GREEN,
            markeredgecolor=_DARK,
            zorder=5,
        )
        ax_curve.axvline(
            best_ep_idx,
            color=_GRAY,
            linestyle=":",
            linewidth=1.3,
            label=f"Early stopping {best_model_name} (ep. {best_ep_idx}, val={best_ep_val:.4f})",
        )

        # Contrast against SingleStepMLP on the same feature set if present
        contrast_key = f"SingleStepMLP__{best_feat_name}" if best_feat_name else ""
        if contrast_key and contrast_key != resolved_key and contrast_key in histories:
            c_hist = histories[contrast_key]
            c_epochs = np.arange(1, len(c_hist["val_rmse"]) + 1)
            ax_curve.plot(
                c_epochs,
                c_hist["val_rmse"],
                color=_VERMILION,
                linewidth=1.5,
                linestyle="-.",
                alpha=0.9,
                label=f"SingleStepMLP ({best_feat_tag}): walidacja (val)",
            )
        curve_title = f"Krzywe uczenia: {best_prefix} train vs val"
    else:
        curve_title = "Krzywe uczenia (train vs val)"

    ax_curve.set_xlabel("Epoka")
    ax_curve.set_ylabel("RMSE [deg/krok]")
    ax_curve.set_title(curve_title)
    ax_curve.legend(loc="upper right", fontsize=8.0, frameon=True)
    _style_axes(ax_curve)

    fig.suptitle("Benchmark modeli i przebieg treningu", fontsize=13, fontweight="bold")
    return _save_figure(fig, output_path, dpi)


def generate_all_plots(
    output_dir: str | Path,
    config: RoverConfig | None = None,
    dpi: int = 300,
) -> dict[str, Path]:
    """Load saved benchmark artifacts and generate all 4 PNG plots in output_dir/plots."""
    out_dir = Path(output_dir)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.read_csv(out_dir / "metrics_summary.csv")
    histories: dict[str, dict[str, list[float]]] = json.loads(
        (out_dir / "training_histories.json").read_text(encoding="utf-8")
    )
    meta: dict[str, Any] = json.loads(
        (out_dir / "best_model_meta.json").read_text(encoding="utf-8")
    )

    normalizer = FeatureNormalizer.from_dict(meta["normalizer"])
    window_size = int(meta["window_size"])
    model = build_model(
        model_name=str(meta["model_name"]),
        input_dim=len(normalizer.feature_cols),
        window_size=window_size,
    )
    state_dict = torch.load(out_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    best_key = f"{meta['model_name']}__{meta['feature_set']}"

    return {
        "quantization_and_noise": plot_quantization_and_noise(
            plots_dir / "01_quantization_and_noise.png",
            config=config,
            dpi=dpi,
        ),
        "wheel_estimation_comparison": plot_wheel_estimation_comparison(
            model=model,
            normalizer=normalizer,
            output_path=plots_dir / "02_wheel_estimation_comparison.png",
            window_size=window_size,
            config=config,
            dpi=dpi,
        ),
        "closed_loop_pid_recovery": plot_closed_loop_pid_recovery(
            model=model,
            normalizer=normalizer,
            output_path=plots_dir / "03_closed_loop_pid_recovery.png",
            window_size=window_size,
            config=config,
            dpi=dpi,
        ),
        "benchmark_features_and_models": plot_benchmark_and_learning_curves(
            metrics_df=metrics_df,
            histories=histories,
            output_path=plots_dir / "04_benchmark_features_and_models.png",
            best_model_key=best_key,
            dpi=dpi,
        ),
    }
