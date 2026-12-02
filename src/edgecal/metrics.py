"""Error metrics for baseline and compensated calibration trials."""

from __future__ import annotations

import numpy as np


def calculate_error_metrics(target_deg, measured_deg) -> dict[str, float | int]:
    target = np.asarray(target_deg, dtype=float)
    measured = np.asarray(measured_deg, dtype=float)
    if target.shape != measured.shape or target.size == 0:
        raise ValueError("target_deg and measured_deg must have equal non-zero size")
    error = measured - target
    absolute = np.abs(error)
    return {
        "samples": int(error.size),
        "mae_deg": float(np.mean(absolute)),
        "rmse_deg": float(np.sqrt(np.mean(error ** 2))),
        "max_abs_error_deg": float(np.max(absolute)),
        "bias_deg": float(np.mean(error)),
    }


def improvement_percent(before: float, after: float) -> float:
    if before <= 0:
        raise ValueError("before must be greater than zero")
    return float((before - after) / before * 100.0)
