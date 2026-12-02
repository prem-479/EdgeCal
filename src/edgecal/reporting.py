"""Compute aggregate and per-joint validation metrics."""

from __future__ import annotations

from .metrics import calculate_error_metrics, improvement_percent
import pandas as pd


def evaluate_validation(baseline: pd.DataFrame,
                        compensated: pd.DataFrame) -> dict:
    baseline_val = baseline[baseline["split"] == "validation"]
    compensated_val = compensated[compensated["split"] == "validation"]
    if baseline_val.empty or compensated_val.empty:
        raise ValueError("Both baseline and compensated validation samples are required")

    before = calculate_error_metrics(baseline_val["target_deg"],
                                     baseline_val["measured_deg"])
    after = calculate_error_metrics(compensated_val["target_deg"],
                                    compensated_val["measured_deg"])
    result = {
        "data_status": "SIMULATED_EXAMPLE_NOT_HARDWARE_RESULTS",
        "baseline_validation": before,
        "compensated_validation": after,
        "mae_improvement_percent": improvement_percent(
            before["mae_deg"], after["mae_deg"]
        ),
        "rmse_improvement_percent": improvement_percent(
            before["rmse_deg"], after["rmse_deg"]
        ),
        "per_joint": {},
    }
    for joint in sorted(set(baseline_val["joint"]) &
                        set(compensated_val["joint"])):
        b = baseline_val[baseline_val["joint"] == joint]
        c = compensated_val[compensated_val["joint"] == joint]
        bm = calculate_error_metrics(b["target_deg"], b["measured_deg"])
        cm = calculate_error_metrics(c["target_deg"], c["measured_deg"])
        result["per_joint"][joint] = {
            "baseline_mae_deg": bm["mae_deg"],
            "compensated_mae_deg": cm["mae_deg"],
            "mae_improvement_percent": improvement_percent(
                bm["mae_deg"], cm["mae_deg"]
            ),
        }
    return result
