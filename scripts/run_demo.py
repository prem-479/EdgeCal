#!/usr/bin/env python3
"""Generate the reproducible simulated dataset, fit models and make plots."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from edgecal.calibration import fit_all_joints, calibration_models_to_json
from edgecal.plotting import (plot_error_comparison, plot_hysteresis,
                              plot_joint_mae)
from edgecal.reporting import evaluate_validation
from edgecal.simulation import generate_simulated_dataset


def main() -> None:
    data_dir = ROOT / "data" / "demo"
    out_dir = ROOT / "outputs" / "demo"
    plots_dir = out_dir / "plots"
    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    baseline, compensated, truth = generate_simulated_dataset()
    train = baseline[baseline["split"] == "train"]
    models = fit_all_joints(train)

    baseline.to_csv(data_dir / "baseline_sweep_simulated.csv", index=False)
    compensated.to_csv(data_dir / "compensated_validation_simulated.csv", index=False)
    truth.to_csv(data_dir / "simulation_truth_DO_NOT_CITE_AS_MEASURED.csv", index=False)

    with (out_dir / "calibration.json").open("w", encoding="utf-8") as file:
        json.dump({
            "data_origin": "SIMULATED_NOT_HARDWARE",
            "model": "measured = offset + gain * commanded + backlash * direction",
            "direction_convention": "+1 increasing-angle approach; -1 decreasing-angle approach",
            "models": calibration_models_to_json(models),
        }, file, indent=2)

    parameter_frame = pd.DataFrame([model.to_dict() for model in models.values()])
    parameter_frame.to_csv(out_dir / "calibration_parameters.csv", index=False)

    metrics = evaluate_validation(baseline, compensated)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    plot_error_comparison(
        baseline[baseline["split"] == "validation"], compensated,
        plots_dir / "validation_error_before_after.png"
    )
    plot_joint_mae(
        baseline[baseline["split"] == "validation"], compensated,
        plots_dir / "per_joint_validation_mae.png"
    )
    plot_hysteresis(
        baseline[(baseline["joint"] == "J1") & (baseline["split"] == "train")],
        models["J1"], plots_dir / "J1_hysteresis_fit.png"
    )

    print("EdgeCal demo completed. DATA IS SIMULATED, NOT HARDWARE-MEASURED.")
    print(f"Baseline samples: {len(baseline)}")
    print(f"Compensated validation samples: {len(compensated)}")
    print(f"Training samples: {len(train)}")
    print(f"Mean fitted R²: {parameter_frame['r_squared'].mean():.6f}")
    print(f"Baseline validation MAE: {metrics['baseline_validation']['mae_deg']:.4f}°")
    print(f"Compensated validation MAE: {metrics['compensated_validation']['mae_deg']:.4f}°")
    print(f"MAE reduction: {metrics['mae_improvement_percent']:.2f}%")
    print(f"Outputs: {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
