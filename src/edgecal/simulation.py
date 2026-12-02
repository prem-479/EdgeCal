"""Deterministic six-joint simulator used for a reproducible software demo."""

from __future__ import annotations

import numpy as np
import pandas as pd


# Synthetic plant parameters. These are not measurements from a physical arm.
SIMULATED_TRUTH = {
    "J1": {"offset_deg": -1.40, "gain": 0.985, "backlash_deg": 1.15},
    "J2": {"offset_deg": 1.80, "gain": 1.012, "backlash_deg": 0.95},
    "J3": {"offset_deg": 0.60, "gain": 0.992, "backlash_deg": 1.30},
    "J4": {"offset_deg": -2.00, "gain": 1.021, "backlash_deg": 1.05},
    "J5": {"offset_deg": 1.10, "gain": 0.988, "backlash_deg": 0.90},
    "J6": {"offset_deg": -0.80, "gain": 1.008, "backlash_deg": 1.00},
}


def generate_simulated_dataset(seed: int = 20261202,
                                noise_std_deg: float = 0.28):
    """Return baseline samples, compensated validation samples and truth.

    Six joints × 21 setpoints × 2 approach directions × 6 cycles = 1,512
    baseline samples. Cycles 1–4 are assigned to training and cycles 5–6
    to validation. Compensation performance is evaluated on a separate
    simulated pass for those held-out validation targets.
    """
    rng = np.random.default_rng(seed)
    setpoints = np.linspace(30.0, 150.0, 21)
    baseline_rows: list[dict] = []
    for joint, params in SIMULATED_TRUTH.items():
        for cycle in range(1, 7):
            split = "train" if cycle <= 4 else "validation"
            sequences = [
                (setpoints, 1),
                (setpoints[::-1], -1),
            ]
            for sequence, direction in sequences:
                for sample_index, command in enumerate(sequence):
                    noise = rng.normal(0.0, noise_std_deg)
                    measured = (params["offset_deg"]
                                + params["gain"] * command
                                + params["backlash_deg"] * direction
                                + noise)
                    baseline_rows.append({
                        "joint": joint,
                        "cycle": cycle,
                        "sample": sample_index,
                        "split": split,
                        "mode": "baseline",
                        "target_deg": float(command),
                        "commanded_deg": float(command),
                        "measured_deg": float(measured),
                        "direction": int(direction),
                        "timestamp_s": float(len(baseline_rows) * 0.05),
                        "data_origin": "SIMULATED_NOT_HARDWARE",
                    })

    baseline = pd.DataFrame(baseline_rows)

    # Fit on training data only. This makes the demo's compensation step
    # identical to the physical workflow rather than using hidden truth.
    from .calibration import fit_all_joints

    training = baseline[baseline["split"] == "train"]
    fitted_models = fit_all_joints(training)

    compensated_rows: list[dict] = []
    validation = baseline[baseline["split"] == "validation"]
    for row in validation.itertuples(index=False):
        model = fitted_models[row.joint]
        corrected_command = model.command_for_target(
            target_deg=float(row.target_deg), direction=int(row.direction)
        )
        params = SIMULATED_TRUTH[row.joint]
        # Independent measurement noise on the second pass.
        noise = rng.normal(0.0, noise_std_deg)
        measured_after = (params["offset_deg"]
                          + params["gain"] * corrected_command
                          + params["backlash_deg"] * row.direction
                          + noise)
        compensated_rows.append({
            "joint": row.joint,
            "cycle": row.cycle,
            "sample": row.sample,
            "split": "validation",
            "mode": "compensated",
            "target_deg": float(row.target_deg),
            "commanded_deg": float(corrected_command),
            "measured_deg": float(measured_after),
            "direction": int(row.direction),
            "timestamp_s": float(row.timestamp_s),
            "data_origin": "SIMULATED_NOT_HARDWARE",
        })

    compensated = pd.DataFrame(compensated_rows)
    truth = pd.DataFrame([
        {"joint": joint, **params}
        for joint, params in SIMULATED_TRUTH.items()
    ])
    return baseline, compensated, truth
