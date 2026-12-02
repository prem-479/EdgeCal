#!/usr/bin/env python3
"""Fit joint calibration parameters from a baseline CSV."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from edgecal.calibration import fit_all_joints, calibration_models_to_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Baseline sweep CSV")
    parser.add_argument("--output", default="outputs/hardware/calibration.json")
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    if "mode" in frame.columns:
        frame = frame[frame["mode"] == "baseline"]
    if "split" in frame.columns:
        frame = frame[frame["split"] == "train"]
    models = fit_all_joints(frame)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as file:
        json.dump({
            "data_origin": "HARDWARE_DATASET_CHECK_SOURCE_CSV",
            "model": "measured = offset + gain * commanded + backlash * direction",
            "direction_convention": "+1 increasing-angle approach; -1 decreasing-angle approach",
            "models": calibration_models_to_json(models),
        }, file, indent=2)
    print(f"Saved calibration model: {out}")
    for joint, model in models.items():
        print(f"{joint}: offset={model.offset_deg:.4f}°, gain={model.gain:.6f}, "
              f"backlash={model.backlash_deg:.4f}°, R²={model.r_squared:.6f}")


if __name__ == "__main__":
    main()
