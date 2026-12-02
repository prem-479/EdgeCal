#!/usr/bin/env python3
"""Compare held-out baseline and compensated hardware validation sweeps."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from edgecal.reporting import evaluate_validation
from edgecal.plotting import plot_error_comparison, plot_joint_mae


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--compensated", required=True)
    parser.add_argument("--output-dir", default="outputs/hardware")
    args = parser.parse_args()
    baseline = pd.read_csv(args.baseline)
    compensated = pd.read_csv(args.compensated)
    baseline = baseline[(baseline["mode"] == "baseline") &
                        (baseline["split"] == "validation")]
    compensated = compensated[compensated["split"] == "validation"]
    if baseline.empty or compensated.empty:
        raise SystemExit("Need baseline and compensated validation samples")
    result = evaluate_validation(baseline, compensated)
    result["data_status"] = "HARDWARE_RESULTS_FROM_PROVIDED_CSV_FILES"
    out = Path(args.output_dir)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    (out / "hardware_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    plot_error_comparison(baseline, compensated,
                          out / "plots" / "hardware_validation_error.png")
    plot_joint_mae(baseline, compensated,
                   out / "plots" / "hardware_per_joint_mae.png")
    print(json.dumps(result, indent=2))
    print(f"Saved metrics and plots under {out}")


if __name__ == "__main__":
    main()
