#!/usr/bin/env python3
"""Collect one joint's bidirectional sweep using LeRobot + Feetech STS3215.

Safety: this script will not move the arm unless --execute is supplied and
an explicit confirmation phrase is typed. Configure conservative joint and
sweep limits first. Collect one joint at a time.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import yaml

from edgecal.adapters.lerobot_feetech import (
    LeRobotFeetechAdapter, MotorMapping
)
from edgecal.calibration import calibration_models_from_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/so100.example.yaml")
    parser.add_argument("--joint", required=True, help="Joint name, e.g. J1")
    parser.add_argument("--mode", choices=["baseline", "compensated"],
                        default="baseline")
    parser.add_argument("--model", help="Required for compensated mode")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cycles", type=int, default=None)
    parser.add_argument("--execute", action="store_true",
                        help="Actually move the selected motor")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.joint not in config.get("motors", {}):
        raise SystemExit(f"Joint {args.joint} is not present in the config")
    joint_config = config["motors"][args.joint]
    mapping = MotorMapping.from_dict(joint_config)
    settle_time = float(config.get("settle_time_s", 0.35))
    step_deg = float(config.get("sweep_step_deg", 6.0))
    cycles = args.cycles or int(config.get("cycles", 6))
    if step_deg <= 0 or cycles < 1 or settle_time < 0:
        raise SystemExit("step_deg and cycles must be positive; settle time cannot be negative")

    model = None
    if args.mode == "compensated":
        if not args.model:
            raise SystemExit("--model is required for compensated collection")
        payload = json.loads(Path(args.model).read_text(encoding="utf-8"))
        models = calibration_models_from_json(payload["models"])
        if args.joint not in models:
            raise SystemExit(f"No fitted calibration model for {args.joint}")
        model = models[args.joint]
        # Compensated data is a separate held-out run, not training data.
        if cycles > 2:
            raise SystemExit("Use no more than 2 compensated validation cycles by default")

    points = np.arange(mapping.sweep_min_deg,
                       mapping.sweep_max_deg + step_deg * 0.5, step_deg)
    if len(points) < 4:
        raise SystemExit("The configured sweep must contain at least four setpoints")
    if points[-1] > mapping.sweep_max_deg + 1e-6:
        points = points[:-1]
    if points[-1] < mapping.sweep_max_deg - 1e-6:
        points = np.append(points, mapping.sweep_max_deg)

    print("\nEDGE CAL HARDWARE PRE-FLIGHT")
    print(f"Joint: {args.joint} (servo ID {mapping.motor_id})")
    print(f"Mode: {args.mode}; sweep: {points[0]:.1f}° to {points[-1]:.1f}°")
    print(f"Cycles: {cycles}; settle time: {settle_time:.2f}s")
    print("Confirm that the base is secured, the workspace is clear, the gripper/tool is removed or safe, and the sweep limits have been physically checked.")
    if not args.execute:
        print("DRY RUN ONLY: no motor movement. Add --execute to enable movement.")
        return
    confirmation = input('Type exactly "ARM SECURED AND WORKSPACE CLEAR" to continue: ')
    if confirmation != "ARM SECURED AND WORKSPACE CLEAR":
        raise SystemExit("Confirmation not received; aborting without movement")

    adapter = LeRobotFeetechAdapter(config["port"], args.joint, mapping)
    rows = []
    try:
        adapter.connect()
        current = adapter.read_angle_deg()
        print(f"Connected. Current mapped angle: {current:.2f}°")

        def send_and_log(target: float, direction: int, cycle: int,
                         sample_index: int) -> None:
            command = (model.command_for_target(target, direction)
                       if model is not None else float(target))
            # The mapping class enforces configured mechanical limits.
            adapter.command_angle_deg(command)
            time.sleep(settle_time)
            measured = adapter.read_angle_deg()
            split = ("train" if args.mode == "baseline" and cycle < 4
                     else "validation")
            rows.append({
                "joint": args.joint,
                "cycle": cycle + 1,
                "sample": sample_index,
                "split": split,
                "mode": args.mode,
                "target_deg": float(target),
                "commanded_deg": float(command),
                "measured_deg": float(measured),
                "direction": int(direction),
                "timestamp_s": time.time(),
                "data_origin": "HARDWARE_LOG",
            })
            print(f"cycle {cycle + 1}/{cycles} | target {target:7.2f}° | "
                  f"command {command:7.2f}° | measured {measured:7.2f}°")

        for cycle in range(cycles):
            # Establish the lower endpoint before logging the increasing leg.
            # This endpoint move is intentionally not included as a sample.
            start_direction = -1
            start_command = (model.command_for_target(float(points[0]), start_direction)
                             if model is not None else float(points[0]))
            adapter.command_angle_deg(start_command)
            time.sleep(settle_time)
            adapter.read_angle_deg()

            sample_index = 0
            for target in points[1:]:
                send_and_log(float(target), +1, cycle, sample_index)
                sample_index += 1
            for target in points[-2::-1]:
                send_and_log(float(target), -1, cycle, sample_index)
                sample_index += 1

    finally:
        adapter.disconnect()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved {len(rows)} hardware samples to {output}")
    print("Inspect the CSV before fitting. Stop immediately if the arm binds, vibrates, heats, or approaches a hard stop.")


if __name__ == "__main__":
    main()
