"""Least-squares identification of joint offset, gain and directional backlash."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class JointCalibration:
    """Identified parameters for one joint.

    Model convention:
        measured_deg = offset_deg + gain * commanded_deg
                       + backlash_deg * direction

    direction is +1 when approaching from lower angles and -1 when
    approaching from higher angles. This convention must be kept identical
    during data collection, fitting and command compensation.
    """

    joint: str
    offset_deg: float
    gain: float
    backlash_deg: float
    r_squared: float
    sample_count: int

    def predict_measured(self, commanded_deg: float | np.ndarray,
                         direction: int | np.ndarray) -> float | np.ndarray:
        return (self.offset_deg + self.gain * np.asarray(commanded_deg)
                + self.backlash_deg * np.asarray(direction))

    def command_for_target(self, target_deg: float,
                           direction: int) -> float:
        """Invert the fitted model for a desired output angle."""
        if direction not in (-1, 1):
            raise ValueError("direction must be +1 or -1")
        if self.gain <= 0:
            raise ValueError("calibration gain must be positive")
        return (target_deg - self.offset_deg
                - self.backlash_deg * direction) / self.gain

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _design_matrix(commanded: np.ndarray, direction: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones_like(commanded), commanded, direction))


def fit_joint_calibration(frame: pd.DataFrame) -> JointCalibration:
    """Fit one joint from columns commanded_deg, measured_deg, direction."""
    required = {"commanded_deg", "measured_deg", "direction"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(frame) < 4:
        raise ValueError("At least four samples are required to fit a joint")

    clean = frame.dropna(subset=list(required)).copy()
    commanded = clean["commanded_deg"].to_numpy(dtype=float)
    measured = clean["measured_deg"].to_numpy(dtype=float)
    direction = clean["direction"].to_numpy(dtype=float)

    if not np.isfinite(commanded).all() or not np.isfinite(measured).all():
        raise ValueError("Angle samples must be finite numbers")
    if not np.isin(direction, [-1.0, 1.0]).all():
        raise ValueError("direction values must be either -1 or +1")

    matrix = _design_matrix(commanded, direction)
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, measured, rcond=None)
    if rank < 3:
        raise ValueError(
            "Calibration data is rank-deficient. Include both directions "
            "and a useful spread of commanded angles."
        )

    offset, gain, backlash = (float(v) for v in coefficients)
    if gain <= 0:
        raise ValueError(
            f"Estimated gain is not positive ({gain:.6f}); inspect encoder "
            "scaling, sign and joint-angle mapping."
        )

    fitted = matrix @ coefficients
    residual_sum = float(np.sum((measured - fitted) ** 2))
    total_sum = float(np.sum((measured - np.mean(measured)) ** 2))
    r_squared = 1.0 - residual_sum / total_sum if total_sum > 0 else 1.0
    joint = str(clean["joint"].iloc[0]) if "joint" in clean.columns else "joint"

    return JointCalibration(
        joint=joint,
        offset_deg=offset,
        gain=gain,
        backlash_deg=backlash,
        r_squared=r_squared,
        sample_count=len(clean),
    )


def fit_all_joints(frame: pd.DataFrame) -> dict[str, JointCalibration]:
    """Fit a separate model for every joint in a dataset."""
    if "joint" not in frame.columns:
        raise ValueError("Dataset must contain a 'joint' column")
    models: dict[str, JointCalibration] = {}
    for joint, joint_frame in frame.groupby("joint", sort=True):
        models[str(joint)] = fit_joint_calibration(joint_frame)
    if not models:
        raise ValueError("No joint samples found")
    return models


def calibration_models_to_json(models: dict[str, JointCalibration]) -> dict[str, Any]:
    return {name: model.to_dict() for name, model in models.items()}


def calibration_models_from_json(payload: dict[str, Any]) -> dict[str, JointCalibration]:
    models: dict[str, JointCalibration] = {}
    for name, values in payload.items():
        models[name] = JointCalibration(
            joint=str(values.get("joint", name)),
            offset_deg=float(values["offset_deg"]),
            gain=float(values["gain"]),
            backlash_deg=float(values["backlash_deg"]),
            r_squared=float(values.get("r_squared", float("nan"))),
            sample_count=int(values.get("sample_count", 0)),
        )
    return models
