import numpy as np
import pandas as pd
import pytest

from edgecal.calibration import fit_joint_calibration
from edgecal.metrics import calculate_error_metrics, improvement_percent


def test_least_squares_recovers_known_parameters():
    commands = np.tile(np.array([10, 20, 30, 40, 50], dtype=float), 2)
    directions = np.repeat([1, -1], 5)
    measured = 2.0 + 1.03 * commands + 1.25 * directions
    frame = pd.DataFrame({
        "joint": "J1",
        "commanded_deg": commands,
        "measured_deg": measured,
        "direction": directions,
    })
    model = fit_joint_calibration(frame)
    assert model.offset_deg == pytest.approx(2.0)
    assert model.gain == pytest.approx(1.03)
    assert model.backlash_deg == pytest.approx(1.25)
    assert model.r_squared == pytest.approx(1.0)


def test_command_inverse_reaches_target_in_fitted_model():
    commands = np.tile(np.array([10, 20, 30, 40, 50], dtype=float), 2)
    directions = np.repeat([1, -1], 5)
    measured = -1.0 + 0.98 * commands + 0.8 * directions
    frame = pd.DataFrame({
        "joint": "J2",
        "commanded_deg": commands,
        "measured_deg": measured,
        "direction": directions,
    })
    model = fit_joint_calibration(frame)
    target = 35.0
    for direction in (-1, 1):
        command = model.command_for_target(target, direction)
        assert model.predict_measured(command, direction) == pytest.approx(target)


def test_invalid_direction_is_rejected():
    frame = pd.DataFrame({
        "joint": ["J1"] * 4,
        "commanded_deg": [10, 20, 30, 40],
        "measured_deg": [10, 20, 30, 40],
        "direction": [1, 1, 0, -1],
    })
    with pytest.raises(ValueError, match="direction"):
        fit_joint_calibration(frame)


def test_metrics():
    metrics = calculate_error_metrics([0, 10], [1, 12])
    assert metrics["mae_deg"] == pytest.approx(1.5)
    assert metrics["rmse_deg"] == pytest.approx(np.sqrt(2.5))
    assert improvement_percent(2.0, 1.0) == pytest.approx(50.0)
