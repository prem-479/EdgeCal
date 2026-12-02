"""Plotting helpers for calibration reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calibration import JointCalibration


def plot_error_comparison(baseline: pd.DataFrame,
                          compensated: pd.DataFrame,
                          output_path: str | Path) -> None:
    base_error = np.abs(baseline["measured_deg"] - baseline["target_deg"])
    comp_error = np.abs(compensated["measured_deg"] - compensated["target_deg"])
    values = [float(base_error.mean()), float(comp_error.mean())]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(["Before calibration", "After compensation"], values)
    ax.set_ylabel("Mean absolute position error (degrees)")
    ax.set_title("Validation error: baseline vs compensated")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{value:.3f}°", ha="center", va="bottom")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_hysteresis(frame: pd.DataFrame,
                    model: JointCalibration,
                    output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for direction, label in [(1, "Increasing-angle approach"),
                             (-1, "Decreasing-angle approach")]:
        subset = frame[frame["direction"] == direction]
        grouped = subset.groupby("commanded_deg")["measured_deg"].mean()
        ax.plot(grouped.index, grouped.values, marker="o", markersize=3,
                linewidth=1.2, label=label)
    x = np.linspace(frame["commanded_deg"].min(),
                    frame["commanded_deg"].max(), 100)
    ax.plot(x, model.offset_deg + model.gain * x + model.backlash_deg,
            linestyle="--", label="Fitted model (+1)")
    ax.plot(x, model.offset_deg + model.gain * x - model.backlash_deg,
            linestyle="--", label="Fitted model (-1)")
    ax.set_xlabel("Commanded angle (degrees)")
    ax.set_ylabel("Measured angle (degrees)")
    ax.set_title(f"{model.joint}: directional hysteresis and fitted model")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_joint_mae(baseline: pd.DataFrame,
                   compensated: pd.DataFrame,
                   output_path: str | Path) -> None:
    joints = sorted(set(baseline["joint"]) & set(compensated["joint"]))
    before = [abs(baseline.loc[baseline.joint == j, "measured_deg"] -
                  baseline.loc[baseline.joint == j, "target_deg"]).mean()
              for j in joints]
    after = [abs(compensated.loc[compensated.joint == j, "measured_deg"] -
                 compensated.loc[compensated.joint == j, "target_deg"]).mean()
             for j in joints]
    x = np.arange(len(joints))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - width / 2, before, width, label="Before")
    ax.bar(x + width / 2, after, width, label="After")
    ax.set_xticks(x, joints)
    ax.set_ylabel("Mean absolute error (degrees)")
    ax.set_title("Per-joint validation error")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
