"""Optional LeRobot/Feetech adapter for one STS3215 motor at a time.

The adapter deliberately requires user-supplied raw-count and joint-angle
limits. It does not assume that motor encoder counts equal physical arm-joint
degrees, because the linkage and servo installation determine that mapping.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MotorMapping:
    motor_id: int
    raw_min: int
    raw_max: int
    joint_min_deg: float
    joint_max_deg: float
    sweep_min_deg: float
    sweep_max_deg: float

    @classmethod
    def from_dict(cls, data: dict) -> "MotorMapping":
        required = ["id", "raw_min", "raw_max", "joint_min_deg",
                    "joint_max_deg", "sweep_min_deg", "sweep_max_deg"]
        missing = [key for key in required if data.get(key) is None]
        if missing:
            raise ValueError(
                "Hardware config is incomplete. Set these values only after "
                f"checking your arm: {', '.join(missing)}"
            )
        mapping = cls(
            motor_id=int(data["id"]),
            raw_min=int(data["raw_min"]),
            raw_max=int(data["raw_max"]),
            joint_min_deg=float(data["joint_min_deg"]),
            joint_max_deg=float(data["joint_max_deg"]),
            sweep_min_deg=float(data["sweep_min_deg"]),
            sweep_max_deg=float(data["sweep_max_deg"]),
        )
        if mapping.raw_max == mapping.raw_min:
            raise ValueError("raw_min and raw_max must be different")
        if mapping.joint_max_deg <= mapping.joint_min_deg:
            raise ValueError("joint_max_deg must be greater than joint_min_deg")
        if not (mapping.joint_min_deg <= mapping.sweep_min_deg <
                mapping.sweep_max_deg <= mapping.joint_max_deg):
            raise ValueError("Sweep limits must be inside mechanical joint limits")
        return mapping

    def degrees_to_raw(self, angle_deg: float) -> int:
        if not self.joint_min_deg <= angle_deg <= self.joint_max_deg:
            raise ValueError(
                f"Requested {angle_deg:.2f}° is outside configured mechanical "
                f"limits [{self.joint_min_deg:.2f}°, {self.joint_max_deg:.2f}°]"
            )
        fraction = ((angle_deg - self.joint_min_deg) /
                    (self.joint_max_deg - self.joint_min_deg))
        raw = round(self.raw_min + fraction * (self.raw_max - self.raw_min))
        return int(max(min(self.raw_min, self.raw_max),
                       min(max(self.raw_min, self.raw_max), raw)))

    def raw_to_degrees(self, raw: int | float) -> float:
        fraction = ((float(raw) - self.raw_min) /
                    (self.raw_max - self.raw_min))
        return self.joint_min_deg + fraction * (
            self.joint_max_deg - self.joint_min_deg
        )


class LeRobotFeetechAdapter:
    """Small wrapper around LeRobot's SerialMotorsBus API."""

    def __init__(self, port: str, joint_name: str, mapping: MotorMapping):
        try:
            from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
        except ImportError as exc:
            raise RuntimeError(
                "LeRobot with Feetech support is required for hardware mode. "
                "Follow the current LeRobot installation instructions, then "
                "retry. The simulation does not need LeRobot."
            ) from exc

        self.joint_name = joint_name
        self.mapping = mapping
        self.bus = SerialMotorsBus(
            port=port,
            motors={joint_name: Motor(
                mapping.motor_id, "sts3215", MotorNormMode.RANGE_M100_100
            )},
        )
        self._connected = False

    def connect(self) -> None:
        self.bus.connect()
        self._connected = True

    def disconnect(self) -> None:
        if self._connected:
            self.bus.disconnect()
            self._connected = False

    def read_angle_deg(self) -> float:
        if not self._connected:
            raise RuntimeError("Motor bus is not connected")
        raw = self.bus.read("Present_Position", self.joint_name,
                            normalize=False)
        return self.mapping.raw_to_degrees(raw)

    def command_angle_deg(self, angle_deg: float) -> None:
        if not self._connected:
            raise RuntimeError("Motor bus is not connected")
        raw = self.mapping.degrees_to_raw(angle_deg)
        self.bus.write("Goal_Position", self.joint_name, raw,
                       normalize=False)
