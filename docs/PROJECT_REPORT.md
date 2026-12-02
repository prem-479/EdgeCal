# EdgeCal: Robotic Arm Calibration and Backlash Compensation Using System Identification

## Abstract

EdgeCal is a compact system-identification project for a low-cost, six-joint servo manipulator. It records commanded joint angles and position feedback during increasing- and decreasing-angle sweeps. A least-squares model estimates joint offset, gain and directional backlash, after which an inverse model generates compensated commands. The target deployment is an NVIDIA Jetson Orin Nano; an RTX 3090 workstation can be used for offline analysis and visualization.

**Result status:** This packaged report's numerical results come from a reproducible synthetic simulator. They are software-demo results, not measurements from an SO-100 robot.

## Objectives

1. Measure command-to-feedback positioning error.
2. Identify offset, gain and direction-dependent backlash for each joint.
3. Fit per-joint parameters using least squares.
4. Apply direction-aware command compensation.
5. Evaluate the model on separate validation cycles.

## System and tools

| Item | Specification |
|---|---|
| Manipulator target | SO-100 / SO-ARM100, six joints |
| Actuators | Feetech STS3215 servo motors |
| Edge target | NVIDIA Jetson Orin Nano |
| Offline workstation | NVIDIA RTX 3090 |
| Software | Python, NumPy, Pandas, SciPy, Matplotlib, LeRobot adapter |
| Measurement | Servo position feedback; external output-side encoder recommended for link-level backlash validation |

The RTX 3090 is not required for the least-squares calculation. The Orin Nano can run the fitted model and command-compensation calculation locally.

## Mathematical model

For each joint, the fitted model is:

\[
\theta_m = o + g\theta_c + bd + \epsilon
\]

where \(\theta_m\) is measured angle, \(\theta_c\) is commanded angle, \(o\) is offset, \(g\) is gain, \(b\) is directional backlash coefficient, and \(d\) is +1 for increasing-angle approach or -1 for decreasing-angle approach.

The compensated command for a target angle is:

\[
\theta_{command} = \frac{\theta_{target}-o-bd}{g}
\]

Each joint is fitted independently using the least-squares solution of the design matrix columns \([1,\theta_c,d]\).

## Experimental design used by the simulator

| Quantity | Value |
|---|---:|
| Number of joints | 6 |
| Setpoints per directional sweep | 21 |
| Setpoint range | 30°–150° |
| Increment | 6° |
| Approach directions | 2 |
| Repeated cycles per joint | 6 |
| Training cycles | 4 |
| Validation cycles | 2 |
| Baseline samples | 1,512 |
| Training samples | 1,008 |
| Baseline validation samples | 504 |
| Compensated validation samples | 504 |

The simulator adds zero-mean Gaussian measurement noise with a standard deviation of 0.28°. Compensation parameters are fitted using training cycles only. Validation cycles are kept separate.

## Identified parameters from the simulated dataset

The script `scripts/run_demo.py` generates the data and fits the model. The table below lists the fitted parameters from the deterministic demo dataset (168 training samples per joint).

| Joint | Offset (°) | Gain | Backlash coefficient (°) | Training R² |
|---|---:|---:|---:|---:|
| J1 | -1.3592 | 0.984474 | 1.1337 | 0.999935 |
| J2 | 1.7258 | 1.012295 | 0.9216 | 0.999947 |
| J3 | 0.5500 | 0.992530 | 1.2968 | 0.999939 |
| J4 | -1.9275 | 1.020126 | 1.0603 | 0.999953 |
| J5 | 1.0923 | 0.987824 | 0.9127 | 0.999929 |
| J6 | -0.8241 | 1.008078 | 0.9829 | 0.999948 |

Mean training R² across the six fitted models: **0.999942**. These are estimates from the simulated training data.

## Validation results

The packaged numerical output is in `outputs/demo/metrics.json`. It reports mean absolute error (MAE), root mean square error (RMSE), maximum absolute error and improvement percentage for baseline and compensated validation samples.

| Metric | Baseline validation | Compensated validation |
|---|---:|---:|
| MAE | 1.6504° | 0.2289° |
| RMSE | 2.0186° | 0.2850° |
| Maximum absolute error | 4.9733° | 0.8501° |

The simulated validation MAE is **86.13% lower** after compensation; RMSE is **85.88% lower**. Both comparisons use 504 held-out samples.

Improvement is calculated as:

\[
\text{MAE reduction (\%)} =
\frac{MAE_{before}-MAE_{after}}{MAE_{before}}\times100
\]

These values must not be presented as physical experimental results. For physical results, follow the hardware workflow in the README, fit only on the training cycles, collect a separate compensated validation pass, and run `scripts/evaluate_hardware.py`.

## Conclusion

The project provides a reproducible pipeline for identifying per-joint offset, gain and directional backlash and applying a fitted compensation model. The simulated demonstration verifies the software pipeline and test suite. A physical SO-100 experiment is still required to establish actual positioning performance. For credible mechanical backlash claims, compare the servo's reported position with an independent measurement of the output link.

## Future work

- Add an independent output-side encoder for each selected joint.
- Model error as a function of speed and payload.
- Add temperature and repeatability experiments.
- Integrate the model as a ROS 2 calibration node.
- Add online parameter updates after validating stability and safety.
