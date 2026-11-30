# Drone Intercept ML

Incoming drone identification, 3D path prediction, and closed-loop interception — trained on real UAV / terminal airspace kinematics with a simulated radar observation model.

## Milestone 1 (current)

- Dataset downloaders for CMU DJI M100, UZH-FPV ground truth, TrajAir
- 10 Hz ENU harmonization + physics-bounded evasive maneuver injection
- Spherical radar noise / glint / Markov burst dropouts
- Flight-ID group splits with anti-leakage tests

**Unit tests do not download data.** Real downloads (~0.5 GB) happen only when you run:

```bash
python -m scripts.download_datasets
python -m scripts.build_dataset
```

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[dev]"
pytest
```

## Hardware

Primary target: local NVIDIA GTX 1650 (4 GB) + optional Google Colab for sweeps.
