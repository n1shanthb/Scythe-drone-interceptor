# Drone Intercept ML

Incoming drone identification, 3D path prediction, and closed-loop interception — trained on real UAV / terminal airspace kinematics with a simulated radar observation model.

## Milestones

1. **Data pipeline** — M100 / UZH-FPV / TrajAir downloaders, 10 Hz ENU harmonization, radar noise/dropouts, flight-ID splits
2. **Classical baselines** — IMM-EKF + residual XGBoost / RF / SVM
3. **Sequence DL** — Residual Bi-GRU, Causal TCN, Micro-Transformer (GTX 1650 FP16 + Colab sweep notebook)
4. **Closed-loop intercept** — 3-DOF dynamics, Pure Pursuit / 3D APN / Predictive Lead-Point, noise×dropout benchmark
5. **Tactical UI** — Streamlit + Plotly 3D dome / PPI radar with cached engagement playback

## Quick start (E-drive venv recommended)

```bash
E:\Drone intercept\.venv\Scripts\python.exe -m pip install -e ".[dev,ml,ui]"
E:\Drone intercept\.venv\Scripts\python.exe -m pytest
```

### Tactical UI

```bash
E:\Drone intercept\.venv\Scripts\python.exe -m streamlit run app/main.py
```

### Data

```bash
python -m scripts.download_datasets
python -m scripts.build_dataset
```

### Train / evaluate

```bash
python -m scripts.train_all --milestone 2
python -m scripts.train_all --milestone 3 --models gru tcn transformer
python -m scripts.run_engagements --max-scenarios 60
```

## Hardware

Primary target: local NVIDIA GTX 1650 (4 GB) + optional Google Colab for sweeps.
Keep large installs on **E:** (`E:\pip-cache`, `E:\pip-wheels`, project `.venv`).
