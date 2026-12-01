# Incoming Drone Trajectory Forecasting & Closed-Loop Interception

End-to-end C-UAS research stack that turns **real UAV / terminal-airspace flight telemetry** into a **spherical radar observation model** (range–angle noise, glint outliers, Markov burst dropouts), benchmarks a **7-model trajectory + regime forecaster suite**, and closes the loop with a **3-DOF speed/accel/lag-limited interceptor** under Pure Pursuit, 3D APN, and Predictive Lead-Point guidance — all inspectable through an interactive **Streamlit + Plotly** tactical UI (3D engagement dome, PPI radar, cached episode playback). A companion Vite / React / Three.js live viewer wires the same real model weights into a cinematic 3D engagement scene.

All ADE / FDE / regime / latency / hit-rate numbers below are taken verbatim from `artifacts/milestone2_metrics.json`, `artifacts/milestone3_metrics.json`, `artifacts/milestone4_metrics.json`, and a full local `pytest` collection (56 tests).

---

## Architecture Pipeline

```mermaid
flowchart LR
  subgraph stage1 [1_Data_and_Radar_Sim]
    Raw[M100_UZH_TrajAir]
    Harm[10Hz_ENU_Harmonizer]
    Radar[Spherical_Radar_Markov_Dropouts]
    Win[Causal_Windows_GroupShuffleSplit]
    Raw --> Harm --> Radar --> Win
  end
  subgraph stage2 [2_State_Estimation_and_ML]
    IMM[IMM_EKF]
    Tree[XGBoost_RF_SVM_Residuals]
    Seq[GRU_TCN_Transformer]
    Win --> IMM
    Win --> Tree
    Win --> Seq
  end
  subgraph stage3 [3_ClosedLoop_3DOF_Guidance]
    Dyn[Vmax_6G_tau_act]
    Laws[PurePursuit_APN_PredictiveLead]
    IMM --> Laws
    Tree --> Laws
    Seq --> Laws
    Dyn --> Laws
  end
  subgraph stage4 [4_Tactical_UI]
    UI[Streamlit_Plotly_Dome_PPI]
    Laws --> UI
  end
```

Four decoupled stages keep data construction, forecasting, engagement physics, and visualization independently testable and cacheable.

---

## Real-World Corpus & Anti-Leakage Engineering

### Harmonized corpus (10 Hz ENU meters)

| Source | Role | Counts used in this build |
| --- | --- | ---: |
| **CMU DJI Matrice 100** | Multirotor outdoor GPS / flight-log kinematics | **200** flight IDs in the windowed split map |
| **UZH-FPV** | High-rate Leica-prism indoor/outdoor GT (13 raw sequences) | **13** flight IDs |
| **CMU TrajAir `111_days`** | Dense terminal-airspace trajectories | **7,237** flight IDs (`111_days` corpus; 3,088 scene `.txt` files on disk) |
| **Total (windowed)** | Flight-ID GroupShuffleSplit members | **7,450** flights |
| **Processed build** | After harmonization / window extraction | **7,498** flights → **170,000** windows, then capped to **120,000 / 25,000 / 25,000** train / val / test (`data/processed/build_summary.json`) |

All trajectories are resampled to **10 Hz** (`dt = 0.1 s`) in a local ENU frame (Pittsburgh–Butler origin in `configs/default.yaml`), with TrajAir windows strided more aggressively (`trajair_stride: 12`) so the denser corpus does not dominate.

### Spherical radar degradation

`src/data/radar_sim.py` projects ENU truth through a spherical measurement model:

- Range / azimuth / elevation / Doppler noise with Gauss–Markov temporal correlation (`σ_r = 2.5 m`, `σ_θ = σ_φ = 0.5°`, `σ_vr = 0.5 m/s`, `corr_time = 0.5 s`).
- **Range-dependent lateral jitter** emerges naturally: fixed angular σ produces cross-track error that grows with slant range after the spherical→ENU back-projection.
- Heavy-tailed **glint** outliers (`glint_prob = 0.02`, `glint_scale = 8×σ`).
- **Markov burst dropouts**: enter a drop with `p_drop = 0.08`, burst length ∈ `[3, 20]` frames, then linger with probability `1 − p_recover` (`p_recover = 0.35`).

### Anti-leakage & representation design

- **Strict flight-ID `GroupShuffleSplit`** (`sklearn.model_selection.GroupShuffleSplit`, nested train/val then hold-out test) so no `source_flight_id` appears in more than one split (`assert_no_flight_leakage`).
- **Causal-only windows**: history length `L = 30` (3.0 s) and horizon `H = 20` (2.0 s); features use forward-filled measurements and finite differences that never peek into the future.
- **Target-centric, heading-aligned residual deltas**: positions/velocities are rotated into a target-body frame (`target_body_frame`) and classical / residual models predict **CV residuals** rather than absolute ENU waypoints. That keeps tree models inside a local, approximately stationary residual distribution and avoids asking XGBoost / RF / SVM to extrapolate absolute runway coordinates they never saw — the usual failure mode of absolute-frame tree regression on flight logs.

Classical Milestone-2 training further applies a **regime-stratified cap** (`--max-train` default **15,000** windows). RBF-SVM residual regression is additionally hard-capped at **4,000** samples because multi-output RBF SVR is \(O(n^2)\) per horizon target.

---

## 7-Model Trajectory & Regime Benchmark

Evaluation on the **full test split** (`n = 25,000` windows). ADE and FDE are in meters over the 2.0 s horizon; regime metrics are 5-class accuracy (and macro-F1 where logged). Latency is mean inference time per window in milliseconds.

| Model | ADE (m) | FDE @ 2.0 s (m) | 5-Class Regime Acc | Regime F1 (macro) | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| IMM-EKF | 28.049 | 40.860 | — | — | 9.550 |
| XGBoost (residual) | 19.490 | 27.841 | 0.78376 | — | 1.012 |
| Random Forest (residual) | 23.799 | 35.888 | 0.76196 | — | 0.985 |
| RBF-SVM (residual; stratified + 4k SVR cap) | 45.714 | 78.501 | 0.72688 | — | 12.722 |
| Residual Bi-GRU | 33.986 | 56.906 | 0.57156 | 0.50583 | 0.141 |
| Causal TCN | 25.819 | 37.173 | 0.54860 | 0.41258 | 0.056 |
| Micro-Transformer | 52.626 | 90.234 | 0.16956 | 0.13941 | 0.085 |

Sources: `artifacts/milestone2_metrics.json`, `artifacts/milestone3_metrics.json` (sequence models trained with `amp_fp16: true` on CUDA; device field `"cuda"`).

---

## Closed-Loop 3-DOF Interceptor Guidance Results

### Physics constraints (engagement benchmark)

| Parameter | Value |
| --- | --- |
| Max speed \(V_{\max}\) | **55 m/s** |
| Accel cap | **6 g** (`a_max_g = 6.0` at the time of the Milestone-4 grid) |
| First-order actuator lag \(\tau_{\mathrm{act}}\) | **0.12 s** |
| Kill radius \(R_{\mathrm{kill}}\) | **3.5 m** |
| Launch range / protected dome | 600 m / 50 m |
| Physics step | 0.05 s (20 Hz guidance) |

Each grid cell runs **60** inbound scenarios (`artifacts/milestone4_metrics.json`).

### Hit rate & mean miss (CV predictor; Clean vs Harsh radar)

| Guidance law | Clean hit rate (%) | Clean mean miss (m) | Harsh hit rate (%) | Harsh mean miss (m) |
| --- | ---: | ---: | ---: | ---: |
| Pure Pursuit | 98.33 | 2.342 | 85.00 | 2.819 |
| 3D APN | 76.67 | 4.004 | 58.33 | 5.681 |
| Predictive Lead-Point | 95.00 | 2.221 | 88.33 | 2.975 |

With a **CA** predictor, Predictive Lead-Point reaches **100%** hit rate and **1.950 m** mean miss under Clean radar (`predictive_lead|ca|clean`), and still **80.0%** / **3.133 m** under Harsh (`predictive_lead|ca|harsh`).

---

## Key Engineering Takeaways

- **Predictive Lead-Point is more dropout-tolerant than APN.** Under Harsh radar with a CV predictor, lead-point holds **88.3%** hit rate (mean miss **2.98 m**) while 3D APN falls to **58.3%** (mean miss **5.68 m**) — LOS-rate APN amplifies intermittent tracks; lead-point consumes an explicit predicted intercept state and degrades more gracefully.
- **Boosted residual trees beat bagging (and beat absolute-frame DL here) on ADE.** Residual XGBoost posts the best ADE/FDE (**19.49 / 27.84 m**) versus RF (**23.80 / 35.89 m**); heading-aligned CV residuals keep the hypothesis class local enough for tree models to generalize across flight IDs.
- **Sequence models win on latency, not ADE, in this FP16 setup.** Causal TCN is the fastest at **0.056 ms**/window but trails XGBoost on ADE (**25.82 m**); the Micro-Transformer under-fit in 7 epochs (val ADE **50.51 m**) and collapses regime accuracy to **0.17**.
- **GTX 1650–class FP16 training is first-class.** `configs/model_grid.yaml` sets `amp_fp16: true` and a 4 GB–safe batch (**256**, auto-lowered below 5 GB VRAM); Milestone-3 artifacts were produced on `"cuda"` without needing a datacenter GPU.

---

## Reproducibility & Quickstart

Requires Python ≥ 3.11. Create and activate a virtualenv, then install from the repo root:

```bash
python -m pip install -e ".[dev,ml,ui]"
```

### Tests

```bash
python -m pytest
# 56 passed (api, classical, guidance, IMM, loaders, metrics,
#            anti-leakage, radar/coords, sequence models, UI data)
```

### Data → forecast benchmark → engagements → UI

```bash
python -m scripts.download_datasets --trajair-full   # M100 + UZH-FPV + TrajAir 111_days
python -m scripts.build_dataset

python -m scripts.train_all --milestone 2            # IMM-EKF + XGBoost / RF / SVM → milestone2_metrics.json
python -m scripts.train_all --milestone 3 --models gru tcn transformer

python -m scripts.run_engagements --max-scenarios 60 # → milestone4_metrics.json

python -m streamlit run app/main.py                  # Plotly 3D dome + PPI tactical UI
```

Optional live 3D viewer (Starlette API + Vite frontend):

```bash
python -m uvicorn api.server:app --host 127.0.0.1 --port 8000
cd frontend && npm install && npm run dev
```

---

## License

MIT — see [`LICENSE`](LICENSE).
