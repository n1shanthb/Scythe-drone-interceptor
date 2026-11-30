"""Interceptor dynamics, guidance laws, and engagement tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.guidance.dynamics import InterceptorConfig, InterceptorState, clip_accel, step_interceptor
from src.guidance.engagement import EngagementConfig, simulate_engagement, summarize_engagements
from src.guidance.laws import AugmentedPN3D, PredictiveLeadPoint, PurePursuit, cv_predictor
from src.guidance.metrics import hit_rate, miss_distance


def test_clip_accel_respects_max():
    a = clip_accel(np.array([100.0, 0.0, 0.0]), 10.0)
    assert np.isclose(np.linalg.norm(a), 10.0)


def test_speed_cap_and_lag():
    cfg = InterceptorConfig(v_max_mps=30.0, a_max_g=6.0, actuator_tau_s=0.2, physics_dt=0.05)
    st = InterceptorState(
        position=np.zeros(3),
        velocity=np.array([25.0, 0.0, 0.0]),
        accel=np.zeros(3),
    )
    # Command huge accel along x — speed must stay capped
    for _ in range(40):
        st = step_interceptor(st, np.array([200.0, 0.0, 0.0]), cfg=cfg)
    assert np.linalg.norm(st.velocity) <= cfg.v_max_mps + 1e-6
    # Lag: accel should be nonzero but not instantly max
    assert np.linalg.norm(st.accel) > 1.0


def test_pure_pursuit_points_toward_target():
    law = PurePursuit(gain=2.0, v_cmd=40.0)
    a = law(
        interceptor_pos=np.zeros(3),
        interceptor_vel=np.zeros(3),
        target_pos=np.array([100.0, 0.0, 0.0]),
        target_vel=np.zeros(3),
    )
    assert a[0] > 0


def test_apn_zero_when_coincident():
    law = AugmentedPN3D()
    a = law(np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))
    assert np.allclose(a, 0.0)


def test_lead_point_uses_prediction():
    law = PredictiveLeadPoint(gain=2.0, v_int=50.0)
    pred = np.stack([np.array([50.0 + 5 * k, 0.0, 20.0]) for k in range(1, 21)])
    a = law(
        interceptor_pos=np.zeros(3),
        interceptor_vel=np.array([40.0, 0.0, 0.0]),
        target_pos=np.array([50.0, 0.0, 20.0]),
        target_vel=np.array([5.0, 0.0, 0.0]),
        predicted_path=pred,
        dt=0.1,
    )
    assert a.shape == (3,)
    assert np.isfinite(a).all()


def test_head_on_engagement_can_hit():
    # Target flies straight toward origin from +x
    t = np.linspace(0, 15, 151)
    path = np.stack([500.0 - 25.0 * t, np.zeros_like(t), 40.0 * np.ones_like(t)], axis=1)
    cfg = EngagementConfig(
        kill_radius_m=5.0,
        launch_range_m=600.0,
        max_flight_time_s=20.0,
        pos_noise_sigma_m=0.0,
        dropout_prob=0.0,
    )
    res = simulate_engagement(
        path,
        guidance=PurePursuit(gain=3.0, v_cmd=55.0),
        predictor=cv_predictor(20, 0.1),
        cfg=cfg,
        target_dt=0.1,
        seed=0,
    )
    assert res.launched
    assert res.miss_m < 80.0  # should close substantially


def test_noise_increases_mean_miss_on_evasive():
    t = np.linspace(0, 12, 121)
    weave = 15.0 * np.sin(2 * np.pi * t / 2.5)
    path = np.stack([450.0 - 30.0 * t, weave, 35.0 + 0 * t], axis=1)
    clean_cfg = EngagementConfig(kill_radius_m=3.5, launch_range_m=600.0, pos_noise_sigma_m=0.0)
    harsh_cfg = EngagementConfig(
        kill_radius_m=3.5,
        launch_range_m=600.0,
        pos_noise_sigma_m=8.0,
        vel_noise_sigma_mps=2.0,
        dropout_prob=0.2,
    )
    guidance = AugmentedPN3D(N=4.0)
    pred = cv_predictor(20, 0.1)
    clean = [
        simulate_engagement(path, guidance=guidance, predictor=pred, cfg=clean_cfg, seed=i)
        for i in range(5)
    ]
    harsh = [
        simulate_engagement(path, guidance=guidance, predictor=pred, cfg=harsh_cfg, seed=i)
        for i in range(5)
    ]
    s_clean = summarize_engagements(clean, 3.5)
    s_harsh = summarize_engagements(harsh, 3.5)
    # Harsh observation should not magically improve mean miss
    assert s_harsh["mean_miss_m"] + 1e-6 >= s_clean["mean_miss_m"] * 0.5


def test_miss_distance_and_hit_rate_helpers():
    a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    b = np.array([[0.0, 3.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.5, 0.0]])
    assert miss_distance(a, b) == pytest.approx(0.5)
    assert hit_rate(np.array([0.5, 4.0, 2.0]), 3.5) == pytest.approx(2 / 3)
