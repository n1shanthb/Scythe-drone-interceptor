export type Vec3 = [number, number, number];

export interface Episode {
  t: number[];
  target_true: Vec3[];
  target_vel: Vec3[];
  radar_obs: Vec3[];
  radar_valid: boolean[];
  interceptor: Vec3[];
  interceptor_vel: Vec3[];
  interceptor_acc: Vec3[];
  predicted: Vec3[][];
  predicted_std: Vec3[][] | null;
  range_m: number[];
  closing_mps: number[];
  hit: boolean;
  miss_m: number;
  closest_idx: number;
  kill_radius_m: number;
  protected_dome_m: number;
  launch_range_m: number;
  time_to_intercept_s: number | null;
  reason: string;
  inference_latency_ms: number;
  n_frames: number;
  has_uncertainty: boolean;
  meta: Record<string, unknown>;
  launch_origin: Vec3;
}

export interface PredictorOption {
  id: string;
  label: string;
}

export interface OptionsPayload {
  regimes: string[];
  predictors: PredictorOption[];
  guidance: PredictorOption[];
  radar: string[];
  kill_radius_default: number;
}

export type CameraMode =
  | "orbit"
  | "chase"
  | "seeker"
  | "target"
  | "impact"
  | "overhead";

export type PlaybackSpeed = 0.25 | 0.5 | 1 | 2;

export type LightingPreset = "dusk" | "day" | "night";
