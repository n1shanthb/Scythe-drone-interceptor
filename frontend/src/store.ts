import { create } from "zustand";
import { fetchEpisode, fetchOptions } from "./lib/api";
import type {
  CameraMode,
  Episode,
  LightingPreset,
  OptionsPayload,
  PlaybackSpeed,
} from "./types";

interface SimState {
  options: OptionsPayload | null;
  episode: Episode | null;
  loading: boolean;
  error: string | null;

  regime: string;
  predictor: string;
  guidance: string;
  radar: string;
  killRadius: number;
  seed: number;

  playing: boolean;
  time: number;
  speed: PlaybackSpeed;
  cameraMode: CameraMode;
  lighting: LightingPreset;
  showPrediction: boolean;
  showUncertainty: boolean;
  muted: boolean;
  drawerOpen: boolean;
  blastActive: boolean;
  blastAge: number;
  blastKey: number;
  shake: number;
  chromAberration: number;
  /** Screen-space HUD projections (normalized -1..1 NDC + depth). */
  hudTarget: { x: number; y: number; visible: boolean };
  hudInterceptor: { x: number; y: number; visible: boolean };
  hudLead: { x: number; y: number; visible: boolean };
  hudGLoad: number;
  hudSpeed: number;

  loadOptions: () => Promise<void>;
  setHud: (
    partial: Partial<
      Pick<
        SimState,
        "hudTarget" | "hudInterceptor" | "hudLead" | "hudGLoad" | "hudSpeed"
      >
    >,
  ) => void;
  simulate: (force?: boolean) => Promise<void>;
  setControls: (
    partial: Partial<
      Pick<
        SimState,
        | "regime"
        | "predictor"
        | "guidance"
        | "radar"
        | "killRadius"
        | "seed"
        | "speed"
        | "cameraMode"
        | "lighting"
        | "showPrediction"
        | "showUncertainty"
        | "muted"
        | "drawerOpen"
      >
    >,
  ) => void;
  setPlaying: (v: boolean) => void;
  setTime: (t: number) => void;
  tick: (dt: number) => void;
  triggerBlast: () => void;
  clearBlast: () => void;
  replay: () => void;
}

export const useSimStore = create<SimState>((set, get) => ({
  options: null,
  episode: null,
  loading: false,
  error: null,

  regime: "Cruise_Approach",
  predictor: "cv",
  guidance: "predictive_lead",
  radar: "Clean",
  killRadius: 3.5,
  seed: 0,

  playing: true,
  time: 0,
  speed: 1,
  cameraMode: "chase",
  lighting: "dusk",
  showPrediction: true,
  showUncertainty: true,
  muted: false,
  drawerOpen: true,
  blastActive: false,
  blastAge: 0,
  blastKey: 0,
  shake: 0,
  chromAberration: 0,
  hudTarget: { x: 0, y: 0, visible: false },
  hudInterceptor: { x: 0, y: 0, visible: false },
  hudLead: { x: 0, y: 0, visible: false },
  hudGLoad: 0,
  hudSpeed: 0,

  setHud: (partial) => set(partial),

  loadOptions: async () => {
    try {
      const options = await fetchOptions();
      const predictor = options.predictors[0]?.id ?? "cv";
      set({
        options,
        predictor,
        regime: options.regimes[0] ?? "Cruise_Approach",
        guidance:
          options.guidance.find((g) => g.id === "predictive_lead")?.id ??
          options.guidance[0]?.id ??
          "predictive_lead",
        killRadius: options.kill_radius_default,
      });
    } catch (e) {
      set({ error: e instanceof Error ? e.message : String(e) });
    }
  },

  simulate: async (force = false) => {
    const s = get();
    set({
      loading: true,
      error: null,
      playing: false,
      blastActive: false,
      blastAge: 0,
      time: 0,
      chromAberration: 0,
    });
    try {
      const episode = await fetchEpisode({
        regime: s.regime,
        predictor: s.predictor,
        guidance: s.guidance,
        radar: s.radar,
        kill_radius_m: s.killRadius,
        seed: s.seed,
        force,
      });
      set({
        episode,
        loading: false,
        playing: true,
        time: 0,
        blastActive: false,
        blastAge: 0,
        blastKey: 0,
        shake: 0,
        chromAberration: 0,
      });
    } catch (e) {
      set({
        loading: false,
        error: e instanceof Error ? e.message : String(e),
      });
    }
  },

  setControls: (partial) => set(partial),
  setPlaying: (v) => set({ playing: v }),
  setTime: (t) => {
    const ep = get().episode;
    if (!ep) return;
    const tmax = ep.t[ep.t.length - 1] ?? 0;
    set({ time: Math.max(0, Math.min(t, tmax)) });
  },

  tick: (dt) => {
    const s = get();
    const ep = s.episode;
    if (!ep) return;

    let nextBlastAge = s.blastAge;
    let nextShake = s.shake;
    let nextChrom = Math.max(0, s.chromAberration - dt * 2.5);
    if (s.blastActive) {
      nextBlastAge = s.blastAge + dt;
      nextShake = Math.max(0, s.shake - dt * 3.5);
    }

    if (!s.playing) {
      set({ blastAge: nextBlastAge, shake: nextShake, chromAberration: nextChrom });
      return;
    }

    const impactT = ep.t[ep.closest_idx] ?? ep.t[ep.t.length - 1];
    const nearImpact = impactT - s.time < 0.5 && s.time < impactT + 0.05;
    const speedMul = nearImpact && !s.blastActive ? 0.25 : s.speed;
    let time = s.time + dt * speedMul;
    const tmax = ep.t[ep.t.length - 1] ?? 0;

    let blastActive = s.blastActive;
    let blastKey = s.blastKey;
    if (!blastActive && time >= impactT) {
      blastActive = true;
      nextBlastAge = 0;
      nextShake = ep.hit ? 1.4 : 0.4;
      nextChrom = ep.hit ? 0.55 : 0.2;
      blastKey = s.blastKey + 1;
      // Do not freeze time — continue into post-hit wreckage window.
    }

    if (time >= tmax) {
      time = tmax;
      set({
        time,
        playing: false,
        blastActive,
        blastAge: nextBlastAge,
        blastKey,
        shake: nextShake,
        chromAberration: nextChrom,
      });
      return;
    }

    set({
      time,
      blastActive,
      blastAge: nextBlastAge,
      blastKey,
      shake: nextShake,
      chromAberration: nextChrom,
    });
  },

  triggerBlast: () => {
    const ep = get().episode;
    if (!ep) return;
    const t = ep.t[ep.closest_idx] ?? 0;
    set({
      time: t,
      blastActive: true,
      blastAge: 0,
      blastKey: get().blastKey + 1,
      shake: ep.hit ? 1.4 : 0.4,
      chromAberration: ep.hit ? 0.55 : 0.2,
      playing: false,
    });
  },

  clearBlast: () => set({ blastActive: false, blastAge: 0, shake: 0, chromAberration: 0 }),

  replay: () =>
    set({
      time: 0,
      playing: true,
      blastActive: false,
      blastAge: 0,
      shake: 0,
      chromAberration: 0,
    }),
}));

/** Map continuous time → fractional frame index into episode arrays. */
export function timeToIndex(
  ep: Episode,
  time: number,
): { i0: number; i1: number; u: number } {
  const t = ep.t;
  if (t.length <= 1) return { i0: 0, i1: 0, u: 0 };
  if (time <= t[0]) return { i0: 0, i1: 0, u: 0 };
  if (time >= t[t.length - 1]) {
    const last = t.length - 1;
    return { i0: last, i1: last, u: 0 };
  }
  let lo = 0;
  let hi = t.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (t[mid] <= time) lo = mid;
    else hi = mid;
  }
  const span = t[hi] - t[lo] || 1e-9;
  return { i0: lo, i1: hi, u: (time - t[lo]) / span };
}
