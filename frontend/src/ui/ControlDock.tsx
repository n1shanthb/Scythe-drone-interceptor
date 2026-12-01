import { resumeAudio } from "../lib/audio";
import { useSimStore } from "../store";
import type { CameraMode, LightingPreset } from "../types";

export function ControlDock() {
  const options = useSimStore((s) => s.options);
  const loading = useSimStore((s) => s.loading);
  const open = useSimStore((s) => s.drawerOpen);
  const regime = useSimStore((s) => s.regime);
  const predictor = useSimStore((s) => s.predictor);
  const guidance = useSimStore((s) => s.guidance);
  const radar = useSimStore((s) => s.radar);
  const killRadius = useSimStore((s) => s.killRadius);
  const seed = useSimStore((s) => s.seed);
  const showPrediction = useSimStore((s) => s.showPrediction);
  const showUncertainty = useSimStore((s) => s.showUncertainty);
  const muted = useSimStore((s) => s.muted);
  const cameraMode = useSimStore((s) => s.cameraMode);
  const lighting = useSimStore((s) => s.lighting);
  const setControls = useSimStore((s) => s.setControls);
  const simulate = useSimStore((s) => s.simulate);

  if (!options) return null;

  const cams: { id: CameraMode; label: string }[] = [
    { id: "chase", label: "Chase" },
    { id: "seeker", label: "Seeker" },
    { id: "target", label: "Target" },
    { id: "impact", label: "Flyby" },
    { id: "overhead", label: "Overhead" },
    { id: "orbit", label: "Orbit" },
  ];
  const lights: { id: LightingPreset; label: string }[] = [
    { id: "dusk", label: "Dusk" },
    { id: "day", label: "Day" },
    { id: "night", label: "Night" },
  ];

  return (
    <aside className={`dock glass ${open ? "" : "closed"}`}>
      <h2>Mission Controls</h2>
      <label>
        Regime
        <select value={regime} onChange={(e) => setControls({ regime: e.target.value })}>
          {options.regimes.map((r) => (
            <option key={r} value={r}>{r}</option>
          ))}
        </select>
      </label>
      <label>
        Seed
        <input
          type="number"
          min={0}
          max={9999}
          value={seed}
          onChange={(e) => setControls({ seed: Number(e.target.value) || 0 })}
        />
      </label>
      <label>
        Predictor (real weights)
        <select value={predictor} onChange={(e) => setControls({ predictor: e.target.value })}>
          {options.predictors.map((p) => (
            <option key={p.id} value={p.id}>{p.label}</option>
          ))}
        </select>
      </label>
      <label>
        Guidance
        <select value={guidance} onChange={(e) => setControls({ guidance: e.target.value })}>
          {options.guidance.map((g) => (
            <option key={g.id} value={g.id}>{g.label}</option>
          ))}
        </select>
      </label>
      <label>
        Radar
        <select value={radar} onChange={(e) => setControls({ radar: e.target.value })}>
          {options.radar.map((r) => (
            <option key={r} value={r}>{r}</option>
          ))}
        </select>
      </label>
      <label>
        Kill radius {killRadius.toFixed(1)} m
        <input
          type="range"
          min={1}
          max={15}
          step={0.5}
          value={killRadius}
          onChange={(e) => setControls({ killRadius: Number(e.target.value) })}
        />
      </label>

      <label>Camera</label>
      <div className="pill-row">
        {cams.map((c) => (
          <button
            key={c.id}
            type="button"
            className={cameraMode === c.id ? "active" : ""}
            onClick={() => setControls({ cameraMode: c.id })}
          >
            {c.label}
          </button>
        ))}
      </div>

      <label style={{ marginTop: "0.75rem" }}>Lighting</label>
      <div className="pill-row">
        {lights.map((l) => (
          <button
            key={l.id}
            type="button"
            className={lighting === l.id ? "active" : ""}
            onClick={() => setControls({ lighting: l.id })}
          >
            {l.label}
          </button>
        ))}
      </div>

      <label className="check" style={{ marginTop: "0.75rem" }}>
        <input
          type="checkbox"
          checked={showPrediction}
          onChange={(e) => setControls({ showPrediction: e.target.checked })}
        />
        Predicted path
      </label>
      <label className="check">
        <input
          type="checkbox"
          checked={showUncertainty}
          onChange={(e) => setControls({ showUncertainty: e.target.checked })}
        />
        Model ±1σ
      </label>
      <label className="check">
        <input
          type="checkbox"
          checked={muted}
          onChange={(e) => {
            if (!e.target.checked) resumeAudio();
            setControls({ muted: e.target.checked });
          }}
        />
        Mute audio
      </label>
      <button
        className="primary"
        disabled={loading}
        onClick={() => {
          resumeAudio();
          void simulate(true);
        }}
      >
        {loading ? "Simulating…" : "Engage / Re-simulate"}
      </button>
    </aside>
  );
}
