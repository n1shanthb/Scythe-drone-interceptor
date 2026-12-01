import { resumeAudio } from "../lib/audio";
import { useSimStore } from "../store";

export function ControlDock() {
  const options = useSimStore((s) => s.options);
  const loading = useSimStore((s) => s.loading);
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
  const setControls = useSimStore((s) => s.setControls);
  const simulate = useSimStore((s) => s.simulate);

  if (!options) return null;

  return (
    <aside className="dock glass">
      <h2>Tactical Controls</h2>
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
      <label>
        Camera
        <select
          value={cameraMode}
          onChange={(e) => setControls({ cameraMode: e.target.value as any })}
        >
          <option value="chase">Interceptor Chase</option>
          <option value="target">Target Lock</option>
          <option value="impact">Impact Cam</option>
          <option value="overhead">Tactical Overhead</option>
          <option value="orbit">Free Orbit</option>
        </select>
      </label>
      <label className="check">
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
        Model ±1σ (if available)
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
