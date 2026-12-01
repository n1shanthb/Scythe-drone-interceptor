import { useEffect } from "react";
import { World } from "./scene/World";
import { ControlDock } from "./ui/ControlDock";
import { TelemetryStrip } from "./ui/TelemetryStrip";
import { PlaybackBar } from "./ui/PlaybackBar";
import { Minimap } from "./ui/Minimap";
import { BenchmarkModal } from "./ui/BenchmarkModal";
import { ReticleOverlay } from "./ui/ReticleOverlay";
import { useSimStore } from "./store";

export default function App() {
  const loadOptions = useSimStore((s) => s.loadOptions);
  const error = useSimStore((s) => s.error);
  const loading = useSimStore((s) => s.loading);
  const options = useSimStore((s) => s.options);
  const drawerOpen = useSimStore((s) => s.drawerOpen);
  const setControls = useSimStore((s) => s.setControls);

  useEffect(() => {
    void (async () => {
      await loadOptions();
      await useSimStore.getState().simulate(false);
    })();
  }, [loadOptions]);

  return (
    <div className="app-shell">
      <div className="viewport">
        <World />
        <div className="corner-bracket tl" />
        <div className="corner-bracket tr" />
        <div className="corner-bracket bl" />
        <div className="corner-bracket br" />

        <div className="hud-top">
          <div>
            <h1>Incoming Drone Intercept</h1>
            <p>Live 3D C-UAS engagement · real model weights · cinematic blast FX</p>
          </div>
          <div className="hud-top-actions">
            <BenchmarkModal />
          </div>
        </div>

        <TelemetryStrip />
        <ReticleOverlay />
        <Minimap />
        <PlaybackBar />

        <button
          type="button"
          className={`drawer-toggle glass ${drawerOpen ? "open" : ""}`}
          onClick={() => setControls({ drawerOpen: !drawerOpen })}
        >
          {drawerOpen ? "Hide Controls" : "Mission Controls"}
        </button>
        <ControlDock />

        {loading && (
          <div className="loading-banner glass">RUNNING CLOSED-LOOP SIM WITH REAL WEIGHTS…</div>
        )}
        {error && <div className="error-banner glass">{error}</div>}
        {!options && !error && (
          <div className="loading-banner glass">CONNECTING TO ENGAGEMENT API…</div>
        )}
      </div>
    </div>
  );
}
