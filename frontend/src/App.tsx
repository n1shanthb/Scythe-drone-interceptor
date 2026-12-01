import { useEffect } from "react";
import { World } from "./scene/World";
import { ControlDock } from "./ui/ControlDock";
import { TelemetryStrip } from "./ui/TelemetryStrip";
import { PlaybackBar } from "./ui/PlaybackBar";
import { Minimap } from "./ui/Minimap";
import { BenchmarkModal } from "./ui/BenchmarkModal";
import { useSimStore } from "./store";

export default function App() {
  const loadOptions = useSimStore((s) => s.loadOptions);
  const simulate = useSimStore((s) => s.simulate);
  const error = useSimStore((s) => s.error);
  const loading = useSimStore((s) => s.loading);
  const options = useSimStore((s) => s.options);

  useEffect(() => {
    void (async () => {
      await loadOptions();
      await useSimStore.getState().simulate(false);
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="app-shell">
      <div className="viewport">
        <World />
        <div className="hud-top">
          <div>
            <h1>Incoming Drone Intercept</h1>
            <p>Live 3D engagement · real model weights · impact blast FX</p>
          </div>
          <BenchmarkModal />
        </div>
        <TelemetryStrip />
        <Minimap />
        <PlaybackBar />
        {loading && <div className="loading-banner glass">Running closed-loop sim with real weights…</div>}
        {error && <div className="error-banner glass">{error}</div>}
        {!options && !error && <div className="loading-banner glass">Connecting to API…</div>}
      </div>
      <ControlDock />
    </div>
  );
}
