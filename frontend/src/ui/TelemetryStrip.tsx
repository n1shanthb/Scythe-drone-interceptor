import { timeToIndex, useSimStore } from "../store";

export function TelemetryStrip() {
  const episode = useSimStore((s) => s.episode);
  const time = useSimStore((s) => s.time);
  const blastActive = useSimStore((s) => s.blastActive);

  if (!episode) {
    return <div className="telemetry glass">Load an engagement to begin.</div>;
  }

  const { i0 } = timeToIndex(episode, time);
  const range = episode.range_m[i0] ?? 0;
  const closing = episode.closing_mps[i0] ?? 0;
  const impactT = episode.t[episode.closest_idx] ?? 0;
  const tti = Math.max(0, impactT - time);
  const status = blastActive
    ? episode.hit
      ? "HIT"
      : "MISS"
    : time >= impactT
      ? episode.hit
        ? "HIT"
        : "MISS"
      : "TRACKING";

  return (
    <div className="telemetry glass">
      <Metric label="Range" value={`${range.toFixed(1)} m`} />
      <Metric label="Closing" value={`${closing.toFixed(1)} m/s`} />
      <Metric label="TTI" value={`${tti.toFixed(2)} s`} />
      <Metric label="Miss" value={`${episode.miss_m.toFixed(2)} m`} />
      <Metric
        label="Status"
        value={status}
        accent={status === "HIT" ? "good" : status === "MISS" ? "bad" : "neutral"}
      />
      <Metric label="Latency" value={`${episode.inference_latency_ms.toFixed(1)} ms`} />
      <Metric
        label="Model"
        value={String(episode.meta?.predictor ?? "—")}
      />
    </div>
  );
}

function Metric({
  label,
  value,
  accent = "neutral",
}: {
  label: string;
  value: string;
  accent?: "good" | "bad" | "neutral";
}) {
  return (
    <div className={`metric accent-${accent}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
