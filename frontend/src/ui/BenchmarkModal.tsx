import { useEffect, useState } from "react";
import { fetchBenchmarks } from "../lib/api";

export function BenchmarkModal() {
  const [open, setOpen] = useState(false);
  const [data, setData] = useState<{
    forecast: Record<string, unknown>[];
    engagement: Record<string, unknown>[];
  } | null>(null);

  useEffect(() => {
    if (!open || data) return;
    void fetchBenchmarks().then(setData).catch(console.error);
  }, [open, data]);

  return (
    <>
      <button className="bench-btn glass" onClick={() => setOpen(true)}>
        Benchmarks
      </button>
      {open && (
        <div className="modal-backdrop" onClick={() => setOpen(false)}>
          <div className="modal glass" onClick={(e) => e.stopPropagation()}>
            <header>
              <h3>Milestone 2–4 Benchmarks</h3>
              <button onClick={() => setOpen(false)}>Close</button>
            </header>
            {!data ? (
              <p>Loading…</p>
            ) : (
              <>
                <h4>Forecast</h4>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Milestone</th>
                        <th>Model</th>
                        <th>ADE</th>
                        <th>FDE</th>
                        <th>Regime Acc</th>
                        <th>Latency</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.forecast.map((r, i) => (
                        <tr key={i}>
                          <td>{String(r.milestone ?? "")}</td>
                          <td>{String(r.model ?? "")}</td>
                          <td>{fmt(r.ade_m)}</td>
                          <td>{fmt(r.fde_m)}</td>
                          <td>{fmt(r.regime_acc)}</td>
                          <td>{fmt(r.latency_ms)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <h4>Engagement (sample)</h4>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Guidance</th>
                        <th>Predictor</th>
                        <th>Radar</th>
                        <th>Hit rate</th>
                        <th>Mean miss</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.engagement.slice(0, 12).map((r, i) => (
                        <tr key={i}>
                          <td>{String(r.guidance ?? "")}</td>
                          <td>{String(r.predictor ?? "")}</td>
                          <td>{String(r.radar ?? "")}</td>
                          <td>{fmt(r.hit_rate)}</td>
                          <td>{fmt(r.mean_miss_m)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </>
  );
}

function fmt(v: unknown) {
  if (typeof v !== "number" || Number.isNaN(v)) return "—";
  return v.toFixed(3);
}
