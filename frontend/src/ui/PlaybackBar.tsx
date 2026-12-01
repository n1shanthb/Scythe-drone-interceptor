import { timeToIndex, useSimStore } from "../store";
import type { PlaybackSpeed } from "../types";

export function PlaybackBar() {
  const episode = useSimStore((s) => s.episode);
  const playing = useSimStore((s) => s.playing);
  const time = useSimStore((s) => s.time);
  const speed = useSimStore((s) => s.speed);
  const drawerOpen = useSimStore((s) => s.drawerOpen);
  const setPlaying = useSimStore((s) => s.setPlaying);
  const setTime = useSimStore((s) => s.setTime);
  const setControls = useSimStore((s) => s.setControls);
  const replay = useSimStore((s) => s.replay);
  const triggerBlast = useSimStore((s) => s.triggerBlast);

  if (!episode) return null;
  const tmax = episode.t[episode.t.length - 1] || 1;
  const { i0 } = timeToIndex(episode, time);
  const impactT = episode.t[episode.closest_idx] ?? 0;
  const tickPct = Math.min(100, Math.max(0, (impactT / tmax) * 100));

  return (
    <div className={`playback glass ${drawerOpen ? "" : "drawer-closed"}`}>
      <button type="button" onClick={() => setPlaying(!playing)}>
        {playing ? "Pause" : "Play"}
      </button>
      <button type="button" onClick={() => replay()}>Replay</button>
      <button type="button" onClick={() => triggerBlast()}>Replay Blast</button>
      <label className="speed">
        Speed
        <select
          value={speed}
          onChange={(e) => setControls({ speed: Number(e.target.value) as PlaybackSpeed })}
        >
          <option value={0.25}>0.25x</option>
          <option value={0.5}>0.5x</option>
          <option value={1}>1x</option>
          <option value={2}>2x</option>
        </select>
      </label>
      <div className="scrub-wrap">
        <input
          className="scrub"
          type="range"
          min={0}
          max={tmax}
          step={0.01}
          value={time}
          onChange={(e) => {
            setPlaying(false);
            setTime(Number(e.target.value));
          }}
        />
        <div className="impact-tick" style={{ left: `${tickPct}%` }} title="Impact" />
      </div>
      <span className="time">
        t={time.toFixed(2)}s · f={i0}/{episode.n_frames - 1}
      </span>
    </div>
  );
}
