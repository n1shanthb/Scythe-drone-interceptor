import { useEffect, useRef } from "react";
import { timeToIndex, useSimStore } from "../store";

export function Minimap() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const episode = useSimStore((s) => s.episode);
  const time = useSimStore((s) => s.time);
  const sweep = useRef(0);

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const canvas = canvasRef.current;
      if (!canvas || !episode) {
        raf = requestAnimationFrame(draw);
        return;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const w = canvas.width;
      const h = canvas.height;
      sweep.current = (sweep.current + 0.035) % (Math.PI * 2);

      ctx.fillStyle = "rgba(2,12,8,0.28)";
      ctx.fillRect(0, 0, w, h);

      const { i0 } = timeToIndex(episode, time);
      const R = Math.max(episode.launch_range_m * 0.55, 200);
      const sx = (e: number, n: number) =>
        [w / 2 + (e / R) * (w * 0.42), h / 2 - (n / R) * (h * 0.42)] as const;

      ctx.strokeStyle = "rgba(74,222,128,0.28)";
      ctx.lineWidth = 1;
      for (const frac of [0.25, 0.5, 0.75, 1]) {
        ctx.beginPath();
        ctx.arc(w / 2, h / 2, (w * 0.42) * frac, 0, Math.PI * 2);
        ctx.stroke();
        // range labels
        ctx.fillStyle = "rgba(74,222,128,0.55)";
        ctx.font = "9px IBM Plex Mono, monospace";
        const rm = Math.round(R * frac);
        ctx.fillText(`${rm}m`, w / 2 + 4, h / 2 - (w * 0.42) * frac + 10);
      }

      // compass
      ctx.fillStyle = "rgba(74,222,128,0.7)";
      ctx.font = "10px IBM Plex Mono, monospace";
      ctx.fillText("N", w / 2 - 3, 14);
      ctx.fillText("S", w / 2 - 3, h - 6);
      ctx.fillText("W", 6, h / 2 + 3);
      ctx.fillText("E", w - 14, h / 2 + 3);

      // sweep wedge
      ctx.beginPath();
      ctx.moveTo(w / 2, h / 2);
      ctx.arc(w / 2, h / 2, w * 0.42, sweep.current, sweep.current + 0.45);
      ctx.closePath();
      const grad = ctx.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w * 0.42);
      grad.addColorStop(0, "rgba(74,222,128,0.0)");
      grad.addColorStop(1, "rgba(74,222,128,0.25)");
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.strokeStyle = "rgba(74,222,128,0.85)";
      ctx.beginPath();
      ctx.arc(
        w / 2,
        h / 2,
        (episode.protected_dome_m / R) * (w * 0.42),
        0,
        Math.PI * 2,
      );
      ctx.stroke();

      const drawPath = (arr: number[][], color: string, upto: number) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let i = 0; i <= upto; i++) {
          const [x, y] = sx(arr[i][0], arr[i][1]);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      };
      const tgtEnd = Math.min(i0, episode.closest_idx);
      drawPath(episode.target_true, "rgba(56,189,248,0.9)", tgtEnd);
      drawPath(episode.interceptor, "rgba(251,113,133,0.95)", Math.min(i0, episode.closest_idx));

      // intercept marker
      const ci = episode.closest_idx;
      const [cx, cy] = sx(episode.interceptor[ci][0], episode.interceptor[ci][1]);
      ctx.strokeStyle = "rgba(251,191,36,0.9)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(cx - 5, cy);
      ctx.lineTo(cx + 5, cy);
      ctx.moveTo(cx, cy - 5);
      ctx.lineTo(cx, cy + 5);
      ctx.stroke();

      const [tx, ty] = sx(episode.target_true[Math.min(i0, tgtEnd)][0], episode.target_true[Math.min(i0, tgtEnd)][1]);
      const [ix, iy] = sx(
        episode.interceptor[Math.min(i0, episode.closest_idx)][0],
        episode.interceptor[Math.min(i0, episode.closest_idx)][1],
      );
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath();
      ctx.arc(tx, ty, 3.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#fb7185";
      ctx.beginPath();
      ctx.arc(ix, iy, 3.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#f97316";
      ctx.fillRect(w / 2 - 2, h / 2 - 2, 4, 4);

      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [episode, time]);

  return (
    <div className="minimap">
      <div className="minimap-label">PPI</div>
      <canvas ref={canvasRef} width={196} height={196} />
    </div>
  );
}
