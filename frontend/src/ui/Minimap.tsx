import { useEffect, useRef } from "react";
import { timeToIndex, useSimStore } from "../store";

export function Minimap() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const episode = useSimStore((s) => s.episode);
  const time = useSimStore((s) => s.time);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !episode) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "rgba(7,17,31,0.85)";
    ctx.fillRect(0, 0, w, h);

    const { i0 } = timeToIndex(episode, time);
    const R = Math.max(episode.launch_range_m * 0.55, 200);
    const sx = (e: number, n: number) => [w / 2 + (e / R) * (w * 0.45), h / 2 - (n / R) * (h * 0.45)] as const;

    // range rings
    ctx.strokeStyle = "rgba(45,212,191,0.25)";
    for (const frac of [0.25, 0.5, 0.75, 1]) {
      ctx.beginPath();
      ctx.arc(w / 2, h / 2, (w * 0.45) * frac, 0, Math.PI * 2);
      ctx.stroke();
    }
    // dome
    ctx.strokeStyle = "rgba(74,222,128,0.7)";
    ctx.beginPath();
    ctx.arc(w / 2, h / 2, (episode.protected_dome_m / R) * (w * 0.45), 0, Math.PI * 2);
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
    drawPath(episode.target_true, "#38bdf8", i0);
    drawPath(episode.interceptor, "#fb7185", i0);

    const [tx, ty] = sx(episode.target_true[i0][0], episode.target_true[i0][1]);
    const [ix, iy] = sx(episode.interceptor[i0][0], episode.interceptor[i0][1]);
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc(tx, ty, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#fb7185";
    ctx.beginPath();
    ctx.arc(ix, iy, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f97316";
    ctx.fillRect(w / 2 - 2, h / 2 - 2, 4, 4);
  }, [episode, time]);

  return (
    <div className="minimap">
      <div className="minimap-label">PPI</div>
      <canvas ref={canvasRef} width={180} height={180} />
    </div>
  );
}
