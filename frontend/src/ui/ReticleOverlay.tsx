import { useEffect, useRef, useState } from "react";
import { timeToIndex, useSimStore } from "../store";
import { enuToThree } from "../lib/coords";

/** Screen-space tactical HUD (avoids drei Html React 19 unmount bugs). */
export function ReticleOverlay() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const episode = useSimStore((s) => s.episode);
  const time = useSimStore((s) => s.time);
  const blastActive = useSimStore((s) => s.blastActive);
  const hudTarget = useSimStore((s) => s.hudTarget);
  const hudInterceptor = useSimStore((s) => s.hudInterceptor);
  const hudLead = useSimStore((s) => s.hudLead);
  const hudGLoad = useSimStore((s) => s.hudGLoad);
  const hudSpeed = useSimStore((s) => s.hudSpeed);
  const [flash, setFlash] = useState(false);

  useEffect(() => {
    if (!blastActive) {
      setFlash(false);
      return;
    }
    setFlash(true);
    const id = window.setTimeout(() => setFlash(false), 2800);
    return () => window.clearTimeout(id);
  }, [blastActive, episode?.closest_idx]);

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const canvas = canvasRef.current;
      if (!canvas) {
        raf = requestAnimationFrame(draw);
        return;
      }
      const parent = canvas.parentElement;
      if (parent) {
        const w = parent.clientWidth;
        const h = parent.clientHeight;
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      const ndcToPx = (x: number, y: number) => [
        (x * 0.5 + 0.5) * w,
        (-y * 0.5 + 0.5) * h,
      ] as const;

      const diamond = (x: number, y: number, size: number, color: string, label: string) => {
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x, y - size);
        ctx.lineTo(x + size, y);
        ctx.lineTo(x, y + size);
        ctx.lineTo(x - size, y);
        ctx.closePath();
        ctx.stroke();
        ctx.font = "11px IBM Plex Mono, monospace";
        ctx.fillText(label, x + size + 6, y + 4);
      };

      const bracket = (x: number, y: number, size: number, color: string) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.6;
        const s = size;
        const g = s * 0.45;
        // corners
        ctx.beginPath();
        ctx.moveTo(x - s, y - s + g);
        ctx.lineTo(x - s, y - s);
        ctx.lineTo(x - s + g, y - s);
        ctx.moveTo(x + s - g, y - s);
        ctx.lineTo(x + s, y - s);
        ctx.lineTo(x + s, y - s + g);
        ctx.moveTo(x + s, y + s - g);
        ctx.lineTo(x + s, y + s);
        ctx.lineTo(x + s - g, y + s);
        ctx.moveTo(x - s + g, y + s);
        ctx.lineTo(x - s, y + s);
        ctx.lineTo(x - s, y + s - g);
        ctx.stroke();
      };

      if (hudTarget.visible) {
        const [x, y] = ndcToPx(hudTarget.x, hudTarget.y);
        diamond(x, y, 14, "#fb7185", "TGT-01");
      }
      if (hudInterceptor.visible) {
        const [x, y] = ndcToPx(hudInterceptor.x, hudInterceptor.y);
        bracket(x, y, 18, "#2dd4bf");
        ctx.fillStyle = "#2dd4bf";
        ctx.font = "10px IBM Plex Mono, monospace";
        ctx.fillText("INT-01", x + 22, y - 10);
      }
      if (hudLead.visible) {
        const [x, y] = ndcToPx(hudLead.x, hudLead.y);
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(x, y, 6, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x - 10, y);
        ctx.lineTo(x + 10, y);
        ctx.moveTo(x, y - 10);
        ctx.lineTo(x, y + 10);
        ctx.stroke();
      }

      // G / speed tape
      ctx.fillStyle = "rgba(232,238,247,0.85)";
      ctx.font = "12px IBM Plex Mono, monospace";
      ctx.fillText(`${hudGLoad.toFixed(1)} G`, 18, h * 0.42);
      ctx.fillText(`${hudSpeed.toFixed(0)} m/s`, 18, h * 0.42 + 16);

      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [hudTarget, hudInterceptor, hudLead, hudGLoad, hudSpeed]);

  if (!episode) return null;
  const { i0 } = timeToIndex(episode, time);
  const range = episode.range_m[Math.min(i0, episode.closest_idx)] ?? 0;
  const closing = episode.closing_mps[Math.min(i0, episode.closest_idx)] ?? 0;
  const tgt = enuToThree(episode.target_true[Math.min(i0, episode.closest_idx)]);
  const hit = episode.hit;

  return (
    <div className="reticle-overlay" aria-hidden>
      <canvas ref={canvasRef} className="hud-canvas" />
      {!blastActive && (
        <div className="hud-lock-card glass">
          <div className="lock-row hostile">HOSTILE · TGT-01</div>
          <div className="lock-meta">
            RNG {range.toFixed(0)} m · CLS {closing.toFixed(0)} m/s · ALT {tgt.y.toFixed(0)} m
          </div>
          <div className="lock-row friendly">INT-01 · ENGAGED</div>
        </div>
      )}
      {blastActive && flash && (
        <div className={`splash-banner fixed ${hit ? "hit" : "miss"}`}>
          {hit ? "SPLASH — TARGET NEUTRALIZED" : "MISS — FLYBY"}
        </div>
      )}
    </div>
  );
}
