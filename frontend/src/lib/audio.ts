/** Lightweight procedural Web Audio FX — no external assets. */

let ctx: AudioContext | null = null;

function ac(): AudioContext {
  if (!ctx) ctx = new AudioContext();
  return ctx;
}

export function resumeAudio() {
  const c = ac();
  if (c.state === "suspended") void c.resume();
}

export function playImpactBoom(hit: boolean) {
  const c = ac();
  const now = c.currentTime;
  const osc = c.createOscillator();
  const gain = c.createGain();
  const filter = c.createBiquadFilter();
  osc.type = "sine";
  osc.frequency.setValueAtTime(hit ? 55 : 90, now);
  osc.frequency.exponentialRampToValueAtTime(hit ? 28 : 50, now + 0.45);
  filter.type = "lowpass";
  filter.frequency.value = hit ? 180 : 320;
  gain.gain.setValueAtTime(hit ? 0.55 : 0.2, now);
  gain.gain.exponentialRampToValueAtTime(0.001, now + (hit ? 1.1 : 0.4));
  osc.connect(filter);
  filter.connect(gain);
  gain.connect(c.destination);
  osc.start(now);
  osc.stop(now + 1.2);

  // Noise burst
  const len = c.sampleRate * 0.35;
  const buf = c.createBuffer(1, len, c.sampleRate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < len; i++) data[i] = (Math.random() * 2 - 1) * (1 - i / len);
  const noise = c.createBufferSource();
  noise.buffer = buf;
  const ng = c.createGain();
  ng.gain.setValueAtTime(hit ? 0.35 : 0.12, now);
  ng.gain.exponentialRampToValueAtTime(0.001, now + 0.35);
  noise.connect(ng);
  ng.connect(c.destination);
  noise.start(now);
}

export function playLaunchWhoosh() {
  const c = ac();
  const now = c.currentTime;
  const osc = c.createOscillator();
  const gain = c.createGain();
  osc.type = "sawtooth";
  osc.frequency.setValueAtTime(120, now);
  osc.frequency.exponentialRampToValueAtTime(40, now + 0.4);
  gain.gain.setValueAtTime(0.08, now);
  gain.gain.exponentialRampToValueAtTime(0.001, now + 0.45);
  osc.connect(gain);
  gain.connect(c.destination);
  osc.start(now);
  osc.stop(now + 0.5);
}
