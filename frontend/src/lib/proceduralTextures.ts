import * as THREE from "three";

function hash2(x: number, y: number) {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return s - Math.floor(s);
}

function noise2(x: number, y: number) {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * (3 - 2 * xf);
  const v = yf * yf * (3 - 2 * yf);
  const a = hash2(xi, yi);
  const b = hash2(xi + 1, yi);
  const c = hash2(xi, yi + 1);
  const d = hash2(xi + 1, yi + 1);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}

function fbm(x: number, y: number, oct = 5) {
  let amp = 0.5;
  let freq = 1;
  let sum = 0;
  for (let i = 0; i < oct; i++) {
    sum += amp * noise2(x * freq, y * freq);
    amp *= 0.5;
    freq *= 2.05;
  }
  return sum;
}

function makeCanvas(size: number) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  return { canvas, ctx };
}

function toTexture(canvas: HTMLCanvasElement) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

/** Soft billowy smoke puff (radial alpha + FBM). */
export function makeSmokePuffTexture(size = 256): THREE.CanvasTexture {
  const { canvas, ctx } = makeCanvas(size);
  const img = ctx.createImageData(size, size);
  const cx = size * 0.5;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = (x - cx) / cx;
      const dy = (y - cx) / cx;
      const r = Math.hypot(dx, dy);
      const n = fbm(x * 0.035, y * 0.035, 5);
      let a = Math.max(0, 1 - r * 1.05);
      a = a * a * (0.55 + n * 0.9);
      a = Math.min(1, Math.max(0, a));
      const i = (y * size + x) * 4;
      const g = 180 + n * 40;
      img.data[i] = g;
      img.data[i + 1] = g;
      img.data[i + 2] = g + 8;
      img.data[i + 3] = Math.floor(a * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  return toTexture(canvas);
}

/** Fire core — hot center fading to transparent. */
export function makeFireCoreTexture(size = 256): THREE.CanvasTexture {
  const { canvas, ctx } = makeCanvas(size);
  const img = ctx.createImageData(size, size);
  const cx = size * 0.5;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = (x - cx) / cx;
      const dy = (y - cx) / cx;
      const r = Math.hypot(dx, dy);
      const n = fbm(x * 0.05 + 3, y * 0.05, 4);
      let a = Math.max(0, 1 - r * 1.15);
      a *= 0.7 + n * 0.6;
      const i = (y * size + x) * 4;
      img.data[i] = 255;
      img.data[i + 1] = Math.floor(120 + (1 - r) * 100);
      img.data[i + 2] = Math.floor(40 + n * 30);
      img.data[i + 3] = Math.floor(Math.min(1, a) * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = toTexture(canvas);
  return tex;
}

/** Tileable arid terrain albedo. */
export function makeTerrainAlbedo(size = 1024): THREE.CanvasTexture {
  const { canvas, ctx } = makeCanvas(size);
  const img = ctx.createImageData(size, size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const n = fbm(x * 0.008, y * 0.008, 6);
      const rock = fbm(x * 0.03 + 9, y * 0.03, 3);
      const i = (y * size + x) * 4;
      const baseR = 110 + n * 55;
      const baseG = 95 + n * 40;
      const baseB = 62 + n * 25;
      const speck = rock > 0.62 ? 28 : 0;
      img.data[i] = Math.min(255, baseR + speck);
      img.data[i + 1] = Math.min(255, baseG + speck * 0.7);
      img.data[i + 2] = Math.min(255, baseB + speck * 0.4);
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = toTexture(canvas);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(18, 18);
  return tex;
}

/** Roughness / bump proxy from same noise field. */
export function makeTerrainBump(size = 512): THREE.CanvasTexture {
  const { canvas, ctx } = makeCanvas(size);
  const img = ctx.createImageData(size, size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const n = fbm(x * 0.02, y * 0.02, 5);
      const v = Math.floor(n * 255);
      const i = (y * size + x) * 4;
      img.data[i] = v;
      img.data[i + 1] = v;
      img.data[i + 2] = v;
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = toTexture(canvas);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(18, 18);
  tex.colorSpace = THREE.NoColorSpace;
  return tex;
}

let _smoke: THREE.CanvasTexture | null = null;
let _fire: THREE.CanvasTexture | null = null;
let _terrain: THREE.CanvasTexture | null = null;
let _bump: THREE.CanvasTexture | null = null;

export function getSmokePuffTexture() {
  return (_smoke ??= makeSmokePuffTexture());
}
export function getFireCoreTexture() {
  return (_fire ??= makeFireCoreTexture());
}
export function getTerrainAlbedo() {
  return (_terrain ??= makeTerrainAlbedo());
}
export function getTerrainBump() {
  return (_bump ??= makeTerrainBump());
}
