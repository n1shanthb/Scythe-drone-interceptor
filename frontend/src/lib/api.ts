import type { Episode, OptionsPayload } from "../types";

const BASE = "";

async function json<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${url}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${body}`);
  }
  return res.json() as Promise<T>;
}

export function fetchOptions() {
  return json<OptionsPayload>("/api/options");
}

export function fetchEpisode(body: {
  regime: string;
  predictor: string;
  guidance: string;
  radar: string;
  kill_radius_m: number;
  seed: number;
  force?: boolean;
}) {
  return json<Episode>("/api/episode", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function fetchBenchmarks() {
  return json<{
    forecast: Record<string, unknown>[];
    engagement: Record<string, unknown>[];
  }>("/api/benchmarks");
}
